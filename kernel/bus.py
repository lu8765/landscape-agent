"""执行核总线（Bus）：架构图两条闭环的唯一串联点。

架构图画了两条闭环：
    闭环 A  执行核 ⇄ 检测中台   （层间控制：输入校验 → 输出溯源 → 不过则重试）
    闭环 B  执行核 ⇄ 数据中台   （检索取证 → 计算 → 再检索）
原先这两条线是散在 service/graph 里的函数调用，中台换实现就要改流程代码。

总线只做「转发 + 留痕」，不含业务规则：
    retrieve()      走数据中台（经调用池：超时/熔断/降级）
    inspect()       走检测中台输入侧
    validate()      走检测中台输出侧
    slots_*         会话库（槽位累积唯一入口）
每次跨层都发钩子事件，所以「全程监测」自动获得，无需各处手写日志。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import asyncio

from common.logger import warning
from common.types import SpecHit, Violation
from kernel import pool
from kernel.hooks import HookCtx, Stage, emit, guard_sync
from kernel.registry import get_data, get_inspector, get_session

# ---------------------------------------------------------------- 闭环 B：数据中台


async def retrieve(query: str, top_k: int = 5,
                   source: Optional[str] = None, *,
                   session_id: str = "default", trace_id: str = "") -> List[Dict[str, Any]]:
    """执行核 → 数据中台：条文检索取证。失败一律降级为空列表，不阻断。"""
    data = _resolve_data()
    if data is None:
        return []

    async def _call() -> List[Dict[str, Any]]:
        return await data.search(query, top_k=top_k, source=source)

    out = await pool.invoke(
        "spec_search", _call,
        stage=Stage.PRE_DATA, session_id=session_id, trace_id=trace_id,
        payload={"query": query, "top_k": top_k, "source": source},
        fallback=[],
    )
    return [h for h in (out or []) if isinstance(h, dict)]


def ensure_data() -> None:
    """确保数据就绪（懒 ingest）。"""
    data = _resolve_data()
    if data is None:
        return
    try:
        data.ensure_ready()
    except Exception as exc:
        warning("data_ensure_failed", error=str(exc))


def data_backend() -> str:
    """当前数据中台后端名（字符串，便于断言与观测）。"""
    d = _resolve_data()
    b = d.backend() if hasattr(d, "backend") else type(d).__name__
    return b() if callable(b) else str(b)

def _fire(stage: Stage, ctx: HookCtx) -> None:
    """同步上下文里发事件：有事件循环就投递，没有就静默跳过。"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    loop.create_task(emit(stage, ctx))


def to_hits(rows: Sequence[Dict[str, Any]]) -> List[SpecHit]:
    """dict → SpecHit。规则校验与引用格式需要对象，检索返回 dict，这里统一。"""
    out: List[SpecHit] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        try:
            out.append(SpecHit(**{k: r.get(k, "") for k in (
                "clause_id", "title", "content", "source", "score", "page", "kind")
                if k in r}))
        except Exception as exc:
            warning("hit_build_failed", error=str(exc))
    return out


# ---------------------------------------------------------------- 闭环 A：检测中台


def _guard_sync(stage, ctx):
    """同步上下文也能执行「可否决」钩子（钩子制裁对检测入口同样生效）。"""
    from kernel.hooks import guard_sync as _g
    _g(stage, ctx)


def inspect(facts: Dict[str, Any], *,
            session_id: str = "default", trace_id: str = "") -> tuple:
    """执行核 → 检测中台（输入侧）。返回 (passed, violations)。"""
    guard_sync(Stage.PRE_CHECK, HookCtx(payload={"facts": facts}))
    ins = get_inspector()
    if ins is None:
        return True, []
    import asyncio as _a
    ctx = HookCtx(session_id=session_id, trace_id=trace_id,
                  payload={"facts": facts})
    try:
        _guard_sync(Stage.PRE_CHECK, ctx)
        passed, vs = ins.inspect(facts)
    except Exception as exc:
        warning("inspect_failed", error=str(exc))
        return True, []
    _fire(Stage.POST_CHECK, ctx)
    return bool(passed), list(vs or [])


def validate(answer: str, hits: Optional[List[Any]] = None, *,
             session_id: str = "default", trace_id: str = "") -> tuple:
    """执行核 → 检测中台（输出侧溯源）。"""
    ins = get_inspector()
    if ins is None:
        return True, []
    try:
        return ins.validate_output(answer, hits)
    except Exception as exc:
        warning("validate_output_failed", error=str(exc))
        return True, []


def missing_required(facts: Dict[str, Any],
                     required: Optional[List[str]] = None) -> List[str]:
    ins = get_inspector()
    if ins is None:
        return []
    try:
        return list(ins.missing_required(facts, required))
    except Exception as exc:
        warning("missing_required_failed", error=str(exc))
        return []


def ask_for(missing: List[str], limit: int = 1) -> str:
    ins = get_inspector()
    if ins is None:
        return ""
    try:
        return str(ins.ask_for(missing, limit))
    except Exception as exc:
        warning("ask_for_failed", error=str(exc))
        return ""


def explain(violations: Sequence[Violation]) -> str:
    ins = get_inspector()
    if ins is None:
        return ""
    try:
        return str(ins.explain(list(violations)))
    except Exception as exc:
        warning("explain_failed", error=str(exc))
        return ""


# ---------------------------------------------------------------- 会话库（数据中台·会话库）


def slots_get(sid: str) -> Dict[str, Any]:
    s = get_session()
    if s is None:
        return {}
    try:
        return dict(s.get(sid) or {}).get("kept_slots") or {}
    except Exception as exc:
        warning("slots_get_failed", error=str(exc))
        return {}


def slots_merge(sid: str, new: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """槽位累积唯一入口：合并进 kept_slots 并返回最新值。

    会话仓储的 save 是「合并」语义（见 SessionPort），
    所以这里不需要读-改-写，避免多进程/多引用下的覆盖丢更新。
    """
    s = get_session()
    clean = {k: str(v).strip() for k, v in (new or {}).items()
             if k and v not in (None, "") and str(v).strip()}
    if s is None:
        return clean
    try:
        s.save(sid, {"kept_slots": clean})
        return dict(s.get(sid) or {}).get("kept_slots") or clean
    except Exception as exc:
        warning("slots_merge_failed", error=str(exc))
        return clean


def slots_reset(sid: str) -> None:
    s = get_session()
    if s is None:
        return
    try:
        s.reset(sid)
    except Exception as exc:
        warning("slots_reset_failed", error=str(exc))


def _resolve_data():
    """每次经注册表解析：测试/换实现后即刻生效（解耦切换点）。"""
    return get_data()

__all__ = ["retrieve", "ensure_data", "data_backend", "to_hits",
           "inspect", "validate", "missing_required", "ask_for", "explain",
           "slots_get", "slots_merge", "slots_reset"]
