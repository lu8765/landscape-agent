"""执行核总线（Bus）：架构图两条闭环的唯一串联点。

闭环 A 执行核 ⇄ 检测中台：输入校验 → 输出溯源 → 不过则重试
闭环 B 执行核 ⇄ 数据中台：检索取证 → 计算 → 再检索

总线只做转发与留痕，不含业务规则；钩子总线由检测中台实例提供（不再使用全局 hooks）。
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import MutableMapping, Optional

from common.logger import warning
from common.types import SpecHit
from infra.inspector.contracts import CheckResult, Violation
from infra.inspector.hooks import HookBus, HookCtx, Stage
from infra.ports.inspector_port import InspectorPort
from kernel import pool
from kernel.registry import get_center, get_data, get_inspector, get_session

# ---------------------------------------------------------------- 闭环 B：数据中台


async def retrieve(query: str, top_k: int = 5,
                   source: Optional[str] = None, *,
                   tool: str = "spec_search",
                   session_id: str = "default",
                   trace_id: str = "") -> list[Mapping[str, object]]:
    """执行核 → 数据中台：条文检索取证。失败一律降级为空列表，不阻断。"""
    data = _resolve_data()
    if data is None:
        return []

    async def _call() -> list[Mapping[str, object]]:
        result = data.search(query, top_k=top_k, source=source)
        if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
            return await result
        return list(result or [])

    out = await pool.invoke(
        tool, _call,
        stage=Stage.PRE_DATA, session_id=session_id, trace_id=trace_id,
        payload={"query": query, "top_k": top_k, "source": source,
                 "tool": tool, "data_stage": data_stage()},
        fallback=[],
    )
    return [h for h in (out or []) if isinstance(h, Mapping)]


def ensure_data() -> None:
    """确保数据就绪（懒 ingest）。"""
    data = _resolve_data()
    if data is None:
        return
    try:
        result = data.ensure_ready()
        if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(result)
            else:
                loop.create_task(result)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        warning("data_ensure_failed", error=str(exc))


def data_backend() -> str:
    """当前数据中台后端名（字符串，便于断言与观测）。"""
    resolved = _resolve_data()
    attr = getattr(resolved, "backend", type(resolved).__name__)
    return str(attr() if callable(attr) else attr)


def capability_report() -> object:
    """取数据中台能力报告；没有配置中心时返回 None。"""
    center = get_center()
    if center is None:
        return None
    return center.capability_report()


def data_stage() -> str:
    """当前数据中台总体阶段，写入 PRE_DATA / POST_DATA 轨迹。"""
    try:
        report = capability_report()
        if report is None:
            return "unknown"
        return str(getattr(report, "overall_stage", "unknown"))
    except (AttributeError, RuntimeError, OSError, ValueError, TypeError, KeyError):
        return "unknown"


def to_hits(rows: Sequence[Mapping[str, object]]) -> list[SpecHit]:
    """dict → SpecHit。规则校验与引用格式需要对象，检索返回 dict，这里统一。"""
    out: list[SpecHit] = []
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        try:
            out.append(SpecHit(**{k: row.get(k, "") for k in (
                "clause_id", "title", "content", "source", "score", "page", "kind")
                if k in row}))
        except (TypeError, ValueError) as exc:
            warning("hit_build_failed", error=str(exc))
    return out


# ---------------------------------------------------------------- 钩子辅助（由检测中台实例提供）


def _hooks_of(inspector: Optional[InspectorPort] | object) -> HookBus | None:
    if inspector is None:
        return None
    hooks = getattr(inspector, "hooks", None)
    return hooks if isinstance(hooks, HookBus) else None


def _current_inspector(inspector: Optional[InspectorPort] | object) -> object | None:
    if inspector is not None:
        return inspector
    return get_inspector()


async def emit_hook(stage: Stage, ctx: HookCtx,
                    inspector: Optional[InspectorPort] | object = None) -> None:
    """异步发挂点事件；没有检测中台/钩子总线时静默跳过。"""
    hooks = _hooks_of(_current_inspector(inspector))
    if hooks is not None:
        await hooks.emit(stage, ctx)


# ---------------------------------------------------------------- 闭环 A：检测中台

_DETECTION_ERRORS = (AttributeError, KeyError, TypeError, ValueError,
                     ZeroDivisionError, OSError, RuntimeError)
_CHECK_UNAVAILABLE = "检测中台暂不可用，无法完成输入合规校验；业务判定已停止，请稍后重试。"
_OUTPUT_UNAVAILABLE = "检测中台暂不可用，无法完成输出溯源体检；已停止输出，请稍后重试。"


def _check_failure(message: str) -> CheckResult:
    """检测中台故障时的统一失败结果：业务路线 fail-closed，不放行。"""
    violation = Violation(rule_id="SYS-CHECK", clause_id="-", level="FATAL",
                          message=message)
    return CheckResult(passed=False, violations=(violation,))


def _output_failure(message: str) -> list[Violation]:
    return [Violation(rule_id="SYS-OUTPUT", clause_id="-", level="FATAL",
                      message=message)]


def check(facts: Mapping[str, object], *,
          session_id: str = "default", trace_id: str = "",
          inspector: Optional[InspectorPort] | object = None) -> CheckResult:
    """执行核 → 检测中台（输入侧），返回完整 CheckResult。

    显式传入 inspector 时优先使用（执行核依赖注入生效）；PRE_CHECK 钩子可否决。
    检测中台未装配或执行异常时返回失败结果，不把“没检成”当成“通过”。
    """
    try:
        ins = _current_inspector(inspector)
    except _DETECTION_ERRORS as exc:
        warning("inspect_unavailable", error=str(exc))
        return _check_failure(_CHECK_UNAVAILABLE)
    hooks = _hooks_of(ins)
    ctx = HookCtx(session_id=session_id, trace_id=trace_id,
                  payload={"facts": dict(facts)})
    if hooks is not None:
        hooks.guard_sync(Stage.PRE_CHECK, ctx)
    if ins is None:
        warning("inspect_unavailable", error="inspector_not_configured")
        return _check_failure(_CHECK_UNAVAILABLE)
    try:
        checker = getattr(ins, "check", None)
        if callable(checker):
            result = checker(facts, session_id=session_id, trace_id=trace_id)
            if isinstance(result, CheckResult):
                if hooks is not None:
                    hooks.emit_sync(Stage.POST_CHECK, ctx)
                return result
        passed, violations = ins.inspect(facts)
        result = CheckResult(passed=bool(passed),
                             violations=tuple(violations or ()))
    except _DETECTION_ERRORS as exc:
        warning("inspect_failed", error=str(exc))
        return _check_failure(_CHECK_UNAVAILABLE)
    if hooks is not None:
        hooks.emit_sync(Stage.POST_CHECK, ctx)
    return result


def inspect(facts: Mapping[str, object], *,
            session_id: str = "default", trace_id: str = "",
            inspector: Optional[InspectorPort] | object = None) -> tuple[bool, list[Violation]]:
    """兼容入口：返回 (passed, violations)。"""
    result = check(facts, session_id=session_id, trace_id=trace_id,
                   inspector=inspector)
    return result.passed, list(result.violations)


def validate(answer: str, hits: Optional[Sequence[object]] = None, *,
             session_id: str = "default", trace_id: str = "",
             inspector: Optional[InspectorPort] | object = None) -> tuple[bool, list[Violation]]:
    """执行核 → 检测中台（输出侧溯源）；检测异常时返回失败，不放行输出。"""
    try:
        ins = _current_inspector(inspector)
    except _DETECTION_ERRORS as exc:
        warning("validate_unavailable", error=str(exc))
        return False, _output_failure(_OUTPUT_UNAVAILABLE)
    if ins is None:
        warning("validate_unavailable", error="inspector_not_configured")
        return False, _output_failure(_OUTPUT_UNAVAILABLE)
    try:
        source_list = list(hits) if hits is not None else None
        return ins.validate_output(answer, source_list)
    except _DETECTION_ERRORS as exc:
        warning("validate_output_failed", error=str(exc))
        return False, _output_failure(_OUTPUT_UNAVAILABLE)


def missing_required(facts: Mapping[str, object],
                     required: Optional[Sequence[str]] = None, *,
                     inspector: Optional[InspectorPort] | object = None) -> list[str]:
    ins = _current_inspector(inspector)
    if ins is None:
        return []
    try:
        req = list(required) if required is not None else None
        return list(ins.missing_required(facts, req))
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        warning("missing_required_failed", error=str(exc))
        return []


def ask_for(missing: Sequence[str], limit: int = 1, *,
            inspector: Optional[InspectorPort] | object = None) -> str:
    ins = _current_inspector(inspector)
    if ins is None:
        return ""
    try:
        return str(ins.ask_for(list(missing), limit))
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        warning("ask_for_failed", error=str(exc))
        return ""


def explain(violations: Sequence[Violation], *,
            inspector: Optional[InspectorPort] | object = None) -> str:
    ins = _current_inspector(inspector)
    if ins is None:
        return ""
    try:
        return str(ins.explain(list(violations)))
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        warning("explain_failed", error=str(exc))
        return ""


# ---------------------------------------------------------------- 会话库（数据中台·会话库）


def slots_get(sid: str) -> MutableMapping[str, object]:
    session = get_session()
    if session is None:
        return {}
    try:
        return dict(session.get(sid) or {}).get("kept_slots") or {}
    except (AttributeError, KeyError, TypeError, OSError) as exc:
        warning("slots_get_failed", error=str(exc))
        return {}


def slots_merge(sid: str, new: Optional[Mapping[str, object]]) -> MutableMapping[str, object]:
    """槽位累积唯一入口：合并进 kept_slots 并返回最新值。"""
    session = get_session()
    clean = {k: str(v).strip() for k, v in (new or {}).items()
             if k and v not in (None, "") and str(v).strip()}
    if session is None:
        return clean
    try:
        session.save(sid, {"kept_slots": clean})
        return dict(session.get(sid) or {}).get("kept_slots") or clean
    except (AttributeError, KeyError, TypeError, OSError) as exc:
        warning("slots_merge_failed", error=str(exc))
        return clean


def slots_reset(sid: str) -> None:
    session = get_session()
    if session is None:
        return
    try:
        session.reset(sid)
    except (AttributeError, OSError) as exc:
        warning("slots_reset_failed", error=str(exc))


def _resolve_data():
    """每次经注册表解析：测试/换实现后即刻生效（解耦切换点）。"""
    return get_data()


__all__ = [
    "HookCtx", "Stage",
    "retrieve", "ensure_data", "data_backend", "capability_report", "data_stage",
    "to_hits", "emit_hook", "check", "inspect", "validate",
    "missing_required", "ask_for", "explain",
    "slots_get", "slots_merge", "slots_reset",
]