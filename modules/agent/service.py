"""步骤 1-4 的编排层：把「配置 → 规则 → 检索 → 计算」串成一次合规检查。

这正是架构图的核心闭环：
    输入 → 检测中台（先查硬性规则）
         → 数据中台（条文级检索取证）
         → 执行核（确定性计算 + 组装答复）
         → 检测中台（输出溯源体检，不过则重试一次）
         → 输出

注意这里刻意**不用 LLM**：1-4 步的目标是「能跑的景观检索工具」，
框架是否成立必须先用确定性方式验证。步骤 6 把 llm_draft 插进
_compose 的位置即可，其余流程与测试全部复用。

工具边界约定（唯一口径，勿在别处再拆壳）：
    ToolRegistry.call() -> ToolResult
    本模块统一用 _tool_payload() 取 data 字典，用 _tool_ok() 判成功。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from common.logger import timed
from common.types import SpecHit, Violation
from .analysis import build_findings, cite_of
from infra.facade import get_data, get_inspector, get_llm
from kernel import bus, set_data

from .contracts import gate, plan_for, validate_output
from .schema import (AgentState, BusinessResult, CheckResult,
                    _RATE_LIMITS, is_deprecated, scope_ok, limit_unit)
from .tools import ToolRegistry, cite, format_hits

_MAX_RETRY = 1


# ---------------------------------------------------------------- 工具边界适配


def _tool_payload(res: Any) -> Dict[str, Any]:
    """拆工具返回值：兼容 dict / ToolResult / ToolResult 套 ToolResult。"""
    seen = 0
    cur = res
    while seen < 5:
        seen += 1
        if isinstance(cur, dict):
            return cur
        data = getattr(cur, "data", None)
        if data is None:
            return {}
        cur = data
    return cur if isinstance(cur, dict) else {}


def _tool_ok(res: Any) -> bool:
    return bool(getattr(res, "ok", False) or
                (isinstance(res, dict) and res.get("ok")))

def _tool_error(res: Any) -> str:
    return str(getattr(res, "error", None) or
               (res.get("error") if isinstance(res, dict) else None) or "")


# ---------------------------------------------------------------- 中台装配


def _bind_store(store: Any, auto_ingest: bool) -> None:
    """调用方传入 store 时绑到检索工具；默认走数据中台门面。"""
    if store is not None:
        from .tools.spec_search import set_store
        set_store(store)
        if int(getattr(store, "size", 0) or 0) == 0:
            try:
                store.ingest_dir()
            except Exception:
                pass
    if auto_ingest:
        get_data().ensure_ready()


# ---------------------------------------------------------------- 节点实现


async def node_compute(state: AgentState, tools: ToolRegistry) -> AgentState:
    """确定性计算节点：能算的先算，不把算术交给模型。"""
    for step in plan_for(state.slots):
        if step["tool"] != "calculator":
            continue
        name = str(step["tool"])
        gate(name, "auto", False)
        res = await tools.call(name, dict(step["args"]))
        if _tool_ok(res):
            data = _tool_payload(res)
            state.computed.update(
                {k: v for k, v in data.items() if k not in ("ok", "formula", "error")}
            )
            if data.get("formula"):
                state.step_trace.append(f"calc:{data['formula']}")
        else:
            state.step_trace.append(f"calc_failed:{_tool_error(res)}")
    return state


async def node_retrieve(state: AgentState, tools: ToolRegistry,
                        source: Optional[str] = None) -> AgentState:
    query = (state.query or "").strip() or _build_query(state)

    args: Dict[str, Any] = {"query": query, "top_k": state.slots.get("top_k") or 5}
    if source:
        args["source"] = source
    # 闭环 B：执行核 ⇄ 数据中台（经 kernel.bus，含超时/熔断/钩子留痕）
    raw = await bus.retrieve(query, top_k=int(args["top_k"]), source=source,
                             session_id=state.session_id, trace_id=state.query[:16])
    if not raw:
        raw = await bus.retrieve("居住区绿地率 规范条文要求", top_k=int(args["top_k"]),
                                 session_id=state.session_id, trace_id=state.query[:16])

    state.hits = bus.to_hits(raw)                # 规则校验继续用 SpecHit，不动
    state.raw_hits = raw                          # ← 只放 state，不进 BusinessResult
    return state


async def node_check(state: AgentState, inspector: Inspector) -> AgentState:
    """检测节点：输入侧规则校验 + 输出侧溯源体检，一次跑完。"""
    facts = _facts(state)
    # 闭环 A：执行核 ⇄ 检测中台（经 kernel.bus，钩子可拦截/审计）
    passed, vs = bus.inspect(facts, session_id=state.session_id)
    out_ok, out_vs = bus.validate(state.answer, state.hits, session_id=state.session_id)
    all_vs = list(vs) + list(out_vs)
    state.check = CheckResult(
        passed=passed and out_ok, violations=all_vs,
        fatal_count=sum(v.level == "FATAL" for v in all_vs),
        warn_count=sum(v.level == "WARN" for v in all_vs),
    )
    state.step_trace.append(f"check:{'pass' if state.check.passed else 'fail'}")
    return state


# ---------------------------------------------------------------- 编排


async def run_check(
    query: str,
    facts: Optional[Dict[str, object]] = None,
    session_id: str = "default",
    *,
    tools: Optional[ToolRegistry] = None,
    inspector: Optional[Inspector] = None,
    store: Optional[VectorStore] = None,
    auto_ingest: bool = True,
    llm: Any = None,
) -> BusinessResult:
    """合规检查唯一入口。

    历史上这里有一份「不用 langgraph 的线性实现」，与 run_graph_check
    逐段重复（节点、重试、RESULT/REJECTED 组装各两份），且行为会分叉。
    现统一委托图闭环：节点实现（node_compute/node_retrieve/node_check）
    仍在本文件，图只负责编排，LLM 缺席时 opinion 节点自动回退模板。
    """
    return await run_graph_check(
        query, facts, session_id,
        tools=tools, inspector=inspector, store=store,
        auto_ingest=auto_ingest, llm=llm,
    )


# ---------------------------------------------------------------- 步骤6：图入口


async def run_graph_check(
    query: str,
    facts: Optional[Dict[str, object]] = None,
    session_id: str = "default",
    *,
    tools: Optional[ToolRegistry] = None,
    inspector: Optional[Inspector] = None,
    store: Optional[VectorStore] = None,
    auto_ingest: bool = True,
    llm: Any = None,
) -> BusinessResult:
    """步骤 6 闭环入口：与 run_check 同签名同返回，内部走 StateGraph。

    与 run_check 的差异只有一处：答复生成走 graph 的 opinion 节点
    （LLM 优先 + 幻觉拦截，失败回退 _compose 模板），其余节点完全复用。
    main.py / 第七步 api 可按需把 run_check 换成本函数，行为对历史测试透明。
    """
    from .graph import GraphCtx, build_pipeline

    tools = tools or ToolRegistry()
    inspector = inspector or get_inspector()
    llm = llm if llm is not None else get_llm()
    _bind_store(store, auto_ingest)

    state = AgentState(session_id=session_id, query=query,
                       slots={k: str(v) for k, v in (facts or {}).items() if v not in (None, "")})

    missing = bus.missing_required(state.slots)
    if missing:
        state.missing = missing
        return BusinessResult(
            type="CLARIFY", ask=bus.ask_for(missing),
            slots=dict(state.slots),
            trace={"missing": missing, "step_trace": state.step_trace},
        )

    ctx = GraphCtx(tools=tools, inspector=inspector, llm=llm, max_retry=_MAX_RETRY)
    state = await build_pipeline().compile().arun(state, ctx)

    if not (state.check and state.check.passed):
        return BusinessResult(
            type="REJECTED", draft=state.answer,
            findings=[_with_clause(v, state.hits) for v in state.check.rule_violations()] if state.check else [],
            finding_details=build_findings(state),
            violations=[v.to_dict() for v in state.check.violations] if state.check else [],
            sources=[h.source for h in state.hits],
            citations=[cite(h) for h in state.hits],
            raw_hits=list(getattr(state, "raw_hits", []) or []),
            trace={"retry": state.retry, "step_trace": state.step_trace,
                   "computed": dict(state.computed), "query_used": state.query},
        )

    out = BusinessResult(
        type="RESULT", draft=state.answer,
        sources=[h.source for h in state.hits],
        citations=[cite(h) for h in state.hits],
        raw_hits=list(getattr(state, "raw_hits", []) or []),
        slots=dict(state.slots), new_slots=_new_slots(state),
        findings=[v.message for v in state.check.violations if v.level == "WARN"],
        finding_details=build_findings(state),
        violations=[v.to_dict() for v in state.check.violations if v.level == "WARN"],
        trace={"retry": state.retry, "step_trace": state.step_trace,
               "raw_hits": list(getattr(state, "raw_hits", []) or []),
               "computed": dict(state.computed), "query_used": state.query},
    )
    validate_output(out.to_dict())
    return out


# ---------------------------------------------------------------- 组装与工具函数


def _with_clause(v: Violation, hits: Sequence[SpecHit]) -> str:
    """规则 message + 规则号 + 条号，让打回意见可直接对照条文。"""
    clause = v.clause_id if v.clause_id and v.clause_id != "-" else ""
    # 规则未挂条号时，退回检索 top1 作为参考依据
    if not clause and hits:
        clause = hits[0].clause_id
    head = f"[{v.rule_id}]"
    return f"{head} {clause} {v.message}".strip()


def _compose(state: AgentState, retry: bool = False) -> str:
    """确定性答复模板。步骤 6 替换为 llm_draft 工具，
    传入 constraints + state.hits 作为唯一事实来源。"""
    parts: List[str] = []
    if state.computed.get("formula"):
        parts.append(f"【核算】{state.computed['formula']}")
    if state.check and state.check.violations:
        parts.append("【检测中台意见】\n" + state.check.explain())
    elif not retry:
        parts.append("【检测中台意见】未发现硬性不合规项。")
    if state.hits:
        parts.append("【规范依据】\n" + format_hits(state.hits, with_content=True))
    else:
        parts.append("【规范依据】知识库中未检索到可直接引用的条文，"
                     "建议补充地方标准或确认条号后再判断。")
    if retry:
        parts.insert(0, "（已按检测意见复核）")
    return "\n\n".join(parts)


def _facts(state: AgentState) -> Dict[str, object]:
    """facts = 用户槽位 + 工具算出的值。检测规则只认这套口径。"""
    facts: Dict[str, object] = dict(state.slots)
    if state.computed.get("value") is not None:
        facts["green_rate"] = state.computed["value"]
    facts.setdefault("query", state.query)
    return facts


def _new_slots(state: AgentState) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if state.computed.get("value") is not None:
        out["green_rate"] = str(state.computed["value"])
    return out


def _build_query(state: AgentState) -> str:
    ptype = state.slots.get("project_type", "")
    city = state.slots.get("city", "")
    return f"{city}{ptype}绿地率 规范条文要求".strip() or "景观绿地率规范条文"


__all__ = ["run_check", "run_graph_check",
           "node_compute", "node_retrieve", "node_check", "build_findings"]
