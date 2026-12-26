"""执行核节点实现与唯一入口：把「配置 → 规则 → 检索 → 计算」串成一次合规检查。

闭环口径：
    输入 → 缺料反问（检测中台）
         → 计算（按目录派生关系 + 登记计算能力组装）
         → 检索（数据中台；为空做一次弱化重试）
         → 规则校验（检测中台输入侧）
         → 意见生成（模型池注入的 LLMClient 优先，失败/幻觉回退模板）
         → 输出体检（检测中台输出侧；仅 OUT-* 不过可重试）
         → 输出

节点依赖从 GraphCtx 注入；默认节点在这里实现，图编排在 graph.py。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import MutableMapping, Optional

from common.config import get_settings
from common.logger import warning
from common.types import SpecHit, ViolationPort, norm_clause
from infra.llm.client import LLMClient
from infra.ports.inspector_port import InspectorPort
from kernel import bus
from kernel.registry import get_data, get_inspector

from .analysis import build_findings, limit_clause_for
from .contracts import build_retrieval_query, plan_for, validate_output
from .schema import AgentState, BusinessResult, CheckResult, catalog_for
from .tools import ToolRegistry, cite, format_hits


# ---------------------------------------------------------------- 工具边界适配


def _tool_payload(res: object) -> Mapping[str, object]:
    """拆工具返回值：单层 ToolResult → data Mapping，不再剥多层壳。"""
    if isinstance(res, Mapping):
        return res
    data = getattr(res, "data", None)
    if isinstance(data, Mapping):
        return data
    return {}


def _tool_ok(res: object) -> bool:
    if isinstance(res, Mapping):
        return bool(res.get("ok"))
    return bool(getattr(res, "ok", False))


def _tool_error(res: object) -> str:
    if isinstance(res, Mapping):
        return str(res.get("error") or "")
    return str(getattr(res, "error", None) or "")


# ---------------------------------------------------------------- 中台装配


async def _bind_store(store: object, auto_ingest: bool) -> None:
    """调用方传入 store 时替换当前中心知识库；auto_ingest 时等待知识库就绪。"""
    if store is not None:
        from infra.data_center.center import KnowledgeLibrary
        from kernel.registry import get_center
        center = get_center()
        if center is not None and hasattr(center, "knowledge"):
            center.knowledge = KnowledgeLibrary(store)
        if int(getattr(store, "size", 0) or 0) == 0:
            try:
                store.ingest_dir()
            except (OSError, ValueError, RuntimeError) as exc:
                warning("store_ingest_failed", error=str(exc))
    if auto_ingest:
        data = get_data()
        if data is None:
            return
        result = data.ensure_ready()
        if hasattr(result, "__await__"):
            await result


# ---------------------------------------------------------------- 节点实现


async def node_compute(state: AgentState, tools: ToolRegistry) -> AgentState:
    """确定性计算节点：按目录派生关系 + 已登记计算能力组装工序并执行。"""
    catalog = catalog_for(state.industry)
    calculations = tools.registered_calculations()
    facts = dict(state.slots)
    facts.setdefault("query", state.query)
    facts.setdefault("topic", state.topic)
    for step in plan_for(facts, catalog, calculations):
        if step.kind != "compute":
            continue
        res = await tools.call(step.tool, step.args,
                               session_id=state.session_id)
        if _tool_ok(res):
            data = _tool_payload(res)
            for key, value in data.items():
                if key not in ("ok", "error"):
                    state.computed[str(key)] = value
            formula = data.get("formula")
            if formula:
                state.step_trace.append(f"calc:{formula}")
        else:
            state.step_trace.append(f"calc_failed:{_tool_error(res)}")
    return state


async def node_retrieve(state: AgentState, source: Optional[str] = None) -> AgentState:
    """检索节点：原话 → 规范用词改写（.contracts）→ 数据中台取证。

    第一次为空时做一次弱化重试（只留话题规范用词），并如实记录
    retrieval_status / assumptions / query_used_weak，供 trace 与答复口径使用。
    """
    catalog = catalog_for(state.industry)
    state.topic = state.topic or catalog.topic_of(state.query)
    plan = build_retrieval_query(state.query, state.slots, state.topic, catalog)
    state.query_used = plan.text
    state.query_used_weak = ""
    state.assumptions = list(plan.assumptions)
    state.step_trace.append(f"rewrite:{plan.text[:24]}")

    top_k = int(state.slots.get("top_k") or get_settings().retrieval.top_k)
    tool_name = catalog.retrieval_tool
    raw = await bus.retrieve(plan.text, top_k=top_k, source=source, tool=tool_name,
                             session_id=state.session_id, trace_id=plan.text[:16])
    if not raw:
        retry_text = plan.weak_retry_text()
        if retry_text and retry_text != plan.text:
            state.query_used_weak = retry_text
            state.step_trace.append(f"rewrite_weak:{retry_text[:24]}")
            raw = await bus.retrieve(retry_text, top_k=top_k, source=source,
                                     tool=tool_name,
                                     session_id=state.session_id,
                                     trace_id=retry_text[:16])
            state.step_trace.append(f"retrieve_weak:{'hit' if raw else 'empty'}")

    state.hits = bus.to_hits(raw)
    state.raw_hits = list(raw)
    anchor = limit_clause_for(str(state.computed.get("metric") or ""))
    existing = {norm_clause(h.clause_id) for h in state.hits}
    if anchor and anchor not in existing:
        extra = await bus.retrieve(anchor, top_k=1, source=source, tool=tool_name,
                                   session_id=state.session_id,
                                   trace_id=f"anchor:{anchor}")
        extra_hits = bus.to_hits(extra)
        if extra_hits:
            state.raw_hits = list(extra) + list(state.raw_hits)
            state.hits = extra_hits + state.hits
            state.step_trace.append(f"retrieve_anchor:{anchor}")
    state.retrieval_status = "hit" if state.hits else "weak"
    state.step_trace.append(f"retrieve:{'hit' if state.hits else 'empty'}")
    return state


async def node_check(state: AgentState, inspector: InspectorPort | None) -> AgentState:
    """检测节点（输入侧）：走检测中台，保留完整 outcomes 供逐条依据使用。"""
    facts = _facts(state)
    result = bus.check(facts, session_id=state.session_id, inspector=inspector)
    state.check = CheckResult(
        passed=result.passed, violations=list(result.violations),
        fatal_count=sum(v.level == "FATAL" for v in result.violations),
        warn_count=sum(v.level == "WARN" for v in result.violations),
        outcomes=list(result.outcomes),
        policy_version=result.policy_version,
    )
    state.step_trace.append(f"check:{'pass' if result.passed else 'fail'}")
    return state


async def check_output(state: AgentState,
                       inspector: InspectorPort | None = None) -> bool:
    """输出侧体检：检 state.answer（真实答复），结论并入 state.check。

    输入侧规则结论只记一次；重试/回退复检时只替换 OUT-*，不叠加旧输出问题。
    """
    out_ok, out_vs = bus.validate(state.answer, state.hits,
                                  session_id=state.session_id,
                                  inspector=inspector)
    base = state.check or CheckResult()
    rules = base.rule_violations()
    input_ok = base.passed or not rules
    all_vs = rules + list(out_vs)
    state.check = CheckResult(
        passed=input_ok and out_ok, violations=all_vs,
        fatal_count=sum(v.level == "FATAL" for v in all_vs),
        warn_count=sum(v.level == "WARN" for v in all_vs),
        outcomes=list(base.outcomes), policy_version=base.policy_version,
    )
    state.step_trace.append(f"check_output:{'pass' if out_ok else 'fail'}")
    return state.check.passed


# ---------------------------------------------------------------- 编排


async def run_check(
    query: str,
    facts: Optional[Mapping[str, object]] = None,
    session_id: str = "default",
    *,
    tools: Optional[ToolRegistry] = None,
    inspector: Optional[InspectorPort] = None,
    store: object = None,
    auto_ingest: bool = True,
    llm: LLMClient | None = None,
) -> BusinessResult:
    """合规检查唯一入口：统一委托图闭环。"""
    return await run_graph_check(
        query, facts, session_id,
        tools=tools, inspector=inspector, store=store,
        auto_ingest=auto_ingest, llm=llm,
    )


async def run_graph_check(
    query: str,
    facts: Optional[Mapping[str, object]] = None,
    session_id: str = "default",
    *,
    topic: str = "",
    industry: str = "landscape",
    tools: Optional[ToolRegistry] = None,
    inspector: Optional[InspectorPort] = None,
    store: object = None,
    auto_ingest: bool = True,
    llm: LLMClient | None = None,
) -> BusinessResult:
    """图闭环入口：缺料反问 → LangGraph 执行 → 兜底复核 → 输出契约校验。"""
    from .graph import GraphCtx, run_graph

    tools = tools or ToolRegistry()
    inspector = inspector if inspector is not None else get_inspector()
    await _bind_store(store, auto_ingest)

    slots = {str(k): str(v) for k, v in (facts or {}).items()
             if v not in (None, "")}
    state = AgentState(session_id=session_id, query=query, topic=topic,
                       industry=industry, slots=slots)
    state.max_retry = max(0, int(get_settings().app.opinion_max_retry))

    missing = bus.missing_required(state.slots, inspector=inspector)
    if missing:
        state.missing = missing
        result = BusinessResult(
            type="CLARIFY", ask=bus.ask_for(missing, inspector=inspector),
            slots=dict(state.slots),
            trace={"missing": missing, "step_trace": state.step_trace},
        )
        validate_output(result.to_dict())
        return result

    ctx = GraphCtx(tools=tools, inspector=inspector, llm=llm)
    state = await run_graph(state, ctx)
    await _fallback_to_template_if_ungrounded(state, inspector)

    check = state.check
    if check is None or not check.passed:
        result = BusinessResult(
            type="REJECTED", draft=state.answer,
            findings=[_with_clause(v, state.hits) for v in check.rule_violations()]
            if check else [],
            finding_details=build_findings(state),
            violations=[v.to_dict() for v in check.violations] if check else [],
            sources=[h.source for h in state.hits],
            citations=[cite(h) for h in state.hits],
            raw_hits=list(state.raw_hits),
            trace=_trace(state),
        )
        validate_output(result.to_dict())
        return result

    result = BusinessResult(
        type="RESULT", draft=state.answer,
        sources=[h.source for h in state.hits],
        citations=[cite(h) for h in state.hits],
        raw_hits=list(state.raw_hits),
        slots=dict(state.slots), new_slots=_new_slots(state),
        findings=[v.message for v in check.violations if v.level in ("WARN", "INFO")],
        finding_details=build_findings(state),
        violations=[v.to_dict() for v in check.violations if v.level in ("WARN", "INFO")],
        trace=_trace(state, include_raw_hits=True),
    )
    validate_output(result.to_dict())
    return result


async def _fallback_to_template_if_ungrounded(
        state: AgentState, inspector: InspectorPort | None = None) -> None:
    """重试耗尽后仍存在输出体检 OUT-* → 回退确定性模板并复检。

    不看输入规则是否失败：即使数据本身不合规（将返回 REJECTED），
    也不能让带假条号的初稿留在 draft 里。
    """
    check = state.check
    if check is None or not check.output_violations() or not state.answer:
        return
    if state.retry < state.max_retry:
        return
    state.answer = _compose(state, retry=True)
    state.step_trace.append("fallback:template")
    await check_output(state, inspector)


# ---------------------------------------------------------------- 组装与工具函数


def _with_clause(v: ViolationPort, hits: Sequence[SpecHit]) -> str:
    """规则 message + 规则号 + 条号，让打回意见可直接对照条文。"""
    clause = v.clause_id if v.clause_id and v.clause_id != "-" else ""
    if not clause and hits:
        clause = hits[0].clause_id
    head = f"[{v.rule_id}]"
    return f"{head} {clause} {v.message}".strip()


def _compose(state: AgentState, retry: bool = False) -> str:
    """确定性答复模板：只回显已确认事实与检索到的条文。"""
    parts: list[str] = []
    if retry:
        parts.append("（已按检测意见复核）")
    if state.assumptions:
        parts.append("【口径说明】\n" + "\n".join(f"- {a}" for a in state.assumptions))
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
    return "\n\n".join(parts)


def metric_label_for(industry: str, metric: str) -> str:
    """指标名 → 目录里的展示名；未登记就退回指标名，不在代码里写死中文名。"""
    if not metric:
        return ""
    try:
        return catalog_for(industry).spec_of(metric).label
    except KeyError:
        return metric


def _facts(state: AgentState) -> MutableMapping[str, object]:
    """facts = 用户槽位 + 工具算出的值；按计算结果自带 metric 落键。"""
    facts: MutableMapping[str, object] = dict(state.slots)
    metric = str(state.computed.get("metric") or "")
    if metric and state.computed.get("value") is not None:
        facts[metric] = state.computed["value"]
    facts.setdefault("query", state.query)
    return facts


def _new_slots(state: AgentState) -> MutableMapping[str, str]:
    out: MutableMapping[str, str] = {}
    metric = str(state.computed.get("metric") or "")
    if metric and state.computed.get("value") is not None:
        out[metric] = str(state.computed["value"])
    return out


def _trace(state: AgentState, *, include_raw_hits: bool = False) -> MutableMapping[str, object]:
    trace: MutableMapping[str, object] = {
        "retry": state.retry,
        "step_trace": list(state.step_trace),
        "computed": dict(state.computed),
        "query_used": state.query_used,
        "query_used_weak": state.query_used_weak,
        "query_original": state.query,
        "topic": state.topic,
        "retrieval_status": state.retrieval_status,
        "assumptions": list(state.assumptions),
    }
    if include_raw_hits:
        trace["raw_hits"] = list(state.raw_hits)
    return trace


__all__ = ["run_check", "run_graph_check",
           "node_compute", "node_retrieve", "node_check", "check_output",
           "build_findings", "_compose", "metric_label_for"]