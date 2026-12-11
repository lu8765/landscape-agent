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
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from common.config import SLOT_QUESTIONS, get_settings
from common.logger import timed, warning
from common.types import SpecHit, Violation
from infra.data_center.vector_store import VectorStore
from infra.inspector.validator import Inspector

from .contracts import gate, plan_for, validate_output
from .schema import AgentState, BusinessResult, CheckResult
from .tools import ToolRegistry, cite, format_hits

_MAX_RETRY = 1


# ---------------------------------------------------------------- 节点实现


async def node_compute(state: AgentState, tools: ToolRegistry) -> AgentState:
    """确定性计算节点：能算的先算，不把算术交给模型。"""
    for step in plan_for(state.slots):
        if step["tool"] != "calculator":
            continue
        name = str(step["tool"])
        gate(name, "auto", False)
        data = await tools.call(name, dict(step["args"]))
        if data.get("ok"):
            state.computed.update({k: v for k, v in data.items() if k != "formula"})
            state.step_trace.append(f"calc:{data.get('formula')}")
        else:
            state.step_trace.append(f"calc_failed:{data.get('error')}")
    return state


async def node_retrieve(state: AgentState, tools: ToolRegistry,
                        source: Optional[str] = None) -> AgentState:
    """检索节点：拿计算结果当查询词，条号命中会被强加权。"""
    query = state.query or _build_query(state)
    if state.computed.get("value") is not None:
        query = f"{query} 绿地率 {state.computed['value']}%"
    args: Dict[str, Any] = {"query": query, "top_k": state.slots.get("top_k") or 5}
    if source:
        args["source"] = source
    data = await tools.call("spec_search", args)
    state.hits = [SpecHit(**h) for h in data["hits"]]
    state.slots.setdefault("query", query)
    state.step_trace.append(f"retrieve:{data['count']}hits@{data['backend']}")
    return state


async def node_check(state: AgentState, inspector: Inspector) -> AgentState:
    """检测节点：输入侧规则校验 + 输出侧溯源体检，一次跑完。"""
    facts = _facts(state)
    passed, vs = inspector.inspect(facts)
    out_ok, out_vs = inspector.validate_output(state.answer, state.hits)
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
) -> BusinessResult:
    """一次完整合规检查。这是 1-4 步对外的唯一入口，也是步骤 6 的骨架。"""
    tools = tools or ToolRegistry()
    inspector = inspector or Inspector()
    if store is not None:
        from .tools.spec_search import set_store
        set_store(store)
        if store.size == 0:
            store.ingest_dir()
    elif auto_ingest:
        from .tools.spec_search import get_store
        if get_store().size == 0:
            get_store().ingest_dir()

    state = AgentState(session_id=session_id, query=query,
                       slots={k: str(v) for k, v in (facts or {}).items() if v not in (None, "")})

    # 1) 缺料先反问：缺数据 ≠ 不合规
    missing = inspector.missing_required(state.slots)
    if missing:
        state.missing = missing
        return BusinessResult(
            type="CLARIFY",
            ask=inspector.ask_for(missing),
            slots=dict(state.slots),
            trace={"missing": missing, "step_trace": state.step_trace},
        )

    # 2) 确定性计算
    with timed("node_compute"):
        state = await node_compute(state, tools)

    # 3) 检索取证（带计算结果）
    with timed("node_retrieve", query=query):
        state = await node_retrieve(state, tools)

    # 4) 组装答复（步骤 6 换成 LLM 生成，这里用确定性模板）
    state.answer = _compose(state)

    # 5) 检测 + 一次重试闭环
    state = await node_check(state, inspector)
    while not state.check.passed and state.retry < _MAX_RETRY:      # type: ignore[union-attr]
        state.retry += 1
        state.answer = _compose(state, retry=True)
        state = await node_check(state, inspector)

    if not state.check.passed:                                       # type: ignore[union-attr]
        return BusinessResult(
            type="REJECTED",
            draft=state.answer,
            findings=[_with_clause(v, state.hits) for v in state.check.rule_violations()],  # type: ignore[union-attr]
            violations=[v.to_dict() for v in state.check.violations],      # type: ignore[union-attr]
            sources=[h.source for h in state.hits],
            citations=[cite(h) for h in state.hits],
            trace={"retry": state.retry, "step_trace": state.step_trace},
        )

    out = BusinessResult(
        type="RESULT",
        draft=state.answer,
        sources=[h.source for h in state.hits],
        citations=[cite(h) for h in state.hits],
        slots=dict(state.slots),
        new_slots=_new_slots(state),
        findings=[v.message for v in state.check.violations if v.level == "WARN"],  # type: ignore[union-attr]
        violations=[v.to_dict() for v in state.check.violations      # type: ignore[union-attr]
                    if v.level == "WARN"],
        trace={"retry": state.retry, "step_trace": state.step_trace,
               "computed": dict(state.computed)},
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


__all__ = ["run_check", "node_compute", "node_retrieve", "node_check"]




