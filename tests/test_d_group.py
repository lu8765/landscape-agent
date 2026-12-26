"""D 组测试（步骤 6）：LangGraph 闭环 + 规则硬校验 + 幻觉拦截。

设计口径
--------
1. 不写补丁、不用 object 伪装类型：
   - 工具桩继承项目真实契约 BaseTool，通过 ToolRegistry(tools={...}) 注入；
   - LLM 桩实现项目真实协议 LLMClient（Protocol，结构化可判）。
   类型不匹配会在构造期就报出来，而不是靠 type: ignore 压掉。
2. 不发网络：conftest 已全局封网 + 强制 local/离线向量。
3. 纯新增：不改历史 68 条用例。

覆盖矩阵
--------
拓扑    : 入口 / 固定边 / 条件路由 / 后端为官方 langgraph
闭环    : 节点顺序不重复 / run_graph_check 返回 BusinessResult
分派    : 达标 RESULT / 超下限 REJECTED / 缺料 CLARIFY / 检索失败兜底
规则    : Inspector 对 28% 判违规、30% 判通过（检测中台非空转）
LLM     : 合法采用 / 幻觉回退模板 / 未配置走模板 / 校验器返回 list
注入    : prompt 标题严格为【规范条文】与【计算结果】
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.exceptions import ContractError, ToolGateError
from common.types import CalculationSpec, RegisteredCalculation, SpecHit
from infra.inspector.contracts import Violation
from infra.inspector.validator import Inspector
from infra.llm import draft as _draft

from modules.agent.analysis import limit_for
from modules.agent.contracts import plan_for, validate_output
from modules.agent.graph import (
    END, GraphCtx, HAS_LANGGRAPH, build_pipeline, route_after_check,
    route_after_opinion, run_graph,
)
from modules.agent.schema import AgentState, BusinessResult, catalog_for
from modules.agent.service import run_graph_check
from modules.agent.tools import BaseTool, ToolRegistry
from modules.agent.tools.calculator import CalculatorTool

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------- 测试替身（真实契约）


class StubCalculator(BaseTool):
    """确定性计算桩：不碰真实工具实现，只按入参回固定结果。"""

    name = "calculator"
    description = "D组测试桩：计算"
    risk = "read"
    calculations = (
        CalculationSpec(metric="green_rate", op="green_rate",
                        inputs=("green_area", "total_area"),
                        arg_names=("green_area", "total_area")),
    )

    def __init__(self, payload: Optional[Mapping[str, object]] = None) -> None:
        self.payload = payload if payload is not None else {
            "ok": True, "metric": "green_rate", "value": 30.0, "unit": "%",
            "formula": "绿地面积1800.0㎡ / 用地面积6000.0㎡ × 100% = 30.0%",
        }
        self.called: list[Mapping[str, object]] = []

    async def _run(self, args: Mapping[str, object], ctx: object) -> Mapping[str, object]:
        self.called.append(dict(args))
        return dict(self.payload)


class StubSpecSearch(BaseTool):
    """检索桩：返回固定的 2.2.3 条文，避免测试依赖向量库内容。"""

    name = "spec_search"
    description = "D组测试桩：规范检索"
    risk = "read"

    def __init__(self, hits: Optional[list[Mapping[str, object]]] = None) -> None:
        self.hits = hits if hits is not None else [{
            "clause_id": "2.2.3",
            "title": "绿地率",
            "content": "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。",
            "source": "GB 55014-2021 园林绿化工程项目规范（内置）",
            "score": 0.97,
        }]
        self.queries: list[str] = []

    async def _run(self, args: Mapping[str, object], ctx: object) -> Mapping[str, object]:
        self.queries.append(str(args.get("query") or ""))
        return {"ok": True, "hits": [dict(h) for h in self.hits]}


class FakeLLM:
    """LLM 桩：实现 LLMClient 协议（runtime_checkable 可判），不发网络。"""

    def __init__(self, reply: Optional[str] = None) -> None:
        self.reply = reply
        self.calls: list[tuple] = []

    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        self.calls.append((system, user, temperature))
        return self.reply


GOOD_OPINION = (
    "**结论：** 绿地率 30.0%，满足新建居住区绿地率不应低于30%的要求。\n\n"
    "**依据：**《GB 55014-2021》第2.2.3条："
    "新建居住区绿地率不应低于 30%。\n\n**建议：**补充乔灌木种植面积明细。"
)

FACTS: Mapping[str, str] = {
    "green_area": "1800", "total_area": "6000", "project_type": "居住区",
}


def _ctx(**kw: object) -> GraphCtx:
    """组装 GraphCtx；未传的用确定性桩补齐。"""
    tools = kw.pop("tools", None) or ToolRegistry(tools={
        "calculator": StubCalculator(),
        "spec_search": StubSpecSearch(),
    })
    inspector = kw.pop("inspector", None) or Inspector(strict=True)
    llm = kw.pop("llm", None)
    return GraphCtx(tools=tools, inspector=inspector, llm=llm, **kw)


def _state(query: str = "苏州某居住区绿地率合规", **kw: object) -> AgentState:
    return AgentState(
        query=query,
        slots={k: str(v) for k, v in FACTS.items()},
        session_id=kw.pop("session_id", "d-group"),
        **kw,
    )


# ---------------------------------------------------------------- 拓扑


async def test_graph_topology():
    """图结构必须与架构图一致：compute→retrieve→check→opinion，opinion 后条件路由。"""
    pipe = build_pipeline()
    assert pipe.entry == "compute"
    assert pipe.edges == {"compute": "retrieve", "retrieve": "check",
                          "check": "opinion", "opinion_retry": "opinion"}
    assert set(pipe.conditional) == {"opinion"}
    assert set(pipe.nodes) == {"compute", "retrieve", "check",
                               "opinion", "opinion_retry"}


async def test_graph_backend_is_langgraph():
    """langgraph 是核心依赖：生产路径必须走官方实现，不是降级壳。"""
    assert HAS_LANGGRAPH is True
    assert build_pipeline().backend == "langgraph"


@pytest.mark.parametrize("passed,retry,rule_ids,expected", [
    (True, 0, (), END),
    (False, 0, ("OUT-001",), "opinion_retry"),
    (False, 1, ("OUT-001",), END),
    (False, 0, ("LR-001",), END),          # 输入规则 FATAL 不触发意见重试
])
async def test_route_after_opinion_matrix(passed, retry, rule_ids, expected):
    """仅输出体检 OUT-* 不过且未超重试才回退；输入规则失败/超重试→结束。"""
    st = _state()
    st.check = _RealCheck(passed=passed, rule_ids=rule_ids)
    st.retry = retry
    st.max_retry = 1
    assert route_after_opinion(st) == expected
    assert route_after_check(st) == expected


# ---------------------------------------------------------------- 闭环执行


async def test_run_graph_node_order():
    """真实跑一遍闭环，节点顺序必须是 compute→retrieve→check→opinion 且不重复。"""
    st = await run_graph(_state(), _ctx())
    trace = [t.split(":")[0] for t in st.step_trace]
    assert trace.count("calc") == 1
    assert trace.count("check") == 1
    assert trace.count("opinion") == 1
    assert trace.index("calc") < trace.index("check") < trace.index("opinion")
    assert st.computed.get("value") == 30.0
    assert st.hits and st.hits[0].clause_id == "2.2.3"
    assert st.raw_hits and isinstance(st.raw_hits[0], dict)


async def test_run_graph_check_returns_result_when_compliant():
    """30% 达标 → RESULT，trace 带 computed，不误打回。"""
    out = await run_graph_check("苏州某居住区绿地率合规", facts=FACTS,
                                tools=ToolRegistry(tools={
                                    "calculator": StubCalculator(),
                                    "spec_search": StubSpecSearch(),
                                }),
                                inspector=Inspector(strict=True),
                                auto_ingest=False, llm=None)
    assert isinstance(out, BusinessResult)
    assert out.type == "RESULT"
    assert out.trace["computed"]["value"] == 30.0
    # step_trace 记的是带结论的 "check:pass"；裸 "check" 只作节点名出现在拓扑里
    assert out.trace["step_trace"].count("check:pass") == 1


async def test_run_graph_check_rejects_below_threshold():
    """28% < 30% 硬规则 → REJECTED，findings 带规则号，trace 有 retry 记录。"""
    low = StubCalculator(payload={
        "ok": True, "metric": "green_rate", "value": 28.0, "unit": "%",
        "formula": "绿地面积1680.0㎡ / 用地面积6000.0㎡ × 100% = 28.0%"})
    out = await run_graph_check("苏州某居住区绿地率合规", facts=FACTS,
                                tools=ToolRegistry(tools={
                                    "calculator": low,
                                    "spec_search": StubSpecSearch(),
                                }),
                                inspector=Inspector(strict=True),
                                auto_ingest=False, llm=None)
    assert out.type == "REJECTED"
    assert out.findings and any(f.startswith("[") for f in out.findings)
    assert out.trace["computed"]["value"] == 28.0


async def test_run_graph_check_clarifies_when_missing_facts():
    """缺料 → CLARIFY 反问，不进图（缺数据 ≠ 不合规）。"""
    out = await run_graph_check("帮我看看这个项目合不合规", facts={},
                                tools=ToolRegistry(tools={
                                    "calculator": StubCalculator(),
                                    "spec_search": StubSpecSearch(),
                                }),
                                inspector=Inspector(strict=True),
                                auto_ingest=False, llm=None)
    assert out.type == "CLARIFY"
    assert out.ask


async def test_retry_path_when_opinion_fails_traceability(monkeypatch):
    """意见引用编造条号 → 输出体检不过 → 回退模板重试一次，trace 留 retry。"""
    bad = FakeLLM("依据《GB 55014-2021》第 9.9.9 条，本项目合规。")
    st = await run_graph(_state(), _ctx(llm=bad))
    # 幻觉被拦 → 回退确定性模板（answer 不含编造条号）；
    # 模板同样能过输出体检，所以不会触发 retry 分支，retry 保持 0
    assert "opinion:template" in st.step_trace
    assert st.retry == 0
    assert "9.9.9" not in st.answer

    # retry 分支单独验证：opinion 之后体检判一次不过、第二次过 → 条件边
    # 走 opinion_retry（retry+1 并复检）。patch 路由函数而非节点：节点在
    # compile 时已被闭包绑定，路由函数则是每次过边时按模块属性查的。
    import modules.agent.graph as _g

    calls = {"n": 0}
    orig = _g.route_after_opinion

    def _flaky_route(state):
        calls["n"] += 1
        return "opinion_retry" if calls["n"] == 1 else orig(state)

    monkeypatch.setattr(_g, "route_after_opinion", _flaky_route)
    st2 = await run_graph(_state(), _ctx(llm=FakeLLM(GOOD_OPINION)))
    assert st2.retry == 1
    assert any(t.startswith("retry:") for t in st2.step_trace)
    # opinion_retry → opinion 会再跑一次意见节点，所以 LLM 共被调 2 次，
    # 且轨迹顺序为 opinion → retry → check → opinion
    assert st2.step_trace.count("opinion:llm") == 2
    i_op = [i for i, t in enumerate(st2.step_trace) if t.startswith("opinion:")]
    i_rt = [i for i, t in enumerate(st2.step_trace) if t.startswith("retry:")]
    assert i_op[0] < i_rt[0] < i_op[1]


async def test_inspector_hard_rule_on_green_rate():
    """检测中台不是空转：28% 判违规，30% 判通过。"""
    ins = Inspector(strict=True)
    ok30, vs30 = ins.inspect({"green_rate": 30.0, "project_type": "居住区",
                              "query": "q"})
    ok28, vs28 = ins.inspect({"green_rate": 28.0, "project_type": "居住区",
                              "query": "q"})
    assert ok30 is True and vs30 == []
    assert ok28 is False and vs28


# ---------------------------------------------------------------- LLM 与幻觉拦截


async def test_opinion_uses_llm_when_valid():
    st = await run_graph(_state(), _ctx(llm=FakeLLM(GOOD_OPINION)))
    assert st.answer == GOOD_OPINION
    assert "opinion:llm" in st.step_trace


async def test_opinion_falls_back_when_hallucinated():
    """LLM 编造条号 → 校验拦截 → 回退确定性模板。"""
    st = await run_graph(_state(), _ctx(llm=FakeLLM(
        "依据《GB 55014-2021》第 5.5.5 条，绿地率应不低于 40%。")))
    assert "opinion:template" in st.step_trace
    assert "5.5.5" not in st.answer


async def test_opinion_falls_back_when_llm_unconfigured():
    st = await run_graph(_state(), _ctx(llm=None))
    assert "opinion:template" in st.step_trace
    assert st.answer


async def test_opinion_output_checked_after_opinion_blocks_fake_clause():
    """回归：初稿用「标准号+条号」编造条文（不带「第X条」，draft.py 不拦）
    → opinion 之后的输出体检拦下 → 重试仍不过 → 回退确定性模板，2.9.9 不流出。"""
    bad = "结论：合规。依据 GB 55014-2021 2.9.9 的规定，本项目满足要求。"
    out = await run_graph_check(
        "苏州某居住区绿地率合规", facts=FACTS,
        tools=ToolRegistry(tools={"calculator": StubCalculator(),
                                  "spec_search": StubSpecSearch()}),
        inspector=Inspector(strict=True), auto_ingest=False, llm=FakeLLM(bad),
    )
    assert out.type == "RESULT"
    assert "2.9.9" not in (out.draft or "")
    assert out.trace["retry"] == 1
    assert any(t.startswith("retry:") for t in out.trace["step_trace"])
    assert "fallback:template" in out.trace["step_trace"]


async def test_validate_output_returns_list():
    assert isinstance(_draft.validate_output(GOOD_OPINION, _HITS), list)
    assert isinstance(_draft.validate_output("", _HITS), list)


@pytest.mark.parametrize("bad", [
    "依据《GB 55014-2021》第 5.5.5 条，本项目合规。",
    "依据《JGJ999-2099》第 2.2.3 条，本项目合规。",
    "规范要求绿地率不应低于 45%，本项目达标。",
    "材料未提供条文正文，无法判断。",
])
async def test_validate_output_blocks_hallucination(bad):
    assert _draft.validate_output(bad, _HITS), f"应被拦截：{bad}"


async def test_validate_output_allows_grounded():
    assert _draft.validate_output(GOOD_OPINION, _HITS) == []


# ---------------------------------------------------------------- 事实注入


async def test_prompt_carries_clause_and_result():
    """喂给 LLM 的材料必须含条号与【计算结果】标题（历史断言口径）。"""
    fake = FakeLLM(GOOD_OPINION)
    await _draft.llm_opinion("居住区绿地率", _HITS, {"value": 30.0, "unit": "%"},
                             [], fake)
    user = fake.calls[0][1]
    assert "2.2.3" in user
    assert "【规范条文】" in user
    assert "【计算结果】" in user


async def test_prompt_has_no_double_book_title():
    """source 已带书名号时不能套成《《…》》。"""
    fake = FakeLLM(GOOD_OPINION)
    await _draft.llm_opinion("居住区绿地率", _HITS, None, [], fake)
    user = fake.calls[0][1]
    assert "《《" not in user


# ---------------------------------------------------------------- 执行核新契约（数据驱动 / 门禁 / 可插拔）


GREEN_HIT: Mapping[str, object] = {
    "clause_id": "2.2.3", "title": "建设要求",
    "content": "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。"
               "综合公园绿化用地面积应大于陆地面积的65%。"
               "（依据 GB 50180-2018 第4.0.5条；GB 55014-2021 第8.0.2条）",
    "source": "GB 55014-2021 园林绿化工程项目规范（内置）",
    "score": 0.98,
}

DEFINITION_HIT: Mapping[str, object] = {
    "clause_id": "4.4.4", "title": "绿地率",
    "content": "绿地率是规划建设用地范围内各类绿地面积占建设用地面积的比例。",
    "source": "GB/T 51346-2019 城市绿地规划标准（内置）",
    "score": 0.91,
}


def _fake_retrieve(monkeypatch, responses):
    """替换数据中台总线检索：记录 (query, tool)，按顺序返回预设结果。"""
    calls: list[tuple] = []
    queue = list(responses)

    async def _retrieve(query, top_k=5, source=None, **kw):
        calls.append((query, kw.get("tool")))
        return queue.pop(0) if queue else []

    monkeypatch.setattr("kernel.bus.retrieve", _retrieve)
    return calls


async def test_plan_for_driven_by_catalog_derivation_and_registered_calculation():
    """新增派生指标只改目录一条派生关系 + 工具登记一项计算，plan_for 不改。"""
    catalog = catalog_for("landscape")
    extended = replace(
        catalog,
        derived=catalog.derived + (("canopy_ratio", ("canopy_area", "total_area")),),
        retrieval_tool="custom_search",
    )
    calculations = (
        RegisteredCalculation(tool="calculator", metric="canopy_ratio",
                              op="ratio", inputs=("canopy_area", "total_area"),
                              arg_names=("a", "b")),
    )
    plan = plan_for({"canopy_area": "400", "total_area": "1000",
                     "query": "树冠覆盖率核算"}, extended, calculations)
    assert [step.kind for step in plan] == ["compute", "retrieve"]
    assert plan[0].tool == "calculator"
    assert dict(plan[0].args) == {"op": "ratio", "metric": "canopy_ratio",
                                  "a": "400", "b": "1000"}
    assert plan[1].tool == "custom_search"
    assert plan[1].args["query"] == "树冠覆盖率核算"

    registered = {item.metric for item in ToolRegistry().registered_calculations()}
    assert {"green_rate", "planting_ratio", "building_ratio"} <= registered


async def test_park_planting_ratio_computes_and_selects_park_limit(monkeypatch):
    """公园绿化占比走目录派生 + 登记能力计算，并选中 2.2.3#park 的 65% 限值。"""
    catalog = replace(catalog_for("landscape"), retrieval_tool="park_search")
    monkeypatch.setattr("modules.agent.service.catalog_for", lambda industry: catalog)
    calls = _fake_retrieve(monkeypatch, [[GREEN_HIT]])
    result = await run_graph_check(
        "综合公园绿化用地占比合规",
        facts={"project_type": "公园", "planting_area": "4200", "park_area": "6000"},
        inspector=Inspector(strict=True), auto_ingest=False,
    )
    assert result.type == "RESULT"
    assert result.new_slots.get("planting_ratio") == "70.0"
    assert result.trace["computed"]["metric"] == "planting_ratio"
    assert calls[0][1] == "park_search"
    assert any(f.clause_id == "2.2.3" and f.limit == "应大于陆地面积65%"
               for f in result.finding_details)
    limit = limit_for("2.2.3", "公园", "planting_ratio")
    assert limit is not None and limit.rule_id == "LR-004" and limit.threshold == 65.0


async def test_retrieve_weak_retry_and_assumptions_reach_state_and_answer(monkeypatch):
    """首次检索为空 → 弱化重试命中；假设进 state / trace / 模板答复。"""
    calls = _fake_retrieve(monkeypatch, [[], [GREEN_HIT]])
    state = AgentState(
        query="绿地率 2.2.3 合规",
        slots={"green_area": "1800", "total_area": "6000"},
        session_id="weak-retry",
    )
    st = await run_graph(state, _ctx())
    assert len(calls) == 2
    assert calls[1][0] == "绿地率 不应低于 新建"
    assert st.retrieval_status == "hit"
    assert st.query_used_weak == "绿地率 不应低于 新建"
    assert st.assumptions == ["未指定项目类型，按默认口径核算"]
    assert "rewrite_weak:" in " ".join(st.step_trace)
    assert "retrieve_weak:hit" in st.step_trace
    assert "【口径说明】" in st.answer


async def test_compile_requires_ctx_and_handlers_are_pluggable(monkeypatch):
    """compile 拒绝无上下文静默降级；GraphCtx.handlers 可替换单个节点。"""
    pipe = build_pipeline()
    with pytest.raises(ValueError):
        pipe.compile(None)
    compiled = pipe.compile(_ctx())
    if HAS_LANGGRAPH:
        assert type(compiled).__name__ == "_RunnableWrapper"

    _fake_retrieve(monkeypatch, [[GREEN_HIT]])

    async def custom_compute(state: AgentState, ctx: GraphCtx) -> AgentState:
        state.step_trace.append("compute:custom")
        state.computed = {"metric": "green_rate", "value": 30.0, "unit": "%",
                          "formula": "custom"}
        return state

    st = await run_graph(_state(), _ctx(handlers={"compute": custom_compute}))
    assert "compute:custom" in st.step_trace
    assert not any(t.startswith("calc:") for t in st.step_trace)
    assert st.computed["value"] == 30.0


async def test_input_fatal_does_not_skip_output_template_fallback(monkeypatch):
    """输入规则 FATAL 时，重试耗尽仍必须清掉带假条号的 LLM 初稿。"""
    _fake_retrieve(monkeypatch, [[GREEN_HIT]])
    bad = FakeLLM("结论：合规。依据 GB 55014-2021 2.9.9 的规定，本项目满足要求。")
    out = await run_graph_check(
        "居住区绿地率合规",
        facts={"project_type": "居住区", "green_area": "100", "total_area": "1000"},
        inspector=Inspector(strict=True), auto_ingest=False, llm=bad,
    )
    assert out.type == "REJECTED"
    assert out.trace["retry"] == 1
    assert "fallback:template" in out.trace["step_trace"]
    assert "2.9.9" not in (out.draft or "")
    assert len(bad.calls) == 2


async def test_registry_call_gate_validate_and_call_safe_single_wrap():
    """ToolRegistry.call 直调也先过闸门与输入契约；失败返回单一 ToolResult。"""
    class WriterTool(BaseTool):
        name = "writer"
        risk = "write"
        required = ("x",)

        async def _run(self, args, ctx):
            return {"ok": True, "written": args["x"]}

    reg = ToolRegistry(tools={"writer": WriterTool()})
    with pytest.raises(ToolGateError):
        await reg.call("writer", {"x": "1"})
    with pytest.raises(ContractError):
        await reg.call("writer", {}, user_approved=True)
    ok = await reg.call("writer", {"x": "1"}, user_approved=True)
    assert ok.ok is True and ok.data["written"] == "1"
    blocked = await reg.call_safe("writer", {"x": "1"})
    assert blocked.ok is False and "需要你确认" in (blocked.error or "")
    assert not (blocked.error or "").startswith("ToolResult")

    calc_reg = ToolRegistry(tools={"calculator": CalculatorTool()})
    failed = await calc_reg.call("calculator",
                                 {"op": "ratio", "metric": "x", "a": 1, "b": 0})
    assert failed.ok is False and "除数" in (failed.error or "")


async def test_validate_output_contract_checks_all_exits():
    with pytest.raises(ContractError):
        validate_output(BusinessResult(type="RESULT").to_dict())
    with pytest.raises(ContractError):
        validate_output(BusinessResult(type="CLARIFY").to_dict())
    validate_output(BusinessResult(type="RESULT", draft="ok").to_dict())


# ---------------------------------------------------------------- 4.15 / 4.16 回归


async def test_template_cross_reference_not_blocked_as_hallucination(monkeypatch):
    """4.15：模板回显命中正文自带的交叉引用条号，不应被判成编造。"""
    calls = _fake_retrieve(monkeypatch, [[GREEN_HIT]])
    out = await run_graph_check(
        "苏州某居住区绿地率合规", facts=FACTS,
        inspector=Inspector(strict=True), auto_ingest=False, llm=None,
    )
    assert out.type == "RESULT"
    assert "4.0.5" in (out.draft or "") and "8.0.2" in (out.draft or "")
    assert "check_output:fail" not in out.trace["step_trace"]
    assert out.trace["retry"] == 0
    assert len(calls) == 1                     # 主检索已含 2.2.3，不再补检


async def test_inspector_allows_body_cross_ref_but_still_blocks_fake_clause():
    """4.15：正文交叉引用放行，但来源里不存在的条号仍拦截。"""
    hit = SpecHit(clause_id="2.2.3", title="建设要求",
                  content=str(GREEN_HIT["content"]),
                  source=str(GREEN_HIT["source"]), score=0.98)
    draft = ("依据《GB 55014-2021》第2.2.3条：新建居住区绿地率不应低于30%。"
             "（转引《GB 50180-2018》第4.0.5条；《GB 55014-2021》第8.0.2条）")
    ok, violations = Inspector(strict=True).validate_output(draft, [hit])
    assert ok is True and violations == []
    bad = draft + "另引用《GB 55014-2021》第9.9.9条。"
    bad_ok, bad_vs = Inspector(strict=True).validate_output(bad, [hit])
    assert bad_ok is False and any(v.rule_id == "OUT-001" for v in bad_vs)


async def test_retrieve_anchor_clause_when_ranking_misses_limit(monkeypatch):
    """4.16：已算出限值指标但主检索没召回限值条时，按条号做一次精确补检。"""
    calls = _fake_retrieve(monkeypatch, [[DEFINITION_HIT], [GREEN_HIT]])
    st = await run_graph(_state(), _ctx())
    assert len(calls) == 2
    assert calls[0][0] == "居住区 绿地率 不应低于 新建"
    assert calls[1][0] == "2.2.3"
    assert calls[1][1] == "spec_search"
    assert [h.clause_id for h in st.hits] == ["2.2.3", "4.4.4"]
    assert st.raw_hits and st.raw_hits[0]["clause_id"] == "2.2.3"
    assert "retrieve_anchor:2.2.3" in st.step_trace
    assert st.retrieval_status == "hit"


async def test_retrieve_does_not_extra_query_when_limit_clause_present(monkeypatch):
    calls = _fake_retrieve(monkeypatch, [[GREEN_HIT]])
    st = await run_graph(_state(), _ctx())
    assert len(calls) == 1
    assert not any(t.startswith("retrieve_anchor:") for t in st.step_trace)


# ---------------------------------------------------------------- 模块级夹具


class _RealCheck:
    """只承载 check 结果，供路由判定使用。"""

    def __init__(self, passed: bool, rule_ids: tuple = ()) -> None:
        self.passed = passed
        self.violations: list[Violation] = [
            Violation(rule_id=rid, clause_id="2.2.3", level="FATAL", message=rid)
            for rid in rule_ids
        ]


_HITS: list[Mapping[str, object]] = [
    {"clause_id": "2.2.3", "title": "绿地率",
     "content": "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。"
                "（依据 GB 50180-2018 第4.0.5条；GB 55014-2021 第8.0.2条）",
     "source": "《GB 55014-2021 园林绿化工程项目规范（内置）》",
     "kind": "rerank", "score": 0.97},
]

__all__ = ["GOOD_OPINION", "FACTS"]
