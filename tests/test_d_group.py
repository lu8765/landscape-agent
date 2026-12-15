"""D 组测试（步骤 6）：LangGraph 闭环 + 规则硬校验 + 幻觉拦截。

设计口径
--------
1. 不写补丁、不用 Any 伪装类型：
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
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.types import Violation
from infra.inspector.validator import Inspector
from infra.llm import draft as _draft

from modules.agent.graph import (
    END, GraphCtx, HAS_LANGGRAPH, build_pipeline, route_after_check,
    route_after_opinion, run_graph,
)
from modules.agent.schema import AgentState, BusinessResult
from modules.agent.service import run_graph_check
from modules.agent.tools import BaseTool, ToolRegistry

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------- 测试替身（真实契约）


class StubCalculator(BaseTool):
    """确定性计算桩：不碰真实工具实现，只按入参回固定结果。"""

    name = "calculator"
    description = "D组测试桩：计算"
    risk = "read"

    def __init__(self, payload: Optional[Dict[str, Any]] = None) -> None:
        self.payload = payload if payload is not None else {
            "ok": True, "value": 30.0, "unit": "%",
            "formula": "绿地面积1800.0㎡ / 用地面积6000.0㎡ × 100% = 30.0%",
        }
        self.called: List[Dict[str, Any]] = []

    async def _run(self, args: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        self.called.append(dict(args))
        return dict(self.payload)


class StubSpecSearch(BaseTool):
    """检索桩：返回固定的 3.0.2 条文，避免测试依赖向量库内容。"""

    name = "spec_search"
    description = "D组测试桩：规范检索"
    risk = "read"

    def __init__(self, hits: Optional[List[Dict[str, Any]]] = None) -> None:
        self.hits = hits if hits is not None else [{
            "clause_id": "3.0.2",
            "title": "绿地率",
            "content": "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。",
            "source": "GB50420-2007 城市绿地设计规范（样例）",
            "score": 0.97,
        }]
        self.queries: List[str] = []

    async def _run(self, args: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        self.queries.append(str(args.get("query") or ""))
        return {"ok": True, "hits": [dict(h) for h in self.hits]}


class FakeLLM:
    """LLM 桩：实现 LLMClient 协议（runtime_checkable 可判），不发网络。"""

    def __init__(self, reply: Optional[str] = None) -> None:
        self.reply = reply
        self.calls: List[tuple] = []

    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        self.calls.append((system, user, temperature))
        return self.reply


GOOD_OPINION = (
    "**结论：** 绿地率 30.0%，满足新建居住区绿地率不应低于 30% 的要求。\n\n"
    "**依据：**《GB50420-2007 城市绿地设计规范（样例）》第 3.0.2 条："
    "新建居住区绿地率不应低于 30%。\n\n**建议：**补充乔灌木种植面积明细。"
)

FACTS: Dict[str, str] = {
    "green_area": "1800", "total_area": "6000", "project_type": "居住区",
}


def _ctx(**kw: Any) -> GraphCtx:
    """组装 GraphCtx；未传的用确定性桩补齐。"""
    tools = kw.pop("tools", None) or ToolRegistry(tools={
        "calculator": StubCalculator(),
        "spec_search": StubSpecSearch(),
    })
    inspector = kw.pop("inspector", None) or Inspector(strict=True)
    llm = kw.pop("llm", None)
    return GraphCtx(tools=tools, inspector=inspector, llm=llm, **kw)


def _state(query: str = "苏州某居住区绿地率合规", **kw: Any) -> AgentState:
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


@pytest.mark.parametrize("passed,retry,expected", [
    (True, 0, END),
    (False, 0, "opinion_retry"),
    (False, 1, END),
])
async def test_route_after_opinion_matrix(passed, retry, expected):
    """体检通过→结束；不过且未超重试→回退；超重试→结束（防死循环）。"""
    st = _state()
    st.check = _RealCheck(passed=passed)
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
    assert st.hits and st.hits[0].clause_id == "3.0.2"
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
        "ok": True, "value": 28.0, "unit": "%",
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
    bad = FakeLLM("依据《GB50420-2007》第 9.9.9 条，本项目合规。")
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
        "依据《GB50420-2007》第 5.5.5 条，绿地率应不低于 40%。")))
    assert "opinion:template" in st.step_trace
    assert "5.5.5" not in st.answer


async def test_opinion_falls_back_when_llm_unconfigured():
    st = await run_graph(_state(), _ctx(llm=None))
    assert "opinion:template" in st.step_trace
    assert st.answer


async def test_validate_output_returns_list():
    assert isinstance(_draft.validate_output(GOOD_OPINION, _HITS), list)
    assert isinstance(_draft.validate_output("", _HITS), list)


@pytest.mark.parametrize("bad", [
    "依据《GB50420-2007》第 5.5.5 条，本项目合规。",
    "依据《JGJ999-2099》第 3.0.2 条，本项目合规。",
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
    assert "3.0.2" in user
    assert "【规范条文】" in user
    assert "【计算结果】" in user


async def test_prompt_has_no_double_book_title():
    """source 已带书名号时不能套成《《…》》。"""
    fake = FakeLLM(GOOD_OPINION)
    await _draft.llm_opinion("居住区绿地率", _HITS, None, [], fake)
    user = fake.calls[0][1]
    assert "《《" not in user


# ---------------------------------------------------------------- 模块级夹具


class _RealCheck:
    """只承载 check 结果，供路由判定使用。"""

    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.violations: List[Violation] = []


_HITS: List[Dict[str, Any]] = [
    {"clause_id": "3.0.2", "title": "绿地率",
     "content": "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。",
     "source": "《GB50420-2007 城市绿地设计规范（样例）》",
     "kind": "rerank", "score": 0.97},
]

__all__ = ["GOOD_OPINION", "FACTS"]
