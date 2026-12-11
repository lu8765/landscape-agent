"""D 组（4）：缺料反问 → 补料 → 检索+核算 → 检测 闭环。"""
import pytest

from modules.agent.service import run_check


@pytest.mark.asyncio
async def test_ask_then_result():
    """第一轮缺用地面积 → CLARIFY；补上后 → RESULT 且绿地率算对。"""
    r1 = await run_check(query="居住区绿地率帮我核一下",
                         facts={"project_type": "居住区", "green_area": 1200},
                         session_id="d-flow", auto_ingest=False)
    assert r1.type == "CLARIFY"
    assert "用地总面积" in (r1.ask or "")

    r2 = await run_check(query="用地面积6000㎡",
                         facts={"project_type": "居住区", "green_area": 1200,
                                "total_area": 6000},
                         session_id="d-flow", auto_ingest=False)
    assert r2.type == "REJECTED"          # 20% < 30%，应被检测中台打回
    assert any("LR-001" in f for f in r2.findings), r2.findings

    r3 = await run_check(query="用地面积6000㎡",
                         facts={"project_type": "居住区", "green_area": 2100,
                                "total_area": 6000},
                         session_id="d-flow3", auto_ingest=False)
    assert r3.type == "RESULT"
    assert r3.citations, "合规结论必须带条号引用"


@pytest.mark.asyncio
async def test_noncompliant_is_blocked_with_clause():
    r = await run_check(
        query="居住区绿地率合规检查",
        facts={"project_type": "居住区", "green_area": 100, "total_area": 1000},
        auto_ingest=False,
    )
    assert r.type == "REJECTED"
    assert any("LR-001" in f for f in r.findings)
    assert r.citations, "打回时必须给出条号依据"


@pytest.mark.asyncio
async def test_compliant_returns_citations():
    r = await run_check(
        query="居住区绿地率合规检查",
        facts={"project_type": "居住区", "green_area": 2100, "total_area": 6000},
        auto_ingest=False,
    )
    assert r.type == "RESULT"
    assert r.citations and "绿地率" in r.draft


@pytest.mark.asyncio
async def test_tool_gate_blocks_write_tool():
    from common.exceptions import ToolGateError
    from modules.agent.tools import gate
    with pytest.raises(ToolGateError):
        gate("submit_approval", "auto", user_approved=False)
    gate("spec_search", "readonly", user_approved=False)   # read 工具放行
