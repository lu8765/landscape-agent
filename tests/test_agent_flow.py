"""D 组（4）：缺料反问 → 补料 → 检索+核算 → 检测 闭环。

API 入口契约也在这里：一次请求只走一遍闭环、改值追问、换对象不串数据。
"""
import pytest
from fastapi.testclient import TestClient

import modules.chat.main as chat_main
from api import deps as api_deps
from infra.llm.client import NullLLM
from modules.agent.service import run_check
from modules.conversation.checkpointer import MemoryCheckpointer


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


# ---------------------------------------------------------------- API 入口契约
@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api_deps, "_build_llm", lambda: NullLLM())
    monkeypatch.setattr(api_deps, "_build_checkpointer", lambda: MemoryCheckpointer())
    from api.app import create_app
    with TestClient(create_app()) as c:
        yield c


def test_chat_runs_pipeline_once(client, monkeypatch):
    """一次请求只执行一次业务闭环（路由层入口是唯一入口）。"""
    calls = {"n": 0}
    orig = chat_main.run_graph_check

    async def _counting(*a, **kw):
        calls["n"] += 1
        return await orig(*a, **kw)

    monkeypatch.setattr(chat_main, "run_graph_check", _counting)
    r = client.post("/api/chat", json={
        "query": "帮我看下这个项目绿地率合不合规", "session_id": "entry-single",
        "facts": {"green_area": 1800, "total_area": 6000, "project_type": "居住区"},
    })
    assert r.status_code == 200
    body = r.json()
    assert calls["n"] == 1, f"应只执行 1 次业务闭环，实际 {calls['n']} 次"
    assert body["type"] == "RESULT"
    assert "30.0%" in body["draft"]
    assert body["trace"]["route"] == "BUSINESS"
    assert body["trace"]["computed"]["value"] == 30.0


def test_readyz_reports_embedding_error_degraded(client, monkeypatch):
    from kernel.registry import get_center

    center = get_center()
    monkeypatch.setattr(center, "embedding_health", lambda: {
        "status": "error", "detail": "embedding 探针失败：quota exhausted"})
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["embedding"]["status"] == "error"
    assert any("quota exhausted" in reason for reason in body["degraded_reasons"])


def test_chat_followup_edit_slot(client):
    """招牌追问：先 facts 1800/6000，再「绿地面积改成 2200㎡」→ 36.67%。"""
    sid = "entry-followup"
    r1 = client.post("/api/chat", json={
        "query": "帮我看下这个项目合不合规", "session_id": sid,
        "facts": {"green_area": 1800, "total_area": 6000, "project_type": "居住区"},
    })
    assert r1.json()["type"] == "RESULT" and "30.0%" in r1.json()["draft"]

    r2 = client.post("/api/chat", json={"query": "那绿地面积改成 2200㎡ 呢", "session_id": sid})
    b2 = r2.json()
    assert b2["type"] == "RESULT", b2
    assert b2["slots"]["green_area"] == "2200" and b2["slots"]["total_area"] == "6000"
    assert abs(float(b2["trace"]["computed"]["value"]) - 36.67) < 0.01
    assert "36.67%" in b2["draft"]


def test_chat_topic_switch_drops_old_areas(client):
    """问完居住区再问综合公园：旧面积不串入；显式 facts 在切换后仍保留。"""
    sid = "entry-switch"
    r1 = client.post("/api/chat", json={
        "query": "帮我看下这个项目合不合规", "session_id": sid,
        "facts": {"green_area": 1800, "total_area": 6000, "project_type": "居住区"},
    })
    assert r1.json()["type"] == "RESULT"

    r2 = client.post("/api/chat", json={"query": "综合公园的绿地率是 70%，合规吗", "session_id": sid})
    slots = r2.json().get("slots") or {}
    assert slots.get("project_type") == "公园"
    assert "green_area" not in slots and "total_area" not in slots, slots

    r3 = client.post("/api/chat", json={
        "query": "帮我把这个综合公园复核一下", "session_id": sid,
        "facts": {"planting_area": 4200, "park_area": 6000},
    })
    b3 = r3.json()
    slots3 = b3.get("slots") or {}
    assert b3.get("type") in ("RESULT", "REJECTED"), b3
    assert slots3.get("park_area") == "6000", slots3
    assert "green_area" not in slots3 and "total_area" not in slots3, slots3
