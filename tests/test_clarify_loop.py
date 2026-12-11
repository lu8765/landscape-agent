"""C 组（4）：模糊意图反问 + 限轮收口 + 跨轮槽位复用。"""
import uuid

import pytest

from main import build_context, handle
from modules.conversation import service as conv
from tests.fixtures.spec_fixtures import C_CASES


def _sid(tag: str) -> str:
    """唯一会话 id：避免用例之间共享会话态导致连锁污染。"""
    return f"{tag}-{uuid.uuid4().hex[:8]}"


@pytest.mark.parametrize("turns,expect_last", C_CASES,
                         ids=["clarify", "chat", "unknown_cmd"])
@pytest.mark.asyncio
async def test_clarify_types(turns, expect_last):
    sid = _sid("clarify-loop")
    ctx = build_context()
    out = None
    for i, t in enumerate(turns):
        out = await handle(f"{sid}-{i}", t, "landscape", ctx)
    assert out["type"] == expect_last


@pytest.mark.asyncio
async def test_clarify_round_limit():
    """连续模糊输入超过上限要强制收口，不能无限追问。"""
    sid = _sid("limit-session")
    ctx = build_context()
    limit = 3
    out = None
    for i in range(limit + 1):
        out = await handle(sid, "随便说说", "landscape", ctx)
    assert out["type"] == "CLARIFY_LIMIT"
    assert conv.get_state(sid)["clarify_round"] == limit


@pytest.mark.asyncio
async def test_slot_reuse_across_turns():
    """跨轮槽位复用：会话态里必须累积上一轮的槽位。"""
    sid = _sid("slot-session")
    ctx = build_context()

    r1 = await handle(sid, "绿地面积1800㎡", "landscape", ctx)
    assert r1["type"] == "CLARIFY", r1

    out = await handle(sid, "居住区，用地面积6000㎡", "landscape", ctx)
    assert out["type"] in ("RESULT", "REJECTED"), out

    # 历史值去会话态查，不去本轮 slots 查
    kept = conv.get_state(sid).get("kept_slots") or {}
    assert str(kept.get("green_area")) == "1800", kept
    assert str(kept.get("total_area")) == "6000", kept


def test_ask_names_missing_slot():
    msg = conv.ask_for(["total_area"])
    assert "用地总面积" in msg and "绿地" not in msg.split("用地总面积")[0][-2:]