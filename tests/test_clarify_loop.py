"""C 组（4）：模糊意图反问 + 限轮收口 + 跨轮槽位复用。

路由层契约测试也在这里：抽槽 / 理解 / 决策 / 体检 / 改写 / 会话 / 入口。
"""
from __future__ import annotations

import uuid
from collections.abc import Mapping

import pytest

from common.exceptions import ContractError
from common.types import SpecHit, SlotState
from core.router import (Route, TurnKind, TurnState, WorkingMemory,
                         _check_decision, extract_slots, route, understand)
from infra.inspector.validator import Inspector
from main import build_context, handle
from modules.agent.contracts import build_retrieval_query
from modules.agent.schema import catalog_for
from modules.conversation import service as conv
from tests.fixtures.spec_fixtures import C_CASES


def _sid(tag: str) -> str:
    """唯一会话 id：避免用例之间共享会话态导致连锁污染。"""
    return f"{tag}-{uuid.uuid4().hex[:8]}"


@pytest.mark.parametrize("case", C_CASES,
                         ids=[c["turns"][0][:6] for c in C_CASES])
@pytest.mark.asyncio
async def test_clarify_types(case):
    turns, expect_last = case["turns"], case["expect_last"]
    sid = _sid("clarify-loop")
    ctx = build_context()
    out = None
    for t in turns:
        # 同一会话 id：跨轮槽位复用是本用例的被测语义
        out = await handle(sid, t, "landscape", ctx)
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


# ---------------------------------------------------------------- 路由层契约
CATALOG = catalog_for("landscape")


def _state(kept: Mapping[str, str] | None = None, topic: str = "",
           last_text: str = "") -> TurnState:
    return TurnState(session_id="t", industry="landscape",
                     kept_slots=SlotState.from_mapping(kept or {}),
                     working_memory=WorkingMemory(last_text=last_text, topic=topic))


# ---------------------------------------------------------------- 抽槽


@pytest.mark.parametrize("text, expect", [
    # A/B 写法：两个面积，绝不产 green_rate
    ("绿地率1800/6000", {"green_area": "1800", "total_area": "6000"}),
    # 改值说法
    ("那绿地面积改成 2200㎡ 呢", {"green_area": "2200"}),
    ("那绿地面积 2200㎡ 呢", {"green_area": "2200"}),
    # 率必须带 %；条件句里的率也要认
    ("居住区绿地率不能低于30%", {"project_type": "居住区", "green_rate": "30"}),
    ("绿地率 30", {}),
    # 比值写法归一成百分比；裸坡度不抢坡道
    ("无障碍坡道坡度1:10", {"ramp_slope": "10"}),
    ("坡道纵坡1:12", {"ramp_slope": "8.3333"}),
    # 类型词里的「绿地」不被当成面积量词；类型词里的率照常抽
    ("道路绿地1800㎡", {"project_type": "道路绿地", "green_area": "1800"}),
    ("道路绿地率25%", {"project_type": "道路绿地", "road_green_rate": "25"}),
    ("人均公园绿地面积8㎡", {"project_type": "公园绿地", "park_area_per_capita": "8"}),
    # 地名词表验真：查不到就不给
    ("苏州市居住区绿地率", {"project_type": "居住区", "city": "苏州市"}),
    ("某某市绿地率", {}),
    # 改建信号
    ("旧区改建绿地率", {"is_rebuild": "是"}),
])
def test_extract_slots_golden(text, expect):
    assert extract_slots(text, CATALOG).as_mapping() == expect


def test_extract_slots_same_number_claimed_once():
    """同一个数字只归一个槽位（优先级高的先认领）。"""
    got = extract_slots("绿地面积1800㎡", CATALOG).as_mapping()
    assert got == {"green_area": "1800"}


# ---------------------------------------------------------------- 理解 + 决策


@pytest.mark.parametrize("text, candidate, topic", [
    ("/规范查 居住区绿地率", Route.COMMAND, ""),
    ("/帮助", Route.COMMAND, ""),
    ("你好呀", Route.CHAT, ""),
    ("你好，帮我查绿地率", Route.BUSINESS, "绿地率"),   # 问候后带业务词 → 不是闲聊
    ("绿地面积1800㎡", Route.BUSINESS, "绿地率"),
    ("覆土深度1.2m", Route.BUSINESS, "覆土"),
    ("随便说说", Route.CLARIFY, ""),
])
async def test_understand_matrix(text, candidate, topic):
    """理解层：规则信号决定候选路线与话题（模型未注入，全部走规则）。"""
    got = await understand(text, _state(), CATALOG)
    assert got.candidate_route is candidate
    assert got.topic == topic
    assert got.signal in ("command", "chat", "business", "slot", "none")


async def test_decide_business_without_project_type_asks():
    """决策层：业务意图但缺项目类型 → 转 CLARIFY；补齐后走 BUSINESS。"""
    got = await route("帮我查绿地率", _state(), "landscape")
    assert got.route is Route.CLARIFY and "project_type" in got.missing_slots
    kept = {"project_type": "居住区"}
    got = await route("绿地率不低于30%", _state(kept=kept), "landscape")
    assert got.route is Route.BUSINESS and got.merged_slots.as_mapping()["green_rate"] == "30"


async def test_missing_slots_come_from_inspector():
    """缺料口径只有一个：检测中台。给了绿地面积就要总面积，且先问总面积。"""
    decision = await route("绿地面积1800㎡", _state(), "landscape")
    assert decision.route is Route.CLARIFY
    assert "total_area" in decision.missing_slots
    assert "用地总面积" in decision.clarify_questions[0]


async def test_slots_accumulate_across_turns_then_business():
    """第二轮补齐总面积 → 走业务路线，槽位是两轮的并集。"""
    kept = {"green_area": "1800"}
    decision = await route("用地面积6000㎡", _state(kept=kept, topic="绿地率"), "landscape")
    assert decision.route is Route.BUSINESS
    assert decision.merged_slots.as_mapping() == {"green_area": "1800", "total_area": "6000"}


async def test_topic_switch_drops_old_metric_slots():
    """话题切换：旧话题的指标槽位作废，只留通用槽位。"""
    kept = {"project_type": "居住区", "green_area": "1800", "total_area": "6000"}
    decision = await route("覆土深度1.2m", _state(kept=kept, topic="绿地率"), "landscape")
    assert decision.topic == "覆土"
    assert decision.merged_slots.as_mapping() == {"project_type": "居住区", "soil_depth": "1.2"}


async def test_unknown_command_becomes_clarify():
    decision = await route("/飞一个", _state(), "landscape")
    assert decision.route is Route.CLARIFY
    assert "不认识命令" in decision.clarify_questions[0]


async def test_command_args_kept():
    decision = await route("/规范查 居住区绿地率", _state(), "landscape")
    assert decision.command == "spec_search"
    assert decision.command_args == "居住区绿地率"


def test_contract_rejects_bad_decision():
    """反问路线没有反问句 → 契约校验直接抛错，不让它流到线上。"""
    from core.router import RouteDecision
    bad = RouteDecision(route=Route.CLARIFY, confidence=0.9, reason="x",
                        industry="landscape", intent="q", topic="", text_slots=SlotState(),
                        merged_slots=SlotState(), missing_slots=("total_area",),
                        clarify_questions=(), understanding_source="rule")
    with pytest.raises(ContractError):
        _check_decision(bad)


async def test_business_handler_must_return_business_result():
    """门禁：业务处理器交回闲聊结果 → 契约校验抛错，不让它流到线上。"""
    from dataclasses import replace

    from core.router import TurnResult, dispatch

    async def bad_handler(decision, state, ctx):
        return TurnResult(kind=TurnKind.CHAT, draft="随便聊聊")

    ctx = replace(build_context(), business_handler=bad_handler)   # 换上一个交回闲聊结果的业务处理器
    with pytest.raises(ContractError):
        await dispatch("绿地率不低于30%", _state(), ctx)


def test_industry_words_come_from_catalog():
    """行业词表在目录里：换一组词，路由代码不变也能识别业务与项目类型。"""
    from common.types import SlotCatalog
    from core.router import _is_business, _read_project_type
    demo = SlotCatalog(industry="demo", slots=(), business_terms=("桥梁",),
                       project_types=("水厂",))
    assert _is_business("桥梁承载力", demo)
    assert not _is_business("桥梁承载力", CATALOG)
    assert _read_project_type("水厂项目", demo).value == "水厂"


# ---------------------------------------------------------------- 输出体检


_HITS = [SpecHit(clause_id="2.2.3", title="建设要求",
                 content="新建居住区绿地率不应低于30%，旧区改建不宜低于25%。",
                 source="GB 55014-2021 园林绿化工程项目规范（内置）", score=0.9)]


@pytest.mark.parametrize("draft, rule_id", [
    ("依据《GB 55014-2021》第 9.9.9 条，本项目合规。", "OUT-001"),
    ("依据《JGJ999-2099》第 2.2.3 条，本项目合规。", "OUT-001"),
    ("规范要求绿地率不应低于 45%，本项目达标。", "OUT-003"),
])
def test_output_check_blocks(draft, rule_id):
    ok, vs = Inspector(strict=True).validate_output(draft, _HITS)
    assert ok is False and rule_id in {v.rule_id for v in vs}


def test_output_check_allows_grounded_and_computed():
    """合法引用放行；计算结果（36.67%）不是规范限值，不误拦。"""
    ok, vs = Inspector(strict=True).validate_output(
        "绿地率 36.67%，满足《GB 55014-2021》第2.2.3条「不应低于30%」的要求。", _HITS)
    assert ok is True and vs == []


def test_missing_required_single_source():
    ins = Inspector(strict=True)
    assert ins.missing_required({}) == ["project_type"]
    # 先问总面积（能立刻解锁计算），再问项目类型
    assert ins.missing_required({"green_area": "1800"}, ("project_type",)) == [
        "total_area", "project_type"]
    assert ins.missing_required({"green_area": "1800", "total_area": "6000"},
                               ("project_type",)) == []


# ---------------------------------------------------------------- 检索改写


def test_rewrite_keeps_refs_drops_numbers():
    """条号 / 标准号原样保留；数值、口语、用户自造说法不进检索词。"""
    q = build_retrieval_query("/规范查 GB 55014-2021 第2.2.3条 绿地面积1800㎡",
                              {}, "绿地率", CATALOG)
    assert "GB 55014-2021" in q.text and "2.2.3" in q.text
    assert "1800" not in q.text and "绿地面积" not in q.text and "规范查" not in q.text
    assert "绿地率" in q.text


def test_rewrite_uses_topic_terms_and_scope():
    q = build_retrieval_query("那绿地面积改成 2200㎡ 呢",
                              {"project_type": "居住区"}, "绿地率", CATALOG)
    assert q.text.startswith("居住区 绿地率")
    assert "2200" not in q.text and "改成" not in q.text


def test_rewrite_keeps_original_when_no_topic():
    """认不出话题 → 保留原话交给检索器按关键词找，不替用户改写问题。"""
    q = build_retrieval_query("随便说说", {}, "", CATALOG)
    assert q.text == "随便说说"


# ---------------------------------------------------------------- 槽位生命周期（路由层唯一口径）


async def test_project_type_switch_drops_old_areas():
    """居住区问完，再问综合公园（项目类型被明确改写）→ 旧的 1800/6000 不得串进来。"""
    from modules.chat.main import build_context, handle
    sid = "keep-switch"
    ctx = build_context()
    await handle(sid, "居住区绿地面积1800㎡，用地面积6000㎡，绿地率多少", "landscape", ctx)
    assert conv.load_turn(sid).kept_slots.get("total_area") == "6000"
    await handle(sid, "综合公园的绿地率是 70%，合规吗", "landscape", ctx)
    kept = conv.load_turn(sid).kept_slots
    assert kept.get("project_type") == "公园"
    assert kept.get("green_area") is None and kept.get("total_area") is None
    assert kept.get("green_rate") == "70"
    conv.reset(sid)


async def test_explicit_rate_keeps_old_areas():
    """用户直接给了绿地率 → 面积不作废，用户给的率优先（执行核不重算）；
    之后再改面积，用留着的用地面积重算，不用再追问。"""
    from modules.chat.main import build_context, handle
    sid = "keep-rate"
    ctx = build_context()
    await handle(sid, "绿地面积1800㎡，用地面积6000㎡", "landscape", ctx)
    second = await handle(sid, "绿地率改成 40%", "landscape", ctx)
    kept = conv.load_turn(sid).kept_slots
    assert kept.get("green_rate") == "40"
    assert kept.get("green_area") == "1800" and kept.get("total_area") == "6000"
    assert "value" not in second["trace"]["computed"]  # 用户给了率，没有重算
    third = await handle(sid, "绿地面积改成 2200㎡", "landscape", ctx)
    assert abs(float(third["trace"]["computed"]["value"]) - 36.67) < 0.01
    conv.reset(sid)


async def test_area_change_drops_stale_rate():
    """用户改了面积 → 旧绿地率作废，否则旧率会压过新算出来的值。"""
    from modules.chat.main import build_context, handle
    sid = "keep-area"
    ctx = build_context()
    await handle(sid, "居住区绿地率 40%", "landscape", ctx)
    assert conv.load_turn(sid).kept_slots.get("green_rate") == "40"
    await handle(sid, "绿地面积改成 2200㎡", "landscape", ctx)
    kept = conv.load_turn(sid).kept_slots
    assert kept.get("green_area") == "2200"
    assert kept.get("green_rate") is None
    conv.reset(sid)


async def test_explicit_facts_recorded_on_chat_route():
    """显式 facts 无论走哪条路线都要记进会话：闲聊路线也不丢。"""
    from modules.chat.main import build_context, handle
    sid = "keep-chat-facts"
    ctx = build_context()
    await handle(sid, "你好呀", "landscape", ctx, facts={"green_area": "1800"})
    state = conv.load_turn(sid)
    assert state.kept_slots.get("green_area") == "1800"
    conv.reset(sid)


def test_stale_rule_comes_from_catalog():
    """派生关系在目录里声明：换一组关系，路由代码不变也能正确作废。"""
    from common.types import SlotCatalog
    catalog = SlotCatalog(
        industry="demo", slots=(),
        derived=(("ratio", ("numerator", "denominator")),))
    # 给了派生值 → 输入不作废（面积留着供以后重算）
    assert catalog.stale_after(["ratio"]) == ()
    # 只改一个输入 → 派生值作废，另一个输入保留
    assert catalog.stale_after(["numerator"]) == ("ratio",)
    # 本轮给了的不算作废
    assert catalog.stale_after(["numerator", "ratio"]) == ()
    assert CATALOG.stale_after(["green_area"]) == ("green_rate",)
    assert CATALOG.stale_after(["green_rate"]) == ()


async def test_explicit_facts_survive_topic_switch():
    """API 显式 facts 属于本轮输入：换了审查对象也不能丢。"""
    from modules.chat.main import build_context, handle
    sid = "keep-facts"
    ctx = build_context()
    await handle(sid, "居住区绿地面积1800㎡，用地面积6000㎡，绿地率多少", "landscape", ctx)
    await handle(sid, "帮我把这个综合公园复核一下", "landscape", ctx,
                 facts={"planting_area": 4200, "park_area": 6000})
    kept = conv.load_turn(sid).kept_slots
    assert kept.get("project_type") == "公园"
    assert kept.get("park_area") == "6000" and kept.get("planting_area") == "4200"
    assert kept.get("green_area") is None and kept.get("total_area") is None
    conv.reset(sid)


# ---------------------------------------------------------------- 会话库 + 入口


def test_session_turn_roundtrip(tmp_path):
    sid = "turn-roundtrip"
    conv.save_turn(sid, SlotState.from_mapping({"green_area": "1800"}),
                   WorkingMemory(last_text="绿地面积1800㎡", topic="绿地率", history_summary="s"), 2)
    st = conv.load_turn(sid)
    assert st.kept_slots.as_mapping() == {"green_area": "1800"}
    assert st.working_memory.topic == "绿地率" and st.clarify_round == 2
    conv.save_turn(sid, SlotState(), WorkingMemory(), 0)
    st = conv.load_turn(sid)
    assert st.kept_slots.as_mapping() == {}          # 整快照写：旧的真的被丢掉
    conv.reset(sid)


async def test_handle_chat_and_command_keep_slots():
    from modules.chat.main import build_context, handle
    sid = "handle-keep"
    ctx = build_context()
    await handle(sid, "绿地面积1800㎡", "landscape", ctx)
    await handle(sid, "你好呀", "landscape", ctx)
    assert conv.load_turn(sid).kept_slots.as_mapping() == {"green_area": "1800"}
    await handle(sid, "/帮助", "landscape", ctx)
    assert conv.load_turn(sid).kept_slots.as_mapping() == {"green_area": "1800"}
    conv.reset(sid)


async def test_handle_clarify_limit():
    from modules.chat.main import build_context, handle
    sid = "handle-limit"
    ctx = build_context()
    for _ in range(4):
        out = await handle(sid, "随便说说", "landscape", ctx)
    assert out["type"] == TurnKind.CLARIFY_LIMIT.value
    assert conv.load_turn(sid).clarify_round == 3
    conv.reset(sid)


async def test_handle_business_result_payload():
    from modules.chat.main import build_context, handle
    sid = "handle-biz"
    out = await handle(sid, "苏州某居住区，绿地面积1800㎡，用地面积6000㎡，帮我查合规",
                       "landscape", build_context())
    assert out["type"] == "RESULT"
    assert out["trace"]["route"] == "BUSINESS"
    assert "绿地率" in out["trace"]["query_used"]
    assert out["slots"]["total_area"] == "6000"
    conv.reset(sid)


# ---------------------------------------------------------------- 会话库合并写与副本隔离
def test_session_merge_keeps_other_fields_and_copy():
    from infra.data_base import session_store
    sid = "merge-fields"
    session_store.save_state(sid, {
        "working_memory": {"last_text": "上一句", "topic": "绿地率"},
        "history_summary": "历史摘要",
        "clarify_round": 2,
    })
    session_store.save_state(sid, {"kept_slots": {"project_type": "居住区"}})
    session_store.save_state(sid, {"clarify_round": 1})
    state = session_store.get_state(sid)
    assert state["working_memory"]["last_text"] == "上一句"
    assert state["history_summary"] == "历史摘要"
    assert state["kept_slots"]["project_type"] == "居住区"
    assert state["clarify_round"] == 2, "clarify_round 合并应取最大值"
    state["working_memory"]["last_text"] = "被调用方改坏"
    assert session_store.get_state(sid)["working_memory"]["last_text"] == "上一句"
