"""意图路由（架构第一层）：命令通道 → 规则快路径 → LLM 三分类。

**步骤 5 才实现完整版**，目前提供可跑的规则版骨架，让 1-4 步的
检索工具能被统一入口调用，也让 A/B 组测试有稳定的调用面。

三条路线（对应架构图）
    COMMAND   "/规范查 xxx" 这类显式命令，零 LLM、零歧义，直接走
    BUSINESS  业务意图 → 槽位齐 → 执行核；槽位缺 → CLARIFY 反问
    CHAT      闲聊旁路，不过检测中台、不查库（省成本的唯一合法通道）

置信度策略
    >= high  按分类结果直接走
    >= mid   疑似业务但信息不足 → 降级 CLARIFY（宁可多问一句，不可乱答）
    <  mid   不明 → CLARIFY

────────────────────────────────────────────────────────────
【槽位抽取的唯一口径】extract_slots()

    全项目「文本 → 槽位」只允许走这里。api/routes/chat.py、main.py、
    CLI 一律不得再写第二套数值正则（历史上 _TURN_NUM/_NUM_KEY/
    _clean_facts 三套重复实现，下标错位会把 green_area/total_area
    绑反，已整体删除）。

    调用方「显式给定」的事实不进文本抽取，走
    modules.conversation.service.merge_facts(session_id, facts)
    落 kept_slots；router 只读 kept_slots，不感知 facts 参数。

【匹配顺序（不可调整）】
    1. RE_RATE_AB 必须最先：绿地率1800/6000 → 两个面积，绝不产 green_rate
    2. 面积：前置量词 → 特殊前置（地1800㎡）→ 后置量词
    3. 率：仅认带 %（含全角％），无 % 的数字一律不当率（避免量纲错配）
    4. 抽面积前先 _strip_type_noise：删掉项目类型命中片段里的「绿/化」
       （道路绿地→道路地），否则「道路绿地」的「绿地」会被当成面积量词
────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from common.config import get_settings
from common.exceptions import RouterError
from common.logger import trace

# ---------------------------------------------------------------- 数据结构


@dataclass
class RouteDecision:
    route: str                                   # COMMAND / BUSINESS / CHAT / CLARIFY
    confidence: float = 1.0
    reason: str = ""
    industry: str = "landscape"
    intent: str = ""
    kept_slots: Dict[str, str] = field(default_factory=dict)
    missing_slots: List[str] = field(default_factory=list)
    clarify_questions: List[str] = field(default_factory=list)
    command: Optional[str] = None
    mode: str = "auto"                           # auto / readonly
    user_approved: bool = False


@dataclass
class DispatchContext:
    """依赖容器：core 不 import modules，全部由 main.py 注入。"""

    llm_client: Any = None
    business_handler: Optional[Callable[[RouteDecision, dict, "DispatchContext"],
                                        Awaitable[Dict[str, Any]]]] = None
    chat_handler: Optional[Callable[[str, "DispatchContext"], Awaitable[str]]] = None
    clarify_handler: Optional[Callable[[RouteDecision, str, "DispatchContext"],
                                       Awaitable[str]]] = None
    tenant: str = "default"
    user_role: str = "user"
    _profile_cache: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- 规则表

RE_COMMAND = re.compile(r"^/\s*([a-zA-Z_\u4e00-\u9fa5]+)\s*(.*)$")

COMMANDS = {
    "规范查": "spec_search",
    "查规范": "spec_search",
    "spec": "spec_search",
    "help": "help",
    "帮助": "help",
}

# 业务关键词：命中即高置信 BUSINESS
RE_BUSINESS = re.compile(
    r"(绿地率|绿化率|规范|标准|条文|条号|合规|审查|送审|审批|面积|覆土|"
    r"无障碍|坡度|栏杆|种植|乔灌|海绵|下凹|居住区|公园用地|复核)"
)
# 闲聊信号
RE_CHAT = re.compile(r"^(你好|您好|hi|hello|在吗|谢谢|辛苦了|拜拜|再见)", re.I)

# ---------------------------------------------------------------- 槽位词表
# 项目类型：长词在前（道路绿地 必须先于 道路/绿地），否则「道路绿地」会被拆
_TYPE_PATS = ["道路绿地", "居住区", "住宅", "小区", "公园绿地", "公园用地",
              "公园", "道路", "商业办公", "商业", "广场"]
RE_PROJECT_TYPE = re.compile("(" + "|".join(_TYPE_PATS) + ")")

_NUM = r"(\d+(?:\.\d+)?)"
# 单位：长词在前（平方米 必须先于 平方/平），交替从左到右优先
_UNIT = r"(?:㎡|平方米|平米|平方|m2|M2|平|亩|公顷)"
_SEP = r"[:：=＝是为]?"
# 率与数字之间允许夹比较词：绿地率不应低于30%
_RATE_GAP = (r"(?:\s*[:：=＝是为]?\s*(?:不应低于|不得低于|不低于|不宜低于|"
             r"小于|大于|低于|高于|≥|<=?|>=?)?\s*)?")

# 面积：前置量词（绿地面积1800㎡）；「面积」兜底只配后置数字+单位
# 注意：裸「面积」不放这里，放 RE_TOTAL_PRE 末尾——
# 追问轮「用地面积6000㎡」这种写法的主体是用地，放这里会把 6000 绑成 green_area
RE_AREA_PRE = re.compile(rf"(?:绿地总面积|绿化总面积|绿地面积|绿化面积)"
                         rf"\s*{_SEP}?\s*{_NUM}\s*{_UNIT}?")
# 特殊前置：项目类型删「绿/化」后，「道路绿地1800㎡」→「道路地1800㎡」
RE_AREA_PRE2 = re.compile(rf"地\s*{_NUM}\s*{_UNIT}")
# 后置量词：1800㎡绿地
RE_AREA_POST = re.compile(rf"{_NUM}\s*{_UNIT}\s*(?:的)?\s*(?:绿地|绿化)")

RE_TOTAL_PRE = re.compile(rf"(?:用地总面积|总用地面积|总占地面积|占地面积|总用地|用地面积|总面积)"
                          rf"\s*{_SEP}?\s*{_NUM}(?!\s*(?:%|％))\s*{_UNIT}?")
# 用地/占地 + 裸「面积」：用地总面积、用地面积6000㎡（裸面积已被 RE_TOTAL_PRE 排除）
RE_TOTAL_PRE3 = re.compile(rf"(?:用地|占地)\s*(?:的)?\s*(?:总)?\s*面积\s*{_SEP}?\s*{_NUM}(?!\s*(?:%|％))\s*{_UNIT}?")

RE_TOTAL_PRE2 = re.compile(rf"(?:总用地|总占地|用地)\s*{_NUM}\s*{_UNIT}?")
# 后置量词：6000㎡用地
RE_TOTAL_POST = re.compile(rf"{_NUM}\s*{_UNIT}\s*(?:的)?\s*(?:用地|占地)")

# 率：仅认带 %（含全角％）的写法，避免把面积数字当成率
RE_RATE = re.compile(rf"(?:绿地率|绿化率){_RATE_GAP}{_NUM}\s*(?:%|％)")
# A/B 写法：绿地率1800/6000 → 两个面积，不产率（必须最先匹配）
RE_RATE_AB = re.compile(rf"(?:绿地率|绿化率)\s*{_SEP}?\s*{_NUM}\s*{_UNIT}?"
                        rf"\s*[/／]\s*{_NUM}\s*{_UNIT}?")

RE_REBUILD = re.compile(r"(旧区改建|改造|更新|改建)")
RE_CITY_SUFFIX = re.compile(r"([\u4e00-\u9fa5]{2,6}?)\s*(?:市|地区)")
RE_PROVINCE = re.compile(r"([\u4e00-\u9fa5]{2,6}?)\s*(?:省|自治区)")


def _match_city(text: str) -> str | None:
    """候选 + 词表验真；查不到返回 None，绝不臆造地名。"""
    geo = get_settings().geo
    stop = geo.stopword_set

    m = RE_CITY_SUFFIX.search(text)
    if m and (name := m.group(1)) not in stop and name in geo.city_set:
        return f"{name}市"

    m = RE_PROVINCE.search(text)
    if m and (name := m.group(1)) not in stop and name in geo.province_set:
        return f"{name}省"
    return None


def _strip_type_noise(text: str) -> str:
    """删掉项目类型命中片段里的「绿/化」，避免类型词被当成面积量词。

    道路绿地 → 道路地；公园绿地 → 公园地。
    居住区 / 小区 / 广场 不含「绿化」，不受影响；
    「用地」「总面积」不在类型词表内，不会被误伤。
    """
    if not text:
        return text
    out = list(text)
    for pat in _TYPE_PATS:
        for m in re.finditer(pat, text):
            for i in range(m.start(), m.end()):
                if text[i] in "绿化":
                    out[i] = ""
    return "".join(out)


def _m_num_taken(slots, rx, probe) -> bool:
    """rx 在 probe 中首个匹配的数字是否已被某槽位占用。"""
    m = rx.search(probe)
    return bool(m) and any(m.group(1) == v for v in slots.values())


def extract_slots(text: str) -> Dict[str, str]:
    """文本 → 槽位。全项目唯一实现；顺序约定见模块 docstring。"""
    raw = (text or "").strip()
    slots: Dict[str, str] = {}

    m = RE_PROJECT_TYPE.search(raw)
    if m:
        slots["project_type"] = m.group(1)

    city = _match_city(raw)
    if city:
        slots["city"] = city

    # 类型词里的「绿化」会污染面积量词，先剔除再抽数值
    probe = _strip_type_noise(raw)

    # 1) A/B 写法最优先：两个面积，绝不产 green_rate
    m = RE_RATE_AB.search(probe)
    if m:
        slots["green_area"] = m.group(1)
        slots["total_area"] = m.group(2)
    else:
        # 2) 面积/用地：按量词在句中出现顺序依次匹配（先到先得）。
        #    每组量词仍从头搜，但分组之间有先后：
        #    「绿地面积…用地总面积…」→ 先面积后用地；
        #    「用地6000㎡，绿地1800㎡」→ 用地量词先出现，先归 total_area
        for _key, _rx in (("green_area", RE_AREA_PRE), ("total_area", RE_TOTAL_PRE), ("total_area", RE_TOTAL_PRE3),
                          ("green_area", RE_AREA_PRE2), ("total_area", RE_TOTAL_PRE2),
                          ("green_area", RE_AREA_POST), ("total_area", RE_TOTAL_POST)):
            # 同一个数字已归给另一个槽位（如 1800 已是绿地面积），不再重复认领
            if _key in slots or _m_num_taken(slots, _rx, probe):
                continue
            _mm = _rx.search(probe)
            if _mm:
                slots[_key] = _mm.group(1)
        # 3) 率：仅认带 %
        m = RE_RATE.search(probe)
        if m:
            slots["green_rate"] = m.group(1)

    if RE_REBUILD.search(raw):
        slots["is_rebuild"] = "是"
    return slots


# ---------------------------------------------------------------- 路由


def route(text: str, session_state: Optional[dict] = None,
          industry: str = "landscape") -> RouteDecision:
    """纯规则路由。步骤 5 在此基础上加 LLM 三分类兜底，签名不变。"""
    cfg = get_settings()
    raw = (text or "").strip()
    if not raw:
        raise RouterError("输入为空")

    # 1) 命令通道：最优先，零歧义
    m = RE_COMMAND.match(raw)
    if m:
        key = m.group(1)
        cmd = COMMANDS.get(key)
        if not cmd:
            return RouteDecision(route="CLARIFY", confidence=1.0,
                                 reason=f"未知命令 /{key}",
                                 clarify_questions=[f"不认识命令 /{key}，可用：/规范查、/帮助"])
        return RouteDecision(route="COMMAND", confidence=1.0,
                             reason="显式命令", command=cmd,
                             intent=m.group(2).strip(), industry=industry)

    # 2) 闲聊旁路
    if RE_CHAT.match(raw) and not RE_BUSINESS.search(raw):
        return RouteDecision(route="CHAT", confidence=0.9,
                             reason="闲聊信号词", intent=raw, industry=industry)

    # 3) 业务判定：文本槽位 + 会话已确认槽位（facts 由 API 层 merge_facts 落库）
    slots = extract_slots(raw)
    kept = dict((session_state or {}).get("kept_slots", {}))
    kept.update(slots)

    hit = bool(RE_BUSINESS.search(raw)) or bool(slots)
    if not hit:
        # 无信号：信息不足，反问而不是猜
        return RouteDecision(route="CLARIFY", confidence=0.5,
                             reason="无业务/闲聊信号", intent=raw,
                             kept_slots=kept, missing_slots=["project_type"],
                             clarify_questions=["你是想查景观规范条文，还是做方案合规检查？"
                                                "说下项目类型我可以更准。"])

    # 4) 槽位齐否 -> BUSINESS / CLARIFY
    from modules.conversation.service import missing_slots
    missing = missing_slots({"kept_slots": kept})
    conf = 0.95 if RE_BUSINESS.search(raw) else 0.7
    if missing and conf < 0.8:  # 规则版阈值，步骤5接LLM后读配置
        from modules.conversation.service import ask_for
        return RouteDecision(route="CLARIFY", confidence=conf,
                             reason="信息不足，先问再办", intent=raw,
                             kept_slots=kept, missing_slots=missing,
                             clarify_questions=[ask_for(missing)])

    return RouteDecision(route="BUSINESS", confidence=conf,
                         reason="业务意图" + ("（槽位齐）" if not missing else "（带缺项，交给执行核反问）"),
                         intent=raw, kept_slots=kept, missing_slots=missing,
                         industry=industry)


# ---------------------------------------------------------------- 分发


async def dispatch(text: str, session_state: Optional[dict] = None,
                   industry: str = "landscape",
                   ctx: Optional[DispatchContext] = None) -> Dict[str, Any]:
    ctx = ctx or DispatchContext()
    dec = route(text, session_state, industry)
    trace.log_route(route=dec.route, confidence=dec.confidence,
                    reason=dec.reason, mode=dec.mode, command=dec.command)

    if session_state is not None:
        from modules.conversation.service import accumulate_slots
        session_state["kept_slots"] = accumulate_slots(
            session_state.get("session_id") or "default", dec.kept_slots)
#

    if dec.route == "COMMAND":
        if dec.command == "help":
            return {"type": "HELP",
                    "reply": "可用命令：/规范查 <问题或条号>、/帮助"}
        if ctx.business_handler is None:
            raise RouterError("business_handler 未注入")
        return await ctx.business_handler(dec, session_state or {}, ctx)

    if dec.route == "BUSINESS":
        if ctx.business_handler is None:
            raise RouterError("business_handler 未注入")
        return await ctx.business_handler(dec, session_state or {}, ctx)

    if dec.route == "CHAT":
        if ctx.chat_handler is None:
            return {"type": "CHAT", "reply": "(chat 旁路未注入)"}
        return {"type": "CHAT", "reply": await ctx.chat_handler(text, ctx)}

    # CLARIFY
    if ctx.clarify_handler is not None:
        ask = await ctx.clarify_handler(dec, text, ctx)
    else:
        ask = dec.clarify_questions[0] if dec.clarify_questions else "能再说具体点吗？"
    return {"type": "CLARIFY", "ask": ask,
            "missing": dec.missing_slots, "slots": dec.kept_slots}


__all__ = ["RouteDecision", "DispatchContext", "route", "dispatch", "extract_slots"]
