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

# 槽位抽取：从一句话里把能确定的信息先捞出来（规则版 NER，步骤 5 换 LLM）
RE_PROJECT_TYPE = re.compile(r"(居住区|住宅|小区|公园|道路绿地|道路|商业办公|商业|广场)")
RE_CITY_SUFFIX = re.compile(r"([\u4e00-\u9fa5]{2,6}?)\s*(?:市|地区)")
RE_PROVINCE = re.compile(r"([\u4e00-\u9fa5]{2,6}?)\s*(?:省|自治区)")
RE_AREA = re.compile(r"(绿地面积|绿化面积)\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(㎡|平方米|m2|平米)?")
RE_TOTAL = re.compile(r"(用地面积|总面积|用地总面积)\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(㎡|平方米|m2|平米)?")
RE_RATE = re.compile(r"(绿地率|绿化率)\s*[:：]?\s*(\d+(?:\.\d+)?)\s*%?")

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


def extract_slots(text: str) -> Dict[str, str]:
    slots: Dict[str, str] = {}
    m = RE_PROJECT_TYPE.search(text)
    if m:
        slots["project_type"] = m.group(1)

    city = _match_city(text)
    if city:
        slots["city"] = city

    m = RE_AREA.search(text)
    if m:
        slots["green_area"] = m.group(2)

    m = RE_TOTAL.search(text)
    if m:
        slots["total_area"] = m.group(2)

    m = RE_RATE.search(text)
    if m:
        slots["green_rate"] = m.group(2)

    if re.search(r"(旧区改建|改造|更新|改建)", text):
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

    # 3) 业务判定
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
        session_state["kept_slots"] = {
            **(session_state.get("kept_slots") or {}),
            **{k: v for k, v in (dec.kept_slots or {}).items() if v not in (None, "")}
        }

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
