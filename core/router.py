"""意图路由（架构第一层）：命令通道 → 闲聊旁路 → 业务/反问。

定位（先读这段，避免架构跑偏）
    查询理解不是第四层，也不设第二条路线。它是路由节点里的两步：
        understand()  读懂这句话 —— 抽槽位、认话题、看信号（规则优先，模型兜底）
        decide()      决定走哪条路线 —— 合并槽位、按检测中台口径判缺料
    检索文本怎么改写属于执行核的事（见 modules/agent/contracts.py），本层不碰。

三条路线（对应架构图）
    COMMAND   "/规范查 xxx" 这类显式命令，零模型、零歧义
    CHAT      闲聊旁路：不抽槽、不写会话、不调工具与检测
    BUSINESS  业务路线：槽位齐 → 执行核；缺料 → 转 CLARIFY
    CLARIFY   反问路线：只按缺失槽位提问，不查库、不出意见

置信度策略
    规则能判定就直接走；规则信号为零且置信度低于阈值时，才问一次模型。
    模型只「提议」路线，缺料仍由检测中台判定 —— 模型没有放行权。

────────────────────────────────────────────────────────────
【槽位抽取的唯一口径】extract_slots()
    全项目「文本 → 槽位」只允许走这里，正则全部来自 modules/agent/schema.py
    的槽位目录，本文件不写第二套数值正则。

【匹配顺序（不可调整）】
    1. A/B 写法最优先：绿地率1800/6000 → 两个面积，绝不产 green_rate
    2. 其余按目录 priority 升序认领，同一个数字只归一个槽位
    3. 抽数值前先 _strip_type_noise：删掉项目类型命中片段里的「绿/化」
       （道路绿地 → 道路地），否则类型词里的「绿地」会被当成面积量词
    4. 率只认带 %（含全角％）或 a:b 比值写法，裸数字不当率
────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import (Awaitable, Callable, Mapping, Optional, Protocol, Sequence)

from common.config import get_settings
from common.exceptions import ContractError, RouterError
from common.logger import new_trace_id, trace
from common.types import Finding
from common.types import (SlotCatalog, SlotCatalogSet, SlotKind, SlotReading,
                        SlotSource, SlotSpec, SlotState)
from kernel.bus import HookCtx, Stage, emit_hook


# ---------------------------------------------------------------- 数据结构


class Route(str, Enum):
    """架构图的三条路线。COMMAND 是路由最前的确定性通道，不算第四条路线。"""

    COMMAND = "COMMAND"
    CHAT = "CHAT"
    BUSINESS = "BUSINESS"
    CLARIFY = "CLARIFY"


class TurnKind(str, Enum):
    """一轮对话的出口类型（API 响应里的 type 字段）。"""

    RESULT = "RESULT"
    REJECTED = "REJECTED"
    CLARIFY = "CLARIFY"
    CLARIFY_LIMIT = "CLARIFY_LIMIT"   # 连续反问到上限，先按现有信息给一版
    CHAT = "CHAT"
    HELP = "HELP"


@dataclass(frozen=True)
class WorkingMemory:
    """会话的工作记忆：原话、话题、摘要。与 kept_slots 分开存。"""

    last_text: str = ""
    topic: str = ""
    history_summary: str = ""


@dataclass(frozen=True)
class TurnState:
    """路由与业务共用的会话态（一次请求内的只读快照）。"""

    session_id: str
    industry: str
    kept_slots: SlotState
    working_memory: WorkingMemory
    clarify_round: int = 0


@dataclass(frozen=True)
class Understanding:
    """understand() 的产出：这句话「说了什么」。"""

    text: str
    topic: str
    text_slots: SlotState
    signal: str                      # command / chat / business / slot / model / none
    confidence: float
    candidate_route: Route
    command_key: str = ""           # 命令通道：斜杠后的词
    command_args: str = ""          # 命令通道：斜杠词后面的内容


@dataclass(frozen=True)
class RouteDecision:
    """decide() 的产出：走哪条路线、凭什么、还缺什么。"""

    route: Route
    confidence: float
    reason: str
    industry: str
    intent: str
    topic: str
    text_slots: SlotState
    merged_slots: SlotState
    missing_slots: tuple[str, ...]
    clarify_questions: tuple[str, ...]
    understanding_source: str       # rule / model
    command: Optional[str] = None
    command_args: str = ""
    mode: str = "auto"


@dataclass(frozen=True)
class RouteProposal:
    """路由模型的一次提议。只允许三条语义路线，不允许命令。"""

    route: Route
    confidence: float
    reason: str


@dataclass(frozen=True)
class TurnResult:
    """一次对话的完整产出。层间只传这个类型，不传字典。

    violations / raw_hits 是检测中台与数据中台给的只读字典（它们各自的
    to_dict 产物），这里不再二次包装；对外统一走 to_payload()。
    """

    kind: TurnKind
    draft: str = ""
    ask: str = ""
    sources: tuple[str, ...] = ()
    citations: tuple[str, ...] = ()
    slots: SlotState = field(default_factory=SlotState)
    findings: tuple[str, ...] = ()
    finding_details: tuple[Finding, ...] = ()
    violations: tuple[Mapping[str, object], ...] = ()
    raw_hits: tuple[Mapping[str, object], ...] = ()
    trace: Mapping[str, object] = field(default_factory=dict)

    def to_payload(self) -> Mapping[str, object]:
        """唯一的序列化出口：CLI 打印、API 响应都用这一份字段。"""
        return {
            "type": self.kind.value,
            "draft": self.draft or None,
            "ask": self.ask or None,
            "sources": list(self.sources),
            "citations": list(self.citations),
            "slots": dict(self.slots.as_mapping()),
            "findings": list(self.findings),
            "finding_details": [f.to_dict() for f in self.finding_details],
            "violations": [dict(v) for v in self.violations],
            "raw_hits": [dict(h) for h in self.raw_hits],
            "trace": dict(self.trace),
        }


@dataclass(frozen=True)
class RouteEvent:
    """路由挂点的留痕结构：检测层订阅事件时拿到的就是这些字段。"""

    text: str
    route: str = ""
    confidence: float = 0.0
    topic: str = ""
    missing_slots: tuple[str, ...] = ()

    def payload(self) -> Mapping[str, object]:
        """转成钩子上下文用的只读载荷。"""
        return {"text": self.text, "route": self.route,
                "confidence": self.confidence, "topic": self.topic,
                "missing_slots": list(self.missing_slots)}


# ---------------------------------------------------------------- 端口协议


class MissingSlotsPort(Protocol):
    """缺料判定的唯一口径（实现方：infra.inspector.validator.Inspector）。"""

    def missing_required(self, facts: Mapping[str, object],
                         required: Optional[Sequence[str]] = None) -> list[str]: ...

    def ask_for(self, missing: Sequence[str], limit: int = 1) -> str: ...


class ToolResultPort(Protocol):
    """工具返回值的最小契约（实现方：modules.agent.tools.base.ToolResult）。"""

    ok: bool
    error: Optional[str]


class ToolPort(Protocol):
    """技能库调用能力（实现方：modules.agent.tools.ToolRegistry）。"""

    def call(self, name: str, args: Mapping[str, object],
             ctx: object = None) -> ToolResultPort: ...


class TextGeneratorPort(Protocol):
    """文本生成能力（实现方：infra.llm.client.LLMClient / ModelPool）。"""

    async def complete(self, system: str, user: str,
                      temperature: float = 0.2) -> Optional[str]: ...


class RouteLLMClient(Protocol):
    """路由模型的提议能力。失败返回 None，由规则结论兜底。"""

    async def propose_route(self, text: str, topic_hint: str) -> Optional[RouteProposal]: ...


class BusinessResultPort(Protocol):
    """执行核结果的契约（实现方：modules.agent.schema.BusinessResult）。

    路由层只认这些字段；violations / raw_hits 是检测中台、数据中台给的只读字典。
    """

    type: str
    draft: Optional[str]
    ask: Optional[str]
    sources: Sequence[str]
    citations: Sequence[str]
    slots: Mapping[str, str]
    findings: Sequence[str]
    finding_details: Sequence[Finding]
    violations: Sequence[Mapping[str, object]]
    raw_hits: Sequence[Mapping[str, object]]
    trace: Mapping[str, object]


BusinessHandler = Callable[[RouteDecision, TurnState, "DispatchContext"],
                           Awaitable[TurnResult]]
ChatHandler = Callable[[str, "DispatchContext"], Awaitable[str]]
ClarifyHandler = Callable[[RouteDecision, TurnState, "DispatchContext"],
                          Awaitable[str]]


@dataclass
class DispatchContext:
    """依赖容器：core 不 import modules，全部由装配点注入。"""

    inspector: MissingSlotsPort
    catalogs: SlotCatalogSet
    tools: Optional[ToolPort] = None
    llm_client: Optional[TextGeneratorPort] = None
    #: 业务执行核专用模型（draft 角色）；为空时沿用 llm_client，兼容旧测试
    business_llm: Optional[TextGeneratorPort] = None
    route_model: Optional[RouteLLMClient] = None
    business_handler: Optional[BusinessHandler] = None
    chat_handler: Optional[ChatHandler] = None
    clarify_handler: Optional[ClarifyHandler] = None


# ---------------------------------------------------------------- 词表（非数值槽位）


class Command(str, Enum):
    """显式命令。新增命令 = 这里加一项 + COMMAND_WORDS 加一个别名。"""

    SPEC_SEARCH = "spec_search"
    HELP = "help"


COMMAND_WORDS: Mapping[str, Command] = {
    "规范查": Command.SPEC_SEARCH,
    "查规范": Command.SPEC_SEARCH,
    "spec": Command.SPEC_SEARCH,
    "help": Command.HELP,
    "帮助": Command.HELP,
}

RE_COMMAND = re.compile(r"^/\s*([a-zA-Z_\u4e00-\u9fa5]+)\s*(.*)$")

#: 通用业务意图词（与行业无关）；行业专有的业务词在目录 business_terms 里
RE_BUSINESS = re.compile(r"(规范|标准|条文|条号|合规|审查|送审|审批|复核)")


def _is_business(text: str, catalog: SlotCatalog) -> bool:
    """业务信号 = 通用意图词，或目录里的行业业务词。"""
    if RE_BUSINESS.search(text):
        return True
    for term in catalog.business_terms:
        if term in text:
            return True
    return False
#: 闲聊信号：只认句首问候/致谢，避免「你好，帮我查绿地率」被当闲聊
RE_CHAT = re.compile(r"^(你好|您好|hi|hello|在吗|谢谢|辛苦了|拜拜|再见)", re.I)
RE_CITY_SUFFIX = re.compile(r"([\u4e00-\u9fa5]{2,6}?)\s*(?:市|地区)")
RE_PROVINCE = re.compile(r"([\u4e00-\u9fa5]{2,6}?)\s*(?:省|自治区)")
#: 比值写法：1:10 / 1比10 → 归一成坡度百分比
RE_RATIO_VALUE = re.compile(r"^1\s*[:：]\s*(\d+(?:\.\d+)?)$")

#: 项目类型词表已移到目录（SlotCatalog.project_types），长词在前保证「道路绿地」不被「道路」抢先拆开


# ---------------------------------------------------------------- 槽位抽取


def _match_city(text: str) -> str:
    """候选 + 词表验真；查不到返回空串，绝不臆造地名。"""
    geo = get_settings().geo
    stop = geo.stopword_set

    m = RE_CITY_SUFFIX.search(text)
    if m and (name := m.group(1)) not in stop and name in geo.city_set:
        return f"{name}市"

    m = RE_PROVINCE.search(text)
    if m and (name := m.group(1)) not in stop and name in geo.province_set:
        return f"{name}省"
    return ""


def _strip_type_noise(text: str, catalog: SlotCatalog) -> str:
    """删掉项目类型命中片段里的「绿/化」，避免类型词被当成面积量词。

    道路绿地 → 道路地；公园绿地 → 公园地。
    居住区 / 小区 / 广场 不含「绿化」，不受影响。
    """
    if not text:
        return text
    out = list(text)
    for word in catalog.project_types:
        for m in re.finditer(word, text):
            for i in range(m.start(), m.end()):
                if text[i] in "绿化":
                    out[i] = ""
    return "".join(out)


def _fmt_number(value: float) -> str:
    """数值转字符串：去掉多余的 0（30.0 → 30，12.5 保持不变）。"""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _normalize(spec: SlotSpec, raw: str) -> Optional[str]:
    """按槽位类型归一取值；归一失败返回 None（表示这条不采用）。"""
    text = raw.strip()
    if spec.kind in (SlotKind.TEXT, SlotKind.BOOLEAN):
        return text
    if ":" in text or "：" in text:
        m = RE_RATIO_VALUE.match(text.replace("：", ":"))
        if m is None:
            return None
        # 1:10 → 100*1/10 = 10%
        return _fmt_number(100.0 / float(m.group(1)))
    try:
        return _fmt_number(float(text))
    except ValueError:
        return None


def _read_project_type(text: str, catalog: SlotCatalog) -> Optional[SlotReading]:
    """项目类型：取句中第一个命中的类型词（长词优先由目录顺序保证）。"""
    for word in catalog.project_types:
        if word in text:
            return SlotReading(name="project_type", value=word, source=SlotSource.RULE)
    return None


def extract_slots(text: str, catalog: Optional[SlotCatalog] = None) -> SlotState:
    """文本 → 槽位。全项目唯一实现；顺序约定见模块 docstring。

    返回 SlotState（不可变值对象）。老代码习惯按 key 读，所以 SlotState
    提供只读的 [] / get / in，不提供写入 —— 想改就 merged() 出新对象。
    """
    raw = (text or "").strip()
    if not raw:
        return SlotState()
    catalog = catalog or _default_catalog()

    readings: list[SlotReading] = []
    taken: set[str] = set()

    # 1) 非数值槽位：项目类型、城市（词表验真）、改建信号
    ptype = _read_project_type(raw, catalog)
    if ptype is not None:
        readings.append(ptype)
    city = _match_city(raw)
    if city:
        readings.append(SlotReading(name="city", value=city, source=SlotSource.RULE))
    for term in catalog.rebuild_terms:
        if term in raw:
            readings.append(SlotReading(name="is_rebuild", value="是", source=SlotSource.RULE))
            break

    # 2) A/B 写法最优先：两个面积，绝不产率（正则和槽位名都来自目录）
    ab = None
    if catalog.ab_pattern:
        ab = re.search(catalog.ab_pattern, raw)
    if ab:
        first, second = catalog.ab_slots
        readings.append(SlotReading(name=first, value=ab.group(1), source=SlotSource.RULE))
        readings.append(SlotReading(name=second, value=ab.group(2), source=SlotSource.RULE))
        taken.update({ab.group(1), ab.group(2)})

    # 3) 其余数值槽位：目录 priority 升序，同一个数字只归一个槽位
    probe = _strip_type_noise(raw, catalog)
    for _, spec, pattern in _ordered_patterns(catalog, skip_area=bool(ab)):
        if any(r.name == spec.name for r in readings):
            continue
        # 只有 A/B 写法的那两个面积怕被类型词干扰，走去噪文本；其余槽位用原句，
        # 否则「道路绿地率」「人均公园绿地面积」会被去噪成认不出的词
        source_text = probe if spec.name in catalog.ab_slots else raw
        reading = _claim(spec, pattern, source_text, taken)
        if reading is not None:
            readings.append(reading)

    return SlotState(readings=tuple(readings))




def _ordered_patterns(catalog: SlotCatalog, skip_area: bool) -> list[tuple[int, SlotSpec, object]]:
    """把目录里所有正则摊平成一张按优先级排序的认领表。

    priority 相同时按目录顺序，保证「长词优先」的约定不被打乱。
    """
    entries: list[tuple[int, SlotSpec, object]] = []
    for spec in catalog.slots:
        if spec.kind in (SlotKind.TEXT, SlotKind.BOOLEAN):
            continue
        if skip_area and spec.name in catalog.ab_slots:
            continue
        for pattern in spec.patterns:
            entries.append((pattern.priority, spec, pattern.pattern))
    entries.sort(key=lambda e: e[0])
    compiled: list[tuple[int, SlotSpec, object]] = []
    for priority, spec, pattern in entries:
        compiled.append((priority, spec, re.compile(pattern)))
    return compiled


def _claim(spec: SlotSpec, pattern: re.Pattern, probe: str,
           taken: set[str]) -> Optional[SlotReading]:
    """用一条正则认领一个值；数字已被别的槽位占用则放弃。"""
    m = pattern.search(probe)
    if m is None:
        return None
    raw = m.group("value")
    if raw in taken:
        return None
    value = _normalize(spec, raw)
    if value is None:
        return None
    taken.add(raw)
    return SlotReading(name=spec.name, value=value, source=SlotSource.RULE)


def _default_catalog() -> SlotCatalog:
    """按行业取目录。core 不知道有哪些行业，所以这里必须延后导入业务目录。"""
    from modules.agent.schema import catalog_for
    return catalog_for("landscape")


# ---------------------------------------------------------------- 理解与分流


async def understand(text: str, state: TurnState, catalog: SlotCatalog,
                     route_model: Optional[RouteLLMClient] = None) -> Understanding:
    """读懂这句话：信号 → 槽位 → 话题。规则优先，模型只做兜底提议。"""
    raw = (text or "").strip()
    if not raw:
        raise RouterError("输入为空")

    command_match = RE_COMMAND.match(raw)
    if command_match:
        return Understanding(text=raw, topic="", text_slots=SlotState(),
                            signal="command", confidence=1.0,
                            candidate_route=Route.COMMAND,
                            command_key=command_match.group(1),
                            command_args=command_match.group(2).strip())

    slots = extract_slots(raw, catalog)
    topic = catalog.topic_of(raw) or state.working_memory.topic
    business_hit = _is_business(raw, catalog)
    chat_hit = bool(RE_CHAT.match(raw)) and not business_hit and len(slots) == 0

    if chat_hit:
        return Understanding(text=raw, topic=topic, text_slots=slots,
                            signal="chat", confidence=0.9,
                            candidate_route=Route.CHAT)
    if business_hit or len(slots) > 0:
        return Understanding(text=raw, topic=topic, text_slots=slots,
                            signal="business" if business_hit else "slot",
                            confidence=0.95 if business_hit else 0.7,
                            candidate_route=Route.BUSINESS)

    # 规则信号为零：问一次模型（模型只提议，不放行；低于阈值视为没把握）
    proposal = None
    if route_model is not None:
        proposal = await route_model.propose_route(raw, topic)
    threshold = get_settings().app.route_confidence_threshold
    if proposal is not None and proposal.confidence >= threshold:
        signal = "model" if proposal.route is Route.CHAT else "none"
        return Understanding(text=raw, topic=topic, text_slots=slots,
                             signal=signal, confidence=proposal.confidence,
                             candidate_route=proposal.route)
    return Understanding(text=raw, topic=topic, text_slots=slots,
                         signal="none", confidence=0.5,
                         candidate_route=Route.CLARIFY)


def decide(understanding: Understanding, state: TurnState,
           inspector: MissingSlotsPort, catalog: SlotCatalog) -> RouteDecision:
    """决定路线：合并槽位 → 按检测中台口径判缺料 → 定路线与反问句。"""
    topic = understanding.topic
    kept = _kept_for_turn(understanding, state, catalog)

    command: Optional[str] = None
    route = understanding.candidate_route
    confidence = understanding.confidence
    reason = understanding.signal
    missing: tuple[str, ...] = ()
    questions: tuple[str, ...] = ()

    if route is Route.COMMAND:
        command = COMMAND_WORDS[understanding.command_key].value \
            if understanding.command_key in COMMAND_WORDS else None
        if command is None:
            route = Route.CLARIFY
            reason = "未知命令"
            questions = (f"不认识命令 /{understanding.command_key}，"
                         "可用：/规范查、/帮助",)
        else:
            reason = "显式命令"

    if route is Route.BUSINESS:
        merged = kept.merged(understanding.text_slots)
        missing = tuple(inspector.missing_required(
            merged.as_mapping(), catalog.required_for(topic)))
        if missing:
            route = Route.CLARIFY
            reason = "信息不足，先问再办"
            questions = (inspector.ask_for(missing),)

    if route is Route.CLARIFY and not questions:
        merged = kept.merged(understanding.text_slots)
        missing = tuple(inspector.missing_required(
            merged.as_mapping(), catalog.required_for(topic)))
        questions = ("你是想查景观规范条文，还是做方案合规检查？"
                     "说下项目类型我可以更准。",)

    merged_slots = kept.merged(understanding.text_slots)
    if route is Route.COMMAND:
        merged_slots = kept          # 命令只检索，不消费会话槽位

    decision = RouteDecision(
        route=route, confidence=confidence, reason=reason,
        industry=state.industry, intent=understanding.text, topic=topic,
        text_slots=understanding.text_slots, merged_slots=merged_slots,
        missing_slots=missing, clarify_questions=questions,
        understanding_source="model" if understanding.signal == "model" else "rule",
        command=command, command_args=understanding.command_args,
    )
    _check_decision(decision)
    return decision


def _kept_for_turn(understanding: Understanding, state: TurnState,
                   catalog: SlotCatalog) -> SlotState:
    """会话槽位的生命周期（全项目唯一口径）：

    · 换了审查对象（话题变了，或项目类型被明确改写）→ 旧指标槽位作废，只留通用槽位
    · 本轮给了某些槽位 → 与它们有派生关系的历史值作废（关系在目录里声明）
    """
    kept = state.kept_slots
    text = understanding.text_slots
    # 规则一：话题换了，或项目类型被明确改写 → 旧指标槽位作废，只留通用槽位
    old_topic = state.working_memory.topic
    new_topic = understanding.topic
    topic_changed = bool(old_topic) and bool(new_topic) and new_topic != old_topic
    old_type = kept.get("project_type")
    new_type = text.get("project_type")
    type_changed = bool(old_type) and bool(new_type) and new_type != old_type
    if topic_changed or type_changed:
        old_metrics = tuple(name for name in kept.names() if name not in catalog.universal)
        kept = kept.dropping(old_metrics)
    # 规则二：本轮给了某些槽位 → 与它们有派生关系的历史值作废（关系在目录里声明）
    given_names = text.names()
    expired = catalog.stale_after(given_names)
    return kept.dropping(expired)


def _check_decision(decision: RouteDecision) -> None:
    """层间契约校验：形状不对立刻抛，不等线上输出一个 None。"""
    if not 0.0 <= decision.confidence <= 1.0:
        raise ContractError(f"路由置信度越界：{decision.confidence}")
    if decision.route is Route.BUSINESS and not decision.intent.strip():
        raise ContractError("业务路线缺少用户原话")
    if decision.route is Route.CLARIFY and not decision.clarify_questions:
        raise ContractError("反问路线缺少反问句")
    if decision.route is Route.COMMAND and not decision.command:
        raise ContractError("命令路线缺少命令名")


#: 业务路线允许交回的结果：有结论、被拦下、或反问；交回闲聊/帮助视为违约
BUSINESS_KINDS = (TurnKind.RESULT, TurnKind.REJECTED, TurnKind.CLARIFY)


def _check_result(result: TurnResult) -> None:
    """层间契约校验：业务处理器交回的结果必须是业务结果。"""
    if result.kind not in BUSINESS_KINDS:
        raise ContractError(f"业务路线交回了非业务结果：{result.kind.value}")


# ---------------------------------------------------------------- 分发


async def route(text: str, state: Optional[TurnState] = None,
                industry: str = "landscape") -> RouteDecision:
    """只判定路线，不执行（调试与单测用）。缺料口径走检测中台。"""
    from modules.agent.schema import catalog_for
    catalog = catalog_for(industry)
    state = state or TurnState(session_id="default", industry=industry,
                              kept_slots=SlotState(), working_memory=WorkingMemory())
    understanding = await understand(text, state, catalog)
    inspector = _default_inspector()
    return decide(understanding, state, inspector, catalog)


def _default_inspector() -> MissingSlotsPort:
    """取检测中台。装配点未注入时走注册表兜底，保证 CLI 可跑。"""
    from kernel.registry import get_inspector
    ins = get_inspector()
    if ins is None:
        raise RouterError("检测中台未装配")
    return ins


async def dispatch(text: str, state: TurnState,
                   ctx: DispatchContext,
                   facts: Optional[Mapping[str, str]] = None) -> TurnResult:
    """一次分流：PRE_ROUTE → 理解/决策 → POST_ROUTE → 交给对应处理器。

    本函数只读会话态，不写会话库 —— 写回统一在 modules.chat.main.apply_turn。
    """
    catalog = ctx.catalogs.for_industry(state.industry)
    trace_id = new_trace_id()
    event = RouteEvent(text=text)
    await _emit_route(Stage.PRE_ROUTE, state, trace_id, event, ctx.inspector)

    understanding = await understand(text, state, catalog, ctx.route_model)
    if facts:
        # 调用方显式给定的事实算「本轮输入」：换了审查对象也不能把它们丢掉
        understanding = replace(understanding, text_slots=understanding.text_slots.merged(
            SlotState.from_mapping(facts)))
    decision = decide(understanding, state, ctx.inspector, catalog)
    trace.log_route(route=decision.route.value, confidence=decision.confidence,
                    reason=decision.reason, mode=decision.mode,
                    topic=decision.topic, missing=list(decision.missing_slots))
    event = RouteEvent(text=text, route=decision.route.value,
                       confidence=decision.confidence, topic=decision.topic,
                       missing_slots=decision.missing_slots)
    await _emit_route(Stage.POST_ROUTE, state, trace_id, event, ctx.inspector)

    if decision.route is Route.COMMAND:
        result = await _run_command(decision, state, ctx)
    elif decision.route is Route.CHAT:
        reply = "" if ctx.chat_handler is None else await ctx.chat_handler(decision.intent, ctx)
        result = TurnResult(kind=TurnKind.CHAT, draft=reply or "(chat 旁路未注入)")
    elif decision.route is Route.BUSINESS:
        if ctx.business_handler is None:
            raise RouterError("business_handler 未注入")
        result = await ctx.business_handler(decision, state, ctx)
        _check_result(result)
    else:
        # CLARIFY：只反问，不查库
        if ctx.clarify_handler is not None:
            ask = await ctx.clarify_handler(decision, state, ctx)
        else:
            ask = decision.clarify_questions[0]
        result = TurnResult(kind=TurnKind.CLARIFY, ask=ask, slots=decision.merged_slots)

    return TurnResult(**{**result.__dict__, "trace": {
        **dict(result.trace), "route": decision.route.value, "topic": decision.topic,
        "reason": decision.reason, "confidence": decision.confidence,
        "missing": list(decision.missing_slots)}})


async def _run_command(decision: RouteDecision, state: TurnState,
                       ctx: DispatchContext) -> TurnResult:
    if decision.command == Command.HELP.value:
        return TurnResult(kind=TurnKind.HELP,
                          draft="可用命令：/规范查 <问题或条号>、/帮助")
    if ctx.business_handler is None:
        raise RouterError("business_handler 未注入")
    return await ctx.business_handler(decision, state, ctx)


async def _emit_route(stage: Stage, state: TurnState, trace_id: str,
                      event: RouteEvent, inspector: object | None = None) -> None:
    """路由挂点事件：检测层订阅它即可拿到每次分流的证据。"""
    await emit_hook(stage, HookCtx(session_id=state.session_id, trace_id=trace_id,
                                   payload=event.payload()), inspector=inspector)


__all__ = ["Route", "TurnKind", "WorkingMemory", "TurnState", "Understanding",
           "RouteDecision", "RouteProposal", "TurnResult", "RouteEvent",
           "DispatchContext", "MissingSlotsPort", "ToolPort", "ToolResultPort",
           "TextGeneratorPort", "RouteLLMClient", "BusinessResultPort",
           "Command", "COMMAND_WORDS",
           "route", "dispatch", "understand", "decide", "extract_slots",
           "BusinessHandler", "ChatHandler", "ClarifyHandler"]
