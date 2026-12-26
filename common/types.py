"""公共类型别名与数据契约（零业务依赖，任何层都能 import）。

本模块只放「跨层共用、无业务判断」的结构与纯函数：
    别名      JsonDict / TraceId / SlotMap
    常量      EMPTY_CLAUSE
    纯函数    norm_clause
    数据类    SpecHit / ToolCall / Finding（Violation 已迁至 infra.inspector.contracts）
    槽位契约  SlotKind / SlotSpec / SlotReading / SlotState / TopicSpec / SlotCatalog
              （路由抽槽、会话保存、检测读数共用的唯一形状，见文件后半部分）

Finding 为什么放这里而不是 schema.py：
    schema.py 是 agent 层的状态契约，会 import 本模块（SpecHit）。
    若 Finding 定义在 schema.py，而 norm_clause 在本模块，两层互相引用会成环。
    Finding 是「逐条依据」的纯数据结构，不含业务判定逻辑，放这里不破坏分层；
    限值、目录、槽位话术等业务规则由数据中台业务库（data/business.json）提供。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Iterator, Mapping, Optional, Protocol

# ---- 基础别名 ----
JsonDict = Mapping[str, object]
TraceId = str
SlotMap = Mapping[str, str]

#: Violation 用这个值表示「规则未挂条号」，比对时必须先排除
EMPTY_CLAUSE = "-"


def norm_clause(cid: Optional[str]) -> str:
    """条号归一化：抽出纯数字条号，供限值表与跨对象比对。

    历史口径不统一，此处收口：
        SpecHit.clause_id    实测为纯条号  "2.2.3"
                             注释举例带号  "GB50420-2007 2.2.3"
        Violation.clause_id  空值约定为    "-"  （见 EMPTY_CLAUSE）
    统一规则：空值/占位 → ""；带空格或书名号 → 取末段；再去掉书名号与空白。
    """
    s = (cid or "").strip()
    if not s or s == EMPTY_CLAUSE:
        return ""
    if " " in s or "　" in s:
        s = s.rsplit(None, 1)[-1]
    return s.strip("《》 \u3000").strip()


@dataclass
class SpecHit:
    """一条命中的规范条文（检索层 → 检测层 → 输出层共用的契约）。"""

    clause_id: str          # 条文号；实测为纯条号 "2.2.3"（比对前过 norm_clause）
    title: str              # 条款标题
    content: str            # 条文原文
    source: str             # 来源文件名
    score: float = 0.0      # 归一化相关度 0~1
    page: Optional[int] = None
    kind: str = "vector"    # vector / keyword / hybrid

    def cite(self) -> str:
        """引用格式：对外输出必须能溯源到条号。"""
        return f"《{self.source}》{self.clause_id} {self.title}".strip()


@dataclass
class ToolCall:
    """工具调用记录，用于 trace 与评测。"""

    tool: str
    args: JsonDict = field(default_factory=dict)
    ok: bool = True
    error: Optional[str] = None
    latency_ms: float = 0.0


@dataclass
class Finding:
    """一条结构化审查结论（BusinessResult.finding_details 的元素类型）。

    与 Violation 的分工，别混用：
        Violation      检测中台开出的「问题」（FATAL/WARN），合规时为空
        Finding        面向用户的「逐条依据」，PASS/FAIL/WARN/INFO 全覆盖

    findings(List[str]) 是历史口径（既有测试按子串断言，保持 List[str] 不动），
    finding_details    是本结构的列表，供下游审查表 / 二次加工消费。
    两者同源：to_line() 保证同一条依据的字符串形态与结构形态不打架。
    """

    clause_id: str
    title: str = ""
    source: str = ""
    level: str = "INFO"                       # PASS / FAIL / WARN / INFO
    message: str = ""
    content: str = ""
    computed: Optional[Mapping[str, object]] = None
    limit: Optional[str] = None
    rule_id: Optional[str] = None

    def to_dict(self) -> JsonDict:
        return {
            "clause_id": self.clause_id,
            "title": self.title,
            "source": self.source,
            "level": self.level,
            "message": self.message,
            "content": self.content,
            "computed": dict(self.computed) if self.computed else None,
            "limit": self.limit,
            "rule_id": self.rule_id,
        }

    def to_line(self) -> str:
        """转成 findings 那套字符串口径，保证两字段同源。"""
        head = f"[{self.rule_id}]" if self.rule_id else f"[{self.level}]"
        return f"{head} {self.clause_id} {self.message}".strip()




# ---------------------------------------------------------------- 检测结果的结构化视图（层间契约）
# 执行核只认「长什么样」，不 import 检测中台实现；Infra/inspector 的 Violation / RuleOutcome
# 结构上满足这两个 Protocol，端口与模块间解耦。
class ViolationPort(Protocol):
    rule_id: str
    clause_id: str
    level: str
    message: str
    actual: float | None
    expected: str | None
    basis: str
    policy_version: str


class RuleOutcomePort(Protocol):
    rule_id: str
    clause_id: str
    title: str
    level: str
    status: str
    actual: float | None
    expected: float | None
    unit: str
    message: str
    display: str
    basis: str


__all__ = [
    "JsonDict", "TraceId", "SlotMap",
    "EMPTY_CLAUSE", "norm_clause",
    "SpecHit", "ToolCall", "Finding", "ViolationPort", "RuleOutcomePort",
    "CalculationSpec", "RegisteredCalculation",
]

# ---------------------------------------------------------------- 槽位契约：路由抽槽、会话保存、检测读数共用的唯一形状
# 槽位契约：路由层抽槽、会话库保存、检测层读数共用的唯一形状。
#
# 为什么要这个文件（架构图「层间契约点」的落地）：
#     原先槽位是各处手写的 dict —— 路由抽一份、会话存一份、规则表读一份，
#     谁多塞一个 key 下游就被带偏。这里把「槽位长什么样」定死成类型，
#     任何一层要传槽位，只能传 SlotState / SlotReading。
#
# 三条口径（改之前先读完）：
#     1. SlotState 是不可变值对象：合并只产生新对象，原地不改。
#     2. 同名槽位「本轮值覆盖历史值」；本轮没提到的保留历史值。
#     3. 槽位只存「用户已明示或已确认」的值；原话、话题、摘要属于
#        WorkingMemory（见 core.router），不进 SlotState。
#
# 依赖方向：本模块只依赖标准库，任何层都能 import。

class SlotKind(str, Enum):
    """槽位取值类型，决定文本归一方式。"""

    TEXT = "text"          # 项目类型等枚举文本
    NUMBER = "number"      # 面积、宽度、高度、数量
    PERCENT = "percent"    # 百分比（允许 1:10 比值写法，归一见 core.router._normalize）
    BOOLEAN = "boolean"     # 是/否


class SlotSource(str, Enum):
    """槽位来源：规则抽取 / 模型提议 / 调用方显式给定。

    检测层规则只认「已确认」值；模型提议必须过类型与范围校验才转正。
    """

    RULE = "rule"
    LLM = "llm"
    USER_FACT = "user_fact"


@dataclass(frozen=True)
class SlotPattern:
    """一条抽取正则。priority 决定跨槽位的匹配先后（数字小的先认领）。

    必须含命名组 value；一条正则只产一个值。
    """

    pattern: str
    priority: int = 100


@dataclass(frozen=True)
class CalculationSpec:
    """一个工具登记的计算能力：算哪个指标、用哪个运算、吃哪些输入槽位。"""

    metric: str
    op: str
    inputs: tuple[str, ...]
    arg_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class RegisteredCalculation:
    """注册表汇总后的可执行计算能力（带工具名）。"""

    tool: str
    metric: str
    op: str
    inputs: tuple[str, ...]
    arg_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class SlotSpec:
    """一个槽位的定义：叫什么、什么类型、怎么问、怎么抽。"""

    name: str
    label: str
    kind: SlotKind
    unit: str = ""
    question: str = ""
    patterns: tuple[SlotPattern, ...] = ()
    topics: tuple[str, ...] = ()
    required: bool = False


@dataclass(frozen=True)
class SlotReading:
    """一次槽位取值：值 + 来源。值统一存字符串，读数时再按类型转。"""

    name: str
    value: str
    source: SlotSource = SlotSource.RULE


@dataclass(frozen=True)
class SlotState:
    """一组已确认槽位（不可变）。"""

    readings: tuple[SlotReading, ...] = ()

    # ---- 读
    def value_of(self, name: str) -> Optional[str]:
        for r in self.readings:
            if r.name == name:
                return r.value
        return None

    def get(self, name: str, default: Optional[str] = None) -> Optional[str]:
        value = self.value_of(name)
        return default if value is None else value

    def names(self) -> tuple[str, ...]:
        return tuple(r.name for r in self.readings)

    def as_mapping(self) -> Mapping[str, str]:
        """给「按 key 读 facts」的规则引擎用。"""
        return {r.name: r.value for r in self.readings}

    # ---- 写（都返回新对象）
    def merged(self, patch: "SlotState") -> "SlotState":
        """本轮值覆盖同名历史值，未提及的保留。"""
        values = {r.name: r.value for r in self.readings}
        sources = {r.name: r.source for r in self.readings}
        for r in patch.readings:
            values[r.name] = r.value
            sources[r.name] = r.source
        return SlotState(readings=tuple(
            SlotReading(name=n, value=v, source=sources[n])
            for n, v in values.items()))

    def dropping(self, names: tuple[str, ...]) -> "SlotState":
        """按名删除（话题切换时丢弃旧话题的指标槽位）。"""
        return SlotState(readings=tuple(
            r for r in self.readings if r.name not in names))

    @classmethod
    def from_mapping(cls, values: Mapping[str, object],
                     source: SlotSource = SlotSource.USER_FACT) -> "SlotState":
        """会话库 / API facts → SlotState。空值一律丢弃。"""
        readings: list[SlotReading] = []
        for name, value in values.items():
            text = str(value).strip()
            if value in (None, "") or not text:
                continue
            readings.append(SlotReading(name=str(name), value=text, source=source))
        return cls(readings=tuple(readings))

    # ---- 兼容「按 key 读」的调用习惯（只读，不提供写入）
    def __getitem__(self, name: str) -> str:
        value = self.value_of(name)
        if value is None:
            raise KeyError(name)
        return value

    def __contains__(self, name: object) -> bool:
        return any(r.name == name for r in self.readings)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self.readings)


@dataclass(frozen=True)
class TopicSpec:
    """一个业务话题。

    keywords      识别用：句子里出现这些词就归到本话题
    slots         归属用：本话题关心的槽位（话题切换时作废的范围）
    search_terms  检索用：改写成检索问题时使用的规范用词（条文里的原词）
    """

    name: str
    keywords: tuple[str, ...]
    slots: tuple[str, ...]
    search_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class SlotCatalog:
    """一个行业的槽位目录：槽位定义 + 话题表。"""

    industry: str
    slots: tuple[SlotSpec, ...]
    topics: tuple[TopicSpec, ...] = ()
    #: 话题切换时仍然保留的通用槽位（项目类型、城市、是否改建）
    universal: tuple[str, ...] = ("project_type", "city", "is_rebuild")
    #: 派生关系：比值由哪些输入算出，如 (green_rate, (green_area, total_area))
    derived: tuple[tuple[str, tuple[str, ...]], ...] = ()
    #: 项目类型词（长词在前，先命中先得）
    project_types: tuple[str, ...] = ()
    #: 行业专有的业务信号词，命中即业务意图；与行业无关的意图词（规范/条文/合规…）在路由里
    business_terms: tuple[str, ...] = ()
    #: 改建信号词，命中即「是否改建 = 是」
    rebuild_terms: tuple[str, ...] = ()
    #: A/B 写法：一个正则 + 两个槽位名，如「绿地率1800/6000」→ 绿地面积、用地面积
    ab_pattern: str = ""
    ab_slots: tuple[str, str] = ()
    #: 认不出话题、也抽不到槽位时的兜底检索词（行业名 + 规范，不写死在代码里）
    default_terms: tuple[str, ...] = ("园林绿化工程", "规范")
    #: 检索能力归属的工具名；换检索实现时只改目录
    retrieval_tool: str = "spec_search"
    #: 未指定项目类型、但已具备可核算条件时的口径说明
    assumption_without_type: str = ""

    def spec_of(self, name: str) -> SlotSpec:
        for s in self.slots:
            if s.name == name:
                return s
        raise KeyError(f"槽位目录未登记：{name}")

    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.slots)

    def topic_of(self, text: str) -> str:
        """按关键词识别话题；命中多个取目录顺序第一个（长词优先由目录保证）。"""
        for t in self.topics:
            if any(k in text for k in t.keywords):
                return t.name
        return ""

    def slots_of_topic(self, topic: str) -> tuple[str, ...]:
        for t in self.topics:
            if t.name == topic:
                return t.slots
        return ()

    def search_terms_of(self, topic: str) -> tuple[str, ...]:
        """话题 → 检索用词。没认出话题时用目录的兜底词。"""
        for t in self.topics:
            if t.name == topic:
                return t.search_terms
        return self.default_terms

    def stale_after(self, given: Iterable[str]) -> tuple[str, ...]:
        """本轮给了这些槽位 → 哪些历史值因此作废。

        只有一条规则：给了派生关系的任一输入（如绿地面积）→ 派生值（绿地率）作废，
        否则旧率会压过新算出来的值。
        反过来给了派生值不作废输入：面积是项目的事实，留着供以后改面积时重算；
        用户给的率由执行核「用户已给就不重算」保住，不靠作废面积。
        """
        names = set(given)
        stale: set[str] = set()
        for derived_name, inputs in self.derived:
            if not names.isdisjoint(inputs):
                stale.add(derived_name)
        expired = sorted(stale - names)
        return tuple(expired)

    def required_for(self, topic: str) -> tuple[str, ...]:
        """本话题的必填槽位 = 通用必填 + 该话题专属必填。

        注意：面积类「按需必填」（给了绿地面积就要总面积）属于规则策略，
        由检测中台 missing_required 判定，不写死在目录里。
        """
        return tuple(s.name for s in self.slots
                     if s.required and (not s.topics or topic in s.topics))


@dataclass(frozen=True)
class SlotCatalogSet:
    """行业 → 槽位目录。换行业只加目录，不改路由代码。"""

    catalogs: tuple[SlotCatalog, ...]

    def for_industry(self, industry: str) -> SlotCatalog:
        for c in self.catalogs:
            if c.industry == industry:
                return c
        raise KeyError(f"未注册行业槽位目录：{industry}")




# ---------------------------------------------------------------- 数据中台契约
# 数据中台的业务限值纯数据、能力报告数据结构；不依赖任何层，供 infra 与 modules 共用。

@dataclass(frozen=True)
class RateLimit:
    """一条可机器判定的限值。"""

    clause_id: str
    threshold: float
    display: str
    rule_id: str
    scope: Optional[tuple[str, ...]] = None
    op: str = ">="
    unit: str = "%"
    metric: str = ""

    def passed(self, value: float) -> bool:
        return value > self.threshold if self.op == ">" else value >= self.threshold


@dataclass(frozen=True)
class LibraryCapability:
    """数据中台某一个库的能力报告。"""

    name: str
    stage: str
    backend: str
    counts: Mapping[str, int]
    facts: Mapping[str, object]
    capabilities: tuple[str, ...]
    guarantees: tuple[str, ...]
    limitations: tuple[str, ...]
    issues: tuple[str, ...]


@dataclass(frozen=True)
class CapabilityReport:
    """数据中台整体能力报告。"""

    generated_at: str
    overall_stage: str
    libraries: tuple[LibraryCapability, ...]
    capabilities: tuple[str, ...]
    issues: tuple[str, ...]
