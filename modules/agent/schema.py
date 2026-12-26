"""业务域数据结构：状态图、工具、检测三方共用的契约；
槽位/话题目录只保留查询入口，业务数据统一从业务库端口读取。

dataclass 而非 dict 的理由：
    字段一旦定了就不能靠猜，拼错 key 在测试阶段就炸，
    而不是等线上输出一个 None 让用户看不懂。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, MutableMapping, Optional

from common.types import (Finding, RuleOutcomePort, SlotCatalog, SlotCatalogSet,
                          SpecHit, ViolationPort)

@dataclass
class RetrievalPlan:
    """检索计划：一次合规检查要问库里的哪几个问题。"""

    queries: list[str] = field(default_factory=list)
    top_k: int = 5
    where: MutableMapping[str, str] = field(default_factory=dict)


@dataclass
class CheckResult:
    """检测中台结论。"""

    passed: bool = True
    violations: list[ViolationPort] = field(default_factory=list)
    fatal_count: int = 0
    warn_count: int = 0
    outcomes: list[RuleOutcomePort] = field(default_factory=list)
    policy_version: str = ""

    def rule_violations(self) -> list[ViolationPort]:
        """输入侧规则问题（排除输出溯源类 OUT-*），用于打回说明。"""
        return [v for v in self.violations if not v.rule_id.startswith("OUT-")]

    def output_violations(self) -> list[ViolationPort]:
        """输出侧溯源体检问题（OUT-*），只用于重试反馈与留痕。"""
        return [v for v in self.violations if v.rule_id.startswith("OUT-")]

    def explain(self) -> str:
        """给用户看的合规意见：只解释输入侧规则。

        OUT-* 是对「初稿」的溯源体检结论，只进留痕、不回显——
        它的 message 本身带着疑似伪造的条号，回显等于把假条号再说一遍。
        """
        rules = self.rule_violations()
        if not rules:
            return "未发现硬性不合规项。"
        lines: list[str] = []
        for v in rules:
            if v.level == "FATAL":
                tag = "硬性不合规"
            elif v.level == "WARN":
                tag = "风险提示"
            else:
                tag = "提示"
            basis = f"（依据 {v.clause_id}）" if v.clause_id and v.clause_id != "-" else ""
            lines.append(f"[{tag}·{v.rule_id}] {v.message}{basis}")
        return "\n".join(lines)


@dataclass
class AgentState:
    """执行核的状态（步骤 6 直接作为 LangGraph 的 state）。"""

    session_id: str = ""
    # 用户输入
    query: str = ""
    # 当前话题（由路由层识别，检索改写按它选规范用词）
    topic: str = ""
    # 行业（决定用哪套槽位目录做检索改写）
    industry: str = "landscape"
    # 真正送进数据中台的检索词（改写后），留痕用
    query_used: str = ""
    # 第一次检索为空时的弱化重试词，留痕用
    query_used_weak: str = ""
    # 检索状态：hit / weak（两次都没查到可引用条文）
    retrieval_status: str = ""
    # 改写时做的假设（如未指定项目类型按默认口径核算），答复要如实说明
    assumptions: list[str] = field(default_factory=list)
    # 已确认槽位
    slots: MutableMapping[str, str] = field(default_factory=dict)
    # 缺失槽位（触发反问）
    missing: list[str] = field(default_factory=list)
    # 工具产物
    computed: MutableMapping[str, object] = field(default_factory=dict)   # calculator 结果
    hits: list[SpecHit] = field(default_factory=list)        # 检索命中
    raw_hits: list[Mapping[str, object]] = field(default_factory=list)  # 检索原始 dict（LLM 事实源）
    # 检测
    check: Optional[CheckResult] = None
    # 控制
    retry: int = 0
    max_retry: int = 1
    clarify_round: int = 0
    # 输出
    answer: str = ""
    step_trace: list[str] = field(default_factory=list)

    def to_dict(self) -> Mapping[str, object]:
        return {
            "session_id": self.session_id, "query": self.query,
            "topic": self.topic, "query_used": self.query_used,
            "query_used_weak": self.query_used_weak,
            "retrieval_status": self.retrieval_status,
            "assumptions": list(self.assumptions),
            "slots": dict(self.slots), "missing": list(self.missing),
            "computed": dict(self.computed),
            "hits": [h.__dict__ for h in self.hits],
            "check": ({"passed": self.check.passed,
                       "violations": [v.to_dict() for v in self.check.violations]}
                      if self.check else None),
            "retry": self.retry, "clarify_round": self.clarify_round,
            "answer": self.answer, "step_trace": list(self.step_trace),
        }


@dataclass
class BusinessResult:
    """业务执行结果，路由层只认这一种返回。

    type:
        RESULT        —— 正常答复（带 citations）
        CLARIFY       —— 缺信息，反问（带 ask）
        REJECTED      —— 检测中台两次未过，拒绝输出
        NEED_CONFIRM  —— 有副作用动作，等用户确认
    """

    type: str
    draft: Optional[str] = None
    ask: Optional[str] = None
    sources: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    slots: MutableMapping[str, str] = field(default_factory=dict)
    new_slots: MutableMapping[str, str] = field(default_factory=dict)
    #: 字符串口径的逐条依据。历史口径，既有测试按子串断言，保持 list[str] 不动。
    findings: list[str] = field(default_factory=list)
    #: 结构化逐条依据（PASS/FAIL/WARN/INFO 全覆盖），合规场景也非空。
    #: 与 findings 同源：_build_findings 同时产出两者。
    finding_details: list[Finding] = field(default_factory=list)
    violations: list[Mapping[str, object]] = field(default_factory=list)
    raw_hits: list[Mapping[str, object]] = field(default_factory=list)
    trace: MutableMapping[str, object] = field(default_factory=dict)

    @property
    def is_final(self) -> bool:
        return self.type in ("RESULT", "REJECTED")

    def to_dict(self) -> Mapping[str, object]:
        return {
            "type": self.type, "draft": self.draft, "ask": self.ask,
            "sources": self.sources, "citations": self.citations,
            "slots": self.slots, "new_slots": self.new_slots,
            "findings": self.findings,
            "finding_details": [f.to_dict() for f in self.finding_details],
            "violations": self.violations,
            "raw_hits": self.raw_hits,
            "trace": self.trace,
        }

# ---------------------------------------------------------------- 数据目录入口（数据来自业务库端口）


def _business():
    from kernel.registry import get_business
    business = get_business()
    if business is None:
        raise RuntimeError("业务库未装配")
    return business


def catalog_for(industry: str) -> SlotCatalog:
    """按行业取槽位目录（唯一数据源：注册表当前装配的业务库）。"""
    return _business().catalog_for(industry)


def catalogs() -> SlotCatalogSet:
    return _business().catalogs()


__all__ = ["RetrievalPlan", "CheckResult", "AgentState", "BusinessResult",
           "catalog_for", "catalogs"]
