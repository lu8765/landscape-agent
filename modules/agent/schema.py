"""业务域数据结构：状态图、工具、检测三方共用的契约。

dataclass 而非 dict 的理由：
    字段一旦定了就不能靠猜，拼错 key 在测试阶段就炸，
    而不是等线上输出一个 None 让用户看不懂。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.types import Finding, SpecHit, Violation

#: 可机器判定的限值条文：clause_id(纯条号) -> (数值下限, 展示用限值文本, 违规规则号)
#: 只登记「不应低于 / 应大于」类可数值比较的强条；「不宜 / 宜」类推荐性条文不进表，走 INFO。
#: 条号比对前须过 norm_clause()（common.types），兼容带规范号的写法。
#: 口径依据 GB 55014-2021《园林绿化工程项目规范》（2022-01-01 实施，强制性工程建设规范）。
_RATE_LIMITS: Dict[str, tuple] = {
    # 居住区绿地率：条文库 2.2.3 原文有「新建居住区绿地率不应低于30%」
    "2.2.3": (30.0, "不应低于30%", "LR-001"),
    # 综合公园绿化用地：同条原文「绿化用地面积应大于陆地面积65%」，仅公园类适用（见 LIMIT_SCOPE）
    # 人均公园绿地 / 道路绿地率：GB 55014 正文未给数值（8.0.2 仅「符合现行有关标准」），
    # 由规则表 LR-003/LR-004 按其他现行标准判定，不挂 GB 55014 限值。
}

#: 已废止依据来源：命中的条文只作参考（INFO），不出 PASS/FAIL 判定。
#: GB 55014-2021 实施后，GB 50420-2007 等相关强制性条文同时废止。
DEPRECATED_SOURCES: tuple = ("GB50420-2007", "GB 50420-2007")

#: 限值条文的适用项目类型与量纲：clause_id -> (适用类型集合, 量纲)
#: 用途：避免拿「综合公园绿化占比65%」卡居住区项目，或拿道路指标卡居住区。
#: 量纲非 "%" 的（如 ㎡/人）不与绿地率混比，走 INFO 提示补充资料。
LIMIT_SCOPE: Dict[str, tuple] = {
    "2.2.3": ({"居住区", "住宅", "小区", "商业办公", "商业"}, "%"),
    "2.1.4(+2.1.5)": ({"居住区", "住宅", "小区"}, "㎡/人"),
    "2.2.3": ({"公园", "综合公园", "公园用地"}, "%"),
    "8.0.2": ({"道路绿地", "道路"}, "%"),
}


def scope_ok(clause_id: str, project_type: str) -> bool:
    """条文是否适用于该项目类型。未登记适用类型的条文一律放行。"""
    scope = LIMIT_SCOPE.get(str(clause_id or "").strip())
    if not scope or not scope[0]:
        return True
    pt = str(project_type or "").strip()
    return any(t in pt or pt in t for t in scope[0])


def limit_unit(clause_id: str) -> str:
    """条文的量纲；未登记返回空串。"""
    scope = LIMIT_SCOPE.get(str(clause_id or "").strip())
    return scope[1] if scope else ""


def is_deprecated(source: str) -> bool:
    """判断条文来源是否为已废止标准。"""
    s = str(source or "")
    return any(d in s for d in DEPRECATED_SOURCES)


@dataclass
class RetrievalPlan:
    """检索计划：一次合规检查要问库里的哪几个问题。"""

    queries: List[str] = field(default_factory=list)
    top_k: int = 5
    where: Dict[str, str] = field(default_factory=dict)


@dataclass
class CheckResult:
    """检测中台结论。"""

    passed: bool = True
    violations: List[Violation] = field(default_factory=list)
    fatal_count: int = 0
    warn_count: int = 0

    def rule_violations(self) -> List[Violation]:
        """输入侧规则问题（排除输出溯源类 OUT-*），用于打回说明。"""
        return [v for v in self.violations if not v.rule_id.startswith("OUT-")]

    def explain(self) -> str:
        if self.passed:
            return "未发现硬性不合规项。"
        lines: List[str] = []
        for v in self.violations:
            tag = "硬性不合规" if v.level == "FATAL" else "风险提示"
            lines.append(f"[{tag}·{v.rule_id}] {v.message}（依据 {v.clause_id}）")
        return "\n".join(lines)


@dataclass
class AgentState:
    """执行核的状态（步骤 6 直接作为 LangGraph 的 state）。"""

    session_id: str = ""
    # 用户输入
    query: str = ""
    # 已确认槽位
    slots: Dict[str, str] = field(default_factory=dict)
    # 缺失槽位（触发反问）
    missing: List[str] = field(default_factory=list)
    # 工具产物
    computed: Dict[str, Any] = field(default_factory=dict)   # calculator 结果
    hits: List[SpecHit] = field(default_factory=list)        # 检索命中
    raw_hits: List[Dict[str, Any]] = field(default_factory=list)  # 检索原始 dict（LLM 事实源）
    # 检测
    check: Optional[CheckResult] = None
    # 控制
    retry: int = 0
    max_retry: int = 1
    clarify_round: int = 0
    # 输出
    answer: str = ""
    step_trace: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id, "query": self.query,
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
    sources: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    slots: Dict[str, str] = field(default_factory=dict)
    new_slots: Dict[str, str] = field(default_factory=dict)
    #: 字符串口径的逐条依据。历史口径，既有测试按子串断言，保持 List[str] 不动。
    findings: List[str] = field(default_factory=list)
    #: 结构化逐条依据（PASS/FAIL/WARN/INFO 全覆盖），合规场景也非空。
    #: 与 findings 同源：_build_findings 同时产出两者。
    finding_details: List[Finding] = field(default_factory=list)
    violations: List[Dict[str, Any]] = field(default_factory=list)
    raw_hits: List[Dict[str, Any]] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_final(self) -> bool:
        return self.type in ("RESULT", "REJECTED")

    def to_dict(self) -> Dict[str, Any]:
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
