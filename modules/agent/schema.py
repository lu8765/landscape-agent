"""业务域数据结构：状态图、工具、检测三方共用的契约。

dataclass 而非 dict 的理由：
    字段一旦定了就不能靠猜，拼错 key 在测试阶段就炸，
    而不是等线上输出一个 None 让用户看不懂。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.types import SpecHit, Violation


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
    findings: List[str] = field(default_factory=list)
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
            "findings": self.findings, "violations": self.violations,
            "raw_hits": self.raw_hits,
            "trace": self.trace,
        }
