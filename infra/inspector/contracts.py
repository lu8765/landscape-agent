"""检测中台纯契约：不依赖项目其它层，可被其它 Agent 项目直接复用。

只放数据结构与序列化，不做 IO、不读配置、不 import common/kernel/modules。
调用方（执行核、路由层、API）只依赖这里的 Violation / CheckResult。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from .rules import Rule


@dataclass(frozen=True)
class Violation:
    """检测中台开出的一条问题。level 允许 FATAL / WARN / INFO。"""

    rule_id: str
    clause_id: str = "-"
    level: str = "FATAL"
    message: str = ""
    actual: float | None = None
    expected: str | None = None
    basis: str = ""
    policy_version: str = ""

    def to_dict(self) -> Mapping[str, object]:
        return {
            "rule_id": self.rule_id,
            "clause_id": self.clause_id,
            "level": self.level,
            "message": self.message,
            "actual": self.actual,
            "expected": self.expected,
            "basis": self.basis,
            "policy_version": self.policy_version,
        }


@dataclass(frozen=True)
class RuleOutcome:
    """单条规则的判定结果（含 pass / missing / skip / hint，便于生成逐条依据）。"""

    rule_id: str
    clause_id: str
    title: str
    level: str
    status: str                     # pass / violation / hint / missing / skip / error
    actual: float | None = None
    expected: float | None = None
    unit: str = ""
    message: str = ""
    display: str = ""
    basis: str = ""

    @property
    def judged(self) -> bool:
        return self.status in ("pass", "violation", "hint")


@dataclass(frozen=True)
class CheckResult:
    """一次检测的完整结果：调用方只用它，不摸检测内部状态。"""

    passed: bool
    violations: tuple[Violation, ...] = ()
    outcomes: tuple[RuleOutcome, ...] = ()
    checks_run: int = 0
    policy_version: str = ""
    policy_checksum: str = ""
    latency_ms: float = 0.0
    skipped: tuple[str, ...] = ()

    def to_dict(self) -> Mapping[str, object]:
        return {
            "passed": self.passed,
            "violations": [v.to_dict() for v in self.violations],
            "outcomes": [
                {
                    "rule_id": o.rule_id, "clause_id": o.clause_id,
                    "title": o.title, "level": o.level, "status": o.status,
                    "actual": o.actual, "expected": o.expected,
                    "unit": o.unit, "message": o.message,
                    "display": o.display, "basis": o.basis,
                }
                for o in self.outcomes
            ],
            "checks_run": self.checks_run,
            "policy_version": self.policy_version,
            "policy_checksum": self.policy_checksum,
            "latency_ms": self.latency_ms,
            "skipped": list(self.skipped),
        }


@dataclass(frozen=True)
class PolicyPack:
    """一份已加载的策略包（领域策略数据，不写死在代码里）。"""

    industry: str
    version: str
    checksum: str
    source: str
    rules: tuple["Rule", ...] = field(default_factory=tuple)


__all__ = ["Violation", "RuleOutcome", "CheckResult", "PolicyPack"]