"""检测中台：独立、可插拔、高内聚的检测模块。

    contracts  Violation / CheckResult / RuleOutcome / PolicyPack（纯 dataclass）
    hooks      HookBus（实例级挂点，独立于项目其它层）
    audit      AuditPlane（metrics + JSONL / PostgreSQL / LangSmith sink）
    rules      策略包加载、规则自检与单条规则判定
    validator  Inspector：输入侧校验、缺料反问、输出侧溯源

本包只依赖 Python 标准库与已列依赖（psycopg / requests），不 import common / kernel / modules。
"""
from .audit import AuditPlane, JsonlAuditSink, LangSmithSink, PgAuditSink
from .contracts import CheckResult, PolicyPack, RuleOutcome, Violation
from .hooks import HookBus, HookCtx, HookRejected, Stage
from .rules import (DEFAULT_PACK, DEFAULT_POLICY_PATH, RULES, Rule,
                    get_rules, load_policy, validate_rule_table)
from .validator import Inspector, get_inspector, inspect

__all__ = [
    "Violation", "RuleOutcome", "CheckResult", "PolicyPack",
    "HookBus", "HookCtx", "HookRejected", "Stage",
    "AuditPlane", "JsonlAuditSink", "PgAuditSink", "LangSmithSink",
    "Rule", "RULES", "DEFAULT_PACK", "DEFAULT_POLICY_PATH",
    "get_rules", "load_policy", "validate_rule_table",
    "Inspector", "get_inspector", "inspect",
]