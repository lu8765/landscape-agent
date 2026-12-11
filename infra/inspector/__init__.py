"""检测中台（监理方）：规则表 + 校验器，纯函数、零 LLM 依赖。

    rules.RULES        20+ 条景观硬性规范规则（每条挂条号）
    validator.Inspector 提取数值 → 比对 → 打回 / 反问

它同时管两件事：
    1. 输入侧：facts 不合规 → 打回，附条号
    2. 输出侧：LLM 初稿引用无法溯源 → 拒绝输出
"""
from .rules import RULES, Rule, get_rules, validate_rule_table
from .validator import Inspector, get_inspector, inspect

__all__ = ["RULES", "Rule", "get_rules", "validate_rule_table",
           "Inspector", "get_inspector", "inspect"]
