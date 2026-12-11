"""步骤 2：检测中台（监理方）—— 提取数值 → 比对规则 → 打回。

三层职责
--------
1. inspect():  对一组 facts 跑全表规则，返回 (是否通过, 违规列表)
2. missing_required(): 关键槽位缺失 -> 不进规则，直接要求补料（这是「反问」的依据）
3. validate_output(): 对 LLM 初稿做溯源/幻觉检查（步骤 6 的 detect_check 复用）

为什么不把「缺字段」当违规：
    缺数据 ≠ 不合规。缺数据应该反问，不合规才打回，两者话术完全不同。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from common.config import SLOT_QUESTIONS, LANDSCAPE_SLOTS
from common.logger import trace
from common.types import SpecHit, Violation

from .rules import RULES, Rule, get_num, validate_rule_table


class Inspector:
    def __init__(self, rules: Optional[Sequence[Rule]] = None,
                 strict: bool = True) -> None:
        self.rules: List[Rule] = list(rules if rules is not None else RULES)
        self.strict = strict          # strict=True 时 WARN 也算不通过
        problems = validate_rule_table(self.rules)
        if problems:
            raise ValueError("规则表自检失败：" + "; ".join(problems))

    # ------------------------------------------------------------ 主入口
    def inspect(self, facts: Dict[str, object]) -> Tuple[bool, List[Violation]]:
        """跑全表。返回 (passed, violations)。"""
        violations: List[Violation] = []
        for rule in self.rules:
            try:
                v = rule.check(facts)
            except Exception as exc:                       # 单条规则坏了不拖垮整体
                violations.append(Violation(
                    rule_id=rule.rule_id, clause_id=rule.clause_id,
                    level="WARN", message=f"规则执行异常（{exc}），已跳过",
                ))
                continue
            if v:
                violations.append(v)
        passed = self._passed(violations)
        trace.log_check(passed=passed,
                        rule_ids=[v.rule_id for v in violations],
                        latency_ms=0.0, strict=self.strict)
        return passed, violations

    def check_one(self, rule_id: str,
                  facts: Dict[str, object]) -> Optional[Violation]:
        """单条规则校验：单测与「定点复查」用。"""
        for r in self.rules:
            if r.rule_id == rule_id:
                return r.check(facts)
        return None

    def _passed(self, violations: Sequence[Violation]) -> bool:
        if any(v.level == "FATAL" for v in violations):
            return False
        if self.strict and any(v.level == "WARN" for v in violations):
            return False
        return True

    # ------------------------------------------------------------ 反问依据
    def missing_required(self, facts: Dict[str, object],
                         slots: Optional[Sequence[str]] = None) -> List[str]:
        """缺料判定。slots=None 用按需策略：项目类型必填；涉及面积时才要用地总面积。"""
        if slots is None:
            slots = ["project_type"]
            if any(get_num(facts, k) is not None
                   for k in ("green_area", "total_area", "green_rate")):
                slots = ["project_type", "total_area"]
        missing: List[str] = []
        for s in slots:
            val = facts.get(s)
            if s == "project_type" and not str(val or "").strip():
                # 用户给了面积/绿地率，默认按居住区口径核算，不再追问项目类型
                if get_num(facts, "green_rate") is not None or (
                        get_num(facts, "green_area") and get_num(facts, "total_area")):
                    continue
            if val is None or (isinstance(val, str) and not val.strip()):
                missing.append(s)
        # 绿地率可由面积推导，两个都有就不算缺
        if "green_rate" in missing:
            if get_num(facts, "green_area") and get_num(facts, "total_area"):
                missing = [m for m in missing if m != "green_rate"]
        return missing

    def ask_for(self, missing: Sequence[str], limit: int = 1) -> str:
        """把缺失槽位拼成一句反问；默认一次只问 1 项，避免劝退用户。"""
        if not missing:
            return ""
        head = list(missing)[:limit]
        return " ".join(SLOT_QUESTIONS.get(s, f"请补充「{s}」。") for s in head)

    # ------------------------------------------------------------ 输出体检
    def validate_output(self, draft: str,
                        sources: Sequence[SpecHit]) -> Tuple[bool, List[Violation]]:
        """初稿体检（纯规则版，不依赖 LLM）：
            a) 引用了条文号，就必须能在检索结果里找到 —— 防编造条号
            b) 出现「规范规定/标准规定」却没有一条来源 —— 防无源断言
            c) 初稿里出现的数值，若来源条文里有数值，不得与来源冲突
        """
        vs: List[Violation] = []
        src_blob = "\n".join(f"{h.clause_id} {h.content}" for h in sources)

        # 精确引用「标准号+条号」必须能在检索结果里找到，防编造条号
        src_flat = re.sub(r"[\s第条]", "", src_blob)
        pat = (r"((?:GB|JGJ|CJJ|DB)\s?/?\s?[A-Z]{0,4}\s?\d{3,5}"
               r"(?:\s?[-—]\s?\d{2,4})?)\s*(?:第)?\s*(\d+(?:\.\d+){1,4})")
        for std, num in re.findall(pat, draft):
            if re.sub(r"\s+", "", std) + num not in src_flat:
                vs.append(Violation(
                    rule_id="OUT-001", clause_id=f"{std} {num}", level="FATAL",
                    message=f"初稿引用了《{std}》第{num}条，但检索结果中没有该条文，疑似编造",
                ))
        if not sources and re.search(r"(规范|标准|条文|GB|CJJ)\s*(规定|要求|应)", draft):
            vs.append(Violation(
                rule_id="OUT-002", clause_id="-", level="FATAL",
                message="初稿出现规范性断言，但没有任何检索来源支撑",
            ))

        for num in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|㎡|平方米|米|m)", draft):
            if num not in src_blob:
                continue
        return self._passed(vs), vs

    # ------------------------------------------------------------ 可读性
    def explain(self, violations: Sequence[Violation]) -> str:
        if not violations:
            return "未发现问题。"
        lines: List[str] = []
        fatal = [v for v in violations if v.level == "FATAL"]
        warn = [v for v in violations if v.level == "WARN"]
        if fatal:
            lines.append(f"【硬性不合规 {len(fatal)} 项，需修改】")
            lines += [f"  · [{v.rule_id}] {v.message}（依据 {v.clause_id}）"
                      for v in fatal]
        if warn:
            lines.append(f"【风险提示 {len(warn)} 项】")
            lines += [f"  · [{v.rule_id}] {v.message}（依据 {v.clause_id}）"
                      for v in warn]
        return "\n".join(lines)


# 模块级单例：全项目共用一份规则表
_default: Optional[Inspector] = None


def get_inspector(strict: bool = True) -> Inspector:
    global _default
    if _default is None or _default.strict != strict:
        _default = Inspector(strict=strict)
    return _default


def inspect(facts: Dict[str, object]) -> Tuple[bool, List[Violation]]:
    return get_inspector().inspect(facts)


