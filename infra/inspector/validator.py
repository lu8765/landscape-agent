"""检测中台核心：通用检测内核 + 可注入策略包 / 钩子 / 审计。

职责边界（高内聚）：
    contracts  纯数据结构
    hooks      实例级挂点
    audit      trace/metrics/sink
    rules      策略加载与单条规则判定
    validator  组合以上三者的 Inspector（对外唯一门面）

本文件不 import common / kernel / modules，可整体拷到其它 Agent 项目复用。
"""
from __future__ import annotations

import logging
import re
import time
from typing import Mapping, Sequence

from .audit import AuditPlane
from .contracts import CheckResult, RuleOutcome, Violation
from .hooks import HookBus
from .rules import DEFAULT_POLICY_PATH, Rule, get_num, load_policy, validate_rule_table

_log = logging.getLogger(__name__)


def _norm_num(value: str) -> str:
    """数值归一化：30.0 / 30.00 / 30 → '30'。"""
    try:
        return str(float(value)).rstrip("0").rstrip(".")
    except ValueError:
        return value


def _field(obj: object, name: str, default: str = "") -> str:
    """兼容对象属性与 Mapping 两种来源，不依赖具体 SpecHit 类型。"""
    if isinstance(obj, Mapping):
        value = obj.get(name, default)
        return default if value is None else str(value)
    value = getattr(obj, name, default)
    return default if value is None else str(value)


def _plain_clause(clause_id: str) -> str:
    text = (clause_id or "").strip().strip("《》 ")
    if not text or text == "-":
        return ""
    if " " in text:
        return text.rsplit(None, 1)[-1].strip()
    return text


def _allowed_clauses(sources: Sequence[object]) -> set[str]:
    """允许引用的条号：命中条文自身条号 + 正文里交叉引用的条号。"""
    allow: set[str] = set()
    for source in sources:
        own = _plain_clause(_field(source, "clause_id"))
        if own:
            allow.add(own)
        content = _field(source, "content")
        for ref in re.findall(r"(?<![\d.])(\d{1,2}(?:\.\d{1,2}){1,4})\s*条", content):
            allow.add(_plain_clause(ref))
    return allow


class Inspector:
    """检测中台门面：输入侧规则校验、缺料反问、输出侧溯源体检。"""

    def __init__(self, rules: Sequence[Rule] | None = None,
                 strict: bool = True,
                 slot_questions: Mapping[str, str] | None = None,
                 policy_path: object = None,
                 audit: AuditPlane | None = None,
                 hooks: HookBus | None = None) -> None:
        if rules is not None:
            self.rules = list(rules)
            self.policy_version = "custom"
            self.policy_checksum = ""
            self.policy_source = "custom"
            problems = validate_rule_table(self.rules)
            if problems:
                raise ValueError("规则表自检失败：" + "; ".join(problems))
        else:
            pack = load_policy(policy_path if policy_path is not None else DEFAULT_POLICY_PATH)
            self.rules = list(pack.rules)
            self.policy_version = pack.version
            self.policy_checksum = pack.checksum
            self.policy_source = pack.source
        self.strict = strict
        self.slot_questions: dict[str, str] = dict(slot_questions or {})
        self.hooks = hooks or HookBus()
        self.audit = audit or AuditPlane()
        self._plain_rules: dict[str, str] = {}
        self._index_rules()

    # ------------------------------------------------------------ 主入口

    def check(self, facts: Mapping[str, object], *, session_id: str = "default",
              trace_id: str = "", record: bool = True) -> CheckResult:
        """跑完整策略包，返回 CheckResult（含逐条 outcome 与审计信息）。"""
        started = time.perf_counter()
        outcomes: list[RuleOutcome] = []
        for rule in self.rules:
            try:
                outcome = rule.evaluate(facts)
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
                outcome = RuleOutcome(
                    rule_id=rule.rule_id, clause_id=rule.clause_id,
                    title=rule.title, level="WARN", status="error",
                    message=f"规则执行异常（{exc}），已跳过",
                )
            if outcome.status != "skip":
                outcomes.append(outcome)

        violations: list[Violation] = []
        for outcome in outcomes:
            if outcome.status not in ("violation", "error", "hint"):
                continue
            violations.append(Violation(
                rule_id=outcome.rule_id,
                clause_id=outcome.clause_id or "-",
                level=outcome.level,
                message=outcome.message,
                actual=outcome.actual,
                expected=(outcome.display or
                          (f"{outcome.expected}{outcome.unit}"
                           if outcome.expected is not None else None)),
                basis=outcome.basis,
                policy_version=self.policy_version,
            ))

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        passed = self._passed(violations)
        checks_run = sum(1 for o in outcomes if o.judged)
        skipped = tuple(o.rule_id for o in outcomes if o.status in ("missing", "error"))
        result = CheckResult(
            passed=passed,
            violations=tuple(violations),
            outcomes=tuple(outcomes),
            checks_run=checks_run,
            policy_version=self.policy_version,
            policy_checksum=self.policy_checksum,
            latency_ms=latency_ms,
            skipped=skipped,
        )
        if record:
            self.audit.record_run(result, session_id=session_id, trace_id=trace_id,
                                  facts=facts, policy_source=self.policy_source)
        return result

    def inspect(self, facts: Mapping[str, object], *,
                session_id: str = "default", trace_id: str = "") -> tuple[bool, list[Violation]]:
        """兼容入口：返回 (passed, violations)。"""
        result = self.check(facts, session_id=session_id, trace_id=trace_id)
        return result.passed, list(result.violations)

    def check_one(self, rule_id: str,
                  facts: Mapping[str, object]) -> Violation | None:
        """单条规则校验：单测与定点复查用。"""
        for rule in self.rules:
            if rule.rule_id != rule_id:
                continue
            outcome = rule.evaluate(facts)
            if outcome.status not in ("violation", "error", "hint"):
                return None
            return Violation(
                rule_id=outcome.rule_id, clause_id=outcome.clause_id or "-",
                level=outcome.level, message=outcome.message,
                actual=outcome.actual,
                expected=outcome.display or (
                    f"{outcome.expected}{outcome.unit}" if outcome.expected is not None else None),
                basis=outcome.basis, policy_version=self.policy_version,
            )
        return None

    def _passed(self, violations: Sequence[Violation]) -> bool:
        if any(v.level == "FATAL" for v in violations):
            return False
        if self.strict and any(v.level == "WARN" for v in violations):
            return False
        return True

    # ------------------------------------------------------------ 反问依据

    def missing_required(self, facts: Mapping[str, object],
                         slots: Sequence[str] | None = None) -> list[str]:
        """缺料判定：缺数据 ≠ 不合规。项目类型必填；有绿地面积就要总面积。"""
        want = list(slots) if slots is not None else ["project_type"]
        if ("total_area" not in want
                and get_num(facts, "green_area") is not None
                and get_num(facts, "total_area") is None):
            want.append("total_area")

        missing = [s for s in want if self._blank(facts.get(s))]
        computable = (get_num(facts, "green_area") is not None
                      and get_num(facts, "total_area") is not None)
        if computable or get_num(facts, "green_rate") is not None:
            missing = [m for m in missing if m != "project_type"]
        if computable:
            missing = [m for m in missing if m != "green_rate"]
        if get_num(facts, "green_area") is not None and "total_area" in missing:
            missing.sort(key=lambda m: 0 if m == "total_area" else 1)
        return missing

    @staticmethod
    def _blank(value: object) -> bool:
        return value is None or (isinstance(value, str) and not value.strip())

    def ask_for(self, missing: Sequence[str], limit: int = 1) -> str:
        if not missing:
            return ""
        head = list(missing)[:limit]
        return " ".join(self.slot_questions.get(s, f"请补充「{s}」。") for s in head)

    # ------------------------------------------------------------ 输出体检

    def validate_output(self, draft: str,
                        hits: Sequence[object] | None = None) -> tuple[bool, list[Violation]]:
        """初稿体检：条号/标准号/限值必须能在检索来源中找到，防编造与篡改。"""
        vs: list[Violation] = []
        text = draft or ""
        src = list(hits or ())
        src_text = "\n".join(
            f"{_field(h, 'clause_id')} {_field(h, 'content')} {_field(h, 'source')}"
            for h in src
        )
        src_flat = re.sub(r"[\s《》]", "", src_text)

        allow_clauses = _allowed_clauses(src)
        pat = (r"((?:GB|JGJ|CJJ|DB)\s?/?\s?[A-Z]{0,4}\s?\d{2,5}"
               r"(?:\s?[-—]\s?\d{2,4})?)[》\s]*(?:第)?\s*(\d+(?:\.\d+){1,4})")
        for std, num in re.findall(pat, text):
            if re.sub(r"\s+", "", std) not in src_flat:
                vs.append(Violation(
                    rule_id="OUT-001", clause_id=f"{std} {num}", level="FATAL",
                    message=f"初稿引用了《{std}》，但检索结果中没有该标准，疑似编造",
                ))
            elif _plain_clause(num) not in allow_clauses:
                vs.append(Violation(
                    rule_id="OUT-001", clause_id=f"{std} {num}", level="FATAL",
                    message=f"初稿引用了《{std}》第{num}条，但检索结果中没有该条文，疑似编造",
                ))
        if not src and re.search(r"(规范|标准|条文|GB|CJJ)\s*(规定|要求|应)", text):
            vs.append(Violation(
                rule_id="OUT-002", clause_id="-", level="FATAL",
                message="初稿出现规范性断言，但没有任何检索来源支撑",
            ))
        allow_nums = {_norm_num(n) for n in re.findall(r"\d+(?:\.\d+)?", src_text)}
        for num in re.findall(
                r"(?:不应低于|不宜低于|不得低于|不低于|不应大于|不应超过|不应小于)"
                r"\s*(\d+(?:\.\d+)?)\s*[%％]", text):
            if _norm_num(num) not in allow_nums:
                vs.append(Violation(
                    rule_id="OUT-003", clause_id="-", level="FATAL",
                    message=f"初稿声称规范限值为 {num}%，但检索来源中没有该数值，疑似编造",
                ))
        return self._passed(vs), vs

    # ------------------------------------------------------------ 可观测与辅助

    def explain(self, violations: Sequence[Violation]) -> str:
        if not violations:
            return "未发现问题。"
        lines: list[str] = []
        for level, head in (("FATAL", "【硬性不合规，需修改】"),
                            ("WARN", "【风险提示】"),
                            ("INFO", "【提示（无国标硬性依据）】")):
            group = [v for v in violations if v.level == level]
            if not group:
                continue
            lines.append(head)
            lines += [f"  · [{v.rule_id}] {v.message}（依据 {v.clause_id}）"
                      for v in group]
        return "\n".join(lines)

    def anchor_clause(self, metric: str) -> str:
        """指标对应的锚点条号（供检索补检使用），不参与判定。"""
        return self._plain_rules.get(metric, "")

    def capability(self) -> Mapping[str, object]:
        return {
            "policy_version": self.policy_version,
            "policy_checksum": self.policy_checksum,
            "policy_source": self.policy_source,
            "rules": len(self.rules),
            "strict": self.strict,
            "audit": self.audit.snapshot(),
        }

    def metrics(self) -> Mapping[str, object]:
        return self.audit.metrics.snapshot()

    def close(self) -> None:
        self.audit.close()

    def reload_policy(self, policy_path: object = None) -> None:
        """策略热更新：重新加载策略文件并替换规则表。"""
        pack = load_policy(policy_path if policy_path is not None else DEFAULT_POLICY_PATH)
        self.rules = list(pack.rules)
        self.policy_version = pack.version
        self.policy_checksum = pack.checksum
        self.policy_source = pack.source
        self._index_rules()

    def _index_rules(self) -> None:
        """建立 指标→锚点条号 索引（同一指标取第一条非提示规则）。"""
        self._plain_rules = {}
        for rule in self.rules:
            if rule.metric and rule.kind != "hint" and rule.metric not in self._plain_rules:
                plain = _plain_clause(rule.clause_id)
                if plain:
                    self._plain_rules[rule.metric] = plain


# 兼容旧入口：默认检测器（默认策略 + 无 sink 审计）
_default: Inspector | None = None


def get_inspector(strict: bool = True) -> Inspector:
    global _default
    if _default is None or _default.strict != strict:
        _default = Inspector(strict=strict)
    return _default


def inspect(facts: Mapping[str, object]) -> tuple[bool, list[Violation]]:
    return get_inspector().inspect(facts)


__all__ = ["Inspector", "get_inspector", "inspect"]