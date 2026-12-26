"""领域策略包（Policy Pack）加载与规则引擎：检测中台的「法条」数据化。

设计口径
--------
1. 规则是数据，不是代码：默认从 data/policies/<industry>.json 加载；
   换行业、换版本只换策略文件，检测内核不变。
2. 规则支持三类：threshold（数值阈值/分场景表）、range（区间）、hint（无国标依据的提示）。
3. 查表类规则通过 cases / range 选择阈值；缺失场景字段时标 missing，不硬判。
4. 无国标依据的规则降为 INFO 提示，不参与 passed/failed 硬判定。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .contracts import PolicyPack, RuleOutcome

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "policies" / "landscape.json"

OPS = (">=", ">", "<=", "<", "==")
_LEVELS = ("FATAL", "WARN", "INFO")
_KINDS = ("threshold", "range", "hint")
_BOOL_TRUE = ("是", "true", "1", "yes", "旧区改建", "改建", "改造", "更新")
_BOOL_FALSE = ("否", "false", "0", "no", "新建", "")

#: 条件的内部表示：((字段名, (候选值, ...)), ...)
Conditions = tuple[tuple[str, tuple[str, ...]], ...]


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(round(value, 2))


def read_number(facts: Mapping[str, object], key: str) -> float | None:
    """读取数值：0 是合法值；支持 '35%' / '35％' / '1.5m'。缺失返回 None。"""
    if key not in facts:
        return None
    value = facts[key]
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("％", "%")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if match is None:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def compare(actual: float, op: str, expected: float) -> bool:
    """返回 True 表示「满足要求」。"""
    if op == ">=":
        return actual >= expected
    if op == ">":
        return actual > expected
    if op == "<=":
        return actual <= expected
    if op == "<":
        return actual < expected
    if op == "==":
        return abs(actual - expected) < 1e-9
    raise ValueError(f"未知比较符：{op}")


def op_text(op: str, expected: float) -> str:
    return {
        ">=": f"不低于 {_fmt(expected)}",
        ">": f"应大于 {_fmt(expected)}",
        "<=": f"不高于 {_fmt(expected)}",
        "<": f"应小于 {_fmt(expected)}",
        "==": f"应等于 {_fmt(expected)}",
    }[op]


def _as_conditions(raw: object) -> Conditions:
    """把 JSON 里的 {"field": "a"} 或 {"field": ["a","b"]} 转成不可变条件元组。"""
    if not isinstance(raw, Mapping):
        return ()
    out: list[tuple[str, tuple[str, ...]]] = []
    for key, value in raw.items():
        name = str(key).strip()
        if not name:
            continue
        if isinstance(value, (list, tuple)):
            values = tuple(str(v).strip() for v in value)
        else:
            values = (str(value).strip(),)
        out.append((name, values))
    return tuple(out)


def _actual_text(facts: Mapping[str, object], name: str) -> str:
    value = facts.get(name)
    return "" if value is None else str(value).strip()


def _match_field(actual: str, expected: Sequence[str], field: str = "") -> bool:
    """单个字段的条件匹配：布尔字段支持 是/否 中英文，气候区等代码字段精确匹配。"""
    low = actual.lower()
    if not actual:
        return any(v.lower() in _BOOL_FALSE for v in expected)
    exact = field in ("climate_zone", "life_circle", "road_condition", "is_rebuild")
    for value in expected:
        low_value = value.lower()
        if low_value in ("是", "true", "1", "yes"):
            if low in _BOOL_TRUE:
                return True
        elif low_value in ("否", "false", "0", "no"):
            if low in _BOOL_FALSE:
                return True
        elif value and (value == actual or (not exact and value in actual)):
            return True
    return False


def _match_conditions(conditions: Conditions, facts: Mapping[str, object]) -> bool:
    for name, expected in conditions:
        if not _match_field(_actual_text(facts, name), expected, name):
            return False
    return True


@dataclass(frozen=True)
class Case:
    """分场景阈值：when 条件全满足 + range 可选数值区间。"""

    when: Conditions = ()
    range_field: str = ""
    range_gt: float | None = None
    range_gte: float | None = None
    range_lt: float | None = None
    range_lte: float | None = None
    value: float | None = None
    display: str = ""
    note: str = ""

    def matches(self, facts: Mapping[str, object]) -> bool:
        if not _match_conditions(self.when, facts):
            return False
        if not self.range_field:
            return True
        actual = read_number(facts, self.range_field)
        if actual is None:
            return False
        if self.range_gt is not None and not actual > self.range_gt:
            return False
        if self.range_gte is not None and not actual >= self.range_gte:
            return False
        if self.range_lt is not None and not actual < self.range_lt:
            return False
        if self.range_lte is not None and not actual <= self.range_lte:
            return False
        return True


def _parse_cases(raw: object) -> tuple[Case, ...]:
    cases: list[Case] = []
    if not isinstance(raw, list):
        return ()
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        rng = item.get("range")
        if not isinstance(rng, Mapping):
            rng = {}

        def _opt_float(mapping: Mapping[str, object], key: str) -> float | None:
            value = mapping.get(key)
            if value is None or isinstance(value, bool):
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        cases.append(Case(
            when=_as_conditions(item.get("when")),
            range_field=str(rng.get("field") or ""),
            range_gt=_opt_float(rng, "gt"),
            range_gte=_opt_float(rng, "gte"),
            range_lt=_opt_float(rng, "lt"),
            range_lte=_opt_float(rng, "lte"),
            value=_opt_float(item, "value"),
            display=str(item.get("display") or ""),
            note=str(item.get("note") or ""),
        ))
    return tuple(cases)


@dataclass(frozen=True)
class Derivation:
    """指标派生定义：inputs[0] / inputs[1] * scale，由策略文件声明。"""

    inputs: tuple[str, str]
    scale: float = 100.0


@dataclass(frozen=True)
class Rule:
    """一条策略规则；只做纯判定，不读库、不写审计。"""

    rule_id: str
    clause_id: str
    title: str
    level: str
    metric: str
    kind: str = "threshold"
    op: str = ">="
    value: float | None = None
    unit: str = ""
    when: Conditions = ()
    when_not: Conditions = ()
    cases: tuple[Case, ...] = ()
    scale_when: Conditions = ()
    scale: float = 1.0
    default_value: float | None = None
    default_display: str = ""
    default_note: str = ""
    display: str = ""
    note: str = ""
    basis: str = ""
    source: str = ""
    derivation: Derivation | None = None

    def applies(self, facts: Mapping[str, object]) -> bool:
        if self.when and not _match_conditions(self.when, facts):
            return False
        if self.when_not and _match_conditions(self.when_not, facts):
            return False
        return True

    def metric_value(self, facts: Mapping[str, object]) -> float | None:
        """优先读直接指标；缺失时按策略文件声明的派生关系计算。"""
        direct = read_number(facts, self.metric)
        if direct is not None:
            return direct
        derivation = self.derivation
        if derivation is None:
            return None
        numerator = read_number(facts, derivation.inputs[0])
        denominator = read_number(facts, derivation.inputs[1])
        if numerator is None or denominator is None or denominator == 0:
            return None
        return round(numerator / denominator * derivation.scale, 2)

    def _resolve_expected(self, facts: Mapping[str, object]) -> tuple[float | None, str, str]:
        """返回 (阈值, 展示文案, 说明)。分场景表优先，其次默认阈值。"""
        for case in self.cases:
            if case.matches(facts):
                return self._resolved(case.value, case.display, case.note, facts)
        if self.default_value is not None:
            return self._resolved(self.default_value, self.default_display,
                                  self.default_note, facts)
        return self._resolved(self.value, self.display or self.default_display, self.note, facts)

    def _resolved(self, value: float | None, display: str, note: str,
                  facts: Mapping[str, object]) -> tuple[float | None, str, str]:
        if value is None:
            return None, "", note
        expected = float(value)
        if self.scale_when and _match_conditions(self.scale_when, facts):
            expected = round(expected * self.scale, 2)
        if not display:
            display = f"{op_text(self.op, expected)}{self.unit}"
        return expected, display, note

    def evaluate(self, facts: Mapping[str, object]) -> RuleOutcome:
        if not self.applies(facts):
            return RuleOutcome(rule_id=self.rule_id, clause_id=self.clause_id,
                               title=self.title, level=self.level, status="skip")
        actual = self.metric_value(facts)
        if self.kind == "hint":
            if actual is None:
                return RuleOutcome(rule_id=self.rule_id, clause_id=self.clause_id,
                                   title=self.title, level="INFO", status="missing")
            message = f"{self.title}：当前 {self.metric}={_fmt(actual)}{self.unit}，暂无入库国标依据，仅作提示（待核定）。"
            return RuleOutcome(rule_id=self.rule_id, clause_id=self.clause_id,
                               title=self.title, level="INFO", status="hint",
                               actual=actual, unit=self.unit, message=message,
                               basis=self.basis or self.source)
        expected, display, note = self._resolve_expected(facts)
        if actual is None or expected is None:
            return RuleOutcome(rule_id=self.rule_id, clause_id=self.clause_id,
                               title=self.title, level=self.level, status="missing",
                               actual=actual, expected=expected, unit=self.unit,
                               display=display, basis=self.basis or self.source)
        ok = compare(actual, self.op, expected)
        suffix = f"（{note}）" if note else ""
        if ok:
            message = f"{self.title}：当前 {self.metric}={_fmt(actual)}{self.unit}，满足规范要求（{display}）。"
            status = "pass"
        else:
            message = f"{self.title}：当前 {self.metric}={_fmt(actual)}{self.unit}，规范要求{display}。{suffix}"
            status = "violation"
        return RuleOutcome(
            rule_id=self.rule_id, clause_id=self.clause_id, title=self.title,
            level=self.level, status=status, actual=actual, expected=expected,
            unit=self.unit, message=message, display=display,
            basis=self.basis or self.source,
        )


def _parse_rule(raw: Mapping[str, object],
                derivations: Mapping[str, Derivation] | None = None) -> Rule:
    def _opt_float(key: str) -> float | None:
        value = raw.get(key)
        if value is None or isinstance(value, bool):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    scale = raw.get("scale")
    try:
        scale_value = float(scale) if scale is not None else 1.0
    except (TypeError, ValueError):
        scale_value = 1.0
    metric = str(raw.get("metric") or "")
    return Rule(
        rule_id=str(raw.get("rule_id") or ""),
        clause_id=str(raw.get("clause_id") or ""),
        title=str(raw.get("title") or ""),
        level=str(raw.get("level") or "FATAL").upper(),
        metric=metric,
        kind=str(raw.get("kind") or "threshold"),
        op=str(raw.get("op") or ">="),
        value=_opt_float("value"),
        unit=str(raw.get("unit") or ""),
        when=_as_conditions(raw.get("when")),
        when_not=_as_conditions(raw.get("when_not")),
        cases=_parse_cases(raw.get("cases")),
        scale_when=_as_conditions(raw.get("scale_when")),
        scale=scale_value,
        default_value=_opt_float("default_value"),
        default_display=str(raw.get("default_display") or ""),
        default_note=str(raw.get("default_note") or ""),
        display=str(raw.get("display") or ""),
        note=str(raw.get("note") or ""),
        basis=str(raw.get("basis") or ""),
        source=str(raw.get("source") or ""),
        derivation=(derivations or {}).get(metric),
    )


def _parse_derivations(raw: object) -> dict[str, Derivation]:
    """解析策略文件顶部 derivations；格式错误在装配期直接报错。"""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("策略文件 derivations 必须是对象")
    out: dict[str, Derivation] = {}
    for metric, item in raw.items():
        name = str(metric).strip()
        if not name:
            raise ValueError("策略 derivations 存在空指标名")
        if not isinstance(item, Mapping):
            raise ValueError(f"策略 derivations.{name} 必须是对象")
        raw_inputs = item.get("inputs")
        if not isinstance(raw_inputs, (list, tuple)) or len(raw_inputs) != 2:
            raise ValueError(f"策略 derivations.{name}.inputs 必须是两个字段名")
        numerator = str(raw_inputs[0]).strip()
        denominator = str(raw_inputs[1]).strip()
        if not numerator or not denominator:
            raise ValueError(f"策略 derivations.{name}.inputs 不能为空")
        raw_scale = item.get("scale", 100.0)
        if isinstance(raw_scale, bool):
            raise ValueError(f"策略 derivations.{name}.scale 必须是数字")
        try:
            scale = float(raw_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"策略 derivations.{name}.scale 必须是数字") from exc
        if scale <= 0:
            raise ValueError(f"策略 derivations.{name}.scale 必须大于 0")
        out[name] = Derivation(inputs=(numerator, denominator), scale=scale)
    return out


def load_policy(path: object = None) -> PolicyPack:
    """读取并校验策略文件；校验失败在装配期直接抛出，不让坏策略上线。"""
    policy_path = Path(str(path)) if path is not None else DEFAULT_POLICY_PATH
    raw_bytes = policy_path.read_bytes()
    checksum = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"策略文件加载失败：{policy_path}：{exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError("策略文件顶层必须是对象")
    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError("策略文件必须包含非空 rules 列表")
    derivations = _parse_derivations(data.get("derivations"))
    rules: list[Rule] = []
    for item in raw_rules:
        if not isinstance(item, Mapping):
            raise ValueError("策略 rules 每一项必须是对象")
        rules.append(_parse_rule(item, derivations))
    used_metrics = {rule.metric for rule in rules}
    unknown_derivations = sorted(set(derivations) - used_metrics)
    if unknown_derivations:
        raise ValueError("策略 derivations 引用了未出现在 rules 的指标：" + ", ".join(unknown_derivations))
    pack = PolicyPack(
        industry=str(data.get("industry") or ""),
        version=str(data.get("version") or ""),
        checksum=checksum,
        source=policy_path.name,
        rules=tuple(rules),
    )
    problems = validate_rule_table(rules)
    if not pack.industry or not pack.version:
        problems.append("策略包缺 industry 或 version")
    if problems:
        raise ValueError("规则表自检失败：" + "; ".join(problems))
    return pack


def validate_rule_table(rules: Sequence[Rule] | None = None) -> list[str]:
    """规则表自检：启动即发现重复/非法枚举/空条号，而不是等线上炸。"""
    target = list(rules) if rules is not None else list(RULES)
    problems: list[str] = []
    seen: set[str] = set()
    for rule in target:
        if not rule.rule_id:
            problems.append("存在空 rule_id")
            continue
        if rule.rule_id in seen:
            problems.append(f"rule_id 重复：{rule.rule_id}")
        seen.add(rule.rule_id)
        if rule.level not in _LEVELS:
            problems.append(f"{rule.rule_id} level 非法：{rule.level}")
        if rule.kind not in _KINDS:
            problems.append(f"{rule.rule_id} kind 非法：{rule.kind}")
        if not rule.clause_id:
            problems.append(f"{rule.rule_id} 缺 clause_id")
        if not rule.metric:
            problems.append(f"{rule.rule_id} 缺 metric")
        if rule.kind != "hint" and rule.op not in OPS:
            problems.append(f"{rule.rule_id} op 非法：{rule.op}")
        if (rule.kind != "hint" and rule.value is None and rule.default_value is None
                and not rule.cases):
            problems.append(f"{rule.rule_id} 没有任何阈值来源")
        if rule.derivation is not None:
            first, second = rule.derivation.inputs
            if not first or not second:
                problems.append(f"{rule.rule_id} 派生指标 inputs 不能为空")
            if rule.derivation.scale <= 0:
                problems.append(f"{rule.rule_id} 派生指标 scale 必须大于 0")
    return problems


def get_rules(level: str | None = None) -> list[Rule]:
    if level:
        return [r for r in RULES if r.level == level.upper()]
    return list(RULES)


def get_num(facts: Mapping[str, object], *keys: str) -> float | None:
    """兼容旧调用：按优先级读第一个存在的数值。"""
    for key in keys:
        value = read_number(facts, key)
        if value is not None:
            return value
    return None


DEFAULT_PACK = load_policy()
RULES: tuple[Rule, ...] = tuple(DEFAULT_PACK.rules)

__all__ = [
    "DEFAULT_POLICY_PATH", "DEFAULT_PACK", "RULES", "Rule", "Case", "Derivation",
    "load_policy", "validate_rule_table", "get_rules",
    "read_number", "get_num", "compare", "op_text",
]