"""步骤 2：景观硬性规范规则表（检测中台的「法条」）。

设计要点
--------
1. 每条规则必须挂 clause_id —— 打回时能给条号，不然用户没法改。
2. 规则是纯数据 + 纯函数，零 LLM 依赖，可 100% 单测。
3. FATAL = 硬拦截（不合规就不能出方案）；WARN = 提示（可带风险输出）。
4. 数值比较统一走 compare()，避免浮点和百分比口径不一致。

数据来源：GB 55014-2021《园林绿化工程项目规范》（2022-01-01 实施，强制性工程建设规范，
全部条文严格执行；原 GB 50420-2007 等相关强制性条文同时废止）。
无障碍类指标引 GB 55019-2021。以项目实际适用的地方标准为准，规则表可热更新，不必改代码。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from common.types import Violation

# ---------------------------------------------------------------- 取值辅助


def get_num(facts: Dict[str, object], *keys: str) -> Optional[float]:
    """按优先级从 facts 里取数值；支持 "35%" 这类带百分号的字符串。"""
    for k in keys:
        if k not in facts:
            continue
        v = facts[k]
        if v is None:
            continue
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip().replace("％", "%")
        try:
            return float(s.rstrip("%"))
        except ValueError:
            continue
    return None


def get_str(facts: Dict[str, object], *keys: str) -> str:
    for k in keys:
        v = facts.get(k)
        if v:
            return str(v).strip()
    return ""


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
    return {">=": f"不低于 {expected}", ">": f"应大于 {expected}",
            "<=": f"不高于 {expected}", "<": f"应小于 {expected}",
            "==": f"应等于 {expected}"}[op]


# ---------------------------------------------------------------- 规则结构


@dataclass(frozen=True)
class Rule:
    rule_id: str
    clause_id: str           # 规范条号，打回时必须带上
    title: str
    level: str               # FATAL / WARN
    metric: str              # 被检指标名
    extract: Callable[[Dict[str, object]], Optional[float]]
    op: str
    expected: float
    unit: str
    applies: Callable[[Dict[str, object]], bool] | None = None
    note: str = ""
    basis: str = ""

    def check(self, facts: Dict[str, object]) -> Optional[Violation]:
        """不满足 -> 返回 Violation；不适用或缺值 -> None（缺值由 validator 单独处理）。"""
        if self.applies and not self.applies(facts):
            return None
        actual = self.extract(facts)
        if actual is None:
            return None
        if compare(actual, self.op, self.expected):
            return None
        return Violation(
            rule_id=self.rule_id,
            clause_id=self.clause_id,
            level=self.level,
            message=(
                f"{self.title}：当前 {self.metric}={_fmt(actual)}{self.unit}，"
                f"规范要求{op_text(self.op, self.expected)}{self.unit}。"
                + (f"（{self.note}）" if self.note else "")
            ),
            actual=actual,
            expected=f"{self.op} {self.expected}{self.unit}",
        )


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(round(v, 2))


# ---------------------------------------------------------------- 适用范围

RESIDENTIAL = ("居住区", "住宅", "居住", "小区")
PUBLIC_PARK = ("公园", "综合公园", "社区公园", "专类公园")


def _is_rebuild(f: Dict[str, object]) -> bool:
    v = get_str(f, "is_rebuild", "rebuild", "phase")
    return any(k in v for k in ("旧区改建", "改建", "改造", "更新", "true", "1", "是"))


def is_residential(f: Dict[str, object]) -> bool:
    t = get_str(f, "project_type", "type")
    return any(k in t for k in RESIDENTIAL)


def is_park(f: Dict[str, object]) -> bool:
    t = get_str(f, "project_type", "type")
    return any(k in t for k in PUBLIC_PARK)


# ---------------------------------------------------------------- 规则表

RULES: List[Rule] = [
    # ===== A. 绿地率（居住区）=====
    # 注意：LR-001 / LR-002 互斥（applies 里互相排除），
    # 否则旧区改建会同时命中 30% 和 25% 两条，永远过不了。
    Rule(
        rule_id="LR-001",
        clause_id="GB 55014-2021 2.2.3",
        title="居住区绿地率",
        level="FATAL",
        metric="绿地率",
        extract=lambda f: get_num(f, "green_rate")
        or _ratio(get_num(f, "green_area"), get_num(f, "total_area")),
        op=">=",
        expected=30.0,
        unit="%",
        applies=lambda f: is_residential(f) and not _is_rebuild(f),
        note="旧区改建适用 25% 下限（LR-002）",
    ),
    Rule(
        rule_id="LR-002",
        clause_id="GB 55014-2021 2.2.3",
        title="居住区绿地率（旧区改建）",
        level="FATAL",
        metric="绿地率",
        extract=lambda f: get_num(f, "green_rate")
        or _ratio(get_num(f, "green_area"), get_num(f, "total_area")),
        op=">=",
        expected=25.0,
        unit="%",
        applies=lambda f: is_residential(f) and _is_rebuild(f),
        note="仅旧区改建适用",
    ),
    # ===== B. 人均公园绿地 =====
    Rule(
        rule_id="LR-003",
        clause_id="GB 55014-2021 3.0.3",
        title="新建居住区人均公园绿地面积",
        level="WARN",
        metric="人均公园绿地",
        extract=lambda f: get_num(f, "park_area_per_capita", "per_capita_park"),
        op=">=",
        expected=1.0,
        unit="㎡/人",
        applies=is_residential,
    ),
    # ===== C. 公园绿地占比 =====
    Rule(
        rule_id="LR-004",
        clause_id="GB 55014-2021 2.2.3",
        title="公园内绿化用地占比",
        level="FATAL",
        metric="绿化用地占比",
        extract=lambda f: get_num(f, "planting_ratio")
        or _ratio(get_num(f, "planting_area"), get_num(f, "park_area")),
        op=">=",
        expected=65.0,
        unit="%",
        applies=is_park,
        note="绿化用地含园路及铺装以外的植被覆盖区域",
    ),
    Rule(
        rule_id="LR-005",
        clause_id="GB 55014-2021 2.2.3",
        title="公园内建筑占地占比",
        level="FATAL",
        metric="建筑占地占比",
        extract=lambda f: get_num(f, "building_ratio")
        or _ratio(get_num(f, "building_area"), get_num(f, "park_area")),
        op="<=",
        expected=3.0,
        unit="%",
        applies=is_park,
    ),
    # ===== D. 道路绿地率 =====
    Rule(
        rule_id="RD-001",
        clause_id="GB 55014-2021 8.0.5",
        title="园林景观路绿地率",
        level="FATAL",
        metric="道路绿地率",
        extract=lambda f: get_num(f, "road_green_rate"),
        op=">",
        expected=40.0,
        unit="%",
        applies=lambda f: "道路" in get_str(f, "project_type", "type"),
    ),
    Rule(
        rule_id="RD-002",
        clause_id="GB 55014-2021 8.0.3",
        title="红线宽度>50m 道路绿地率",
        level="FATAL",
        metric="道路绿地率",
        extract=lambda f: get_num(f, "road_green_rate"),
        op=">",
        expected=30.0,
        unit="%",
        applies=lambda f: (
            "道路" in get_str(f, "project_type", "type")
            and (get_num(f, "road_width") or 0) > 50
        ),
    ),
    # ===== E. 种植设计（通用）=====
    Rule(
        rule_id="PL-001",
        clause_id="GB 55014-2021 4.0.2",
        title="乔木种植覆土厚度",
        level="FATAL",
        metric="覆土厚度",
        extract=lambda f: get_num(f, "soil_depth", "cover_depth"),
        op=">=",
        expected=1.5,
        unit="m",
        note="大乔木栽于地下车库顶板上时的最低覆土要求",
    ),
    Rule(
        rule_id="PL-002",
        clause_id="GB 55014-2021 3.3.1",
        title="常绿落叶乔木比例",
        level="WARN",
        metric="常绿乔木占比",
        extract=lambda f: get_num(f, "evergreen_ratio"),
        op=">=",
        expected=30.0,
        unit="%",
        note="北方城市宜提高常绿比例，兼顾冬季景观",
    ),
    Rule(
        rule_id="PL-003",
        clause_id="GB 55014-2021 3.3.1",
        title="乔灌木占种植面积比例",
        level="WARN",
        metric="乔灌木占比",
        extract=lambda f: get_num(f, "tree_shrub_ratio"),
        op=">=",
        expected=50.0,
        unit="%",
        note="防止过度草坪化，单方养护成本高、生态效益低",
    ),
    # ===== F. 无障碍与安全 =====
    Rule(
        rule_id="SF-001",
        clause_id="GB 55019-2021 2.0.2",
        title="无障碍通道净宽",
        level="FATAL",
        metric="无障碍通道净宽",
        extract=lambda f: get_num(f, "accessible_width", "ramp_width"),
        op=">=",
        expected=1.20,
        unit="m",
    ),
    Rule(
        rule_id="SF-002",
        clause_id="GB 55019-2021 2.0.4",
        title="无障碍通道纵坡",
        level="FATAL",
        metric="纵坡坡度",
        extract=lambda f: get_num(f, "ramp_slope", "slope"),
        op="<=",
        expected=8.0,
        unit="%",
        note=">8% 需按轮椅坡道处理并设休息平台",
    ),
    Rule(
        rule_id="SF-003",
        clause_id="GB 55014-2021 5.0.4",
        title="儿童活动区防护栏杆高度",
        level="FATAL",
        metric="栏杆高度",
        extract=lambda f: get_num(f, "rail_height", "fence_height"),
        op=">=",
        expected=1.20,
        unit="m",
        note="临水、临空处须设置；竖向栏杆净距≤0.11m",
    ),
    # ===== G. 竖向与排水 =====
    Rule(
        rule_id="DR-001",
        clause_id="GB 55014-2021 3.1.3",
        title="绿地排水坡度",
        level="WARN",
        metric="排水坡度",
        extract=lambda f: get_num(f, "drain_slope", "ground_slope"),
        op=">=",
        expected=0.3,
        unit="%",
        note="坡度<0.3% 易积水，需增设雨水口",
    ),
    # ===== H. 设施配套 =====
    Rule(
        rule_id="FC-001",
        clause_id="GB 55014-2021 3.5.2",
        title="公园休息座椅配置",
        level="WARN",
        metric="座椅数量",
        extract=lambda f: get_num(f, "bench_count"),
        op=">=",
        expected=1.0,
        unit="个/h㎡",
        note="按陆地面积每公顷不少于 1 组计",
    ),
]


def _ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """百分比口径：green_area / total_area * 100。"""
    if a is None or b is None or b == 0:
        return None
    return round(a / b * 100, 2)


# 规则表自检：启动即发现配置错误，而不是等用户报错
def validate_rule_table(rules: List[Rule] = RULES) -> List[str]:
    problems: List[str] = []
    seen = set()
    for r in rules:
        if r.rule_id in seen:
            problems.append(f"rule_id 重复：{r.rule_id}")
        seen.add(r.rule_id)
        if r.level not in ("FATAL", "WARN"):
            problems.append(f"{r.rule_id} level 非法：{r.level}")
        if r.op not in (">=", ">", "<=", "<", "=="):
            problems.append(f"{r.rule_id} op 非法：{r.op}")
        if not r.clause_id:
            problems.append(f"{r.rule_id} 缺 clause_id")
    return problems


def get_rules(level: Optional[str] = None) -> List[Rule]:
    if level:
        return [r for r in RULES if r.level == level]
    return list(RULES)
