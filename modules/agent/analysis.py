"""分析口径唯一出口：条号、引用、限值、逐条依据。

【为什么有这个文件】
架构复盘的量化审计（tools/arch_audit.py）发现同一职责被多处各写一份：
    条号归一化  9 处    引用格式化  6 处
    findings    3 处    限值表      2 处
结果是口径漂移：rules.py 用精确匹配、service.py 用 endswith、vector_store
又按空格切，同一条号在不同层被判成不同东西，改一处崩另一处。

【收敛原则】
本模块是全项目唯一的口径来源，其它位置一律 import，不再自己写。
    norm_clause     条号归一化（common.types 保留薄封装，避免循环依赖）
    cite_of         引用格式化
    LIMITS / limit_for   限值表与查询
    build_findings  逐条依据（PASS/FAIL/WARN/INFO 全覆盖）

【依赖方向】
common.types(纯数据) ← modules.agent.analysis(口径) ← service/graph/api
不 import infra.*，保持纯函数、零副作用、可被任何层安全调用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from common.types import EMPTY_CLAUSE, SpecHit, Violation, norm_clause

__all__ = ["RateLimit", "LIMITS", "limit_for", "applies_to", "cite_of",
           "Finding", "build_findings", "norm_clause", "EMPTY_CLAUSE",
           "PROJECT_TYPE_ALIAS", "clause_of"]


# ---------------------------------------------------------------- 条号


def clause_of(v: Any) -> str:
    """从 Violation / dict / str 里安全取条号（已归一化）。"""
    if isinstance(v, Violation):
        raw = v.clause_id
    elif isinstance(v, dict):
        raw = str(v.get("clause_id") or "")
    else:
        raw = str(v or "")
    return norm_clause(raw)


def cite_of(h: Any) -> str:
    """引用格式：《来源》条号 标题。SpecHit / dict 都可传入。"""
    if isinstance(h, SpecHit):
        return h.cite()
    if isinstance(h, dict):
        src = str(h.get("source") or "")
        cid = norm_clause(h.get("clause_id"))
        title = str(h.get("title") or "")
        return f"《{src}》{cid} {title}".strip()
    return str(getattr(h, "cite", lambda: str(h))())


# ---------------------------------------------------------------- 限值表


@dataclass(frozen=True)
class RateLimit:
    """一条可机器判定的限值。

    clause_id  纯条号
    threshold  数值下限
    display    展示用限值文案
    rule_id    违规时挂的规则号（合规时不用）
    scope      适用项目类型；None 表示不限类型
    op         比较算子：">=" 或 ">"
    unit       量纲，当前只处理 "%"
    """

    clause_id: str
    threshold: float
    display: str
    rule_id: str
    scope: Optional[tuple] = None
    op: str = ">="
    unit: str = "%"

    def passed(self, value: float) -> bool:
        return value > self.threshold if self.op == ">" else value >= self.threshold


#: 可机器判定的限值条文（GB 55014-2021 现行强条）。
#: 只登记「不应低于 / 应大于」类可数值比较的强条；「宜 / 不宜」类不进表，走 INFO。
LIMITS: Dict[str, RateLimit] = {
    "2.2.3": RateLimit("2.2.3", 30.0, "不应低于30%", "LR-001",
                       scope=("居住区", "住宅", "小区", "商业办公", "商业")),
    # 人均公园绿地（转引 GB 50180-2018，见条文库 6.0.3）
    "6.0.3": RateLimit("6.0.3", 1.0, "不应小于1㎡/人", "LR-003",
                       scope=("居住区", "住宅", "小区")),
    # 公园绿化用地占比：与 2.2.3 绿率率同条不同指标，键加后缀避免覆盖
    "2.2.3#park": RateLimit("2.2.3", 65.0, "应大于陆地面积65%", "LR-004",
                            scope=("公园", "综合公园", "公园用地"), op=">"),
    # 道路绿地率（转致条 7.0.2）
    "7.0.2": RateLimit("7.0.2", 20.0, "不应低于20%", "RD-001",
                       scope=("道路绿地", "道路")),
}

#: 项目类型别名：用户写法 → 归一口径
PROJECT_TYPE_ALIAS = {
    "住宅": "居住区", "小区": "居住区", "居住区": "居住区",
    "商业": "商业办公", "商业办公": "商业办公",
    "公园": "公园", "综合公园": "公园", "公园用地": "公园",
    "道路": "道路绿地", "道路绿地": "道路绿地",
    "广场": "广场",
}


def limit_for(clause_id: str) -> Optional[RateLimit]:
    """按条号查限值。条号先归一化，兼容带规范号的写法。"""
    return LIMITS.get(norm_clause(clause_id))


def applies_to(limit: RateLimit, project_type: str) -> Optional[bool]:
    """该限值是否适用于此项目类型。

    True  适用；False 明确不适用（跨类型，应提示而非判定）；
    None  项目类型未知，无法判断（走 INFO）。
    """
    if not limit.scope:
        return True
    pt = PROJECT_TYPE_ALIAS.get(str(project_type or "").strip())
    if not pt:
        return None
    return any(PROJECT_TYPE_ALIAS.get(s, s) == pt for s in limit.scope)


# ---------------------------------------------------------------- Finding


@dataclass
class Finding:
    """一条结构化逐条依据。

    与 Violation 分工（别混用）：
        Violation  检测中台开出的「问题」（FATAL/WARN），合规时为空
        Finding    面向用户的「逐条依据」，PASS/FAIL/WARN/INFO 全覆盖
    """

    clause_id: str
    title: str = ""
    source: str = ""
    level: str = "INFO"                   # PASS / FAIL / WARN / INFO
    message: str = ""
    content: str = ""
    computed: Optional[Dict[str, Any]] = None
    limit: Optional[str] = None
    rule_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clause_id": self.clause_id, "title": self.title,
            "source": self.source, "level": self.level,
            "message": self.message, "content": self.content,
            "computed": dict(self.computed) if self.computed else None,
            "limit": self.limit, "rule_id": self.rule_id,
        }

    def to_line(self) -> str:
        """转成 findings 那套字符串口径（List[str]），保证两字段同源。"""
        head = f"[{self.rule_id}]" if self.rule_id else f"[{self.level}]"
        return f"{head} {self.clause_id} {self.message}".strip()


def _match_violation(viols: Sequence[Violation], cid: str) -> Optional[Violation]:
    """找与条号关联的 violation。条号两侧都归一化，排除 "-" 空条号。"""
    if not cid:
        return None
    for v in viols:
        vc = clause_of(v)
        if vc and vc == cid:
            return v
    return None


def build_findings(state: Any) -> List[Finding]:
    """把 hits × computed × violations 归纳成结构化逐条依据。

    合规场景也有 PASS/INFO 条目 —— 这是 findings 不再恒空的根本。
    state 只需有 hits / computed / check 三个属性（AgentState 满足）。
    """
    computed: Dict[str, Any] = dict(getattr(state, "computed", None) or {})
    hits: Sequence[Any] = getattr(state, "hits", None) or []
    check = getattr(state, "check", None)
    viols: List[Violation] = list(check.violations) if check else []
    ptype = str((getattr(state, "slots", None) or {}).get("project_type") or "")

    is_rate = computed.get("unit") == "%"
    try:
        val = float(computed.get("value")) if is_rate and computed.get("value") is not None else None
    except (TypeError, ValueError):
        val = None

    out: List[Finding] = []
    for h in hits:
        cid = clause_of(getattr(h, "clause_id", ""))
        src = str(getattr(h, "source", "") or "")
        title = str(getattr(h, "title", "") or "")
        content = str(getattr(h, "content", "") or "")
        limit = limit_for(cid)

        rel = _match_violation(viols, cid)
        if rel is not None:
            out.append(Finding(
                clause_id=cid, title=title, source=src,
                level="FAIL" if rel.level == "FATAL" else "WARN",
                message=rel.message, content=content,
                computed=dict(computed) if computed else None,
                limit=limit.display if limit else None, rule_id=rel.rule_id,
            ))
            continue

        if limit and val is not None:
            scope = applies_to(limit, ptype)
            if scope is True:
                ok = limit.passed(val)
                out.append(Finding(
                    clause_id=cid, title=title, source=src,
                    level="PASS" if ok else "FAIL",
                    message=(f"本项目{val}%，达到「{limit.display}」要求" if ok
                             else f"本项目{val}%，未达「{limit.display}」要求"),
                    content=content, computed=dict(computed),
                    limit=limit.display, rule_id=None if ok else limit.rule_id,
                ))
                continue
            if scope is False:
                out.append(Finding(
                    clause_id=cid, title=title, source=src, level="INFO",
                    message=f"该条适用于其他项目类型（{limit.display}），本项目不据此判定",
                    content=content, computed=dict(computed), limit=limit.display,
                ))
                continue

        out.append(Finding(
            clause_id=cid, title=title, source=src, level="INFO",
            message="现有资料无法判断，需补充相关资料",
            content=content, computed=dict(computed) if computed else None,
            limit=limit.display if limit else None,
        ))
    return out
