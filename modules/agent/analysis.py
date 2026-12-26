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

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import MutableMapping, Optional, Sequence, TypeVar

from common.types import (EMPTY_CLAUSE, RateLimit, RuleOutcomePort, SpecHit,
                          ViolationPort, norm_clause)
from kernel.registry import get_business

__all__ = ["RateLimit", "LIMITS", "limit_for", "limit_clause_for", "applies_to",
           "cite_of", "Finding", "build_findings", "norm_clause", "EMPTY_CLAUSE",
           "PROJECT_TYPE_ALIAS", "clause_of"]


# ---------------------------------------------------------------- 条号


def clause_of(v: object) -> str:
    """从 Violation / dict / str 里安全取条号（已归一化）。"""
    if hasattr(v, "clause_id"):
        raw = v.clause_id
    elif isinstance(v, dict):
        raw = str(v.get("clause_id") or "")
    else:
        raw = str(v or "")
    return norm_clause(raw)


def cite_of(h: object) -> str:
    """引用格式：《来源》条号 标题。SpecHit / dict 都可传入。"""
    if isinstance(h, SpecHit):
        return h.cite()
    if isinstance(h, dict):
        src = str(h.get("source") or "")
        cid = norm_clause(h.get("clause_id"))
        title = str(h.get("title") or "")
        return f"《{src}》{cid} {title}".strip()
    return str(getattr(h, "cite", lambda: str(h))())


# ---------------------------------------------------------------- 限值表（数据来自业务库端口，运行期为 PostgreSQL）


def _business():
    business = get_business()
    if business is None:
        raise RuntimeError("业务库未装配")
    return business


T = TypeVar("T")


class _LazyCatalog(Mapping[str, T]):
    """业务库目录的只读懒加载视图：首次访问才读库，避免 import 期连接 PG。"""

    def __init__(self, loader: Callable[[], Mapping[str, T]]) -> None:
        self._loader = loader
        self._data: Optional[Mapping[str, T]] = None

    def _load(self) -> Mapping[str, T]:
        if self._data is None:
            self._data = self._loader()
        return self._data

    def __getitem__(self, key: str) -> T:
        return self._load()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())


#: 兼容旧导入的只读视图；真正查询走业务库，不在代码里复制业务数据
LIMITS: Mapping[str, RateLimit] = _LazyCatalog(lambda: _business().limits())
PROJECT_TYPE_ALIAS: Mapping[str, str] = _LazyCatalog(lambda: _business().project_type_alias())


def limit_for(clause_id: str, project_type: str = "",
              metric: str = "") -> Optional[RateLimit]:
    """按条号查限值；同条多指标时用 metric / 项目类型选中对应那一项。"""
    return _business().limit_for(clause_id, project_type, metric)


def limit_clause_for(metric: str) -> str:
    """指标 → 可机器判定的限值条号；未登记返回空串。"""
    return _business().limit_clause_for(metric)


def applies_to(limit: RateLimit, project_type: str) -> Optional[bool]:
    """该限值是否适用于此项目类型（口径来自业务库）。"""
    return _business().applies_to(limit, project_type)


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
    computed: Optional[Mapping[str, object]] = None
    limit: Optional[str] = None
    rule_id: Optional[str] = None

    def to_dict(self) -> Mapping[str, object]:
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


def _match_violation(viols: Sequence[ViolationPort], cid: str) -> Optional[ViolationPort]:
    """找与条号关联的 violation。条号两侧都归一化，排除 "-" 空条号。"""
    if not cid:
        return None
    for v in viols:
        vc = clause_of(v)
        if vc and vc == cid:
            return v
    return None


def _finding_level(outcome: RuleOutcomePort) -> str:
    """把检测 outcome 转成面向用户的逐条依据等级。"""
    if outcome.status == "hint":
        return "INFO"
    if outcome.status in ("violation", "error"):
        return "FAIL" if outcome.level == "FATAL" else "WARN"
    return "PASS"


def _finding_from_outcome(outcome: RuleOutcomePort, *, computed: Mapping[str, object],
                          source: str = "", content: str = "") -> Finding:
    level = _finding_level(outcome)
    return Finding(
        clause_id=norm_clause(outcome.clause_id) or outcome.clause_id,
        title=outcome.title,
        source=source or outcome.basis,
        level=level,
        message=outcome.message,
        content=content,
        computed=dict(computed) if computed else None,
        limit=outcome.display or None,
        rule_id=outcome.rule_id if level in ("FAIL", "WARN") else None,
    )


def build_findings(state: object) -> list[Finding]:
    """把检测 outcome × hits 归纳成结构化逐条依据（检测中台是唯一判定口径）。

    - 规则 PASS/FAIL/WARN/INFO 全部来自检测中台 outcomes，不再用业务库旧限值二次判分；
    - 输出体检 OUT-* 仍从 check.violations 关联；
    - 未被任何规则覆盖的检索条文如实标 INFO「现有资料无法判断」。
    """
    computed: MutableMapping[str, object] = dict(getattr(state, "computed", None) or {})
    hits: Sequence[object] = getattr(state, "hits", None) or []
    check = getattr(state, "check", None)
    viols: list[ViolationPort] = list(check.violations) if check else []
    outcomes: list[RuleOutcome] = list(getattr(check, "outcomes", ()) or ())
    judged = [o for o in outcomes if o.status in ("pass", "violation", "hint", "error")]
    used: set[int] = set()
    out: list[Finding] = []

    for h in hits:
        cid = norm_clause(getattr(h, "clause_id", ""))
        src = str(getattr(h, "source", "") or "")
        title = str(getattr(h, "title", "") or "")
        content = str(getattr(h, "content", "") or "")
        matched = [o for o in judged if norm_clause(o.clause_id) == cid]
        if matched:
            # 同条号多条规则：优先展示不合规，再展示通过/提示
            matched.sort(key=lambda o: 0 if o.status in ("violation", "error") else 1)
            for outcome in matched:
                used.add(id(outcome))
                out.append(_finding_from_outcome(outcome, computed=computed,
                                                 source=src, content=content))
            continue

        rel = _match_violation(viols, cid)
        if rel is not None:
            out.append(Finding(
                clause_id=cid, title=title, source=src,
                level="FAIL" if rel.level == "FATAL" else "WARN",
                message=rel.message, content=content,
                computed=dict(computed) if computed else None,
                limit=rel.expected, rule_id=rel.rule_id,
            ))
            continue

        out.append(Finding(
            clause_id=cid, title=title, source=src, level="INFO",
            message="现有资料无法判断，需补充相关资料",
            content=content, computed=dict(computed) if computed else None,
        ))

    # 有判定但检索未召回的规则（例如未提供条文）也保留在逐条依据里，避免结论丢失
    for outcome in judged:
        if id(outcome) in used:
            continue
        out.append(_finding_from_outcome(outcome, computed=computed))
    return out
