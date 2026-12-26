"""业务库：限值、项目类型别名、槽位/话题目录、反问话术、废止标准清单。

运行期唯一数据源是 PostgreSQL dc_business schema；本地 data/business.json 仅用于离线测试
与一次性迁移（PgBusinessLibrary.seed_from_json）。本模块只负责加载、查询、校验与能力报告。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Mapping

from common.config import ROOT_DIR, get_settings
from common.types import (LibraryCapability, RateLimit, SlotCatalog,
                          SlotCatalogSet, SlotKind, SlotPattern, SlotSpec,
                          TopicSpec, norm_clause)

DEFAULT_BUSINESS_PATH = ROOT_DIR / "data" / "business.json"


def _pg_errors() -> tuple[type[BaseException], ...]:
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


_DB_ERRORS = (OSError, RuntimeError, ValueError, TypeError,
              KeyError, AttributeError) + _pg_errors()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _business_json_path(path: object = None) -> Path:
    if path is None:
        return DEFAULT_BUSINESS_PATH
    if isinstance(path, Path):
        return path
    return Path(str(path))


class BusinessLibrary:
    """业务库实现（BusinessPort）。"""

    name = "business"

    def __init__(self, path: object = None) -> None:
        self._path = _business_json_path(path)
        self._data: Mapping[str, object] = {}
        self._limits: dict[str, RateLimit] = {}
        self._alias: dict[str, str] = {}
        self._questions: dict[str, str] = {}
        self._deprecated: tuple[str, ...] = ()
        self._catalog_set = SlotCatalogSet(catalogs=())
        self._duplicate_keys: list[str] = []
        self._load_issue = ""
        self._loaded_mtime_ns = 0
        self._reload()

    # ---------------------------------------------------------------- 加载

    def reload(self) -> None:
        """重新从磁盘加载，供同步命令或文件更新后刷新内存视图。"""
        self._reload()

    def _reload(self) -> None:
        self._limits = {}
        self._alias = {}
        self._questions = {}
        self._deprecated = ()
        self._catalog_set = SlotCatalogSet(catalogs=())
        self._duplicate_keys = []
        self._load_issue = ""
        if not self._path.exists():
            self._load_issue = f"业务库文件不存在：{self._path.name}"
            self._data = {}
            return
        try:
            text = self._path.read_text(encoding="utf-8")
            duplicates: list[str] = []

            def _pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
                out: dict[str, object] = {}
                for key, value in pairs:
                    if key in out:
                        duplicates.append(key)
                    out[key] = value
                return out

            raw = json.loads(text, object_pairs_hook=_pairs_hook)
            if not isinstance(raw, Mapping):
                self._load_issue = "业务库顶层必须是对象"
                self._data = {}
                return
            self._duplicate_keys = duplicates
            self._data = raw
            self._loaded_mtime_ns = self._path.stat().st_mtime_ns
            self._apply(raw)
        except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
            self._load_issue = f"业务库加载失败：{type(exc).__name__}: {exc}"
            self._data = {}

    def _apply(self, raw: Mapping[str, object]) -> None:
        alias = raw.get("project_type_alias") or {}
        if isinstance(alias, Mapping):
            for key, value in alias.items():
                self._alias[str(key)] = str(value)
        deprecated = raw.get("deprecated_sources") or []
        if isinstance(deprecated, list):
            self._deprecated = tuple(str(x) for x in deprecated if str(x))
        questions = raw.get("slot_questions") or {}
        if isinstance(questions, Mapping):
            for key, value in questions.items():
                self._questions[str(key)] = str(value)

        limits = raw.get("limits") or []
        if isinstance(limits, list):
            for item in limits:
                if not isinstance(item, Mapping):
                    continue
                key = str(item.get("key") or "")
                if not key:
                    continue
                scope_raw = item.get("scope") or []
                scope = tuple(str(x) for x in scope_raw) if isinstance(scope_raw, list) else None
                self._limits[key] = RateLimit(
                    clause_id=str(item.get("clause_id") or ""),
                    threshold=float(item.get("threshold", 0.0)),
                    display=str(item.get("display") or ""),
                    rule_id=str(item.get("rule_id") or ""),
                    scope=scope,
                    op=str(item.get("op") or ">="),
                    unit=str(item.get("unit") or "%"),
                    metric=str(item.get("metric") or ""),
                )

        catalog_raw = raw.get("catalog")
        if isinstance(catalog_raw, Mapping):
            catalog = self._build_catalog(catalog_raw)
            self._catalog_set = SlotCatalogSet(catalogs=(catalog,))

    def _build_catalog(self, raw: Mapping[str, object]) -> SlotCatalog:
        slots_raw = raw.get("slots") or []
        slots: list[SlotSpec] = []
        if isinstance(slots_raw, list):
            for item in slots_raw:
                if not isinstance(item, Mapping):
                    continue
                patterns: list[SlotPattern] = []
                pat_raw = item.get("patterns") or []
                if isinstance(pat_raw, list):
                    for p in pat_raw:
                        if isinstance(p, Mapping):
                            patterns.append(SlotPattern(
                                pattern=str(p.get("pattern") or ""),
                                priority=int(p.get("priority", 100)),
                            ))
                slots.append(SlotSpec(
                    name=str(item.get("name") or ""),
                    label=str(item.get("label") or ""),
                    kind=SlotKind(str(item.get("kind") or "text")),
                    unit=str(item.get("unit") or ""),
                    question=str(item.get("question") or ""),
                    patterns=tuple(patterns),
                    topics=tuple(str(x) for x in (item.get("topics") or [])),
                    required=bool(item.get("required", False)),
                ))
        topics_raw = raw.get("topics") or []
        topics: list[TopicSpec] = []
        if isinstance(topics_raw, list):
            for item in topics_raw:
                if isinstance(item, Mapping):
                    topics.append(TopicSpec(
                        name=str(item.get("name") or ""),
                        keywords=tuple(str(x) for x in (item.get("keywords") or [])),
                        slots=tuple(str(x) for x in (item.get("slots") or [])),
                        search_terms=tuple(str(x) for x in (item.get("search_terms") or [])),
                    ))
        derived_raw = raw.get("derived") or []
        derived: list[tuple[str, tuple[str, ...]]] = []
        if isinstance(derived_raw, list):
            for pair in derived_raw:
                if isinstance(pair, list) and len(pair) == 2:
                    metric = str(pair[0])
                    inputs = tuple(str(x) for x in (pair[1] or []))
                    derived.append((metric, inputs))
        ab_slots_raw = raw.get("ab_slots") or []
        ab_slots = tuple(str(x) for x in ab_slots_raw) if isinstance(ab_slots_raw, list) else ()
        return SlotCatalog(
            industry=str(raw.get("industry") or "landscape"),
            slots=tuple(slots),
            topics=tuple(topics),
            universal=tuple(str(x) for x in (raw.get("universal") or [])),
            derived=tuple(derived),
            project_types=tuple(str(x) for x in (raw.get("project_types") or [])),
            business_terms=tuple(str(x) for x in (raw.get("business_terms") or [])),
            rebuild_terms=tuple(str(x) for x in (raw.get("rebuild_terms") or [])),
            ab_pattern=str(raw.get("ab_pattern") or ""),
            ab_slots=(str(ab_slots[0]), str(ab_slots[1])) if len(ab_slots) == 2 else (),
            default_terms=tuple(str(x) for x in (raw.get("default_terms") or ())),
            retrieval_tool=str(raw.get("retrieval_tool") or "spec_search"),
            assumption_without_type=str(raw.get("assumption_without_type") or ""),
        )

    # ---------------------------------------------------------------- 查询

    def limits(self) -> Mapping[str, RateLimit]:
        return dict(self._limits)

    def limit_for(self, clause_id: str, project_type: str = "",
                  metric: str = "") -> RateLimit | None:
        cid = norm_clause(clause_id)
        exact = self._limits.get(cid)
        candidates = [lim for key, lim in self._limits.items()
                      if norm_clause(key.split("#", 1)[0]) == cid]
        if not candidates:
            return exact
        if metric:
            for lim in candidates:
                if lim.metric == metric:
                    return lim
        pt = self._alias.get(str(project_type or "").strip(),
                             str(project_type or "").strip())
        if pt:
            for lim in candidates:
                if lim.scope and pt in {self._alias.get(s, s) for s in lim.scope}:
                    return lim
        return exact or candidates[0]

    def limit_clause_for(self, metric: str) -> str:
        name = str(metric or "").strip()
        if not name:
            return ""
        for lim in self._limits.values():
            if lim.metric == name:
                return norm_clause(lim.clause_id)
        return ""

    def applies_to(self, limit: RateLimit, project_type: str) -> bool | None:
        if not limit.scope:
            return True
        pt = self._alias.get(str(project_type or "").strip())
        if not pt:
            return None
        return any(self._alias.get(s, s) == pt for s in limit.scope)

    def catalogs(self) -> SlotCatalogSet:
        return self._catalog_set

    def catalog_for(self, industry: str) -> SlotCatalog:
        return self._catalog_set.for_industry(industry)

    def slot_questions(self) -> Mapping[str, str]:
        return dict(self._questions)

    def project_type_alias(self) -> Mapping[str, str]:
        return dict(self._alias)

    def deprecated_sources(self) -> tuple[str, ...]:
        return self._deprecated

    def is_deprecated(self, source: str) -> bool:
        text = str(source or "")
        return any(item in text for item in self._deprecated)

    def revision(self) -> tuple[object, ...]:
        """能力报告缓存指纹：文件变更时间 + 加载状态。"""
        current = 0
        if self._path.exists():
            try:
                current = self._path.stat().st_mtime_ns
            except OSError:
                current = 0
        return ("json", self._loaded_mtime_ns, current, self._load_issue)

    # ---------------------------------------------------------------- 校验/报告

    def validate(self) -> list[str]:
        issues: list[str] = []
        if self._load_issue:
            issues.append(self._load_issue)
        for key in sorted(set(self._duplicate_keys)):
            issues.append(f"business.json 存在重复键：{key}")
        if not self._limits:
            issues.append("限值表为空")
        for key, lim in self._limits.items():
            if not lim.clause_id or not lim.rule_id or not lim.display:
                issues.append(f"限值 {key} 缺少 clause_id/rule_id/display")
            if lim.op not in (">=", ">"):
                issues.append(f"限值 {key} 的比较算子不支持：{lim.op}")
            if lim.unit != "%" and lim.unit != "㎡/人":
                issues.append(f"限值 {key} 量纲未登记：{lim.unit}")
        if not self._catalog_set.catalogs:
            issues.append("行业槽位目录为空")
        for catalog in self._catalog_set.catalogs:
            names = set(catalog.names())
            if not catalog.slots:
                issues.append(f"行业 {catalog.industry} 槽位目录为空")
            for slot in catalog.slots:
                for pattern in slot.patterns:
                    try:
                        compiled = re.compile(pattern.pattern)
                    except re.error as exc:
                        issues.append(f"槽位 {slot.name} 正则非法：{exc}")
                        continue
                    if slot.name != "project_type" and "value" not in compiled.groupindex:
                        issues.append(f"槽位 {slot.name} 正则缺少命名组 value")
            for metric, inputs in catalog.derived:
                if metric not in names:
                    issues.append(f"派生指标 {metric} 未在槽位目录登记")
                for name in inputs:
                    if name not in names:
                        issues.append(f"派生指标 {metric} 的输入槽位缺失：{name}")
            for topic in catalog.topics:
                for name in topic.slots:
                    if name not in names:
                        issues.append(f"话题 {topic.name} 引用了未登记槽位：{name}")
            for key in self._questions:
                if key not in names:
                    issues.append(f"反问话术 {key} 未在槽位目录登记")
            if not self._alias:
                issues.append("项目类型别名为空")
        return issues

    def capability(self) -> LibraryCapability:
        issues = self.validate()
        mtime_now = 0
        if self._path.exists():
            try:
                mtime_now = self._path.stat().st_mtime_ns
            except OSError as exc:
                issues.append(f"业务库文件状态读取失败：{exc}")
        if self._load_issue:
            stage = "empty" if not self._path.exists() else "error"
        elif issues:
            stage = "degraded"
        elif mtime_now and mtime_now != self._loaded_mtime_ns:
            stage = "stale"
        else:
            stage = "ready"

        caps: list[str] = []
        if not issues:
            if self._limits:
                caps.append("business.limit_lookup")
            if self._catalog_set.catalogs:
                caps.append("business.catalog_lookup")
            if self._questions:
                caps.append("business.slot_questions")
            if self._deprecated:
                caps.append("business.deprecated_check")
        guarantees: list[str] = []
        if stage == "ready":
            guarantees = [
                "限值、项目类型别名、槽位/话题目录、反问话术均来自同一份 data/business.json",
                "业务库只读查询，不修改调用方数据",
            ]
        limitations: list[str] = []
        if stage == "stale":
            limitations.append("业务数据文件已变更但尚未刷新，请执行数据中台同步或重新加载")
        if stage == "empty":
            limitations.append("业务库为空，无法提供限值/目录/话术")
        if stage == "error":
            limitations.append("业务库加载失败，请检查 data/business.json 格式")
        if stage == "degraded":
            limitations.append("业务库存在校验问题，相关能力保证已暂停输出")
        facts: dict[str, object] = {
            "source_file": self._path.name,
            "loaded_mtime_ns": self._loaded_mtime_ns,
            "current_mtime_ns": mtime_now,
            "topics": sum(len(c.topics) for c in self._catalog_set.catalogs),
            "slots": sum(len(c.slots) for c in self._catalog_set.catalogs),
        }
        counts = {
            "limits": len(self._limits),
            "slots": sum(len(c.slots) for c in self._catalog_set.catalogs),
            "topics": sum(len(c.topics) for c in self._catalog_set.catalogs),
            "slot_questions": len(self._questions),
            "deprecated_sources": len(self._deprecated),
        }
        return LibraryCapability(
            name=self.name, stage=stage, backend="json", counts=counts,
            facts=facts, capabilities=tuple(caps),
            guarantees=tuple(guarantees), limitations=tuple(limitations),
            issues=tuple(issues),
        )


class PgBusinessLibrary(BusinessLibrary):
    """业务库 PostgreSQL 实现：固定落在 dc_business schema。

    分区高内聚：
        business_limits / business_project_type_alias /
        business_slot_questions / business_deprecated_sources / business_catalogs
    每张表都带 industry，当前默认 industry=landscape，后续可横向扩展行业。
    """

    SCHEMA = "dc_business"

    def __init__(self, dsn: str | None = None, conn: object | None = None) -> None:
        self._dsn = dsn
        self._owns_conn = conn is None
        self._path = Path("postgres:dc_business")   # 仅用于继承方法判空，不读写文件
        self._data: Mapping[str, object] = {}
        self._limits = {}
        self._alias = {}
        self._questions = {}
        self._deprecated = ()
        self._catalog_set = SlotCatalogSet(catalogs=())
        self._duplicate_keys = []
        self._load_issue = ""
        self._loaded_mtime_ns = 0
        self._loaded_revision: tuple[object, ...] = ()
        if conn is not None:
            self.conn = conn
        else:
            import psycopg
            cfg = get_settings().postgres
            self.conn = psycopg.connect(dsn or cfg.psycopg_dsn,
                                        autocommit=True, connect_timeout=5)
        self._ensure_schema()
        self._reload()

    def _ensure_conn(self) -> None:
        if self.conn is None or getattr(self.conn, "closed", False):
            if not self._owns_conn:
                raise RuntimeError("外部注入的 PostgreSQL 连接已关闭")
            import psycopg
            self.conn = psycopg.connect(self._dsn or self._cfg_dsn(),
                                        autocommit=True, connect_timeout=5)

    @staticmethod
    def _cfg_dsn() -> str:
        from common.config import get_settings
        return get_settings().postgres.psycopg_dsn

    def close(self) -> None:
        if self._owns_conn and self.conn is not None and not getattr(self.conn, "closed", False):
            self.conn.close()

    def _ensure_schema(self) -> None:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.SCHEMA}")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS public.schema_migrations (
                    version    text PRIMARY KEY,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.business_limits (
                    industry    text NOT NULL,
                    limit_key   text NOT NULL,
                    clause_id   text NOT NULL,
                    metric      text NOT NULL,
                    threshold   double precision NOT NULL,
                    display     text NOT NULL,
                    rule_id     text NOT NULL,
                    scope       jsonb NOT NULL DEFAULT '[]'::jsonb,
                    op          text NOT NULL DEFAULT '>=',
                    unit        text NOT NULL DEFAULT '%',
                    updated_at  timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (industry, limit_key)
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.business_project_type_alias (
                    industry     text NOT NULL,
                    alias        text NOT NULL,
                    project_type text NOT NULL,
                    updated_at   timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (industry, alias)
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.business_slot_questions (
                    industry   text NOT NULL,
                    slot_name  text NOT NULL,
                    question   text NOT NULL,
                    updated_at timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (industry, slot_name)
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.business_deprecated_sources (
                    industry      text NOT NULL,
                    source_pattern text NOT NULL,
                    updated_at    timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (industry, source_pattern)
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.business_catalogs (
                    industry   text PRIMARY KEY,
                    payload    jsonb NOT NULL,
                    version    bigint NOT NULL DEFAULT 1,
                    updated_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                "INSERT INTO public.schema_migrations (version) VALUES (%s) "
                "ON CONFLICT (version) DO NOTHING",
                ("002_dc_business",),
            )

    @staticmethod
    def _json_value(value: object) -> object:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    def _reload(self) -> None:
        self._limits = {}
        self._alias = {}
        self._questions = {}
        self._deprecated = ()
        self._catalog_set = SlotCatalogSet(catalogs=())
        self._duplicate_keys = []
        self._load_issue = ""
        try:
            self._ensure_conn()
            with self.conn.cursor() as cur:
                cur.execute(
                    f"SELECT limit_key, clause_id, metric, threshold, display, "
                    f"rule_id, scope, op, unit FROM {self.SCHEMA}.business_limits "
                    "WHERE industry=%s ORDER BY limit_key",
                    (self.industry,),
                )
                limit_rows = cur.fetchall()
                cur.execute(
                    f"SELECT alias, project_type FROM {self.SCHEMA}.business_project_type_alias "
                    "WHERE industry=%s",
                    (self.industry,),
                )
                alias_rows = cur.fetchall()
                cur.execute(
                    f"SELECT slot_name, question FROM {self.SCHEMA}.business_slot_questions "
                    "WHERE industry=%s",
                    (self.industry,),
                )
                question_rows = cur.fetchall()
                cur.execute(
                    f"SELECT source_pattern FROM {self.SCHEMA}.business_deprecated_sources "
                    "WHERE industry=%s",
                    (self.industry,),
                )
                deprecated_rows = cur.fetchall()
                cur.execute(
                    f"SELECT payload FROM {self.SCHEMA}.business_catalogs WHERE industry=%s",
                    (self.industry,),
                )
                catalog_row = cur.fetchone()
            if not limit_rows and catalog_row is None:
                self._data = {}
                self._load_issue = "业务库为空：dc_business 尚未导入数据（请执行 center migrate）"
                return
            raw: dict[str, object] = {
                "limits": [
                    {"key": r[0], "clause_id": r[1], "metric": r[2],
                     "threshold": r[3], "display": r[4], "rule_id": r[5],
                     "scope": self._json_value(r[6]) or [],
                     "op": r[7], "unit": r[8]}
                    for r in limit_rows
                ],
                "project_type_alias": {r[0]: r[1] for r in alias_rows},
                "slot_questions": {r[0]: r[1] for r in question_rows},
                "deprecated_sources": [r[0] for r in deprecated_rows],
            }
            if catalog_row is not None:
                raw["catalog"] = self._json_value(catalog_row[0])
            self._data = raw
            self._apply(raw)
            self._loaded_revision = self.revision()
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            self._load_issue = f"业务库加载失败：{type(exc).__name__}: {exc}"
            self._data = {}

    def reload(self) -> None:
        self._reload()

    @property
    def industry(self) -> str:
        return "landscape"

    def revision(self) -> tuple[object, ...]:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                  (SELECT count(*) FROM {self.SCHEMA}.business_limits WHERE industry=%s),
                  (SELECT count(*) FROM {self.SCHEMA}.business_project_type_alias WHERE industry=%s),
                  (SELECT count(*) FROM {self.SCHEMA}.business_slot_questions WHERE industry=%s),
                  (SELECT count(*) FROM {self.SCHEMA}.business_deprecated_sources WHERE industry=%s),
                  (SELECT max(updated_at) FROM {self.SCHEMA}.business_catalogs WHERE industry=%s)
                """,
                (self.industry,) * 5,
            )
            row = cur.fetchone() or (0, 0, 0, 0, None)
        return ("postgres", int(row[0] or 0), int(row[1] or 0),
                int(row[2] or 0), int(row[3] or 0), str(row[4] or ""))

    def seed_from_payload(self, raw: Mapping[str, object]) -> int:
        """把一份业务配置整体替换进 dc_business（迁移/初始化专用，幂等）。"""
        catalog_raw = raw.get("catalog")
        if not isinstance(catalog_raw, Mapping):
            raise ValueError("业务配置缺少 catalog 对象")
        industry = str(catalog_raw.get("industry") or self.industry)
        limits = raw.get("limits") or []
        alias = raw.get("project_type_alias") or {}
        questions = raw.get("slot_questions") or {}
        deprecated = raw.get("deprecated_sources") or []
        if not isinstance(limits, list) or not isinstance(alias, Mapping) \
                or not isinstance(questions, Mapping) or not isinstance(deprecated, list):
            raise ValueError("业务配置 limits/alias/questions/deprecated 结构不正确")
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(f"DELETE FROM {self.SCHEMA}.business_limits WHERE industry=%s", (industry,))
                cur.execute(f"DELETE FROM {self.SCHEMA}.business_project_type_alias WHERE industry=%s", (industry,))
                cur.execute(f"DELETE FROM {self.SCHEMA}.business_slot_questions WHERE industry=%s", (industry,))
                cur.execute(f"DELETE FROM {self.SCHEMA}.business_deprecated_sources WHERE industry=%s", (industry,))
                for item in limits:
                    if not isinstance(item, Mapping):
                        continue
                    cur.execute(
                        f"""
                        INSERT INTO {self.SCHEMA}.business_limits
                            (industry, limit_key, clause_id, metric, threshold, display,
                             rule_id, scope, op, unit)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s)
                        """,
                        (industry, str(item.get("key") or ""),
                         str(item.get("clause_id") or ""), str(item.get("metric") or ""),
                         float(item.get("threshold", 0.0)), str(item.get("display") or ""),
                         str(item.get("rule_id") or ""),
                         json.dumps(item.get("scope") or [], ensure_ascii=False),
                         str(item.get("op") or ">="), str(item.get("unit") or "%")),
                    )
                for key, value in alias.items():
                    cur.execute(
                        f"INSERT INTO {self.SCHEMA}.business_project_type_alias "
                        "(industry, alias, project_type) VALUES (%s,%s,%s)",
                        (industry, str(key), str(value)),
                    )
                for key, value in questions.items():
                    cur.execute(
                        f"INSERT INTO {self.SCHEMA}.business_slot_questions "
                        "(industry, slot_name, question) VALUES (%s,%s,%s)",
                        (industry, str(key), str(value)),
                    )
                for value in deprecated:
                    cur.execute(
                        f"INSERT INTO {self.SCHEMA}.business_deprecated_sources "
                        "(industry, source_pattern) VALUES (%s,%s)",
                        (industry, str(value)),
                    )
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.business_catalogs (industry, payload, version)
                    VALUES (%s, %s::jsonb, 1)
                    ON CONFLICT (industry) DO UPDATE SET
                        payload = EXCLUDED.payload,
                        version = business_catalogs.version + 1,
                        updated_at = now()
                    """,
                    (industry, json.dumps(dict(catalog_raw), ensure_ascii=False)),
                )
        self._reload()
        return 1

    def seed_from_json(self, path: object = None) -> int:
        """显式迁移入口：读本地 business.json 一次并写入 dc_business。"""
        target = _business_json_path(path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("business.json 顶层必须是对象")
        return self.seed_from_payload(raw)

    def validate(self) -> list[str]:
        issues = super().validate()
        issues = [item.replace("business.json 存在重复键", "业务库存在重复键") for item in issues]
        try:
            self._ensure_conn()
            with self.conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        except _DB_ERRORS as exc:
            issues.append(f"PostgreSQL 业务库不可用：{exc}")
        return issues

    def capability(self) -> LibraryCapability:
        issues = self.validate()
        if self._load_issue:
            stage = "empty" if "为空" in self._load_issue else "error"
        elif any("PostgreSQL" in item for item in issues):
            stage = "error"
        elif issues:
            stage = "degraded"
        else:
            stage = "ready"
        caps: list[str] = []
        if not issues:
            if self._limits:
                caps.append("business.limit_lookup")
            if self._catalog_set.catalogs:
                caps.append("business.catalog_lookup")
            if self._questions:
                caps.append("business.slot_questions")
            if self._deprecated:
                caps.append("business.deprecated_check")
        guarantees: list[str] = []
        if stage == "ready":
            guarantees = [
                "限值、项目类型别名、槽位/话题目录、反问话术均来自 PostgreSQL dc_business schema",
                "业务库只读查询，不修改调用方数据",
            ]
        limitations: list[str] = []
        if stage == "empty":
            limitations.append("dc_business 为空，请执行迁移导入业务配置")
        elif stage == "error":
            limitations.append("dc_business 读取失败，请查看 issues 与数据库连通性")
        elif stage == "degraded":
            limitations.append("业务库存在校验问题，相关能力保证已暂停输出")
        facts: dict[str, object] = {
            "schema": self.SCHEMA,
            "tables": "business_limits,business_project_type_alias,business_slot_questions,"
                      "business_deprecated_sources,business_catalogs",
            "industry": self.industry,
            "topics": sum(len(c.topics) for c in self._catalog_set.catalogs),
            "slots": sum(len(c.slots) for c in self._catalog_set.catalogs),
        }
        counts = {
            "limits": len(self._limits),
            "slots": sum(len(c.slots) for c in self._catalog_set.catalogs),
            "topics": sum(len(c.topics) for c in self._catalog_set.catalogs),
            "slot_questions": len(self._questions),
            "deprecated_sources": len(self._deprecated),
        }
        return LibraryCapability(
            name=self.name, stage=stage, backend="postgres", counts=counts,
            facts=facts, capabilities=tuple(caps),
            guarantees=tuple(guarantees), limitations=tuple(limitations),
            issues=tuple(issues),
        )


__all__ = ["BusinessLibrary", "PgBusinessLibrary", "DEFAULT_BUSINESS_PATH"]
