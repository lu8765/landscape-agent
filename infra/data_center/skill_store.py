"""技能库：只存可调用技能目录（名称/描述/参数/风险/计算能力）。

运行期使用 PgSkillLibrary（dc_skills.skill_catalog）；本地 data/skills.json 仅测试/迁移。
工具实现代码仍在 modules/agent/tools；本库只做目录加载、校验、与执行核登记实现比对。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from common.config import ROOT_DIR
from common.types import LibraryCapability

DEFAULT_SKILLS_PATH = ROOT_DIR / "data" / "skills.json"


def _pg_errors() -> tuple[type[BaseException], ...]:
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


_DB_ERRORS = (OSError, RuntimeError, ValueError, TypeError,
              KeyError, AttributeError) + _pg_errors()


def _skills_json_path(path: object = None) -> Path:
    if path is None:
        return DEFAULT_SKILLS_PATH
    if isinstance(path, Path):
        return path
    return Path(str(path))


class SkillLibrary:
    """技能库实现（SkillPort）。"""

    name = "skills"

    def __init__(self, path: object = None) -> None:
        self._path = _skills_json_path(path)
        self._skills: dict[str, dict[str, object]] = {}
        self._load_issue = ""
        self._loaded_mtime_ns = 0
        self._implementations: Mapping[str, Mapping[str, object]] | None = None
        self._reload()

    def _reload(self) -> None:
        self._skills = {}
        self._load_issue = ""
        if not self._path.exists():
            self._load_issue = f"技能库文件不存在：{self._path.name}"
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping):
                self._load_issue = "技能库顶层必须是对象"
                return
            items = raw.get("skills") or []
            if not isinstance(items, list):
                self._load_issue = "技能库 skills 必须是数组"
                return
            for item in items:
                if isinstance(item, Mapping):
                    name = str(item.get("name") or "")
                    if name:
                        self._skills[name] = self._normalize_skill(item)
            self._loaded_mtime_ns = self._path.stat().st_mtime_ns
        except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
            self._load_issue = f"技能库加载失败：{type(exc).__name__}: {exc}"
            self._skills = {}

    @staticmethod
    def _normalize_skill(item: Mapping[str, object]) -> dict[str, object]:
        params_raw = item.get("parameters") or {}
        params: dict[str, object] = {}
        if isinstance(params_raw, Mapping):
            for key, value in params_raw.items():
                if isinstance(value, Mapping):
                    params[str(key)] = dict(value)
        calcs_raw = item.get("calculations") or []
        calcs: list[dict[str, object]] = []
        if isinstance(calcs_raw, list):
            for calc in calcs_raw:
                if isinstance(calc, Mapping):
                    calcs.append({
                        "metric": str(calc.get("metric") or ""),
                        "op": str(calc.get("op") or ""),
                        "inputs": [str(x) for x in (calc.get("inputs") or [])],
                        "arg_names": [str(x) for x in (calc.get("arg_names") or [])],
                    })
        required_raw = item.get("required") or []
        return {
            "name": str(item.get("name") or ""),
            "description": str(item.get("description") or ""),
            "risk": str(item.get("risk") or "read"),
            "required": [str(x) for x in required_raw] if isinstance(required_raw, list) else [],
            "parameters": params,
            "calculations": calcs,
        }

    def reload(self) -> None:
        self._reload()

    def list_skills(self) -> tuple[Mapping[str, object], ...]:
        return tuple(dict(self._skills[name]) for name in sorted(self._skills))

    def get(self, name: str) -> Mapping[str, object] | None:
        item = self._skills.get(str(name))
        return dict(item) if item is not None else None

    def bind_implementations(self, specs: Sequence[Mapping[str, object]]) -> None:
        """执行核启动时把自己登记的工具能力传给技能库，用于一致性比对。"""
        bound: dict[str, Mapping[str, object]] = {}
        for item in specs:
            name = str(item.get("name") or "")
            if name:
                bound[name] = item
        self._implementations = bound

    def revision(self) -> tuple[object, ...]:
        current = 0
        if self._path.exists():
            try:
                current = self._path.stat().st_mtime_ns
            except OSError:
                current = 0
        return ("json", self._loaded_mtime_ns, current,
                self._implementations is not None, self._load_issue)

    # ---------------------------------------------------------------- 校验/报告

    def validate(self) -> list[str]:
        issues: list[str] = []
        if self._load_issue:
            issues.append(self._load_issue)
        if not self._skills:
            issues.append("技能目录为空")
        for name, item in self._skills.items():
            if not item.get("description"):
                issues.append(f"技能 {name} 缺少 description")
            params = item.get("parameters")
            if not isinstance(params, Mapping) or not params:
                issues.append(f"技能 {name} 缺少 parameters 定义")
            required = item.get("required")
            if isinstance(required, list):
                for key in required:
                    if isinstance(params, Mapping) and key not in params:
                        issues.append(f"技能 {name} 的必填参数未在 parameters 登记：{key}")
            calcs = item.get("calculations") or []
            metrics: set[str] = set()
            if isinstance(calcs, list):
                for calc in calcs:
                    if not isinstance(calc, Mapping):
                        continue
                    metric = str(calc.get("metric") or "")
                    if not metric or not calc.get("op") or not calc.get("inputs"):
                        issues.append(f"技能 {name} 存在不完整的计算能力声明")
                    if metric in metrics:
                        issues.append(f"技能 {name} 计算指标重复：{metric}")
                    metrics.add(metric)
        if self._implementations is not None:
            registered = set(self._skills)
            implemented = set(self._implementations)
            for name in sorted(registered - implemented):
                issues.append(f"技能库登记但执行核未实现：{name}")
            for name in sorted(implemented - registered):
                issues.append(f"执行核已实现但技能库未登记：{name}")
            for name in sorted(registered & implemented):
                self._compare_skill(name, self._skills[name],
                                    self._implementations[name], issues)
        return issues

    @staticmethod
    def _compare_skill(name: str, declared: Mapping[str, object],
                       actual: Mapping[str, object], issues: list[str]) -> None:
        if str(declared.get("risk") or "") != str(actual.get("risk") or ""):
            issues.append(f"技能 {name} 风险级别与执行核实现不一致")
        if list(declared.get("required") or []) != list(actual.get("required") or []):
            issues.append(f"技能 {name} 必填参数与执行核实现不一致")
        declared_params = declared.get("parameters") or {}
        actual_params = actual.get("parameters") or {}
        if isinstance(declared_params, Mapping) and isinstance(actual_params, Mapping):
            if set(declared_params) != set(actual_params):
                issues.append(f"技能 {name} 参数集合与执行核实现不一致")
        declared_calcs = declared.get("calculations") or []
        actual_calcs = actual.get("calculations") or []
        declared_summary = sorted(
            (str(c.get("metric") or ""), str(c.get("op") or ""), tuple(c.get("inputs") or ()))
            for c in declared_calcs if isinstance(c, Mapping))
        actual_summary = sorted(
            (str(c.get("metric") or ""), str(c.get("op") or ""), tuple(c.get("inputs") or ()))
            for c in actual_calcs if isinstance(c, Mapping))
        if declared_summary != actual_summary:
            issues.append(f"技能 {name} 计算能力与执行核实现不一致")

    def capability(self) -> LibraryCapability:
        issues = self.validate()
        mtime_now = 0
        if self._path.exists():
            try:
                mtime_now = self._path.stat().st_mtime_ns
            except OSError as exc:
                issues.append(f"技能库文件状态读取失败：{exc}")
        if self._load_issue:
            stage = "empty" if not self._path.exists() else "error"
        elif issues:
            stage = "degraded"
        elif mtime_now and mtime_now != self._loaded_mtime_ns:
            stage = "stale"
        else:
            stage = "ready"
        caps: list[str] = []
        if self._implementations is not None and not issues and self._skills:
            caps.append("skill.catalog")
        guarantees: list[str] = []
        if stage == "ready":
            if self._implementations is not None:
                guarantees.append("技能目录声明的名称、参数、风险级别与执行核登记实现一致")
            guarantees.append("技能库只声明能力目录，不包含也不替换工具执行代码")
        limitations: list[str] = []
        if self._implementations is None:
            limitations.append("尚未绑定执行核实现，当前仅完成目录内部校验")
        if stage == "stale":
            limitations.append("技能数据文件已变更但尚未刷新")
        if stage in ("empty", "error", "degraded"):
            limitations.append("技能目录不完整，相关能力保证已暂停输出")
        calc_count = sum(len(item.get("calculations") or []) for item in self._skills.values())
        facts: dict[str, object] = {
            "source_file": self._path.name,
            "loaded_mtime_ns": self._loaded_mtime_ns,
            "current_mtime_ns": mtime_now,
            "skill_names": sorted(self._skills),
            "implementations_bound": self._implementations is not None,
        }
        counts = {"skills": len(self._skills), "calculations": calc_count}
        return LibraryCapability(
            name=self.name, stage=stage, backend="json", counts=counts,
            facts=facts, capabilities=tuple(caps),
            guarantees=tuple(guarantees), limitations=tuple(limitations),
            issues=tuple(issues),
        )


class PgSkillLibrary(SkillLibrary):
    """技能库 PostgreSQL 实现：固定落在 dc_skills.skill_catalog。"""

    SCHEMA = "dc_skills"

    def __init__(self, dsn: str | None = None, conn: object | None = None) -> None:
        self._dsn = dsn
        self._owns_conn = conn is None
        self._path = Path("postgres:dc_skills")
        self._skills: dict[str, dict[str, object]] = {}
        self._load_issue = ""
        self._loaded_mtime_ns = 0
        self._loaded_revision: tuple[object, ...] = ()
        self._implementations: Mapping[str, Mapping[str, object]] | None = None
        if conn is not None:
            self.conn = conn
        else:
            import psycopg
            from common.config import get_settings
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
            from common.config import get_settings
            self.conn = psycopg.connect(self._dsn or get_settings().postgres.psycopg_dsn,
                                        autocommit=True, connect_timeout=5)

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
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.skill_catalog (
                    name         text PRIMARY KEY,
                    description  text NOT NULL DEFAULT '',
                    risk         text NOT NULL DEFAULT 'read',
                    required     jsonb NOT NULL DEFAULT '[]'::jsonb,
                    parameters   jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                    calculations jsonb NOT NULL DEFAULT '[]'::jsonb,
                    version      bigint NOT NULL DEFAULT 1,
                    updated_at   timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                "INSERT INTO public.schema_migrations (version) VALUES (%s) "
                "ON CONFLICT (version) DO NOTHING",
                ("003_dc_skills",),
            )

    @staticmethod
    def _json_value(value: object, fallback: object) -> object:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return fallback
        return fallback if value is None else value

    def _reload(self) -> None:
        self._skills = {}
        self._load_issue = ""
        try:
            self._ensure_conn()
            with self.conn.cursor() as cur:
                cur.execute(
                    f"SELECT name, description, risk, required, parameters, calculations "
                    f"FROM {self.SCHEMA}.skill_catalog ORDER BY name"
                )
                rows = cur.fetchall()
            for row in rows:
                item = {
                    "name": row[0],
                    "description": row[1],
                    "risk": row[2],
                    "required": self._json_value(row[3], []),
                    "parameters": self._json_value(row[4], {}),
                    "calculations": self._json_value(row[5], []),
                }
                name = str(item.get("name") or "")
                if name:
                    self._skills[name] = self._normalize_skill(item)
            if not self._skills:
                self._load_issue = "技能目录为空：dc_skills 尚未导入数据（请执行 center migrate）"
            self._loaded_revision = self.revision()
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            self._load_issue = f"技能库加载失败：{type(exc).__name__}: {exc}"
            self._skills = {}

    def reload(self) -> None:
        self._reload()

    def revision(self) -> tuple[object, ...]:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT count(*), max(updated_at) FROM {self.SCHEMA}.skill_catalog"
            )
            row = cur.fetchone() or (0, None)
        return ("postgres", int(row[0] or 0), str(row[1] or ""),
                self._implementations is not None)

    def seed_from_payload(self, raw: Mapping[str, object]) -> int:
        """把技能目录整体替换进 dc_skills（幂等迁移/初始化专用）。"""
        items = raw.get("skills")
        if not isinstance(items, list):
            raise ValueError("技能配置缺少 skills 数组")
        self._ensure_conn()
        names: list[str] = []
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(f"DELETE FROM {self.SCHEMA}.skill_catalog")
                for item in items:
                    if not isinstance(item, Mapping):
                        continue
                    normalized = self._normalize_skill(item)
                    name = str(normalized.get("name") or "")
                    if not name:
                        continue
                    names.append(name)
                    cur.execute(
                        f"""
                        INSERT INTO {self.SCHEMA}.skill_catalog
                            (name, description, risk, required, parameters, calculations)
                        VALUES (%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb)
                        """,
                        (name, str(normalized.get("description") or ""),
                         str(normalized.get("risk") or "read"),
                         json.dumps(normalized.get("required") or [], ensure_ascii=False),
                         json.dumps(normalized.get("parameters") or {}, ensure_ascii=False),
                         json.dumps(normalized.get("calculations") or [], ensure_ascii=False)),
                    )
        self._reload()
        return len(names)

    def seed_from_json(self, path: object = None) -> int:
        target = _skills_json_path(path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("skills.json 顶层必须是对象")
        return self.seed_from_payload(raw)

    def validate(self) -> list[str]:
        issues = super().validate()
        try:
            self._ensure_conn()
            with self.conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        except _DB_ERRORS as exc:
            issues.append(f"PostgreSQL 技能库不可用：{exc}")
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
        if self._implementations is not None and not issues and self._skills:
            caps.append("skill.catalog")
        guarantees: list[str] = []
        if stage == "ready":
            if self._implementations is not None:
                guarantees.append("技能目录声明的名称、参数、风险级别与执行核登记实现一致")
            guarantees.append("技能库只声明能力目录，不包含也不替换工具执行代码")
        limitations: list[str] = []
        if self._implementations is None:
            limitations.append("尚未绑定执行核实现，当前仅完成目录内部校验")
        if stage in ("empty", "error", "degraded"):
            limitations.append("技能目录不完整，相关能力保证已暂停输出")
        calc_count = sum(len(item.get("calculations") or []) for item in self._skills.values())
        facts: dict[str, object] = {
            "schema": self.SCHEMA,
            "table": "skill_catalog",
            "skill_names": sorted(self._skills),
            "implementations_bound": self._implementations is not None,
        }
        counts = {"skills": len(self._skills), "calculations": calc_count}
        return LibraryCapability(
            name=self.name, stage=stage, backend="postgres", counts=counts,
            facts=facts, capabilities=tuple(caps),
            guarantees=tuple(guarantees), limitations=tuple(limitations),
            issues=tuple(issues),
        )


__all__ = ["SkillLibrary", "PgSkillLibrary", "DEFAULT_SKILLS_PATH"]
