"""会话库存储后端：运行期用 PgSessionLibrary（dc_sessions schema）；本地文件实现仅离线测试/迁移。

本地文件实现为进程内缓存 + JSON 落盘（单机多进程安全）；PostgreSQL 实现见文件后半：
working_cache 热缓存 + sessions/turns/summaries 长期原话与摘要分层。

步骤 6 接 LangGraph checkpointer 时，图快照走
modules/conversation/checkpointer.py（PostgresSaver）；
本模块负责的是「会话态」kept_slots / clarify_round / history_summary，
两者职责不重叠，接口签名长期不变：
    get_state(session_id) / save_state(id, state) / reset(id) / all_sessions()

────────────────────────────────────────────────────────────
多进程一致性设计（本文件的核心约束，改之前先读完）

    uvicorn --reload 会起 reloader 父进程 + worker 子进程；
    workers>1 或 gunicorn 下多进程并存。原实现有两处脆弱点：

    1. _load() 的 `_STORE 非空就 return` 短路：
       进程内缓存一旦建立就不再看盘，别的进程改了本进程永远看不见。
    2. _flush() 写全量 sessions.json：
       两进程各持一份 _STORE，后写的整体覆盖先写的，
       reload 瞬间可能把刚落的槽位盖掉。

本版三条对策（纯文件层，不引外部服务）：
    ─ 分文件：一会话一 JSON，写冲突面从「全库」降到「单会话」
    ─ 原子写：tempfile + os.replace（同盘 rename 原子），
      读方要么旧文件要么新文件，不会出现半截 JSON
    ─ mtime 感知：_load 不再无条件短路，按文件 mtime 判断，
      盘上更新就重读；未变化仍走缓存，保住性能

残留限制（切到 PG 会话后端后消失）：
    ─ 同一 session_id 被两进程「同时」写仍是 last-write-wins。
      分文件+原子写保证不损坏、不串数据，但不保证不丢更新。
    ─ 跨机部署（NFS/容器多副本）文件锁可能失效，须走 PG。
    ─ 调试槽位/facts 仍建议 APP_RELOAD=0，减少无谓进程切换。
────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Mapping, MutableMapping, Optional

from common.config import get_settings
from common.logger import warning
from common.types import LibraryCapability

_lock = threading.RLock()

#: 进程内缓存：session_id -> (state, 该文件上次观察到的 mtime)
#: 存 mtime 用于区分「缓存最新」与「盘上被别的进程改过」
_STORE: MutableMapping[str, tuple] = {}

_LEGACY_NAME = "sessions.json"
_SESS_DIR = "sessions"

def _blank() -> MutableMapping[str, object]:
    """一份新的空白会话态。每次调用都新建，避免共享模板被原地改写后污染所有会话。"""
    return {"history_summary": "", "kept_slots": {}, "clarify_round": 0,
            "working_memory": {}}


# ---------------------------------------------------------------- 路径


def _base_dir() -> Path:
    return get_settings().app.specs_dir.parent / _SESS_DIR


def _legacy_path() -> Path:
    return get_settings().app.specs_dir.parent / _LEGACY_NAME


def _safe_name(session_id: str) -> str:
    """session_id → 文件名。只留安全字符，防路径穿越。"""
    s = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(session_id))
    s = s.strip(".") or "default"
    return f"{s[:64]}.json"


def _path(session_id: str) -> Path:
    return _base_dir() / _safe_name(session_id)


# ---------------------------------------------------------------- 文件锁（跨平台尽力而为）


def _flock_acquire(fd) -> bool:
    try:  # pragma: no cover - 平台分支
        import msvcrt
        msvcrt.locking(fd.fileno(), msvcrt.LK_LOCK, 1)
        return True
    except (ImportError, OSError):
        pass
    try:  # pragma: no cover - 平台分支
        import fcntl
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        return True
    except (ImportError, OSError):
        pass
    return False


def _flock_release(fd) -> None:  # pragma: no cover - 平台分支
    try:
        import msvcrt
        msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)
        return
    except (ImportError, OSError):
        pass
    try:
        import fcntl
        fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass


# ---------------------------------------------------------------- 读写原语


def _read_file(path: Path) -> Optional[MutableMapping[str, object]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            if _flock_acquire(f):
                try:
                    data = json.load(f)
                finally:
                    _flock_release(f)
            else:
                data = json.load(f)
        return data if isinstance(data, dict) else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        warning("session_read_failed", path=str(path), error=str(exc))
        return None


def _write_file(path: Path, data: Mapping[str, object]) -> bool:
    """原子写：同目录临时文件 + os.replace 覆盖。"""
    fd = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=str(path.parent), prefix=".sess_", suffix=".tmp", delete=False,
        )
        json.dump(data, fd, ensure_ascii=False, indent=2)
        fd.flush()
        os.fsync(fd.fileno())
        tmp = Path(fd.name)
        fd.close()
        fd = None
        os.replace(tmp, path)
        return True
    except OSError as exc:
        warning("session_write_failed", path=str(path), error=str(exc))
        if fd is not None:
            try:
                Path(fd.name).unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


# ---------------------------------------------------------------- 旧库迁移


def _migrate_legacy() -> None:
    """旧版单文件 sessions.json → 分文件。只做一次，旧文件改名保留可回滚。"""
    legacy = _legacy_path()
    if not legacy.exists():
        return
    try:
        data = json.loads(legacy.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        warning("session_legacy_read_failed", error=str(exc))
        return
    if not isinstance(data, dict):
        return

    base = _base_dir()
    base.mkdir(parents=True, exist_ok=True)
    n = 0
    for sid, st in data.items():
        if not isinstance(st, dict):
            continue
        p = base / _safe_name(sid)
        if p.exists():
            continue
        if _write_file(p, st):
            n += 1
    try:
        legacy.rename(legacy.with_suffix(".json.migrated"))
    except OSError:
        pass
    if n:
        from common.logger import info
        info("session_legacy_migrated", count=n, dir=str(base))


_MIGRATED = False


def _ensure_migrate() -> None:
    global _MIGRATED
    if _MIGRATED:
        return
    with _lock:
        if _MIGRATED:
            return
        _migrate_legacy()
        _MIGRATED = True


# ---------------------------------------------------------------- 对外接口（签名不变）


def get_state(session_id: str) -> MutableMapping[str, object]:
    """取会话态。返回深拷贝副本，调用方原地改不会污染进程缓存。"""
    _ensure_migrate()
    sid = str(session_id or "default")
    path = _path(sid)

    with _lock:
        cached = _STORE.get(sid)
        disk_mtime = _mtime(path)

        if cached is not None:
            state, seen_mtime = cached
            if abs(disk_mtime - seen_mtime) < 1e-6:
                return copy.deepcopy(state)
            fresh = _read_file(path) if path.exists() else None
            if fresh is not None:
                merged = {**_blank(), **fresh}
                if not isinstance(merged.get("kept_slots"), dict):
                    merged["kept_slots"] = {}
                if not isinstance(merged.get("working_memory"), dict):
                    merged["working_memory"] = {}
                _STORE[sid] = (copy.deepcopy(merged), disk_mtime)
                return copy.deepcopy(merged)
            return copy.deepcopy(state)

        data = _read_file(path) if path.exists() else None
        state = {**_blank(), **(data or {})}
        if not isinstance(state.get("kept_slots"), dict):
            state["kept_slots"] = {}
        if not isinstance(state.get("working_memory"), dict):
            state["working_memory"] = {}
        _STORE[sid] = (copy.deepcopy(state), disk_mtime)
        return copy.deepcopy(state)


def save_state(session_id: str, state: Mapping[str, object]) -> None:
    """合并写字段：只覆盖本次传入的字段，其余字段从缓存/磁盘保留。"""
    _ensure_migrate()
    sid = str(session_id or "default")
    path = _path(sid)

    with _lock:
        cached = _STORE.get(sid)
        if cached is not None:
            base = {**_blank(), **copy.deepcopy(dict(cached[0]))}
        else:
            disk = _read_file(path) if path.exists() else None
            base = {**_blank(), **copy.deepcopy(disk or {})}
        payload = {**_blank(), **copy.deepcopy(base)}
        incoming = dict(state or {})
        for key, value in incoming.items():
            if key == "kept_slots":
                old_slots = payload.get("kept_slots")
                if not isinstance(old_slots, dict):
                    old_slots = {}
                new_slots = dict(value) if isinstance(value, Mapping) else {}
                payload["kept_slots"] = {**old_slots, **new_slots}
            elif key == "working_memory":
                old_memory = payload.get("working_memory")
                if not isinstance(old_memory, dict):
                    old_memory = {}
                new_memory = dict(value) if isinstance(value, Mapping) else {}
                payload["working_memory"] = {**old_memory, **new_memory}
            elif key == "clarify_round":
                try:
                    old_round = int(payload.get("clarify_round") or 0)
                    new_round = int(value or 0)
                    payload["clarify_round"] = max(old_round, new_round)
                except (TypeError, ValueError):
                    payload["clarify_round"] = 0
            else:
                payload[key] = copy.deepcopy(value)
        payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
        if not isinstance(payload.get("kept_slots"), dict):
            payload["kept_slots"] = {}
        if not isinstance(payload.get("working_memory"), dict):
            payload["working_memory"] = {}
        if _write_file(path, payload):
            _STORE[sid] = (copy.deepcopy(payload), _mtime(path))
        else:
            _STORE[sid] = (copy.deepcopy(payload), _mtime(path))
            warning("session_save_degraded", sid=sid,
                    note="写入失败，本次仅保留进程内缓存")


def save_turn(session_id: str, kept_slots: Mapping[str, object],
              working_memory: Mapping[str, object], clarify_round: int,
              turn: Mapping[str, object] | None = None) -> None:
    """按「一轮对话」整快照落盘：kept_slots / working_memory / clarify_round。

    与 save_state 的区别（别混用）：
        save_state —— 字段合并写，适合零散更新单个字段；
        save_turn  —— 整轮快照写，话题切换时能真正丢弃旧话题的槽位，
                      working_memory 也能随轮次覆盖而不是只增不减。
    """
    _ = turn  # 本地文件实现仅用于离线测试/迁移，不保存原话缓存
    _ensure_migrate()
    sid = str(session_id or "default")
    path = _path(sid)
    payload = {**_blank(),
               "kept_slots": {str(k): str(v) for k, v in (kept_slots or {}).items()},
               "working_memory": {str(k): str(v) for k, v in (working_memory or {}).items()},
               "clarify_round": int(clarify_round or 0),
               "updated_at": datetime.now().isoformat(timespec="seconds")}
    with _lock:
        if _write_file(path, payload):
            _STORE[sid] = (copy.deepcopy(payload), _mtime(path))
        else:
            _STORE[sid] = (copy.deepcopy(payload), _mtime(path))
            warning("session_save_degraded", sid=sid,
                    note="写入失败，本次仅保留进程内缓存")


def reset(session_id: str) -> None:
    sid = str(session_id or "default")
    with _lock:
        _STORE.pop(sid, None)
        p = _path(sid)
        try:
            p.unlink(missing_ok=True)
        except OSError as exc:
            warning("session_reset_failed", path=str(p), error=str(exc))


def all_sessions() -> MutableMapping[str, MutableMapping[str, object]]:
    """列出全部会话。扫目录，不依赖缓存——多进程下缓存只是局部视图。"""
    _ensure_migrate()
    with _lock:
        base = _base_dir()
        out: MutableMapping[str, MutableMapping[str, object]] = {}
        if not base.exists():
            return out
        for p in sorted(base.glob("*.json")):
            if p.name.startswith("."):
                continue
            data = _read_file(p)
            if data is not None:
                out[p.stem] = copy.deepcopy({**_blank(), **data})
        return out


def stats() -> Mapping[str, object]:
    """运维用：缓存/文件规模与 pid，排查多进程问题。"""
    with _lock:
        base = _base_dir()
        files = list(base.glob("*.json")) if base.exists() else []
        return {
            "backend": "file-sharded",
            "cached_sessions": len(_STORE),
            "files_on_disk": len([f for f in files if not f.name.startswith(".")]),
            "dir": str(base),
            "legacy_migrated": _MIGRATED,
            "pid": os.getpid(),
        }



# ---------------------------------------------------------------- 端口实现


class SessionLibrary:
    """会话库实现（SessionPort）：包装文件存储模块并提供能力报告。"""

    name = "sessions"

    @property
    def storage_dir(self) -> Path:
        """当前会话落盘目录（能力报告缓存指纹使用）。"""
        return _base_dir()

    def get(self, session_id: str) -> dict[str, object]:
        return dict(get_state(session_id))

    def save(self, session_id: str, state: Mapping[str, object]) -> None:
        save_state(session_id, state)

    def save_turn(self, session_id: str, kept_slots: Mapping[str, object],
                  working_memory: Mapping[str, object], clarify_round: int,
                  turn: Mapping[str, object] | None = None) -> None:
        save_turn(session_id, kept_slots, working_memory, clarify_round, turn)

    def latest_summary(self, session_id: str) -> str:
        state = get_state(session_id)
        memory = state.get("working_memory") or {}
        if isinstance(memory, Mapping):
            text = str(memory.get("history_summary") or "")
            if text:
                return text
        return str(state.get("history_summary") or "")

    def flush(self, session_id: str,
              summary: str | None = None) -> dict[str, object]:
        _ = session_id, summary
        return {"archived_turns": 0, "summary_updated": False}

    def archive_idle(self, idle_seconds: int | None = None) -> int:
        _ = idle_seconds
        return 0

    def cleanup(self, retention_days: int | None = None) -> dict[str, object]:
        _ = retention_days
        return {"expired_cache": 0, "deleted_turns": 0, "deleted_summaries": 0}

    def flush_all(self) -> dict[str, object]:
        return {"sessions": 0, "archived_turns": 0}

    def revision(self) -> tuple[object, ...]:
        base = _base_dir()
        entries: list[object] = []
        if base.exists():
            try:
                for path in sorted(base.glob("*.json")):
                    stat = path.stat()
                    entries.append((path.name, stat.st_mtime_ns, stat.st_size))
            except OSError:
                entries.append(("stat_error",))
        return ("file-sharded", len(_STORE), tuple(entries))

    def close(self) -> None:
        return None

    def reset(self, session_id: str) -> None:
        reset(session_id)

    def all_sessions(self) -> dict[str, dict[str, object]]:
        return {key: dict(value) for key, value in all_sessions().items()}

    def validate(self) -> list[str]:
        issues: list[str] = []
        base = _base_dir()
        try:
            base.mkdir(parents=True, exist_ok=True)
            probe = base / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError as exc:
            issues.append(f"会话目录不可写：{exc}")
            return issues
        for path in sorted(base.glob("*.json")):
            if path.name.startswith("."):
                continue
            data = _read_file(path)
            if data is None:
                issues.append(f"会话文件损坏或不可读：{path.name}")
        return issues

    def capability(self) -> LibraryCapability:
        issues = self.validate()
        stage = "ready" if not issues else "degraded"
        caps: tuple[str, ...] = ()
        guarantees: tuple[str, ...] = ()
        if stage == "ready":
            caps = ("session.merge_write", "session.turn_snapshot")
            guarantees = (
                "save_state 只覆盖本次传入字段，不会清空已有 working_memory / history_summary",
                "get_state 返回深拷贝副本，调用方原地修改不污染进程缓存",
                "save_turn 整轮快照写回，可丢弃旧话题槽位",
            )
        limitations = (
            "本地文件会话存储：单机可用，多进程同一会话并发写为 last-write-wins",
            "多副本部署需在装配层替换为 PostgreSQL 会话后端",
        )
        base = _base_dir()
        counts = {"cached_sessions": len(_STORE)}
        try:
            facts = {
                "backend": "file-sharded",
                "dir": str(base),
                "files_on_disk": len(list(base.glob("*.json"))) if base.exists() else 0,
                "legacy_migrated": _MIGRATED,
            }
        except OSError:
            facts = {"backend": "file-sharded", "dir": str(base)}
        return LibraryCapability(
            name=self.name, stage=stage, backend="file-sharded", counts=counts,
            facts=facts, capabilities=caps, guarantees=guarantees,
            limitations=limitations, issues=tuple(issues),
        )


# ---------------------------------------------------------------- PostgreSQL 会话库


def _session_pg_errors() -> tuple[type[BaseException], ...]:
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


_SESSION_DB_ERRORS = (OSError, RuntimeError, ValueError, TypeError,
                      KeyError, AttributeError) + _session_pg_errors()


class PgSessionLibrary:
    """会话库 PostgreSQL 实现：热缓存 working_cache + 长期 turns/summaries。

    数据分层：
        热缓存  dc_sessions.working_cache  当前会话态 + 未归档原话轮次，TTL 过期
        长期表  dc_sessions.sessions       会话快照与滚动摘要
                dc_sessions.turns          每轮 user/assistant 原话（事实源，不可变）
                dc_sessions.summaries      带覆盖轮次的摘要版本（压缩上下文）

    每轮写缓存；累计到 flush_turns 或显式 flush/空闲过期时，先把原话写 turns、
    生成摘要写 summaries/sessions，再清空缓存中的未归档轮次。
    """

    name = "sessions"
    SCHEMA = "dc_sessions"

    def __init__(self, dsn: str | None = None, conn: object | None = None,
                 ttl_seconds: int | None = None, flush_turns: int | None = None,
                 retention_days: int | None = None,
                 keep_summaries: int | None = None) -> None:
        cfg = get_settings().session
        self._dsn = dsn
        self._owns_conn = conn is None
        self._ttl = int(cfg.cache_ttl_seconds if ttl_seconds is None else ttl_seconds)
        self._flush_turns = int(cfg.flush_turns if flush_turns is None else flush_turns)
        self._retention_days = int(cfg.retention_days if retention_days is None else retention_days)
        self._keep_summaries = int(cfg.keep_summaries if keep_summaries is None else keep_summaries)
        if conn is not None:
            self.conn = conn
        else:
            import psycopg
            pg_cfg = get_settings().postgres
            self.conn = psycopg.connect(dsn or pg_cfg.psycopg_dsn,
                                        autocommit=True, connect_timeout=5)
        self._ensure_schema()

    def _ensure_conn(self) -> None:
        if self.conn is None or getattr(self.conn, "closed", False):
            if not self._owns_conn:
                raise RuntimeError("外部注入的 PostgreSQL 连接已关闭")
            import psycopg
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
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.working_cache (
                    session_id    text PRIMARY KEY,
                    state         jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                    pending_turns jsonb NOT NULL DEFAULT '[]'::jsonb,
                    turn_no       integer NOT NULL DEFAULT 0,
                    version       bigint NOT NULL DEFAULT 1,
                    updated_at    timestamptz NOT NULL DEFAULT now(),
                    expires_at    timestamptz NOT NULL
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_session_cache_expires "
                f"ON {self.SCHEMA}.working_cache (expires_at)"
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.sessions (
                    session_id      text PRIMARY KEY,
                    state           jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                    kept_slots      jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                    working_memory  jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                    clarify_round   integer NOT NULL DEFAULT 0,
                    rolling_summary text NOT NULL DEFAULT '',
                    summary_turn_no integer NOT NULL DEFAULT 0,
                    last_turn_no    integer NOT NULL DEFAULT 0,
                    created_at      timestamptz NOT NULL DEFAULT now(),
                    updated_at      timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.turns (
                    id          bigserial PRIMARY KEY,
                    session_id  text NOT NULL,
                    turn_no     integer NOT NULL,
                    role        text NOT NULL CHECK (role IN ('user', 'assistant')),
                    raw_text    text NOT NULL DEFAULT '',
                    meta        jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at  timestamptz NOT NULL DEFAULT now(),
                    UNIQUE (session_id, turn_no, role)
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_session_turns_order "
                f"ON {self.SCHEMA}.turns (session_id, turn_no)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_session_turns_created "
                f"ON {self.SCHEMA}.turns (created_at)"
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.summaries (
                    id                bigserial PRIMARY KEY,
                    session_id        text NOT NULL,
                    summary           text NOT NULL,
                    covered_from_turn integer NOT NULL,
                    covered_to_turn   integer NOT NULL,
                    created_at        timestamptz NOT NULL DEFAULT now(),
                    UNIQUE (session_id, covered_to_turn)
                )
                """
            )
            cur.execute(
                "INSERT INTO public.schema_migrations (version) VALUES (%s) "
                "ON CONFLICT (version) DO NOTHING",
                ("004_dc_sessions",),
            )

    # ---------------------------------------------------------------- 纯函数辅助

    @staticmethod
    def _sid(session_id: str) -> str:
        return str(session_id or "default")

    @staticmethod
    def _blank_state() -> dict[str, object]:
        return {"history_summary": "", "kept_slots": {}, "clarify_round": 0,
                "working_memory": {}}

    @staticmethod
    def _normalize_state(raw: object) -> dict[str, object]:
        source = raw if isinstance(raw, Mapping) else {}
        state: dict[str, object] = copy.deepcopy(dict(source))
        for key, value in PgSessionLibrary._blank_state().items():
            state.setdefault(key, value)
        if not isinstance(state.get("kept_slots"), dict):
            state["kept_slots"] = {}
        if not isinstance(state.get("working_memory"), dict):
            state["working_memory"] = {}
        try:
            state["clarify_round"] = int(state.get("clarify_round") or 0)
        except (TypeError, ValueError):
            state["clarify_round"] = 0
        return state

    @staticmethod
    def _merge_state(base: Mapping[str, object],
                     incoming: Mapping[str, object]) -> dict[str, object]:
        payload = PgSessionLibrary._normalize_state(base)
        for key, value in incoming.items():
            if key == "kept_slots":
                old = payload.get("kept_slots") if isinstance(payload.get("kept_slots"), dict) else {}
                payload["kept_slots"] = {**dict(old), **dict(value)} if isinstance(value, Mapping) else dict(old)
            elif key == "working_memory":
                old = payload.get("working_memory") if isinstance(payload.get("working_memory"), dict) else {}
                payload["working_memory"] = {**dict(old), **dict(value)} if isinstance(value, Mapping) else dict(old)
            elif key == "clarify_round":
                try:
                    payload["clarify_round"] = max(int(payload.get("clarify_round") or 0), int(value or 0))
                except (TypeError, ValueError):
                    payload["clarify_round"] = 0
            else:
                payload[key] = copy.deepcopy(value)
        payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
        return PgSessionLibrary._normalize_state(payload)

    @staticmethod
    def _json_text(value: object) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)

    @staticmethod
    def _json_value(value: object, fallback: object) -> object:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return fallback
        return fallback if value is None else value

    @staticmethod
    def _truncate(text: object, limit: int) -> str:
        value = " ".join(str(text or "").split())
        if len(value) <= limit:
            return value
        return value[:max(limit - 1, 0)] + "…"

    def _build_summary(self, state: Mapping[str, object],
                       pending: list[dict[str, object]],
                       previous: str = "") -> str:
        """确定性模板摘要：不依赖 LLM，LLM 不可用时仍能稳定归档。"""
        slots = state.get("kept_slots") if isinstance(state.get("kept_slots"), dict) else {}
        memory = state.get("working_memory") if isinstance(state.get("working_memory"), dict) else {}
        topic = str(memory.get("topic") or "")
        turns = [item for item in pending if int(item.get("turn_no") or 0) > 0]
        lines: list[str] = []
        if previous:
            lines.append("历史摘要：" + self._truncate(previous, 360))
        lines.append("主题：" + (topic or "未识别"))
        if slots:
            pairs = "；".join(f"{key}={slots[key]}" for key in sorted(slots, key=str))
            lines.append("已确认槽位：" + pairs)
        if turns:
            first = int(turns[0].get("turn_no") or 0)
            last = int(turns[-1].get("turn_no") or 0)
            lines.append(f"覆盖轮次：第 {first}-{last} 轮，共 {len(turns)} 轮")
            last_user = next((str(t.get("user_text") or "") for t in reversed(turns)
                              if str(t.get("user_text") or "")), "")
            last_reply = next((str(t.get("assistant_text") or "") for t in reversed(turns)
                               if str(t.get("assistant_text") or "")), "")
            if last_user:
                lines.append("最近用户：" + self._truncate(last_user, 160))
            if last_reply:
                lines.append("最近回复：" + self._truncate(last_reply, 220))
        return "\n".join(lines)[:2000]

    # ---------------------------------------------------------------- 读/写缓存

    def get(self, session_id: str) -> dict[str, object]:
        sid = self._sid(session_id)
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT state FROM {self.SCHEMA}.working_cache WHERE session_id=%s",
                (sid,),
            )
            row = cur.fetchone()
            if row is not None:
                return self._normalize_state(self._json_value(row[0], {}))
            cur.execute(
                f"SELECT state, rolling_summary, summary_turn_no, last_turn_no "
                f"FROM {self.SCHEMA}.sessions WHERE session_id=%s",
                (sid,),
            )
            row = cur.fetchone()
        if row is None:
            return self._blank_state()
        state = self._normalize_state(self._json_value(row[0], {}))
        summary = str(row[1] or "")
        memory = state.get("working_memory")
        if isinstance(memory, dict) and summary and not memory.get("history_summary"):
            memory["history_summary"] = summary
            state["history_summary"] = summary
        return state

    def latest_summary(self, session_id: str) -> str:
        sid = self._sid(session_id)
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT rolling_summary FROM {self.SCHEMA}.sessions WHERE session_id=%s",
                (sid,),
            )
            row = cur.fetchone()
            if row is not None and str(row[0] or ""):
                return str(row[0])
            cur.execute(
                f"SELECT summary FROM {self.SCHEMA}.summaries WHERE session_id=%s "
                "ORDER BY covered_to_turn DESC LIMIT 1",
                (sid,),
            )
            row = cur.fetchone()
        return str(row[0]) if row else ""

    def list_turns(self, session_id: str, limit: int = 100) -> list[dict[str, object]]:
        sid = self._sid(session_id)
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT turn_no, role, raw_text, meta, created_at FROM {self.SCHEMA}.turns "
                "WHERE session_id=%s ORDER BY turn_no DESC, CASE role WHEN 'user' THEN 0 ELSE 1 END "
                "LIMIT %s",
                (sid, max(1, int(limit))),
            )
            rows = cur.fetchall()
        out = [{
            "turn_no": int(row[0]), "role": str(row[1]),
            "raw_text": str(row[2] or ""),
            "meta": self._json_value(row[3], {}),
            "created_at": str(row[4] or ""),
        } for row in rows]
        out.reverse()
        return out

    def save(self, session_id: str, state: Mapping[str, object]) -> None:
        sid = self._sid(session_id)
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    f"SELECT state, pending_turns, turn_no FROM {self.SCHEMA}.working_cache "
                    "WHERE session_id=%s FOR UPDATE",
                    (sid,),
                )
                row = cur.fetchone()
                if row is not None:
                    base = self._normalize_state(self._json_value(row[0], {}))
                    pending = self._json_value(row[1], [])
                    turn_no = int(row[2] or 0)
                else:
                    cur.execute(
                        f"SELECT state, last_turn_no FROM {self.SCHEMA}.sessions WHERE session_id=%s",
                        (sid,),
                    )
                    old = cur.fetchone()
                    base = self._normalize_state(self._json_value(old[0], {}) if old else {})
                    pending = []
                    turn_no = int(old[1] or 0) if old else 0
                merged = self._merge_state(base, state)
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.working_cache
                        (session_id, state, pending_turns, turn_no, version, expires_at)
                    VALUES (%s, %s::jsonb, %s::jsonb, %s, 1,
                            now() + make_interval(secs => %s))
                    ON CONFLICT (session_id) DO UPDATE SET
                        state = EXCLUDED.state,
                        pending_turns = EXCLUDED.pending_turns,
                        turn_no = EXCLUDED.turn_no,
                        version = working_cache.version + 1,
                        updated_at = now(),
                        expires_at = EXCLUDED.expires_at
                    """,
                    (sid, self._json_text(merged), self._json_text(pending),
                     turn_no, self._ttl),
                )

    def save_turn(self, session_id: str, kept_slots: Mapping[str, object],
                  working_memory: Mapping[str, object], clarify_round: int,
                  turn: Mapping[str, object] | None = None) -> None:
        sid = self._sid(session_id)
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    f"SELECT pending_turns, turn_no FROM {self.SCHEMA}.working_cache "
                    "WHERE session_id=%s FOR UPDATE",
                    (sid,),
                )
                row = cur.fetchone()
                if row is not None:
                    pending = self._json_value(row[0], [])
                    turn_no = int(row[1] or 0)
                else:
                    cur.execute(
                        f"SELECT last_turn_no FROM {self.SCHEMA}.sessions WHERE session_id=%s",
                        (sid,),
                    )
                    old = cur.fetchone()
                    pending = []
                    turn_no = int(old[0] or 0) if old else 0
                if not isinstance(pending, list):
                    pending = []
                state = self._blank_state()
                state["kept_slots"] = {str(k): str(v) for k, v in (kept_slots or {}).items()}
                state["working_memory"] = {str(k): str(v) for k, v in (working_memory or {}).items()}
                state["clarify_round"] = int(clarify_round or 0)
                state["updated_at"] = datetime.now().isoformat(timespec="seconds")
                if turn is not None:
                    turn_no += 1
                    pending.append({
                        "turn_no": turn_no,
                        "user_text": str(turn.get("user_text") or ""),
                        "assistant_text": str(turn.get("assistant_text") or ""),
                        "meta": dict(turn.get("meta") or {}) if isinstance(turn.get("meta"), Mapping) else {},
                    })
                archived: list[dict[str, object]] = []
                if len(pending) >= self._flush_turns and pending:
                    state, archived = self._archive_locked(cur, sid, state, pending, turn_no)
                    pending = []
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.working_cache
                        (session_id, state, pending_turns, turn_no, version, expires_at)
                    VALUES (%s, %s::jsonb, %s::jsonb, %s, 1,
                            now() + make_interval(secs => %s))
                    ON CONFLICT (session_id) DO UPDATE SET
                        state = EXCLUDED.state,
                        pending_turns = EXCLUDED.pending_turns,
                        turn_no = EXCLUDED.turn_no,
                        version = working_cache.version + 1,
                        updated_at = now(),
                        expires_at = EXCLUDED.expires_at
                    """,
                    (sid, self._json_text(state), self._json_text(pending),
                     turn_no, self._ttl),
                )
        _ = archived

    # ---------------------------------------------------------------- 归档/摘要

    def _archive_locked(self, cur: object, sid: str, state: Mapping[str, object],
                        pending: list[dict[str, object]], turn_no: int,
                        override_summary: str | None = None) -> tuple[dict[str, object], list[dict[str, object]]]:
        """在调用方事务内：原话落 turns → 摘要落 summaries → 更新 sessions。

        返回 (更新后的 state, 已归档轮次列表)；调用方负责清空缓存 pending。
        """
        cur.execute(
            f"SELECT rolling_summary, last_turn_no FROM {self.SCHEMA}.sessions "
            "WHERE session_id=%s FOR UPDATE",
            (sid,),
        )
        existing = cur.fetchone()
        previous_summary = str(existing[0] or "") if existing else ""
        old_last = int(existing[1] or 0) if existing else 0
        turns = [item for item in pending if isinstance(item, Mapping)
                 and int(item.get("turn_no") or 0) > 0]
        turns.sort(key=lambda item: int(item.get("turn_no") or 0))
        summary = previous_summary
        covered_from = 0
        covered_to = old_last
        if turns:
            for item in turns:
                number = int(item.get("turn_no") or 0)
                meta_text = self._json_text(item.get("meta") or {})
                user_text = str(item.get("user_text") or "")
                reply_text = str(item.get("assistant_text") or "")
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.turns
                        (session_id, turn_no, role, raw_text, meta)
                    VALUES (%s,%s,'user',%s,%s::jsonb)
                    ON CONFLICT (session_id, turn_no, role) DO NOTHING
                    """,
                    (sid, number, user_text, meta_text),
                )
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.turns
                        (session_id, turn_no, role, raw_text, meta)
                    VALUES (%s,%s,'assistant',%s,%s::jsonb)
                    ON CONFLICT (session_id, turn_no, role) DO NOTHING
                    """,
                    (sid, number, reply_text, meta_text),
                )
            covered_from = int(turns[0].get("turn_no") or 0)
            covered_to = int(turns[-1].get("turn_no") or 0)
            summary = (override_summary if override_summary is not None
                       else self._build_summary(state, list(turns), previous_summary))
            cur.execute(
                f"""
                INSERT INTO {self.SCHEMA}.summaries
                    (session_id, summary, covered_from_turn, covered_to_turn)
                VALUES (%s,%s,%s,%s)
                ON CONFLICT (session_id, covered_to_turn) DO UPDATE SET
                    summary = EXCLUDED.summary,
                    covered_from_turn = EXCLUDED.covered_from_turn,
                    created_at = now()
                """,
                (sid, summary, covered_from, covered_to),
            )
        elif override_summary is not None:
            summary = override_summary
        new_state = self._normalize_state(state)
        memory = new_state.get("working_memory")
        if isinstance(memory, dict) and summary:
            memory["history_summary"] = summary
            new_state["history_summary"] = summary
        new_state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        new_last = max(old_last, turn_no, covered_to)
        cur.execute(
            f"""
            INSERT INTO {self.SCHEMA}.sessions
                (session_id, state, kept_slots, working_memory, clarify_round,
                 rolling_summary, summary_turn_no, last_turn_no)
            VALUES (%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s,%s,%s)
            ON CONFLICT (session_id) DO UPDATE SET
                state = EXCLUDED.state,
                kept_slots = EXCLUDED.kept_slots,
                working_memory = EXCLUDED.working_memory,
                clarify_round = EXCLUDED.clarify_round,
                rolling_summary = EXCLUDED.rolling_summary,
                summary_turn_no = EXCLUDED.summary_turn_no,
                last_turn_no = GREATEST(sessions.last_turn_no, EXCLUDED.last_turn_no),
                updated_at = now()
            """,
            (sid, self._json_text(new_state),
             self._json_text(new_state.get("kept_slots") or {}),
             self._json_text(new_state.get("working_memory") or {}),
             int(new_state.get("clarify_round") or 0),
             summary, covered_to, new_last),
        )
        return new_state, turns

    def flush(self, session_id: str,
              summary: str | None = None) -> dict[str, object]:
        sid = self._sid(session_id)
        self._ensure_conn()
        archived_turns = 0
        covered_to = 0
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    f"SELECT state, pending_turns, turn_no FROM {self.SCHEMA}.working_cache "
                    "WHERE session_id=%s FOR UPDATE",
                    (sid,),
                )
                row = cur.fetchone()
                if row is None:
                    return {"archived_turns": 0, "summary_updated": False}
                state = self._normalize_state(self._json_value(row[0], {}))
                pending = self._json_value(row[1], [])
                turn_no = int(row[2] or 0)
                if not isinstance(pending, list):
                    pending = []
                new_state, turns = self._archive_locked(
                    cur, sid, state, pending, turn_no, override_summary=summary)
                archived_turns = len(turns)
                covered_to = int(turns[-1].get("turn_no") or 0) if turns else 0
                cur.execute(
                    f"""
                    UPDATE {self.SCHEMA}.working_cache
                    SET state=%s::jsonb, pending_turns='[]'::jsonb,
                        version=version+1, updated_at=now(),
                        expires_at=now() + make_interval(secs => %s)
                    WHERE session_id=%s
                    """,
                    (self._json_text(new_state), self._ttl, sid),
                )
        return {"archived_turns": archived_turns,
                "summary_updated": bool(turns) or summary is not None,
                "covered_to": covered_to}

    def flush_all(self) -> dict[str, object]:
        """进程关闭前把所有热缓存归档到长期表（不删缓存，下次启动可继续读）。"""
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT session_id FROM {self.SCHEMA}.working_cache ORDER BY session_id")
            ids = [str(row[0]) for row in cur.fetchall()]
        archived = 0
        for sid in ids:
            result = self.flush(sid)
            archived += int(result.get("archived_turns") or 0)
        return {"sessions": len(ids), "archived_turns": archived}

    def archive_idle(self, idle_seconds: int | None = None) -> int:
        """把空闲超时的热缓存先归档再移出缓存；长期数据仍保留在 sessions/turns。"""
        ttl = self._ttl if idle_seconds is None else int(idle_seconds)
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT session_id FROM {self.SCHEMA}.working_cache "
                "WHERE updated_at <= now() - make_interval(secs => %s) "
                "ORDER BY updated_at",
                (ttl,),
            )
            ids = [str(row[0]) for row in cur.fetchall()]
        count = 0
        for sid in ids:
            with self.conn.transaction():
                with self.conn.cursor() as cur:
                    cur.execute(
                        f"SELECT state, pending_turns, turn_no FROM {self.SCHEMA}.working_cache "
                        "WHERE session_id=%s AND updated_at <= now() - make_interval(secs => %s) "
                        "FOR UPDATE",
                        (sid, ttl),
                    )
                    row = cur.fetchone()
                    if row is None:
                        continue
                    state = self._normalize_state(self._json_value(row[0], {}))
                    pending = self._json_value(row[1], [])
                    turn_no = int(row[2] or 0)
                    if not isinstance(pending, list):
                        pending = []
                    self._archive_locked(cur, sid, state, pending, turn_no)
                    cur.execute(
                        f"DELETE FROM {self.SCHEMA}.working_cache WHERE session_id=%s",
                        (sid,),
                    )
                    count += 1
        return count

    def cleanup(self, retention_days: int | None = None) -> dict[str, object]:
        """生命周期清理：过期缓存先归档后删除；超期原话与超量旧摘要清理。"""
        days = self._retention_days if retention_days is None else int(retention_days)
        expired = self.archive_idle()
        deleted_turns = 0
        deleted_summaries = 0
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                if days > 0:
                    cur.execute(
                        f"DELETE FROM {self.SCHEMA}.turns "
                        "WHERE created_at < now() - make_interval(days => %s)",
                        (days,),
                    )
                    deleted_turns = int(cur.rowcount or 0)
                if self._keep_summaries > 0:
                    cur.execute(
                        f"SELECT session_id FROM {self.SCHEMA}.summaries GROUP BY session_id"
                    )
                    for (sid,) in cur.fetchall():
                        cur.execute(
                            f"""
                            DELETE FROM {self.SCHEMA}.summaries
                            WHERE id IN (
                                SELECT id FROM {self.SCHEMA}.summaries
                                WHERE session_id=%s
                                ORDER BY covered_to_turn DESC, id DESC
                                OFFSET %s
                            )
                            """,
                            (str(sid), self._keep_summaries),
                        )
                        deleted_summaries += int(cur.rowcount or 0)
        return {"expired_cache": expired, "deleted_turns": deleted_turns,
                "deleted_summaries": deleted_summaries}

    def reset(self, session_id: str) -> None:
        sid = self._sid(session_id)
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(f"DELETE FROM {self.SCHEMA}.working_cache WHERE session_id=%s", (sid,))
                cur.execute(f"DELETE FROM {self.SCHEMA}.turns WHERE session_id=%s", (sid,))
                cur.execute(f"DELETE FROM {self.SCHEMA}.summaries WHERE session_id=%s", (sid,))
                cur.execute(f"DELETE FROM {self.SCHEMA}.sessions WHERE session_id=%s", (sid,))

    def all_sessions(self) -> dict[str, dict[str, object]]:
        self._ensure_conn()
        out: dict[str, dict[str, object]] = {}
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT session_id, state FROM {self.SCHEMA}.sessions")
            for sid, state in cur.fetchall():
                out[str(sid)] = self._normalize_state(self._json_value(state, {}))
            cur.execute(f"SELECT session_id, state FROM {self.SCHEMA}.working_cache")
            for sid, state in cur.fetchall():
                out[str(sid)] = self._normalize_state(self._json_value(state, {}))
        return out

    def import_state(self, session_id: str, state: Mapping[str, object],
                     summary: str | None = None) -> int:
        """旧本地会话迁移：只写入长期 sessions 表，不伪造原话；新对话自然建缓存。"""
        sid = self._sid(session_id)
        normalized = self._normalize_state(state)
        memory = normalized.get("working_memory")
        if isinstance(memory, dict) and summary and not memory.get("history_summary"):
            memory["history_summary"] = summary
            normalized["history_summary"] = summary
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.sessions
                        (session_id, state, kept_slots, working_memory, clarify_round,
                         rolling_summary, summary_turn_no, last_turn_no)
                    VALUES (%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s,0,0)
                    ON CONFLICT (session_id) DO UPDATE SET
                        state = EXCLUDED.state,
                        kept_slots = EXCLUDED.kept_slots,
                        working_memory = EXCLUDED.working_memory,
                        clarify_round = EXCLUDED.clarify_round,
                        rolling_summary = EXCLUDED.rolling_summary,
                        updated_at = now()
                    """,
                    (sid, self._json_text(normalized),
                     self._json_text(normalized.get("kept_slots") or {}),
                     self._json_text(normalized.get("working_memory") or {}),
                     int(normalized.get("clarify_round") or 0),
                     str(summary or (memory.get("history_summary") if isinstance(memory, dict) else "") or "")),
                )
        return 1

    # ---------------------------------------------------------------- 校验/能力报告

    def validate(self) -> list[str]:
        issues: list[str] = []
        try:
            self._ensure_conn()
            with self.conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
                cur.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema=%s",
                    (self.SCHEMA,),
                )
                exists = {str(row[0]) for row in cur.fetchall()}
        except _SESSION_DB_ERRORS as exc:
            return [f"PostgreSQL 会话库不可用：{exc}"]
        required = {"working_cache", "sessions", "turns", "summaries"}
        missing = sorted(required - exists)
        if missing:
            issues.append("会话 schema 缺少表：" + ",".join(missing))
        return issues

    def revision(self) -> tuple[object, ...]:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                  (SELECT count(*) FROM {self.SCHEMA}.working_cache),
                  (SELECT count(*) FROM {self.SCHEMA}.sessions),
                  (SELECT count(*) FROM {self.SCHEMA}.turns),
                  (SELECT count(*) FROM {self.SCHEMA}.summaries),
                  (SELECT max(updated_at) FROM {self.SCHEMA}.working_cache),
                  (SELECT max(updated_at) FROM {self.SCHEMA}.sessions)
                """
            )
            row = cur.fetchone() or (0, 0, 0, 0, None, None)
        return ("postgres", int(row[0] or 0), int(row[1] or 0),
                int(row[2] or 0), int(row[3] or 0),
                str(row[4] or ""), str(row[5] or ""))

    def capability(self) -> LibraryCapability:
        issues = self.validate()
        stage = "ready" if not issues else "error"
        counts: dict[str, object] = {}
        if not issues:
            try:
                self._ensure_conn()
                with self.conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT
                          (SELECT count(*) FROM {self.SCHEMA}.sessions),
                          (SELECT count(*) FROM {self.SCHEMA}.working_cache),
                          (SELECT count(*) FROM {self.SCHEMA}.turns),
                          (SELECT count(*) FROM {self.SCHEMA}.summaries),
                          (SELECT coalesce(sum(jsonb_array_length(pending_turns)), 0)
                             FROM {self.SCHEMA}.working_cache)
                        """
                    )
                    row = cur.fetchone() or (0, 0, 0, 0, 0)
                counts = {"sessions": int(row[0] or 0), "cached_sessions": int(row[1] or 0),
                          "turns": int(row[2] or 0), "summaries": int(row[3] or 0),
                          "pending_turns": int(row[4] or 0)}
            except _SESSION_DB_ERRORS as exc:
                issues.append(f"会话库统计失败：{exc}")
                stage = "error"
        caps: tuple[str, ...] = ()
        guarantees: tuple[str, ...] = ()
        if stage == "ready":
            caps = ("session.merge_write", "session.turn_snapshot",
                    "session.working_cache", "session.memory_archive",
                    "session.lifecycle_cleanup")
            guarantees = (
                "每轮先写 working_cache 热缓存，累计/超时后归档到 turns 原话与 summaries 摘要",
                "turns 以 (session_id, turn_no, role) 幂等写入，重复归档不产生重复原话",
                "sessions 保存滚动摘要与最新快照；重启后可从数据库恢复会话状态",
                "save 只做字段合并写，save_turn 为整轮快照写，二者语义不混用",
            )
        limitations: list[str] = []
        if stage != "ready":
            limitations.append("PostgreSQL 会话库不可用，当前无法读写会话")
        facts: dict[str, object] = {
            "schema": self.SCHEMA,
            "tables": "working_cache,sessions,turns,summaries",
            "cache_ttl_seconds": self._ttl,
            "flush_turns": self._flush_turns,
            "retention_days": self._retention_days,
            "keep_summaries": self._keep_summaries,
        }
        return LibraryCapability(
            name=self.name, stage=stage, backend="postgres", counts=counts,
            facts=facts, capabilities=caps, guarantees=guarantees,
            limitations=tuple(limitations), issues=tuple(issues),
        )


__all__ = ["get_state", "save_state", "save_turn", "reset",
           "all_sessions", "stats", "_safe_name", "SessionLibrary",
           "PgSessionLibrary"]
