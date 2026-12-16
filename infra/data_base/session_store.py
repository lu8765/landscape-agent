"""会话库存储后端：进程内缓存 + JSON 落盘（多进程安全），PG 路径预留。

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

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, Optional

from common.config import get_settings
from common.logger import warning

_lock = threading.RLock()

#: 进程内缓存：session_id -> (state, 该文件上次观察到的 mtime)
#: 存 mtime 用于区分「缓存最新」与「盘上被别的进程改过」
_STORE: Dict[str, tuple] = {}

_LEGACY_NAME = "sessions.json"
_SESS_DIR = "sessions"

_BLANK: dict = {"history_summary": "", "kept_slots": {}, "clarify_round": 0}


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
    except Exception:
        pass
    try:  # pragma: no cover - 平台分支
        import fcntl
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        return True
    except Exception:
        pass
    return False


def _flock_release(fd) -> None:  # pragma: no cover - 平台分支
    try:
        import msvcrt
        msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)
        return
    except Exception:
        pass
    try:
        import fcntl
        fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass


# ---------------------------------------------------------------- 读写原语


def _read_file(path: Path) -> Optional[dict]:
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
    except Exception as exc:
        warning("session_read_failed", path=str(path), error=str(exc))
        return None


def _write_file(path: Path, data: dict) -> bool:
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
    except Exception as exc:
        warning("session_write_failed", path=str(path), error=str(exc))
        if fd is not None:
            try:
                Path(fd.name).unlink(missing_ok=True)
            except Exception:
                pass
        return False


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except Exception:
        return 0.0


# ---------------------------------------------------------------- 旧库迁移


def _migrate_legacy() -> None:
    """旧版单文件 sessions.json → 分文件。只做一次，旧文件改名保留可回滚。"""
    legacy = _legacy_path()
    if not legacy.exists():
        return
    try:
        data = json.loads(legacy.read_text(encoding="utf-8"))
    except Exception as exc:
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
    except Exception:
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


def get_state(session_id: str) -> dict:
    """取会话态。缓存命中且盘上未变 → 用缓存；盘上更新 → 重读（跨进程可见）。"""
    _ensure_migrate()
    sid = str(session_id or "default")
    path = _path(sid)

    with _lock:
        cached = _STORE.get(sid)
        disk_mtime = _mtime(path)

        if cached is not None:
            state, seen_mtime = cached
            if abs(disk_mtime - seen_mtime) < 1e-6:
                return state
            fresh = _read_file(path) if path.exists() else None
            if fresh is not None:
                merged = {**_BLANK, **fresh}
                _STORE[sid] = (merged, disk_mtime)
                return merged
            return state

        data = _read_file(path) if path.exists() else None
        state = {**_BLANK, **(data or {})}
        if not isinstance(state.get("kept_slots"), dict):
            state["kept_slots"] = {}
        _STORE[sid] = (state, disk_mtime)
        return state


def save_state(session_id: str, state: dict) -> None:
    """落盘。分文件 + 原子写，只影响本会话。"""
    _ensure_migrate()
    sid = str(session_id or "default")
    path = _path(sid)

    with _lock:
        # 字段合并而非整对象覆盖：调用方常持有旧缓存引用，整存会静默清掉
        # 别人刚写的 kept_slots / clarify_round
        cached = _STORE.get(sid)
        base = {**_BLANK, **(dict(cached[0]) if cached else {})}
        incoming = {**_BLANK, **(state or {})}
        payload = {**base, **incoming}
        payload["kept_slots"] = {**(base.get("kept_slots") or {}),
                                 **(incoming.get("kept_slots") or {})}
        try:
            payload["clarify_round"] = max(int(base.get("clarify_round") or 0),
                                           int(incoming.get("clarify_round") or 0))
        except (TypeError, ValueError):
            payload["clarify_round"] = int(incoming.get("clarify_round") or 0)
        if not isinstance(payload.get("kept_slots"), dict):
            payload["kept_slots"] = {}
        if _write_file(path, payload):
            _STORE[sid] = (dict(payload), _mtime(path))
        else:
            warning("session_save_degraded", sid=sid,
                    note="写入失败，本次仅保留进程内缓存")


def reset(session_id: str) -> None:
    sid = str(session_id or "default")
    with _lock:
        _STORE.pop(sid, None)
        p = _path(sid)
        try:
            p.unlink(missing_ok=True)
        except Exception as exc:
            warning("session_reset_failed", path=str(p), error=str(exc))


def all_sessions() -> Dict[str, dict]:
    """列出全部会话。扫目录，不依赖缓存——多进程下缓存只是局部视图。"""
    _ensure_migrate()
    with _lock:
        base = _base_dir()
        out: Dict[str, dict] = {}
        if not base.exists():
            return out
        for p in sorted(base.glob("*.json")):
            if p.name.startswith("."):
                continue
            data = _read_file(p)
            if data is not None:
                out[p.stem] = {**_BLANK, **data}
        return out


def stats() -> dict:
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


__all__ = ["get_state", "save_state", "reset",
           "all_sessions", "stats", "_safe_name"]
