"""会话库存储后端：进程内 dict + JSON 落盘。

步骤 6 接 LangGraph checkpointer 时，把这里换成
AsyncPostgresSaver（同一套 PostgreSQL 实例，Checkpoint 表），
modules/conversation/service.py 的调用签名不用改。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, Optional

from common.config import get_settings
from common.logger import warning

_lock = threading.RLock()
_STORE: Dict[str, dict] = {}


def _path() -> Path:
    return get_settings().app.specs_dir.parent / "sessions.json"


def _load() -> None:
    p = _path()
    if not p.exists() or _STORE:
        return
    try:
        _STORE.update(json.loads(p.read_text(encoding="utf-8")))
    except Exception as exc:
        warning("session_load_failed", error=str(exc))


def _flush() -> None:
    p = _path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_STORE, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        warning("session_flush_failed", error=str(exc))


def get_state(session_id: str) -> dict:
    with _lock:
        _load()
        return _STORE.setdefault(
            session_id,
            {"history_summary": "", "kept_slots": {}, "clarify_round": 0},
        )


def save_state(session_id: str, state: dict) -> None:
    with _lock:
        _STORE[session_id] = state
        _flush()


def reset(session_id: str) -> None:
    with _lock:
        _STORE.pop(session_id, None)
        _flush()


def all_sessions() -> Dict[str, dict]:
    with _lock:
        _load()
        return {k: dict(v) for k, v in _STORE.items()}
