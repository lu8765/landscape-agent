"""轻量结构化日志 + 链路打点（零第三方依赖）。

输出单行 JSON，方便被 LangSmith / 日志平台直接吃进去。
步骤 7 接可观测性时，只需替换 TraceSink 的实现，业务代码不动。
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional

from .config import get_settings

_LEVEL_ORDER = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}


def _enabled(level: str) -> bool:
    cfg = get_settings()
    return _LEVEL_ORDER.get(level, 20) >= _LEVEL_ORDER.get(cfg.app.log_level, 20)


def _emit(level: str, msg: str, **fields: Any) -> None:
    if not _enabled(level):
        return
    record: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "level": level,
        "msg": msg,
    }
    def safe(v: Any) -> Any:
        if isinstance(v, (str, int, float, bool, type(None))):
            return v
        if isinstance(v, (list, tuple, set)):
            return [safe(x) for x in v]
        if isinstance(v, dict):
            return {str(k): safe(x) for k, x in v.items()}
        return getattr(v, "__dict__", None) or str(v)

    record.update({k: safe(v) for k, v in fields.items()})
    try:
        line = json.dumps(record, ensure_ascii=False, default=str)
    except Exception:
        line = json.dumps({"ts": record["ts"], "level": level, "msg": msg,
                           "note": "log_serialize_failed"}, ensure_ascii=False)
    print(line, file=sys.stderr, flush=True)


def debug(msg: str, **kw: Any) -> None:
    _emit("DEBUG", msg, **kw)


def info(msg: str, **kw: Any) -> None:
    _emit("INFO", msg, **kw)


def warning(msg: str, **kw: Any) -> None:
    _emit("WARN", msg, **kw)


def error(msg: str, **kw: Any) -> None:
    _emit("ERROR", msg, **kw)


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


@contextmanager
def timed(msg: str, **kw: Any) -> Iterator[Dict[str, float]]:
    """耗时打点：with timed("spec_search", query=q) as t: ..."""
    box: Dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _emit("INFO", msg, **kw, latency_ms=box["latency_ms"])


class TraceSink:
    """决策打点抽象。默认只写日志；

    检测中台可传入自定义实现，把决策推到 LangSmith / 数仓，
    用于统计路由误判率、检索召回率，反哺规则表。
    """

    def log_route(self, route: str, confidence: float, reason: str,
                  mode: str, **extra: Any) -> None:
        info("route_decision", route=route, confidence=round(confidence, 3),
             reason=reason, mode=mode, **extra)

    def log_retrieval(self, query: str, hits: int, latency_ms: float,
                      **extra: Any) -> None:
        info("retrieval", query=query, hits=hits,
             latency_ms=latency_ms, **extra)

    def log_check(self, passed: bool, rule_ids: list, latency_ms: float,
                  **extra: Any) -> None:
        info("inspector_check", passed=passed, rule_ids=rule_ids,
             latency_ms=latency_ms, **extra)


trace = TraceSink()
