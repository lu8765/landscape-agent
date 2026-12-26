"""检测审计面（AuditPlane）：trace / metrics / 多 sink 留痕，可独立复用。

默认落地口径：
    - 本地 JSONL：始终可落盘（生产默认 logs/detection_audit.jsonl）
    - PostgreSQL：LandscapeAgent 库 detection schema（复用现有库，不改 dc_*）
    - LangSmith：可选，默认只上报元数据；环境变量开关控制，失败降级不阻断业务
    - 清理：detection_runs 保留 90 天

只依赖 Python 标准库 + 已列依赖（psycopg / requests），不 import 项目其它层。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Mapping, MutableMapping, Sequence

from .contracts import CheckResult

_log = logging.getLogger(__name__)

DEFAULT_AUDIT_PATH = Path(__file__).resolve().parents[2] / "logs" / "detection_audit.jsonl"
DEFAULT_POLICY_VERSION = "unknown"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _facts_digest(facts: Mapping[str, object]) -> str:
    """只留摘要，不把用户原文/事实送到外部 sink。"""
    text = json.dumps(
        {str(k): str(v) for k, v in sorted(facts.items()) if str(k) != "query"},
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _pillow(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(len(ordered) * ratio)) - 1))
    return round(ordered[idx], 2)


class Metrics:
    """进程内轻量指标：只保留最近 1000 次检测延迟，够小团队观测。"""

    def __init__(self, max_latency: int = 1000) -> None:
        self._lock = threading.Lock()
        self._latencies: deque[float] = deque(maxlen=max_latency)
        self._runs = 0
        self._passed = 0
        self._failed = 0
        self._sink_errors = 0
        self._queue_drops = 0
        self._stages: MutableMapping[str, int] = {}

    def record_run(self, result: CheckResult) -> None:
        with self._lock:
            self._runs += 1
            self._latencies.append(float(result.latency_ms))
            if result.passed:
                self._passed += 1
            else:
                self._failed += 1

    def record_stage(self, stage: str) -> None:
        with self._lock:
            self._stages[stage] = self._stages.get(stage, 0) + 1

    def sink_error(self, reason: str) -> None:
        with self._lock:
            self._sink_errors += 1
        _log.warning("audit_sink_failed reason=%s", reason)

    def queue_drop(self) -> None:
        with self._lock:
            self._queue_drops += 1
        _log.warning("audit_queue_full: drop one record")

    def snapshot(self) -> Mapping[str, object]:
        with self._lock:
            lats = list(self._latencies)
            return {
                "runs": self._runs,
                "passed": self._passed,
                "failed": self._failed,
                "p50_ms": _pillow(lats, 0.50),
                "p95_ms": _pillow(lats, 0.95),
                "p99_ms": _pillow(lats, 0.99),
                "sink_errors": self._sink_errors,
                "queue_drops": self._queue_drops,
                "stages": dict(self._stages),
            }


# ---------------------------------------------------------------- sinks


class JsonlAuditSink:
    """本地 JSONL 审计（追加写，不覆盖历史）。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def write_run(self, payload: Mapping[str, object]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError as exc:
            _log.warning("jsonl_audit_failed path=%s error=%s", self.path, exc)


class PgAuditSink:
    """PostgreSQL detection schema 审计 sink；迁移版本 005_detection。"""

    SCHEMA = "detection"
    MIGRATION = "005_detection"
    RETENTION_DAYS = 90

    def __init__(self, dsn: str, retention_days: int = RETENTION_DAYS) -> None:
        self.dsn = dsn
        self.retention_days = max(1, int(retention_days))
        self._ready = False
        self._lock = threading.Lock()

    @staticmethod
    def _pg_errors() -> tuple[type[BaseException], ...]:
        try:
            import psycopg
            return (psycopg.Error,)
        except ImportError:
            return ()

    def ensure_schema(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            try:
                import psycopg
                with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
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
                        CREATE TABLE IF NOT EXISTS {self.SCHEMA}.detection_policy_versions (
                            version    text PRIMARY KEY,
                            checksum   text NOT NULL,
                            source     text NOT NULL DEFAULT '',
                            active     boolean NOT NULL DEFAULT true,
                            loaded_at  timestamptz NOT NULL DEFAULT now()
                        )
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {self.SCHEMA}.detection_runs (
                            id                bigserial PRIMARY KEY,
                            trace_id          text NOT NULL DEFAULT '',
                            session_id        text NOT NULL DEFAULT '',
                            policy_version    text NOT NULL,
                            policy_checksum   text NOT NULL,
                            passed            boolean NOT NULL,
                            checks_run        integer NOT NULL DEFAULT 0,
                            fatal_count       integer NOT NULL DEFAULT 0,
                            warn_count        integer NOT NULL DEFAULT 0,
                            latency_ms        double precision NOT NULL DEFAULT 0,
                            rule_ids          jsonb NOT NULL DEFAULT '[]'::jsonb,
                            skipped           jsonb NOT NULL DEFAULT '[]'::jsonb,
                            facts_digest      text NOT NULL DEFAULT '',
                            created_at        timestamptz NOT NULL DEFAULT now()
                        )
                        """
                    )
                    cur.execute(
                        f"CREATE INDEX IF NOT EXISTS idx_detection_runs_created "
                        f"ON {self.SCHEMA}.detection_runs (created_at)"
                    )
                    cur.execute(
                        "INSERT INTO public.schema_migrations (version) VALUES (%s) "
                        "ON CONFLICT (version) DO NOTHING",
                        (self.MIGRATION,),
                    )
                    # 每个进程首次连库时顺带清理超期审计，避免表无限增长
                    cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
                    cur.execute(
                        f"DELETE FROM {self.SCHEMA}.detection_runs WHERE created_at < %s",
                        (cutoff,),
                    )
                self._ready = True
            except (OSError, ImportError, ValueError) + self._pg_errors() as exc:
                raise RuntimeError(f"detection schema 初始化失败：{exc}") from exc

    def cleanup(self) -> int:
        """删除超过保留期的运行记录；返回删除行数。"""
        self.ensure_schema()
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        try:
            import psycopg
            with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self.SCHEMA}.detection_runs WHERE created_at < %s",
                    (cutoff,),
                )
                return int(cur.rowcount or 0)
        except (OSError, ImportError, ValueError) + self._pg_errors() as exc:
            _log.warning("detection_cleanup_failed error=%s", exc)
            return 0

    def write_run(self, payload: Mapping[str, object]) -> None:
        self.ensure_schema()
        run = payload.get("run")
        if not isinstance(run, Mapping):
            return
        policy = payload.get("policy")
        if not isinstance(policy, Mapping):
            policy = {}
        try:
            import psycopg
            with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.detection_policy_versions
                        (version, checksum, source, active)
                    VALUES (%s, %s, %s, true)
                    ON CONFLICT (version) DO UPDATE
                    SET checksum = EXCLUDED.checksum,
                        source = EXCLUDED.source,
                        loaded_at = now()
                    """,
                    (
                        str(policy.get("version") or DEFAULT_POLICY_VERSION),
                        str(policy.get("checksum") or ""),
                        str(policy.get("source") or ""),
                    ),
                )
                cur.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.detection_runs
                        (trace_id, session_id, policy_version, policy_checksum,
                         passed, checks_run, fatal_count, warn_count, latency_ms,
                         rule_ids, skipped, facts_digest)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,
                            %s::jsonb, %s::jsonb, %s)
                    """,
                    (
                        str(run.get("trace_id") or ""),
                        str(run.get("session_id") or ""),
                        str(policy.get("version") or DEFAULT_POLICY_VERSION),
                        str(policy.get("checksum") or ""),
                        bool(run.get("passed")),
                        int(run.get("checks_run") or 0),
                        int(run.get("fatal_count") or 0),
                        int(run.get("warn_count") or 0),
                        float(run.get("latency_ms") or 0.0),
                        json.dumps(list(run.get("rule_ids") or []), ensure_ascii=False),
                        json.dumps(list(run.get("skipped") or []), ensure_ascii=False),
                        str(run.get("facts_digest") or ""),
                    ),
                )
        except (OSError, ImportError, ValueError) + self._pg_errors() as exc:
            _log.warning("pg_audit_write_failed error=%s", exc)


class LangSmithSink:
    """LangSmith REST 适配：默认只上报元数据；关闭/无 key 时不发外网请求。"""

    MODES = ("metadata", "masked", "full")

    def __init__(self, api_key: str, project: str, endpoint: str,
                 mode: str = "metadata", timeout_seconds: float = 3.0) -> None:
        self.api_key = api_key
        self.project = project or "landscape-agent"
        self.endpoint = (endpoint or "https://api.smith.langchain.com").rstrip("/")
        self.mode = mode if mode in self.MODES else "metadata"
        self.timeout_seconds = max(0.5, float(timeout_seconds))

    @classmethod
    def from_env(cls) -> "LangSmithSink | None":
        enabled = os.getenv("LANGSMITH_ENABLED", "false").strip().lower()
        api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
        if enabled not in ("1", "true", "yes", "on") or not api_key:
            return None
        mode = os.getenv("LANGSMITH_TRACE_MODE", "metadata").strip().lower()
        if mode not in cls.MODES:
            mode = "metadata"
        if mode == "full" and os.getenv("APP_ENV", "dev").lower() == "prod":
            if os.getenv("LANGSMITH_ALLOW_FULL_IN_PROD", "false").lower() not in ("1", "true", "yes"):
                _log.warning("langsmith_full_mode_blocked_in_prod: fallback metadata")
                mode = "metadata"
        try:
            timeout = float(os.getenv("LANGSMITH_TIMEOUT_SECONDS", "3"))
        except ValueError:
            timeout = 3.0
        return cls(
            api_key=api_key,
            project=os.getenv("LANGSMITH_PROJECT", "landscape-agent"),
            endpoint=os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
            mode=mode,
            timeout_seconds=timeout,
        )

    def write_run(self, payload: Mapping[str, object]) -> None:
        try:
            import requests
        except ImportError:
            _log.warning("langsmith_requests_missing")
            return
        run = payload.get("run")
        if not isinstance(run, Mapping):
            return
        policy = payload.get("policy")
        if not isinstance(policy, Mapping):
            policy = {}
        # 元数据模式：只发判定过程字段，绝不发用户原文/facts。
        meta: MutableMapping[str, object] = {
            "trace_id": str(run.get("trace_id") or ""),
            "session_id": str(run.get("session_id") or ""),
            "policy_version": str(policy.get("version") or DEFAULT_POLICY_VERSION),
            "policy_checksum": str(policy.get("checksum") or ""),
            "passed": bool(run.get("passed")),
            "checks_run": int(run.get("checks_run") or 0),
            "fatal_count": int(run.get("fatal_count") or 0),
            "warn_count": int(run.get("warn_count") or 0),
            "latency_ms": float(run.get("latency_ms") or 0.0),
            "rule_ids": list(run.get("rule_ids") or []),
            "trace_mode": self.mode,
        }
        body: MutableMapping[str, object] = {
            "id": str(uuid.uuid4()),
            "name": "detection.check",
            "run_type": "chain",
            "start_time": str(run.get("started_at") or _now_iso()),
            "end_time": str(run.get("ended_at") or _now_iso()),
            "inputs": {"facts_digest": str(run.get("facts_digest") or "")},
            "outputs": {
                "passed": bool(run.get("passed")),
                "rule_ids": list(run.get("rule_ids") or []),
            },
            "session_name": self.project,
            "extra": {"metadata": dict(meta)},
        }
        if self.mode == "full" and isinstance(payload.get("content"), Mapping):
            body["inputs"] = {"facts": dict(payload["content"])}
        try:
            response = requests.post(
                f"{self.endpoint}/runs",
                headers={"x-api-key": self.api_key, "Content-Type": "application/json"},
                json=dict(body),
                timeout=self.timeout_seconds,
            )
            if response.status_code >= 400:
                _log.warning("langsmith_write_failed status=%s", response.status_code)
        except (OSError, ValueError, TypeError, requests.RequestException) as exc:
            _log.warning("langsmith_write_failed error=%s", exc)


class AuditPlane:
    """审计面：同步记账 + 后台单线程写 sink，保证检测主链路不被 IO 拖慢。"""

    def __init__(self, sinks: Sequence[object] | None = None,
                 metrics: Metrics | None = None,
                 capture_content: bool = False,
                 queue_size: int = 1000) -> None:
        self._sinks: list[object] = list(sinks or ())
        self.metrics = metrics or Metrics()
        self.capture_content = bool(capture_content)
        self._queue: queue.Queue[Mapping[str, object] | None] | None = None
        self._worker: threading.Thread | None = None
        if self._sinks:
            self._queue = queue.Queue(maxsize=max(10, int(queue_size)))
            self._worker = threading.Thread(target=self._drain, name="detection-audit",
                                            daemon=True)
            self._worker.start()

    @classmethod
    def from_env(cls, dsn: str = "") -> "AuditPlane":
        """按环境变量组装生产默认 sink；测试可置空变量关闭文件/PG 写。"""
        sinks: list[object] = []
        capture = False
        raw_jsonl = os.getenv("DETECTION_AUDIT_JSONL", str(DEFAULT_AUDIT_PATH))
        if raw_jsonl.strip().lower() not in ("", "0", "off", "none", "false"):
            sinks.append(JsonlAuditSink(Path(raw_jsonl)))
        pg_flag = os.getenv("DETECTION_AUDIT_PG", "1").strip().lower()
        if dsn and pg_flag not in ("0", "false", "off", "no"):
            sinks.append(PgAuditSink(dsn))
        lang = LangSmithSink.from_env()
        if lang is not None:
            sinks.append(lang)
            capture = lang.mode == "full"
        return cls(sinks=sinks, capture_content=capture)

    def record_run(self, result: CheckResult, *, session_id: str = "default",
                   trace_id: str = "", facts: Mapping[str, object] | None = None,
                   policy_source: str = "") -> None:
        self.metrics.record_run(result)
        if self._queue is None:
            return
        violations = list(result.violations)
        payload: MutableMapping[str, object] = {
            "ts": _now_iso(),
            "run": {
                "trace_id": trace_id,
                "session_id": session_id,
                "passed": result.passed,
                "checks_run": result.checks_run,
                "fatal_count": sum(v.level == "FATAL" for v in violations),
                "warn_count": sum(v.level == "WARN" for v in violations),
                "latency_ms": result.latency_ms,
                "rule_ids": [v.rule_id for v in violations],
                "skipped": list(result.skipped),
                "facts_digest": _facts_digest(facts or {}),
                "started_at": _now_iso(),
                "ended_at": _now_iso(),
            },
            "policy": {
                "version": result.policy_version,
                "checksum": result.policy_checksum,
                "source": policy_source,
            },
        }
        if self.capture_content and facts is not None:
            payload["content"] = {str(k): str(v) for k, v in facts.items() if str(k) != "query"}
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            self.metrics.queue_drop()

    def record_event(self, stage: str) -> None:
        self.metrics.record_stage(stage)

    def _drain(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                for sink in self._sinks:
                    writer: Callable[[Mapping[str, object]], None] | None = getattr(sink, "write_run", None)
                    if callable(writer):
                        try:
                            writer(item)
                        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                            self.metrics.sink_error(f"{type(sink).__name__}:{exc}")
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 3.0) -> bool:
        """等待队列写完（测试/优雅关闭用）；返回是否在超时前清空。"""
        if self._queue is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        while self._queue.unfinished_tasks > 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def close(self) -> None:
        if self._queue is None or self._worker is None:
            return
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._worker.join(timeout=2.0)

    def snapshot(self) -> Mapping[str, object]:
        return {
            "sinks": [type(s).__name__ for s in self._sinks],
            "metrics": self.metrics.snapshot(),
        }


__all__ = [
    "DEFAULT_AUDIT_PATH", "Metrics", "JsonlAuditSink", "PgAuditSink",
    "LangSmithSink", "AuditPlane",
]