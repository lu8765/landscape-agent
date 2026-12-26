"""LangGraph checkpointer 持久化（步骤 6 接入点，已实现 PG + 内存降级）。

【后置存储，非前置依赖】
    LangGraph 官方把 checkpointer 传给 graph.compile(checkpointer=...)，
    只在「图执行过程」里存中间态，不参与会话槽位读写。
    本项目的会话槽位仍由 infra/data_base/session_store 负责（kept_slots），
    两者职责不重叠：
        session_store  —— 会话态（kept_slots / clarify_round），跨请求
        checkpointer   —— 图执行快照（节点间状态），单次 run 内回滚/重试

【为什么不会因为 PG 没起而崩】
    get_checkpointer() 按 settings.postgres.session_backend 选择实现：
        "postgres" → PostgresCheckpointer（真实落库，表不存在会自建）
        "memory"   → MemoryCheckpointer（进程内，默认）
    连接失败自动降级到内存并打 warning，服务照常可用。
    本地没装 PG 也能跑通全链路与全部测试。

【接入 LangGraph】
    from modules.conversation.checkpointer import get_checkpointer
    graph = builder.compile(checkpointer=get_checkpointer().lg)
    # PostgresCheckpointer.lg 是 langgraph 的 PostgresSaver 实例
"""
from __future__ import annotations

import threading
from typing import Optional

from common.config import get_settings
from common.logger import info, warning


def _pg_errors() -> tuple[type[BaseException], ...]:
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


_CP_ERRORS = (ImportError, OSError, TypeError, ValueError,
              RuntimeError, AttributeError, KeyError) + _pg_errors()


class MemoryCheckpointer:
    """LangGraph checkpointer 接口的进程内实现（默认 / 降级用）。

    业务代码只依赖 get_checkpointer() 的返回值，不依赖具体类。
    """

    def __init__(self) -> None:
        self._blob: dict[str, object] = {}
        self._lock = threading.RLock()

    def setup(self) -> None:
        return None

    def put(self, key: str, value: object) -> None:
        with self._lock:
            self._blob[key] = value

    def get(self, key: str) -> Optional[object]:
        with self._lock:
            return self._blob.get(key)

    def clear(self) -> None:
        with self._lock:
            self._blob = {}

    @property
    def lg(self) -> Optional[object]:
        """langgraph 侧 checkpointer。内存模式下给 None（不启用持久化）。"""
        return None

    @property
    def backend(self) -> str:
        return "memory"


class PostgresCheckpointer:
    """PostgreSQL 上的 LangGraph checkpointer（步骤 6 正式实现）。

    建表走 langgraph.checkpoint.postgres.PostgresSaver.setup()，
    表名 checkpoints / checkpoint_writes，与向量表共库不同表。
    DSN 统一取 settings.postgres.psycopg_dsn，不在本模块另读环境变量。
    """

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._saver: Optional[object] = None
        self._lock = threading.RLock()
        self._ready = False

    def setup(self) -> None:
        """建表。首次调用时连库；失败只告警不抛，交由降级路径处理。"""
        with self._lock:
            if self._ready:
                return
            try:
                from langgraph.checkpoint.postgres import PostgresSaver
                saver = PostgresSaver.from_conn_string(self._dsn)
                saver.setup()
                self._saver = saver
                self._ready = True
                info("checkpointer_pg_ready", note="checkpoint 表已就绪")
            except _CP_ERRORS as exc:
                warning("checkpointer_pg_unavailable",
                        error=str(exc), note="降级为内存 checkpointer")
                self._ready = False

    def put(self, key: str, value: object) -> None:
        """图快照写入由 langgraph 自行管理；这里只保证接口一致。"""
        return None

    def get(self, key: str) -> Optional[object]:
        return None

    def clear(self) -> None:
        return None

    @property
    def lg(self) -> Optional[object]:
        """langgraph compile(checkpointer=) 需要的对象；未就绪给 None。"""
        if not self._ready:
            return None
        return self._saver

    @property
    def backend(self) -> str:
        return "postgres" if self._ready else "memory(degraded)"


_singleton: Optional[object] = None
_init_lock = threading.RLock()


def get_checkpointer() -> object:
    """进程级单例。按配置选择后端，PG 不可用时降级内存并记录 warning。"""
    global _singleton
    if _singleton is not None:
        return _singleton
    with _init_lock:
        if _singleton is not None:
            return _singleton
        try:
            pg = get_settings().postgres
            backend = (getattr(pg, "session_backend", "memory") or "memory").lower()
        except (AttributeError, TypeError, ValueError):
            backend = "memory"
        if backend == "postgres":
            try:
                inst = PostgresCheckpointer(get_settings().postgres.psycopg_dsn)
                inst.setup()
                _singleton = inst
                return _singleton
            except _CP_ERRORS as exc:
                warning("checkpointer_init_failed",
                        error=str(exc), note="降级为内存 checkpointer")
        _singleton = MemoryCheckpointer()
        return _singleton


def reset_checkpointer() -> None:
    """测试用：清掉单例，让下一次 get_checkpointer 重新按配置建。"""
    global _singleton
    with _init_lock:
        if _singleton is not None:
            try:
                clear = getattr(_singleton, "clear", None)
                if callable(clear):
                    clear()
            except (OSError, RuntimeError, TypeError, ValueError):
                pass
        _singleton = None


__all__ = ["MemoryCheckpointer", "PostgresCheckpointer",
           "get_checkpointer", "reset_checkpointer"]
