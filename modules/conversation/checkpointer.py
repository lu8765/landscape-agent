"""LangGraph checkpointer 持久化（步骤 6 接入点）。

接入方式（届时替换 session_store 的实现，接口不变）：
    from langgraph.checkpoint.postgres import PostgresSaver
    with PostgresSaver.from_conn_string(settings.postgres.dsn) as saver:
        saver.setup()                      # 建 checkpoint 表
        graph = builder.compile(checkpointer=saver)

表会建在同一套 PostgreSQL 实例的 checkpoints / checkpoint_writes 中，
与 landscape_spec_chunks 共库不同表，备份与观测口径统一。

现在这里只提供占位实现，保证 import 不炸、单测可跑。
"""
from __future__ import annotations

from typing import Any, Dict, Optional


class MemoryCheckpointer:
    """LangGraph checkpointer 接口的进程内占位实现。

    步骤 6 用 PostgresSaver 替换；业务代码只依赖
    get_checkpointer() 的返回值，不依赖具体类。
    """

    def __init__(self) -> None:
        self._blob: Dict[str, Any] = {}

    def setup(self) -> None:
        return None

    def put(self, key: str, value: Any) -> None:
        self._blob[key] = value

    def get(self, key: str) -> Optional[Any]:
        return self._blob.get(key)

    def clear(self) -> None:
        self._blob = {}


_singleton: Optional[MemoryCheckpointer] = None


def get_checkpointer() -> MemoryCheckpointer:
    global _singleton
    if _singleton is None:
        _singleton = MemoryCheckpointer()
    return _singleton
