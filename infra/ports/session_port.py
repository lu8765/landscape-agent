"""会话仓储端口（Port）：会话库换成 PG / Redis 时上层零改动。

对齐架构图「数据中台 / 会话库」。
当前实现：infra.data_base.session_store（分文件 + 原子写）；
步骤 6 之后：PostgresCheckpointer。
"""
from __future__ import annotations

from typing import Any, Dict, List, Protocol, runtime_checkable


@runtime_checkable
class SessionPort(Protocol):
    """会话态读写。语义约定（重要）：

    save 是「合并」而非「覆盖」：kept_slots 做字典合并、clarify_round 取 max。
    这条约定是多进程安全的地基，实现方必须遵守。
    """

    def get(self, session_id: str) -> Dict[str, Any]:
        ...

    def save(self, session_id: str, state: Dict[str, Any]) -> None:
        ...

    def reset(self, session_id: str) -> None:
        ...

    def all_sessions(self) -> Dict[str, Dict[str, Any]]:
        ...
