"""数据中台端口（Port）：执行核只认这个接口，不认实现。

对齐架构图「数据 / 知识库·档案库·业务库·会话库」：
中台内部换 pgvector / 本地 numpy / 外部检索服务，上层零改动。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class DataPort(Protocol):
    """检索与取证能力。实现方：VectorStore（pgvector / 本地）。"""

    async def search(self, query: str, top_k: int = 5,
                     source: Optional[str] = None) -> List[Dict[str, Any]]:
        """返回命中条文 dict 列表（含 clause_id/title/content/source/score）。

        实现必须保证：任何失败返回 []，绝不抛异常。
        """
        ...

    def ensure_ready(self) -> None:
        """确保数据就绪（懒 ingest）。无副作用实现可空转。"""
        ...

    @property
    def backend(self) -> str:
        """实现标识，用于 /readyz 与 trace。"""
        ...
