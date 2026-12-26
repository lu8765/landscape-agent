"""会话库端口（兼容既有 import 路径，统一从 data_port 暴露）。"""
from __future__ import annotations

from infra.ports.data_port import SessionPort

__all__ = ["SessionPort"]
