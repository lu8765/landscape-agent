"""中台注册表（Registry）：架构图「三中台可解耦切换」的落地。

架构图里数据中台、检测中台是独立的方框，执行核通过线连过去 ——
意味着换一个实现（本地向量库 → pgvector、内置规则 → 外部审查服务）
不该动执行核一行代码。

原先的问题：业务模块直接 `from infra.data_center.vector_store import VectorStore`、
`from infra.inspector.validator import Inspector`，实现与业务编译期绑死。
本表提供按名取实现的能力，装配发生在唯一位置（bootstrap.py）。

    get_data()      → DataPort
    get_inspector() → InspectorPort
    get_session()   → SessionPort
    register(...)   换实现（测试 mock / 外部服务）

本模块自身不 import 任何中台实现，避免循环依赖；默认实现懒加载。
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional

from common.logger import info, warning
from infra.ports.data_port import DataPort
from infra.ports.inspector_port import InspectorPort
from infra.ports.session_port import SessionPort

_lock = threading.RLock()
_IMPL: Dict[str, Any] = {}
_FACTORY: Dict[str, Any] = {}


def register(name: str, impl: Any) -> None:
    """直接注册实例。name: data / inspector / session。"""
    with _lock:
        _IMPL[name] = impl
        info("mid_registered", name=name, impl=type(impl).__name__)


def register_factory(name: str, fn: Any) -> None:
    """注册工厂（首次取用时才构造，避免启动期重依赖）。"""
    with _lock:
        _FACTORY[name] = fn


def _resolve(name: str) -> Any:
    with _lock:
        if name in _IMPL:
            return _IMPL[name]
        fn = _FACTORY.get(name)
    if fn is None:
        return None
    try:
        impl = fn()
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        warning("mid_factory_failed", name=name,
              type=type(exc).__name__, error=str(exc))
        raise
    with _lock:
        _IMPL[name] = impl
    info("mid_built", name=name, impl=type(impl).__name__)
    return impl


# ---------------------------------------------------------------- 三个中台入口


def get_data() -> Optional[DataPort]:
    """数据中台。默认工厂：复用检索工具的 store 单例（与工具共享同一份库）。"""
    impl = _resolve("data")
    if impl is not None:
        return impl
    from infra.facade import get_data as _legacy
    return _legacy()


def get_inspector() -> Optional[InspectorPort]:
    """检测中台。"""
    impl = _resolve("inspector")
    if impl is not None:
        return impl
    from infra.facade import get_inspector as _legacy
    return _legacy()


def get_session() -> Optional[SessionPort]:
    """会话库（数据中台的一部分，单列以便换 PG/Redis）。"""
    impl = _resolve("session")
    if impl is not None:
        return impl
    from infra.facade import get_session as _legacy
    return _legacy()


def reset() -> None:
    """复位（测试用）。"""
    with _lock:
        _IMPL.clear()
        _FACTORY.clear()


__all__ = ["register", "register_factory", "reset", "set_data", "set_inspector", "set_session",
           "get_data", "get_inspector", "get_session"]


def set_data(impl: Any) -> None:
    """测试/脚本注入自定义数据中台实现。"""
    register("data", impl)


def set_inspector(impl: Any) -> None:
    """测试/脚本注入自定义检测中台实现。"""
    register("inspector", impl)


def set_session(impl: Any) -> None:
    """测试/脚本注入自定义会话库实现。"""
    register("session", impl)
