"""中台注册表：全项目唯一装配入口与运行时切换点。

组件名：
    center / knowledge / business / skills / sessions / inspector
兼容旧入口：
    data（可注入自定义检索实现）/ session（可注入自定义会话实现）

本模块不 import 任何业务模块（modules.*）；默认实现由 infra.facade 构造器懒加载，
装配发生在唯一位置 kernel/bootstrap.py，测试可直接 set_center / set_data 注入。
"""
from __future__ import annotations

import threading
from collections.abc import Callable

from common.logger import info, warning
from infra.ports.data_port import (BusinessPort, DataCenterPort, DataPort,
                                   KnowledgePort, SessionPort, SkillPort)
from infra.ports.inspector_port import InspectorPort

_lock = threading.RLock()
_IMPL: dict[str, object] = {}
_FACTORY: dict[str, Callable[[], object]] = {}
_COMPONENTS = ("knowledge", "business", "skills", "sessions")


def _fallback_factory(name: str) -> Callable[[], object] | None:
    """未显式注册工厂时的默认构造器（导向 infra.facade，不 import modules）。"""
    if name == "center":
        def _center() -> object:
            from infra.facade import build_center
            return build_center(
                knowledge=get_knowledge(), business=get_business(),
                skills=get_skills(), sessions=get_sessions(),
            )
        return _center
    if name == "knowledge":
        from infra.facade import build_knowledge
        return build_knowledge
    if name == "business":
        from infra.facade import build_business
        return build_business
    if name == "skills":
        from infra.facade import build_skills
        return build_skills
    if name == "sessions":
        from infra.facade import build_sessions
        return build_sessions
    if name == "inspector":
        from infra.facade import build_inspector
        return build_inspector
    return None


def register(name: str, impl: object) -> None:
    """直接注册实例（测试注入/外部服务切换）。"""
    with _lock:
        _IMPL[name] = impl
        if name == "center":
            for legacy in ("data", "session"):
                _IMPL.pop(legacy, None)
            for component in _COMPONENTS:
                _IMPL.pop(component, None)
        info("mid_registered", name=name, impl=type(impl).__name__)


def register_factory(name: str, fn: Callable[[], object]) -> None:
    """注册工厂：首次取用时才构造，避免启动期重依赖。"""
    with _lock:
        _FACTORY[name] = fn


def _resolve(name: str) -> object | None:
    with _lock:
        if name in _IMPL:
            return _IMPL[name]
        fn = _FACTORY.get(name)
    if fn is None:
        fn = _fallback_factory(name)
    if fn is None:
        return None
    try:
        impl = fn()
    except (ImportError, AttributeError, TypeError, ValueError,
            OSError, RuntimeError, KeyError) as exc:
        warning("mid_factory_failed", name=name,
                type=type(exc).__name__, error=str(exc))
        raise
    with _lock:
        _IMPL[name] = impl
    info("mid_built", name=name, impl=type(impl).__name__)
    return impl


def _center_or_none() -> object | None:
    return _IMPL.get("center")


# ---------------------------------------------------------------- 数据中台入口


def get_center() -> DataCenterPort | None:
    """数据中台总入口（四库容器）。"""
    impl = _resolve("center")
    if impl is None:
        return None
    return impl  # type: ignore[return-value]


def get_data() -> DataPort | None:
    """兼容旧检索入口：显式注入 data 实现优先，否则走 center.knowledge。"""
    with _lock:
        if "data" in _IMPL:
            return _IMPL["data"]  # type: ignore[return-value]
        has_factory = "data" in _FACTORY
    if has_factory:
        return _resolve("data")  # type: ignore[return-value]
    return get_knowledge()


def get_knowledge() -> KnowledgePort | None:
    with _lock:
        center = _center_or_none()
        if center is not None:
            return center.knowledge  # type: ignore[attr-defined]
    return _resolve("knowledge")  # type: ignore[return-value]


def get_business() -> BusinessPort | None:
    with _lock:
        center = _center_or_none()
        if center is not None:
            return center.business  # type: ignore[attr-defined]
    return _resolve("business")  # type: ignore[return-value]


def get_skills() -> SkillPort | None:
    with _lock:
        center = _center_or_none()
        if center is not None:
            return center.skills  # type: ignore[attr-defined]
    return _resolve("skills")  # type: ignore[return-value]


def get_sessions() -> SessionPort | None:
    with _lock:
        center = _center_or_none()
        if center is not None:
            return center.sessions  # type: ignore[attr-defined]
    return _resolve("sessions")  # type: ignore[return-value]


def get_session() -> SessionPort | None:
    """会话库入口：显式 session 注入优先，否则走 center.sessions。"""
    with _lock:
        if "session" in _IMPL:
            return _IMPL["session"]  # type: ignore[return-value]
    return get_sessions()


# ---------------------------------------------------------------- 检测中台入口


def get_inspector() -> InspectorPort | None:
    impl = _resolve("inspector")
    if impl is None:
        return None
    return impl  # type: ignore[return-value]


def reset() -> None:
    """复位（测试用）。"""
    with _lock:
        _IMPL.clear()
        _FACTORY.clear()


def set_center(impl: object) -> None:
    register("center", impl)


def set_data(impl: object) -> None:
    """测试/脚本注入自定义检索实现；传 None 清除覆盖。"""
    with _lock:
        if impl is None:
            _IMPL.pop("data", None)
            _FACTORY.pop("data", None)
        else:
            _IMPL["data"] = impl
            info("data_port_rebound", impl=type(impl).__name__)


def set_inspector(impl: object) -> None:
    with _lock:
        if impl is None:
            _IMPL.pop("inspector", None)
        else:
            _IMPL["inspector"] = impl


def set_session(impl: object) -> None:
    """测试/脚本注入自定义会话库实现；传 None 清除覆盖。"""
    with _lock:
        if impl is None:
            _IMPL.pop("session", None)
        else:
            _IMPL["session"] = impl
            info("session_port_rebound", impl=type(impl).__name__)


__all__ = [
    "register", "register_factory", "reset", "set_center",
    "set_data", "set_inspector", "set_session",
    "get_center", "get_data", "get_knowledge", "get_business",
    "get_skills", "get_sessions", "get_session", "get_inspector",
]
