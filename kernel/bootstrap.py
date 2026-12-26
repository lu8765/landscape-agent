"""唯一装配点：中台实现绑定 + 钩子安装。

与旧版区别：钩子不再挂到模块级全局表，而是装到当前检测中台实例的 HookBus 上。
    限流   —— guard(PRE_ROUTE)（HTTP 层另有中间件，CLI/MCP 将来复用同一策略）
    审计   —— emit 全挂点留痕（trace_id 全程串联）
    耗时   —— 工具/中台调用慢告警
每个 Inspector 自带钩子总线，换检测中台实例时按实例 id 重新安装，不串台。
"""
from __future__ import annotations

import time
from typing import MutableMapping

from common.logger import info, warning
from infra.inspector.hooks import HookBus, HookCtx, HookRejected, Stage


def _db_errors() -> tuple[type[BaseException], ...]:
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


_SETUP_ERRORS = (ImportError, OSError, RuntimeError, ValueError, KeyError,
                 TypeError) + _db_errors()

_DONE = False
_HOOKS_INSTALLED_FOR: int | None = None

#: 进程内滑动窗口限流（与 api/middleware/rate_limit.py 同口径）
_BUCKET: MutableMapping[str, list[float]] = {}
_WINDOW = 60.0
_LIMIT = 120


def _rate_key(ctx: HookCtx) -> str:
    return str(ctx.payload.get("client") or ctx.session_id or "anon")


async def _hook_rate_limit(ctx: HookCtx) -> None:
    """限流钩子：窗口内超配额即否决。限流器自身异常一律放行。"""
    try:
        now = time.monotonic()
        key = _rate_key(ctx)
        bucket = [t for t in _BUCKET.get(key, []) if now - t < _WINDOW]
        if len(bucket) >= _LIMIT:
            _BUCKET[key] = bucket
            raise HookRejected("请求过于频繁，请稍后再试", stage=ctx.stage)
        bucket.append(now)
        _BUCKET[key] = bucket
    except HookRejected:
        raise
    except (AttributeError, TypeError, KeyError, ValueError):
        return None
    return None


async def _hook_audit(ctx: HookCtx) -> None:
    """审计钩子：每个挂点留一条结构化痕迹（trace_id 全程串联）。"""
    info("hook_audit", stage=ctx.stage, tool=ctx.tool,
         session=ctx.session_id, trace=ctx.trace_id,
         elapsed_ms=ctx.elapsed_ms, error=ctx.error)
    return None


async def _hook_timing(ctx: HookCtx) -> None:
    """耗时钩子：慢调用告警（阈值内静默）。"""
    if ctx.elapsed_ms >= 1000:
        warning("slow_call", tool=ctx.tool, stage=ctx.stage,
                elapsed_ms=ctx.elapsed_ms)


#: 默认钩子表。加横切能力 = 在这里加一行，业务代码不动。
_DEFAULT_HOOKS = (
    (Stage.PRE_ROUTE, _hook_rate_limit),
    (Stage.PRE_TOOL, _hook_audit),
    (Stage.POST_TOOL, _hook_audit),
    (Stage.PRE_DATA, _hook_audit),
    (Stage.POST_DATA, _hook_audit),
    (Stage.PRE_CHECK, _hook_audit),
    (Stage.POST_CHECK, _hook_audit),
    (Stage.POST_TOOL, _hook_timing),
    (Stage.POST_DATA, _hook_timing),
    (Stage.ON_ERROR, _hook_audit),
)


def _current_hook_bus() -> HookBus | None:
    try:
        from kernel.registry import get_inspector
        inspector = get_inspector()
    except (ImportError, RuntimeError, ValueError):
        return None
    bus = getattr(inspector, "hooks", None)
    return bus if isinstance(bus, HookBus) else None


def install_hooks(force: bool = False) -> None:
    """把默认钩子装到当前 Inspector 实例的 HookBus 上。"""
    global _HOOKS_INSTALLED_FOR
    bus = _current_hook_bus()
    if bus is None:
        warning("hooks_installed_skipped", reason="no_inspector_hook_bus")
        return
    try:
        from kernel.registry import get_inspector
        marker = id(get_inspector())
    except (ImportError, RuntimeError, ValueError):
        marker = id(bus)
    if not force and _HOOKS_INSTALLED_FOR == marker:
        return
    if force:
        bus.clear()
    for stage, fn in _DEFAULT_HOOKS:
        bus.on(stage, fn)
    _HOOKS_INSTALLED_FOR = marker
    info("hooks_installed", count=len(_DEFAULT_HOOKS))


def bind_middleware() -> None:
    """把数据中台四库与检测中台的默认构造器注册到唯一注册表。"""
    from infra import facade
    from kernel.registry import (get_business, get_knowledge, get_skills,
                                 get_sessions, register_factory)

    def _center() -> object:
        return facade.build_center(
            knowledge=get_knowledge(), business=get_business(),
            skills=get_skills(), sessions=get_sessions(),
        )

    def _inspector() -> object:
        return facade.build_inspector()

    register_factory("business", facade.build_business)
    register_factory("skills", facade.build_skills)
    register_factory("sessions", facade.build_sessions)
    register_factory("knowledge", facade.build_knowledge)
    register_factory("center", _center)
    register_factory("inspector", _inspector)
    info("middleware_bound",
         impls=["center", "knowledge", "business", "skills", "sessions", "inspector"])


def setup(install: bool = True) -> None:
    """进程启动调一次。幂等；注册表被复位后再次调用会重新登记工厂并重装钩子。"""
    global _DONE
    bind_middleware()
    if install:
        install_hooks()
    if _DONE:
        return
    try:
        from kernel.bus import ensure_data
        ensure_data()
    except _SETUP_ERRORS as exc:
        warning("setup_ensure_data_failed", error=str(exc))
    try:
        from kernel.bus import capability_report
        report = capability_report()
        if report is not None:
            info("data_center_capability",
                 overall_stage=getattr(report, "overall_stage", "unknown"),
                 issues=len(getattr(report, "issues", ())),
                 capabilities=len(getattr(report, "capabilities", ())))
    except _SETUP_ERRORS + (AttributeError,) as exc:
        warning("setup_capability_report_failed", error=str(exc))
    _DONE = True
    info("platform_ready", backend="registry")


def shutdown() -> None:
    """进程退出：先把会话热缓存归档到长期库，再关闭各 store 与检测审计线程。"""
    global _DONE, _HOOKS_INSTALLED_FOR
    center = None
    try:
        from kernel.registry import get_center, get_inspector
        center = get_center()
        inspector = get_inspector()
    except _SETUP_ERRORS as exc:
        warning("platform_shutdown_failed", error=str(exc))
        inspector = None
    if inspector is not None:
        closer = getattr(inspector, "close", None)
        if callable(closer):
            try:
                closer()
            except _SETUP_ERRORS as exc:
                warning("inspector_close_failed", error=str(exc))
    if center is not None:
        sessions = getattr(center, "sessions", None)
        flusher = getattr(sessions, "flush_all", None)
        if callable(flusher):
            try:
                result = flusher()
                info("sessions_flushed", **dict(result or {}))
            except _SETUP_ERRORS as exc:
                warning("sessions_flush_failed", error=str(exc))
        closer = getattr(center, "close", None)
        if callable(closer):
            try:
                closer()
            except _SETUP_ERRORS as exc:
                warning("platform_close_failed", error=str(exc))
    _DONE = False
    _HOOKS_INSTALLED_FOR = None
    _BUCKET.clear()


def reset() -> None:
    """复位（测试用）。"""
    global _DONE, _HOOKS_INSTALLED_FOR
    _DONE = False
    _HOOKS_INSTALLED_FOR = None
    _BUCKET.clear()
    from kernel.registry import reset as _r
    _r()


__all__ = ["setup", "shutdown", "reset", "install_hooks", "bind_middleware"]