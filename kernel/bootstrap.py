"""唯一装配点：中台实现绑定 + 钩子安装。

架构图要求「解耦切换」，前提是**装配只有一处**。原先装配散在
deps.py / service.py / graph.py / chat.py 各处，换实现要改四份。
现在：进程启动调一次 setup()，之后全链路只认 platform 的入口。

这里还把横切关注点装成钩子（原本是散落的手写中间件）：
    限流   —— guard(PRE_ROUTE) 否决超限请求（钩子制裁）
    审计   —— emit 全挂点留痕
    耗时   —— 工具/中台调用耗时打点
把限流做成钩子后，HTTP 中间件与未来的 MCP/CLI 入口共用同一套策略，
不会出现"接口一套、CLI 一套"。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from common.logger import info, warning
from kernel.hooks import HookCtx, HookRejected, Stage, clear, on

_DONE = False

#: 进程内滑动窗口限流（与 api/middleware/rate_limit.py 同口径；
#: 多进程下实际配额≈单进程×进程数，全局限流应交给网关）
_BUCKET: Dict[str, List[float]] = {}
_WINDOW = 60.0
_LIMIT = 60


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
    except Exception:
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


#: 默认钩子表。加横切能力 = 在这里加一行，业务代码不动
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


def install_hooks(force: bool = False) -> None:
    """安装默认钩子。force=True 先清空再装（测试用）。"""
    if force:
        clear()
    for stage, fn in _DEFAULT_HOOKS:
        on(stage, fn)
    info("hooks_installed", count=len(_DEFAULT_HOOKS))


def bind_middleware() -> None:
    """把中台实现绑到注册表（默认实现，可被 register 覆盖）。"""
    from kernel.registry import register_factory

    def _data():
        from modules.agent.tools.spec_search import get_store # 装配期取默认实现；业务层不经 kernel 反引
        from infra.facade import _StoreAdapter
        return _StoreAdapter(get_store())

    def _inspector():
        from infra.inspector.validator import Inspector
        return Inspector()

    def _session():
        from infra.facade import get_session as _legacy
        return _legacy()

    register_factory("data", _data)
    register_factory("inspector", _inspector)
    register_factory("session", _session)
    info("middleware_bound", impls=["data", "inspector", "session"])


def setup(install: bool = True) -> None:
    """进程启动调一次。幂等。"""
    global _DONE
    if _DONE:
        return
    bind_middleware()
    if install:
        install_hooks()
    try:
        from kernel.bus import ensure_data
        ensure_data()
    except Exception as exc:
        warning("setup_ensure_data_failed", error=str(exc))
    _DONE = True
    info("platform_ready", backend="local")


def reset() -> None:
    """复位（测试用）。"""
    global _DONE
    _DONE = False
    _BUCKET.clear()
    clear()
    from kernel.registry import reset as _r
    _r()


__all__ = ["setup", "reset", "install_hooks", "bind_middleware"]
