"""实例级钩子总线：检测中台「层内控制」的挂点，可随 Inspector 注入其它项目。

与旧 kernel/hooks.py 的关键区别：
    1. 每个 Inspector 持有自己的 HookBus，不再用模块级全局表，天然可插拔；
    2. guard / emit 只执行当前 stage 的处理器，修复旧版把所有阶段钩子串台执行的 bug；
    3. 同步/异步处理器走同一张表，不再 on_either 双注册导致重复执行；
    4. 只捕获具体异常，钩子自身失败不拖垮业务主链路。
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from inspect import isawaitable, iscoroutinefunction
from typing import Awaitable, Callable, Mapping, MutableMapping, Sequence

_log = logging.getLogger(__name__)


class HookRejected(Exception):
    """钩子否决：本次调用不应继续。"""

    def __init__(self, reason: str, stage: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.stage = stage


class Stage(str, Enum):
    """全链路挂点，命名与架构图链路一一对应。"""

    PRE_ROUTE = "pre_route"
    POST_ROUTE = "post_route"
    PRE_DATA = "pre_data"
    POST_DATA = "post_data"
    PRE_TOOL = "pre_tool"
    POST_TOOL = "post_tool"
    PRE_CHECK = "pre_check"
    POST_CHECK = "post_check"
    PRE_OUTPUT = "pre_output"
    POST_OUTPUT = "post_output"
    ON_ERROR = "on_error"


@dataclass
class HookCtx:
    """钩子上下文：跨层传递的统一载体，不承载业务判定。"""

    stage: str = ""
    session_id: str = "default"
    trace_id: str = ""
    tool: str = ""
    payload: MutableMapping[str, object] = field(default_factory=dict)
    result: object = None
    error: str | None = None
    started: float = field(default_factory=time.perf_counter)
    extra: MutableMapping[str, object] = field(default_factory=dict)

    @property
    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 3)


Handler = Callable[[HookCtx], object]


class HookBus:
    """某个 Inspector 实例专属的挂点总线。handler 可以返回 None 或 awaitable。"""

    def __init__(self, max_events: int = 500) -> None:
        self._handlers: MutableMapping[Stage, list[Handler]] = {}
        self._events: deque[HookCtx] = deque(maxlen=max(10, int(max_events)))

    # ------------------------------------------------------------ 注册与清理

    def on(self, stage: Stage, handler: Handler) -> None:
        """注册处理器；同一 stage 同一函数只注册一次。"""
        bucket = self._handlers.setdefault(stage, [])
        if handler not in bucket:
            bucket.append(handler)

    def clear(self, stage: Stage | None = None) -> None:
        """清空全部或单个 stage 的处理器与事件（测试/重启用）。"""
        if stage is None:
            self._handlers.clear()
            self._events.clear()
            return
        self._handlers.pop(stage, None)
        kept = [e for e in self._events if e.stage != stage.value]
        self._events = deque(kept, maxlen=self._events.maxlen)

    def events(self, limit: int = 50) -> list[Mapping[str, object]]:
        """最近事件（可观测端点用）。"""
        items = list(self._events)[-max(1, int(limit)):]
        return [
            {
                "stage": e.stage, "tool": e.tool,
                "session_id": e.session_id, "trace_id": e.trace_id,
                "elapsed_ms": e.elapsed_ms, "error": e.error,
            }
            for e in items
        ]

    # ------------------------------------------------------------ 派发

    def _handlers_for(self, stage: Stage) -> Sequence[Handler]:
        return tuple(self._handlers.get(stage, ()))

    async def emit(self, stage: Stage, ctx: HookCtx) -> list[Mapping[str, object]]:
        """广播事件（只观察、不否决）；HookRejected 在 emit 中被记日志但不抛出。"""
        ctx.stage = stage.value
        self._events.append(ctx)
        for handler in self._handlers_for(stage):
            try:
                result = handler(ctx)
                if isawaitable(result):
                    await result
            except HookRejected:
                _log.warning("hook_rejected_in_emit stage=%s", stage.value)
            except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
                _log.warning("hook_handler_failed stage=%s error=%s", stage.value, exc)
        return self.events(10)

    async def guard(self, stage: Stage, ctx: HookCtx) -> None:
        """放行判定：任一 handler 抛 HookRejected 即否决。"""
        ctx.stage = stage.value
        for handler in self._handlers_for(stage):
            try:
                result = handler(ctx)
                if isawaitable(result):
                    await result
            except HookRejected:
                raise
            except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
                _log.warning("hook_guard_degraded stage=%s error=%s", stage.value, exc)

    def _run_sync_handler(self, stage: Stage, handler: Handler,
                          ctx: HookCtx, veto: bool) -> None:
        if iscoroutinefunction(handler):
            self._run_coroutine(handler(ctx), veto=veto, stage=stage)
            return
        try:
            result = handler(ctx)
            if isawaitable(result):
                self._run_coroutine(result, veto=veto, stage=stage)
        except HookRejected:
            if veto:
                raise
            _log.warning("hook_rejected_in_emit stage=%s", stage.value)
        except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
            _log.warning("hook_sync_failed stage=%s error=%s", stage.value, exc)

    @staticmethod
    def _run_coroutine(coro: Awaitable[object], *, veto: bool, stage: Stage) -> None:
        """同步上下文跑协程：无事件循环直接 asyncio.run；有循环则用独立线程。"""
        async def _runner() -> None:
            try:
                await coro
            except HookRejected:
                if veto:
                    raise
                _log.warning("hook_rejected_in_emit stage=%s", stage.value)
            except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
                _log.warning("hook_async_failed stage=%s error=%s", stage.value, exc)

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(_runner())
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, _runner())
            future.result()

    def guard_sync(self, stage: Stage, ctx: HookCtx) -> None:
        """guard 的同步入口：只执行当前 stage，否决结果返回前确定。"""
        ctx.stage = stage.value
        for handler in self._handlers_for(stage):
            self._run_sync_handler(stage, handler, ctx, veto=True)

    def emit_sync(self, stage: Stage, ctx: HookCtx) -> None:
        """emit 的同步入口：只执行当前 stage，只观察不否决。"""
        ctx.stage = stage.value
        self._events.append(ctx)
        for handler in self._handlers_for(stage):
            self._run_sync_handler(stage, handler, ctx, veto=False)


__all__ = ["HookRejected", "Stage", "HookCtx", "HookBus", "Handler"]