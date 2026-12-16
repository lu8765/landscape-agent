"""钩子总线（Hook Bus）：架构图「钩子制裁」的落地。

架构图里各中台之间、输入→输出全程都有「钩子」挂点，用于拦截、审计、监测。
原先这些挂点散落成手写代码（限流中间件、trace 中间件、日志调用），
加一个横切关注点就要改多处 —— 这正是「解耦切换」落不了地的原因之一。

设计：
    任何层（意图路由 / 执行核 / 数据中台 / 检测中台）只做两件事：
        await emit(Stage.PRE_TOOL, ctx)          # 抛事件，不关心谁在听
        await guard(Stage.PRE_TOOL, ctx)         # 问一句"放不放行"
    横切逻辑（限流、审计、耗时、脱敏、监测）写成 Handler 注册进来，
    业务代码一行不改就能加/减能力 —— 这就是「钩子制裁」。

    任一 Handler 抛 HookRejected → 本次调用被否决（制裁生效）；
    任一 Handler 自身异常 → 只告警不影响主链路（钩子永远不能拖垮业务）。

对齐关系：
    层间控制 → PRE_*/POST_* 挂点
    全程监测 → emit 的统一事件流（tracer / metrics 订阅）
    钩子制裁 → guard 的否决权
"""
from __future__ import annotations

import asyncio as _a

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional

from common.logger import warning


class HookRejected(Exception):
    """钩子否决：某个 Handler 判定本次调用不应当继续。"""

    def __init__(self, reason: str, stage: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.stage = stage


class Stage(str, Enum):
    """全链路挂点。命名与架构图上的链路一一对应。"""

    # 输入 → 意图路由
    PRE_ROUTE = "pre_route"
    POST_ROUTE = "post_route"
    # 执行核 ↔ 数据中台（双闭环之一）
    PRE_DATA = "pre_data"
    POST_DATA = "post_data"
    # 执行核调用池（工具）
    PRE_TOOL = "pre_tool"
    POST_TOOL = "post_tool"
    # 执行核 ↔ 检测中台（双闭环之二）
    PRE_CHECK = "pre_check"
    POST_CHECK = "post_check"
    # 输出
    PRE_OUTPUT = "pre_output"
    POST_OUTPUT = "post_output"
    # 异常
    ON_ERROR = "on_error"


@dataclass
class HookCtx:
    """钩子上下文：跨层传递的统一载体（不承载业务语义）。"""

    stage: str = ""
    session_id: str = "default"
    trace_id: str = ""
    tool: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: Optional[str] = None
    started: float = field(default_factory=time.perf_counter)
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 3)


#: Handler 签名：(ctx) -> None；抛 HookRejected 即否决
Handler = Callable[[HookCtx], Awaitable[None]]

_SYNC_HANDLERS: Dict[str, list] = {}
_HANDLERS: Dict[str, List[Handler]] = {}
_EVENTS: List[HookCtx] = []
_MAX_EVENTS = 500


def on(stage: Stage, handler: Handler) -> None:
    """注册钩子。同一挂点可挂多个 Handler，按注册顺序执行。
    同步/异步分流登记：同步钩子绝不进 await 路径，异步钩子绝不进同步路径，
    从根上杜绝「await 一个 list」和「协程未 await」两类口径分叉。"""
    if _a.iscoroutinefunction(handler):
        _HANDLERS.setdefault(stage.value, []).append(handler)
    else:
        _SYNC_HANDLERS.setdefault(stage.value, []).append(handler)


def clear(stage: Optional[Stage] = None) -> None:
    """清空钩子（测试用）。"""
    if stage is None:
        _HANDLERS.clear()
        _SYNC_HANDLERS.clear()
    else:
        _HANDLERS.pop(stage.value, None)
        _SYNC_HANDLERS.pop(stage.value, None)
    _EVENTS.clear()


async def emit(stage: Stage, ctx: HookCtx) -> List[HookCtx]:
    """广播事件（只观察、不否决）。全程监测靠订阅这个事件流。"""
    ctx.stage = stage.value
    _EVENTS.append(ctx)
    if len(_EVENTS) > _MAX_EVENTS:
        del _EVENTS[: len(_EVENTS) - _MAX_EVENTS]
    for h in list(_HANDLERS.get(stage.value, [])) + list(_SYNC_HANDLERS.get(stage.value, [])):
        try:
            _r = h(ctx)
            if _a.iscoroutine(_r):
                await _r
        except HookRejected:
            # emit 语义是"只观察"，否决走 guard；这里吞掉但留痕
            warning("hook_rejected_in_emit", stage=stage.value)
        except Exception as exc:                       # 钩子绝不拖垮主链路
            warning("hook_handler_failed", stage=stage.value, error=str(exc))
    return _EVENTS[-10:]


async def _guard_one(h, ctx):
    _r = h(ctx)
    if _a.iscoroutine(_r):
        await _r



def _sync_wrappers():
    """on_either 注册的“同一批钩子”的同步等价形态。

    异步/同步两条放行路径必须面对同一套否决逻辑，
    否则会出现“同步路径放行、异步路径否决”的口径分叉。
    """
    out = []
    seen = set()
    for lst in (_HANDLERS, _SYNC_HANDLERS):
        for h in lst.values():
            for one in h:
                if one in seen:
                    continue
                seen.add(one)
                out.append(one)
    return out


async def _guard(stage: Stage, ctx: HookCtx) -> None:
    ctx.stage = stage.value
    guard_sync(stage, ctx)          # 同步钩子（含 on_either 全量）先判定
    for h in list(_HANDLERS.get(stage.value, [])):
        try:
            _r = h(ctx)
            if _a.iscoroutine(_r):
                await _r
        except HookRejected:
            raise
        except Exception as exc:
            warning("hook_guard_degraded", stage=stage.value, error=str(exc))


async def guard(stage: Stage, ctx: HookCtx) -> None:
    """放行判定。任一 Handler 抛 HookRejected 即否决本次调用。
    同步等价物 guard_sync：同一事件循环里不能用 await，否则钩子会被
    推迟到下一次 await 才执行，出现「本该否决却放行」的时序漏洞。"""
    await _guard(stage, ctx)


def _run_coro(coro):
    """在独立线程里跑完协程（运行中的循环不能直接 asyncio.run）。"""
    import concurrent.futures as _cf
    with _cf.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(__import__("asyncio").run, coro).result()


def on_either(stage: Stage, h) -> None:
    """注册同时覆盖同步/异步两条放行路径的钩子。

    否决语义必须一致：异步钩子在同步路径里用独立线程跑到底，
    保证 guard_sync 返回时否决结果已确定（不能把协程丢给事件循环"稍后执行"）。
    """
    on(stage, h)
    if _a.iscoroutinefunction(h):
        _SYNC_HANDLERS.setdefault(stage.value, []).append(
            lambda ctx: _run_coro(_guard_one(h, ctx)))
    else:
        _SYNC_HANDLERS.setdefault(stage.value, []).append(h)


def guard_sync(stage: Stage, ctx: HookCtx) -> None:
    """放行判定的同步版本：协程钩子在同一个 run_until_complete 里跑完，
    保证返回时否决结果已经确定。"""
    import asyncio as _a
    ctx = ctx or HookCtx()
    ctx.stage = stage.value
    for h in _sync_wrappers():
        try:
            if _a.iscoroutinefunction(h) or not callable(h):
                # 已在运行中的循环里不能再 asyncio.run；用独立线程跑完再返回，
                # 保证「否决结果在 inspect 返回前确定」
                import concurrent.futures as _cf
                with _cf.ThreadPoolExecutor(max_workers=1) as ex:
                    ex.submit(_a.run, _guard_one(h, ctx)).result()
            else:
                h(ctx)
        except HookRejected:
            raise
        except Exception as exc:
            warning("hook_guard_degraded", stage=stage.value, error=str(exc))


def events(limit: int = 50) -> List[Dict[str, Any]]:
    """最近事件（可观测端点用）。"""
    out = []
    for c in _EVENTS[-limit:]:
        out.append({"stage": c.stage, "tool": c.tool,
                    "session_id": c.session_id, "trace_id": c.trace_id,
                    "elapsed_ms": c.elapsed_ms, "error": c.error})
    return out


__all__ = ["Stage", "HookCtx", "HookRejected", "on", "emit", "guard",
           "guard_sync", "on_either", "clear", "events",
           "clear", "events", "Handler"]
