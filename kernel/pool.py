"""执行核调用池（Invocation Pool）：架构图「执行 AGENT 调用池」的落地。

架构图把执行 AGENT 画成一个「调用池」，而不是一串函数调用。池子该有的三件事，
原先一件都没有：
    1. 统一入口   —— 所有工具/中台调用都从池子过，便于拦截与计量
    2. 熔断降级   —— 同一能力连续失败到阈值就短路，不再反复打穿
    3. 超时预算   —— 单次调用有预算，不因一个慢依赖拖死整条链路

本模块只做这三件事，不认识任何具体工具（工具在 modules/agent/tools）。
与 kernel.hooks 配合：池子在每个调用前后发挂点事件，
限流/审计/监测都是钩子，池子本身不含这些策略。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Optional

from common.logger import warning
from kernel.hooks import HookCtx, Stage, emit, guard

#: 熔断阈值：连续失败达到即短路
FAIL_THRESHOLD = 3
#: 熔断恢复窗口（秒）：短路后过这个时长放行一次探测
COOLDOWN_SEC = 30.0
#: 单次调用默认预算（秒）
DEFAULT_TIMEOUT = 8.0


class PoolError(Exception):
    """池层错误：熔断短路 / 超时。不是业务错误，是能力不可用。"""


class CircuitOpen(PoolError):
    """熔断器打开：该能力暂时不可用。"""


class BudgetExceeded(PoolError):
    """超时预算耗尽。"""


@dataclass
class _Stat:
    """单个被调用能力的运行态。"""

    fails: int = 0
    last_fail: float = 0.0
    calls: int = 0
    total_ms: float = 0.0

    @property
    def open(self) -> bool:
        return self.fails >= FAIL_THRESHOLD and (time.monotonic() - self.last_fail) < COOLDOWN_SEC

    def ok(self, ms: float) -> None:
        self.calls += 1
        self.total_ms += ms
        self.fails = 0

    def fail(self) -> None:
        self.fails += 1
        self.last_fail = time.monotonic()


_STATS: Dict[str, _Stat] = {}


def stats() -> Dict[str, Dict[str, Any]]:
    """各能力运行态（可观测端点用）。"""
    return {k: {"calls": v.calls, "fails": v.fails,
                "avg_ms": round(v.total_ms / v.calls, 3) if v.calls else 0.0,
                "open": v.open}
            for k, v in _STATS.items()}


def reset() -> None:
    """复位（测试用）。"""
    _STATS.clear()


async def invoke(name: str, fn: Callable[[], Awaitable[Any]], *,
                 stage: Stage = Stage.PRE_TOOL,
                 session_id: str = "default", trace_id: str = "",
                 timeout: float = DEFAULT_TIMEOUT,
                 payload: Optional[Dict[str, Any]] = None,
                 fallback: Any = None) -> Any:
    """经池子发起一次调用。

    name      能力名（熔断/计量按它分组）
    fn        实际调用（无参可调用对象）
    timeout   预算秒数；<=0 表示不限
    fallback  失败/熔断/超时时的兜底返回值（默认 None）
              传 _RAISE 则把池层异常抛给调用方
    """
    st = _STATS.setdefault(name, _Stat())
    ctx = HookCtx(session_id=session_id, trace_id=trace_id, tool=name,
                  payload=dict(payload or {}))

    if st.open:
        ctx.error = "circuit_open"
        await emit(Stage.ON_ERROR, ctx)
        warning("pool_circuit_open", tool=name, fails=st.fails)
        return _unwrap(fallback)
    try:
        await guard(stage, ctx)
    except Exception as exc:                       # 钩子否决 = 制裁生效
        ctx.error = f"hook_rejected:{exc}"
        await emit(Stage.ON_ERROR, ctx)
        return _unwrap(fallback)

    await emit(stage, ctx)
    t0 = time.perf_counter()
    try:
        if timeout and timeout > 0:
            out = await asyncio.wait_for(fn(), timeout=timeout)
        else:
            out = await fn()
        st.ok(round((time.perf_counter() - t0) * 1000, 3))
        ctx.result = out
        await emit(Stage(str(stage.value).replace("pre_", "post_")), ctx)
        return out
    except asyncio.TimeoutError:
        st.fail()
        ctx.error = "timeout"
        await emit(Stage.ON_ERROR, ctx)
        warning("pool_timeout", tool=name, timeout=timeout)
    except Exception as exc:
        st.fail()
        ctx.error = str(exc)
        await emit(Stage.ON_ERROR, ctx)
        warning("pool_call_failed", tool=name, error=str(exc))
    return _unwrap(fallback)


class _Raise:
    """哨兵：fallback=_RAISE 时把池层异常抛出去。"""

    def __repr__(self) -> str:
        return "RAISE"


_RAISE = _Raise()


def _unwrap(fallback: Any) -> Any:
    if isinstance(fallback, _Raise):
        raise PoolError("调用池：能力不可用")
    return fallback


__all__ = ["invoke", "stats", "reset", "PoolError", "CircuitOpen",
           "BudgetExceeded", "FAIL_THRESHOLD", "COOLDOWN_SEC",
           "DEFAULT_TIMEOUT", "RAISE"]
