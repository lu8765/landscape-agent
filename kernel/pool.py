"""执行核调用池（Invocation Pool）：超时、熔断、降级与挂点事件。

钩子来源：优先用调用方注入的检测中台实例的 HookBus，未注入时取注册表当前 Inspector。
没有检测中台（例如极简 CLI 启动）时自动跳过钩子，池本身照常工作。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Mapping, MutableMapping, Optional

from common.exceptions import AppError
from common.logger import warning
from infra.inspector.hooks import HookBus, HookCtx, HookRejected, Stage

FAIL_THRESHOLD = 3
COOLDOWN_SEC = 30.0
DEFAULT_TIMEOUT = 8.0


class PoolError(Exception):
    """池层错误：熔断短路 / 超时。不是业务错误，是能力不可用。"""


class CircuitOpen(PoolError):
    """熔断器打开：该能力暂时不可用。"""


class BudgetExceeded(PoolError):
    """超时预算耗尽。"""


@dataclass
class _Stat:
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


_STATS: MutableMapping[str, _Stat] = {}


def stats() -> Mapping[str, Mapping[str, object]]:
    """各能力运行态（可观测端点用）。"""
    return {
        key: {
            "calls": value.calls, "fails": value.fails,
            "avg_ms": round(value.total_ms / value.calls, 3) if value.calls else 0.0,
            "open": value.open,
        }
        for key, value in _STATS.items()
    }


def reset() -> None:
    """复位（测试用）。"""
    _STATS.clear()


def _resolve_hooks(inspector: object | None) -> HookBus | None:
    target = inspector
    if target is None:
        try:
            from kernel.registry import get_inspector
            target = get_inspector()
        except (ImportError, RuntimeError, ValueError):
            return None
    hooks = getattr(target, "hooks", None)
    return hooks if isinstance(hooks, HookBus) else None


async def invoke(name: str, fn: Callable[[], Awaitable[object]], *,
                 stage: Stage = Stage.PRE_TOOL,
                 session_id: str = "default", trace_id: str = "",
                 timeout: float = DEFAULT_TIMEOUT,
                 payload: Optional[Mapping[str, object]] = None,
                 fallback: object = None,
                 inspector: object | None = None) -> object:
    """经池子发起一次调用；失败/熔断/超时返回 fallback，fallback=RAISE 则抛出。"""
    st = _STATS.setdefault(name, _Stat())
    hooks = _resolve_hooks(inspector)
    ctx = HookCtx(session_id=session_id, trace_id=trace_id, tool=name,
                  payload=dict(payload or {}))

    if st.open:
        ctx.error = "circuit_open"
        if hooks is not None:
            await hooks.emit(Stage.ON_ERROR, ctx)
        warning("pool_circuit_open", tool=name, fails=st.fails)
        return _unwrap(fallback)

    try:
        if hooks is not None:
            await hooks.guard(stage, ctx)
    except HookRejected as exc:
        ctx.error = f"hook_rejected:{exc}"
        if hooks is not None:
            await hooks.emit(Stage.ON_ERROR, ctx)
        return _unwrap(fallback)

    if hooks is not None:
        await hooks.emit(stage, ctx)
    started = time.perf_counter()
    try:
        if timeout and timeout > 0:
            out = await asyncio.wait_for(fn(), timeout=timeout)
        else:
            out = await fn()
        st.ok(round((time.perf_counter() - started) * 1000, 3))
        ctx.result = out
        if hooks is not None:
            post_stage = Stage(str(stage.value).replace("pre_", "post_"))
            await hooks.emit(post_stage, ctx)
        return out
    except asyncio.TimeoutError:
        st.fail()
        ctx.error = "timeout"
        if hooks is not None:
            await hooks.emit(Stage.ON_ERROR, ctx)
        warning("pool_timeout", tool=name, timeout=timeout)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AppError) as exc:
        st.fail()
        ctx.error = str(exc)
        if hooks is not None:
            await hooks.emit(Stage.ON_ERROR, ctx)
        warning("pool_call_failed", tool=name, error=str(exc))
    return _unwrap(fallback)


class _Raise:
    """哨兵：fallback=RAISE 时把池层异常抛出去。"""

    def __repr__(self) -> str:
        return "RAISE"


RAISE = _Raise()
_RAISE = RAISE


def _unwrap(fallback: object) -> object:
    if isinstance(fallback, _Raise):
        raise PoolError("调用池：能力不可用")
    return fallback


__all__ = [
    "invoke", "stats", "reset", "PoolError", "CircuitOpen", "BudgetExceeded",
    "FAIL_THRESHOLD", "COOLDOWN_SEC", "DEFAULT_TIMEOUT", "RAISE", "_RAISE",
]