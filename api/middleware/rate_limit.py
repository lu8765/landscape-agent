"""限流中间件：按客户端标识做固定/滑动窗口计数。

设计取舍：
    不引外部依赖（redis 可选），默认进程内滑动窗口。
    多进程下各进程独立计数，实际配额 = 单进程配额 × 进程数，
    这是可接受的近似——真正的全局限流应走网关或 redis，此处只挡突发。

    任何异常都放行：限流器故障不能让全站不可用。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

#: 默认窗口参数。可在 settings.app 上同名覆盖。
DEFAULT_WINDOW_SECONDS = 60
DEFAULT_MAX_REQUESTS = 120

#: 不计入限流的路径（健康检查、文档）
EXEMPT_PATHS = ("/healthz", "/readyz", "/docs", "/redoc", "/openapi.json")

_lock = threading.Lock()
_buckets: Dict[str, Deque[float]] = {}


def client_key(request: Request) -> str:
    """客户端标识：优先 X-Forwarded-For 首段，其次直连 IP。"""
    fwd = request.headers.get("X-Forwarded-For") or ""
    if fwd:
        return fwd.split(",")[0].strip()[:64]
    return (request.client.host if request.client else "unknown") or "unknown"


def _prune(ts: float, window: float, bucket: Deque[float]) -> None:
    """删掉窗口外的旧时间戳。调用方需持锁。"""
    cutoff = ts - window
    while bucket and bucket[0] < cutoff:
        bucket.popleft()


def hit(key: str, window: float, limit: int, ts: float | None = None) -> tuple:
    """记一次命中。返回 (是否放行, 当前计数, 重试等待秒)。纯函数便于单测。"""
    now = time.monotonic() if ts is None else ts
    with _lock:
        bucket = _buckets.setdefault(key, deque())
        _prune(now, window, bucket)
        if len(bucket) >= limit:
            retry = max(1, int(bucket[0] + window - now) + 1)
            return False, len(bucket), retry
        bucket.append(now)
        return True, len(bucket) + 1, 0


def reset() -> None:
    """清空计数。测试用。"""
    with _lock:
        _buckets.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """滑动窗口限流。超限返回 429 + 标准错误体。"""

    def __init__(self, app, **kwargs) -> None:
        super().__init__(app)
        self.window = float(kwargs.get("window_seconds", DEFAULT_WINDOW_SECONDS))
        self.limit = int(kwargs.get("max_requests", DEFAULT_MAX_REQUESTS))

    def _load_conf(self) -> None:
        """从配置覆盖默认值。配置读取失败就用默认值，不抛。"""
        try:
            from common.config import get_settings
            cfg = get_settings().app
            self.window = float(getattr(cfg, "rate_limit_window", self.window))
            self.limit = int(getattr(cfg, "rate_limit_max", self.limit))
        except Exception:
            pass

    async def dispatch(self, request: Request, call_next) -> Response:
        try:  # pragma: no cover - 装配分支
            self._load_conf()
        except Exception:
            pass

        path = request.url.path
        if any(path.startswith(p) for p in EXEMPT_PATHS):
            return await call_next(request)

        try:
            key = client_key(request)
            allowed, count, retry = hit(key, self.window, self.limit)
        except Exception:
            return await call_next(request)     # 限流器故障 → 放行

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"code": "RATE_LIMITED",
                         "message": f"请求过于频繁，请 {retry} 秒后重试"},
                headers={"Retry-After": str(retry),
                         "X-RateLimit-Limit": str(self.limit),
                         "X-RateLimit-Remaining": "0"},
            )

        response = await call_next(request)
        try:
            response.headers["X-RateLimit-Limit"] = str(self.limit)
            response.headers["X-RateLimit-Remaining"] = str(max(0, self.limit - count))
        except Exception:
            pass
        return response


__all__ = ["RateLimitMiddleware", "hit", "reset", "client_key",
           "DEFAULT_WINDOW_SECONDS", "DEFAULT_MAX_REQUESTS"]
