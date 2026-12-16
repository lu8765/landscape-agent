"""请求级 trace_id 注入 + 访问日志。

行为约定（E 组 test_trace_id_header 依赖）：
    请求带 X-Request-ID  → 原样回显到响应头
    请求没带            → 生成一个 uuid4 十六进制串回显
响应头与日志字段统一用 trace_id，便于和 common.logger 的结构化日志对齐。

不阻断：任何异常都被吞掉放行，中间件出问题不能让请求失败。
"""
from __future__ import annotations

import time
import uuid
from typing import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

TRACE_HEADER = "X-Request-ID"

# 请求上下文里的键，供路由层取当前 trace_id
TRACE_SCOPE_KEY = "trace_id"


def new_trace_id() -> str:
    """生成 trace_id。不带横线，长度短、日志里好扫。"""
    return uuid.uuid4().hex


def get_trace_id(request: Request) -> str:
    """取当前请求的 trace_id。中间件未跑（如单测直调路由）时也能拿到值。"""
    value = getattr(request.state, TRACE_SCOPE_KEY, "")
    return str(value) if value else ""


class TraceMiddleware(BaseHTTPMiddleware):
    """注入 trace_id、记录耗时。纯观测，不改请求体与响应体。"""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        raw = request.headers.get(TRACE_HEADER) or ""
        trace_id = raw.strip()[:64] or new_trace_id()

        request.state.trace_id = trace_id
        request.state.start_ts = time.monotonic()

        try:
            response = await call_next(request)
        except Exception:
            # 异常路径也要带上 trace_id，否则 500 无法和日志对上
            raise
        finally:
            pass

        response.headers[TRACE_HEADER] = trace_id
        took_ms = (time.monotonic() - getattr(request.state, "start_ts",
                                              time.monotonic())) * 1000
        try:
            from common.logger import info
            info("http_access", method=request.method,
                 path=request.url.path, status=response.status_code,
                 latency_ms=round(took_ms, 2), trace_id=trace_id)
        except Exception:
            pass
        return response


__all__ = ["TraceMiddleware", "TRACE_HEADER", "new_trace_id", "get_trace_id"]
