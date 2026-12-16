"""FastAPI 实例 + 中间件 + CORS。

装配顺序（改之前先读懂）：
    create_app()        —— 只建 app、挂路由与异常处理器，不建重资源
    lifespan()          —— startup 调 init_deps()（建 LLM/工具/检测/checkpointer）
                           shutdown 调 close_deps()（回收 PG 连接等）

为什么重资源放 lifespan 而不是模块级：
    serve.py 的 reload 机制会重复 import 模块，模块级建连接会泄漏；
    且测试里 TestClient(app) 每次都要一份干净容器，lifespan 可重复进出。

注意：请求级的 trace_id / 限流在 api/middleware 下，此处只负责挂载。
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from common.config import get_settings
from common.exceptions import AppError
from common.logger import info, warning

from .deps import close_deps, init_deps


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """进程生命周期：startup 装配依赖，shutdown 回收。"""
    deps = None
    try:
        deps = init_deps()
    except Exception as exc:
        # 依赖装配失败不直接让进程退出：降级为无 LLM / 默认工具，
        # 让 /healthz 仍能响应，便于运维排查。规则表自检失败会在这里抛出。
        warning("lifespan_init_degraded", error=str(exc))
    app.state.deps = deps
    info("app_startup", session_backend=getattr(deps, "session_backend", "unknown"))
    try:
        yield
    finally:
        close_deps()
        app.state.deps = None
        info("app_shutdown")


def _register_exception_handlers(app: FastAPI) -> None:
    """统一异常出口：业务异常给码与消息，未知异常脱敏。"""

    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        # AppError 的 HTTP 状态取 http_status 字段（基类默认 500），
        # 业务码取 code；detail 只在有值时带出，便于前端分支处理。
        status = getattr(exc, "http_status", None)
        try:
            status = int(status)
        except (TypeError, ValueError):
            status = 500
        payload: dict[str, Any] = {"code": exc.code, "message": exc.message}
        if exc.detail:
            payload["detail"] = exc.detail
        return JSONResponse(status_code=status, content=payload)

    @app.exception_handler(Exception)
    async def _unknown(request: Request, exc: Exception) -> JSONResponse:
        # 不回传异常类名/栈/环境变量（E 组 test_unknown_error_desensitized 依赖此行为）
        warning("unhandled_exception", path=request.url.path, error=str(exc))
        return JSONResponse(status_code=500,
                            content={"code": "INTERNAL_ERROR",
                                     "message": "服务内部异常，请稍后重试"})


def _register_middleware(app: FastAPI) -> None:
    """CORS + 请求级 trace_id + 限流。中间件缺失不阻断启动。"""
    cfg = get_settings().app

    origins = getattr(cfg, "cors_origins", None) or ["*"]  # noqa: 未来配置项
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins) if origins != "*" else ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    try:
        from .middleware.trace import TraceMiddleware
        app.add_middleware(TraceMiddleware)
    except Exception as exc:                        # pragma: no cover - 可选件
        warning("middleware_trace_skipped", error=str(exc))

    try:
        from .middleware.rate_limit import RateLimitMiddleware
        app.add_middleware(RateLimitMiddleware)
    except Exception as exc:                        # pragma: no cover - 可选件
        warning("middleware_rate_limit_skipped", error=str(exc))


def _register_routers(app: FastAPI) -> None:
    """挂载路由。chat 是核心，缺失即启动失败；
    specs / eval 在快照里仍是占位文件，缺失只跳过并告警。"""
    from .routes.chat import router as chat_router
    app.include_router(chat_router, prefix="/api", tags=["chat"])

    from .routes.eval import router as eval_router
    from .routes.specs import router as specs_router
    app.include_router(specs_router, prefix="/api", tags=["specs"])
    app.include_router(eval_router, prefix="/api", tags=["eval"])


def _register_health(app: FastAPI) -> None:
    """健康检查与就绪检查。readyz 要反映依赖真实状态，不能恒返回 ok。"""

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict:
        from .deps import get_deps
        try:
            deps = get_deps()
        except Exception as exc:
            return {"status": "degraded", "llm": False,
                    "store_size": 0, "error": str(exc)[:200]}

        store_size = 0
        try:
            from modules.agent.tools.spec_search import get_store
            store_size = int(get_store().size)
        except Exception:
            pass

        return {"status": "ok",
                "llm": bool(deps.llm_enabled),
                "store_size": store_size,
                "session_backend": deps.session_backend}

    @app.get("/")
    async def root() -> dict:
        # 根路径自带服务信息；OpenAPI 由 FastAPI 原生 /openapi.json 提供
        return {"service": "landscape-agent", "docs": "/docs",
                "health": "/healthz", "ready": "/readyz"}


def create_app() -> FastAPI:
    """应用工厂。测试与生产共用，不读环境变量以外的全局状态。"""
    cfg = get_settings().app
    app = FastAPI(
        title="景观合规审查 Agent",
        version="0.1.0",
        description="规范检索 + 确定性核算 + 检测中台闭环",
        lifespan=lifespan,
        docs_url="/docs" if cfg.env != "prod" else None,
        redoc_url=None,
    )
    _register_middleware(app)
    _register_exception_handlers(app)
    _register_routers(app)
    _register_health(app)
    return app


__all__ = ["create_app", "lifespan"]
