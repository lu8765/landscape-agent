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
from typing import AsyncIterator, Mapping, MutableMapping

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from common.config import get_settings
from common.exceptions import AppError
from common.logger import info, warning

from .deps import close_deps, init_deps


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """进程生命周期：startup 装配依赖（先装钩子与中台绑定），shutdown 回收。"""
    deps = None
    try:
        # 检测层的层内 hooks 与中台注册只在这里装一次；不装则挂点全是空转
        from kernel.bootstrap import setup
        setup()
        deps = init_deps()
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        # 依赖装配失败不直接让进程退出：降级为无 LLM / 默认工具，
        # 让 /healthz 仍能响应，便于运维排查。规则表自检失败会在这里抛出。
        warning("lifespan_init_degraded", error=str(exc))
    app.state.deps = deps
    info("app_startup", session_backend=getattr(deps, "session_backend", "unknown"))
    try:
        yield
    finally:
        try:
            from kernel.bootstrap import shutdown
            shutdown()
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
            warning("app_shutdown_center_failed", error=str(exc))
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
        payload: Mapping[str, object] = {"code": exc.code, "message": exc.message}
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
    except (ImportError, AttributeError) as exc:
        warning("middleware_trace_skipped", error=str(exc))

    try:
        from .middleware.rate_limit import RateLimitMiddleware
        app.add_middleware(RateLimitMiddleware)
    except (ImportError, AttributeError) as exc:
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
    async def healthz() -> Mapping[str, object]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        from fastapi.responses import JSONResponse
        from .deps import get_deps, PG_ERRORS
        try:
            deps = get_deps()
        except PG_ERRORS as exc:
            return JSONResponse(status_code=503, content={
                "status": "unavailable", "llm": False,
                "store_size": 0, "error": str(exc)[:200]})

        store_size = 0
        data_center: Mapping[str, object] = {"overall_stage": "unknown", "issues": 0}
        try:
            from kernel.registry import get_center
            center = get_center()
            if center is None:
                return JSONResponse(status_code=503, content={
                    "status": "unavailable", "llm": bool(deps.llm_enabled),
                    "store_size": 0, "data_center": data_center,
                    "error": "data_center 未装配"})
            report = center.capability_report()
            data_center = {
                "overall_stage": report.overall_stage,
                "issues": len(report.issues),
                "libraries": {lib.name: lib.stage for lib in report.libraries},
            }
            store_size = int(center.knowledge.size)
        except PG_ERRORS + (ImportError, ValueError, TypeError,
                            AttributeError, KeyError) as exc:
            return JSONResponse(status_code=503, content={
                "status": "unavailable", "llm": bool(deps.llm_enabled),
                "store_size": 0, "data_center": data_center,
                "error": str(exc)[:200]})

        detection: Mapping[str, object] = {"policy_version": "", "rules": 0,
                                           "metrics": {}}
        try:
            inspector = deps.inspector
            capability = getattr(inspector, "capability", None)
            if callable(capability):
                detection = dict(capability())
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            warning("readyz_detection_failed", error=str(exc))

        embedding: Mapping[str, object] = {"status": "skipped", "detail": "未执行 embedding 探针"}
        try:
            health_getter = getattr(center, "embedding_health", None)
            if callable(health_getter):
                embedding = dict(health_getter())
        except (AttributeError, TypeError, ValueError, RuntimeError, OSError) as exc:
            warning("readyz_embedding_failed", error=str(exc))
            embedding = {"status": "error", "detail": f"embedding 健康探针异常：{exc}"}

        overall = str(data_center.get("overall_stage", "unknown"))
        ready = overall in ("ready", "stale", "degraded") and int(detection.get("rules", 0) or 0) > 0
        embedding_status = str(embedding.get("status", "unknown"))
        degraded_reasons: list[str] = []
        if embedding_status == "error":
            degraded_reasons.append(
                "embedding: " + str(embedding.get("detail", "embedding 不可用")))
        if overall == "degraded":
            degraded_reasons.append("data_center: overall_stage=degraded")
        if not ready:
            status = "unavailable"
        elif degraded_reasons:
            status = "degraded"
        else:
            status = "ok"
        body: Mapping[str, object] = {
            "status": status,
            "llm": bool(deps.llm_enabled),
            "store_size": store_size,
            "session_backend": deps.session_backend,
            "data_center": data_center,
            "detection": detection,
            "embedding": embedding,
            "degraded_reasons": degraded_reasons,
        }
        if not ready:
            return JSONResponse(status_code=503, content=dict(body))
        return body

    @app.get("/detection/status")
    async def detection_status() -> Mapping[str, object]:
        """检测中台可观测端点：策略版本、审计 sink、运行指标、最近挂点事件。"""
        from .deps import get_deps
        inspector = get_deps().inspector
        capability = getattr(inspector, "capability", None)
        body: MutableMapping[str, object] = dict(capability()) if callable(capability) else {}
        hooks = getattr(inspector, "hooks", None)
        events = getattr(hooks, "events", None)
        if callable(events):
            body["recent_events"] = list(events(20))
        return body

    @app.get("/")
    async def root() -> Mapping[str, object]:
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
