"""依赖注入容器：API 层的 tools / inspector / llm / checkpointer 唯一来源。

【为什么需要它】
    历史上 api/routes/chat.py 直接 `from main import build_context`，
    导致三个问题：
        1. API 反向依赖 CLI 入口模块（main.py），分层倒挂；
        2. main.py 的 _LLM / _REGISTRY 是模块级单例，import 即建连接，
           测试与多进程下无法替换、无法回收；
        3. 没有生命周期钩子，PG checkpointer 这类需要 setup() 的资源无处安放。

    本模块把「装配」收口到一处：api/app.py 的 lifespan 调 init_deps() /
    close_deps()，路由层只调 get_deps() 取只读快照。替换实现（测试 mock、
    多租户差异化）走 set_deps() / reset_deps()。

【与 main.py 的关系】
    main.py 是 CLI 入口，自己持有一份 _LLM / _REGISTRY 供命令行使用；
    本模块是 API 入口的容器，两者共用同一套构造函数（build_llm /
    ToolRegistry / Inspector），不共用实例。这是刻意的：CLI 与 API
    可能跑在不同进程，共享实例反而带来生命周期纠缠。

【不使用 Any / dict 的部位】
    对外暴露的是 Deps 这个具名容器，字段类型明确；
    只有 langgraph 的 checkpointer.lg 因第三方库无稳定类型标注为 object。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


def _pg_errors() -> tuple[type[BaseException], ...]:
    """PG 驱动的错误类型；没装驱动时为空（只剩标准库错误）。"""
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


#: 装配 / 建表时可能出的错：配置、驱动、连接、建表 SQL
PG_ERRORS = (OSError, RuntimeError, ValueError, KeyError, AttributeError) + _pg_errors()

from common.logger import info, warning

#: 懒加载的模块级单例容器。None 表示尚未初始化。
_container: Optional["Deps"] = None


@dataclass
class Deps:
    """一次进程生命周期内的共享依赖。

    字段都是构造完成的对象，不做惰性工厂——避免请求过程中才发现问题。
    """

    tools: object = field(default=None)          # ToolRegistry
    inspector: object = field(default=None)      # Inspector
    llm: object = field(default=None)            # LLMClient
    checkpointer: object = field(default=None)   # MemoryCheckpointer | PostgresCheckpointer

    @property
    def llm_enabled(self) -> bool:
        """llm 是否可用。NullLLM 也算「已装配但无密钥」，此处只看是否为空。"""
        return self.llm is not None and type(self.llm).__name__ != "NullLLM"

    @property
    def session_backend(self) -> str:
        cur = getattr(self.checkpointer, "backend", None)
        return str(cur) if cur else "memory"


def _build_llm() -> object:
    """装配 LLM：从模型池按 chat 角色取（模型名在池里管，这里不认模型名）。
    失败不致命：降级 NullLLM，意见节点走确定性模板。"""
    try:
        from infra.llm.client import get_pool
        return get_pool().for_role("chat")
    except (ImportError, OSError, ValueError, KeyError) as exc:                       # pragma: no cover - 降级分支
        warning("deps_llm_build_failed", error=str(exc))
        return _null_llm()


def _null_llm() -> object:
    """构造一个不可用的 LLM 占位，避免下游判空分支散落各处。"""
    class _NullLLM:
        async def complete(self, *args, **kwargs):   # pragma: no cover
            return None

        async def chat(self, *args, **kwargs):       # pragma: no cover
            return None

    return _NullLLM()


def _build_tools() -> object:
    """装配工具注册表。TOOLS 默认已登记 spec_search / calculator。"""
    from modules.agent.tools import ToolRegistry
    return ToolRegistry()


def _build_inspector() -> object:
    """复用注册表里的检测中台单例，避免 API 与内核各建一套钩子/审计。"""
    from kernel.registry import get_inspector
    inspector = get_inspector()
    if inspector is None:
        raise RuntimeError("检测中台未装配")
    return inspector


def _build_checkpointer() -> object:
    """装配图快照后端。PG 不可用自动降级内存，不阻断启动。"""
    try:
        from modules.conversation.checkpointer import get_checkpointer
        return get_checkpointer()
    except PG_ERRORS as exc:                       # pragma: no cover - 降级分支
        warning("deps_checkpointer_fallback", error=str(exc))
        from modules.conversation.checkpointer import MemoryCheckpointer
        return MemoryCheckpointer()


def init_deps() -> Deps:
    """构建并注册全局依赖。由 api/app.py 的 lifespan 在 startup 调用。

    重复调用是安全的：返回已有容器，不重复建连接。
    """
    global _container
    if _container is not None:
        return _container

    llm = _build_llm()
    tools = _build_tools()
    inspector = _build_inspector()
    checkpointer = _build_checkpointer()

    _container = Deps(tools=tools, inspector=inspector,
                      llm=llm, checkpointer=checkpointer)

    # checkpointer 可能需要建表（PG）。失败只降级，不阻断启动。
    setup = getattr(checkpointer, "setup", None)
    if callable(setup):
        try:
            setup()
        except PG_ERRORS as exc:                   # pragma: no cover - 降级分支
            warning("deps_checkpointer_setup_failed", error=str(exc))

    info("deps_initialized",
         llm="on" if _container.llm_enabled else "off",
         session_backend=_container.session_backend,
         tools=sorted(getattr(tools, "names", lambda: [])()))
    return _container


def get_deps() -> Deps:
    """取依赖容器。未初始化时按默认配置懒初始化——
    保证单测里不写 lifespan 也能直接调用路由层。"""
    if _container is None:
        return init_deps()
    return _container


def set_deps(deps: Deps) -> None:
    """替换容器。测试注入 mock 用。"""
    global _container
    _container = deps


def reset_deps() -> None:
    """清空容器。shutdown 与测试 teardown 用。"""
    global _container
    close_deps()
    _container = None


def close_deps() -> None:
    """释放需要回收的资源（PG 连接池等）。不抛异常。"""
    if _container is None:
        return
    cp = _container.checkpointer
    for name in ("close", "aclose"):
        fn = getattr(cp, name, None)
        if callable(fn):
            try:
                fn()
            except (OSError, RuntimeError, ValueError) as exc:               # pragma: no cover - 降级分支
                warning("deps_close_failed", hook=name, error=str(exc))
            break
    info("deps_closed", session_backend=_container.session_backend)


__all__ = ["Deps", "init_deps", "get_deps",
           "set_deps", "reset_deps", "close_deps"]
