"""中台门面（Facade）：全项目装配中台的唯一位置。

解决的问题（架构复盘结论）：
    原先 modules/agent/service.py 直接 `from infra.data_center.vector_store
    import VectorStore` / `from infra.inspector.validator import Inspector`，
    业务层与中台实现编译期绑死，换实现要改业务代码 —— 架构图里的
    「数据中台 / 检测中台可解耦切换」落不了地。

现在的依赖方向（单向，不可倒挂）：
    api / core / modules  ──>  infra.facade  ──>  infra.{data_center,inspector,llm}
    业务层只依赖 infra.ports 里的接口，不 import 任何具体实现。

用法：
    from infra.facade import get_data, get_inspector, get_llm
    hits = await get_data().search(q, top_k=5)
    ok, vs = get_inspector().inspect(facts)

替换实现（如接外部检索服务）：
    from infra.facade import set_data
    set_data(MyExternalSearch())
    之后全链路走新实现，业务代码一行不动。
"""
from __future__ import annotations

import threading
from typing import Any, Optional

from common.logger import info, warning
from infra.ports.data_port import DataPort
from infra.ports.inspector_port import InspectorPort

_lock = threading.RLock()
_data: Optional[DataPort] = None
_inspector: Optional[InspectorPort] = None
_llm: Any = None
_llm_ready: bool = False
_session: Any = None


# ---------------------------------------------------------------- 数据中台


def get_data() -> DataPort:
    """取数据中台。默认懒装配本地/pgvector 实现。"""
    global _data
    if _data is not None:
        return _data
    with _lock:
        if _data is not None:
            return _data
        # 复用 spec_search 的全局 store 单例：与检索工具共享同一份数据，
        # 避免门面另起一个空库导致「门面查不到、工具查得到」的分裂。
        from modules.agent.tools.spec_search import get_store
        store = get_store()
        _data = _StoreAdapter(store)
        try:
            _data.ensure_ready()
        except Exception as exc:                       # 降级不阻断
            warning("data_port_ensure_failed", error=str(exc))
        info("data_port_bound", backend=_data.backend)
        return _data


def set_data(impl: Optional[DataPort]) -> None:
    """注入自定义数据中台实现（测试 mock / 外部检索服务）。传 None 复位。"""
    global _data
    with _lock:
        _data = impl
        info("data_port_rebound", impl=type(impl).__name__ if impl else "none")


class _StoreAdapter:
    """VectorStore -> DataPort 的薄适配。

    真实 VectorStore.search 返回 List[SpecHit]（对象，非 dict），
    这里统一成 dict，让业务层不必认识 SpecHit / VectorStore 任何一个。
    异常一律吞成空列表 —— 检索降级不阻断主链路。
    """

    _FIELDS = ("clause_id", "title", "content", "source", "score", "page", "kind")

    def __init__(self, store: Any) -> None:
        self._store = store

    async def search(self, query: str, top_k: int = 5,
                     source: Any = None) -> list:
        try:
            try:
                hits = self._store.search(query, top_k=top_k, source=source)
            except TypeError:
                # 底层实现不认 source 过滤（如本地 VectorStore）→ 退化为不过滤
                hits = self._store.search(query, top_k=top_k)
        except Exception as exc:
            warning("data_search_failed", error=str(exc))
            return []
        out = []
        for h in (hits or []):
            if isinstance(h, dict):
                out.append(dict(h))
            else:
                out.append({k: getattr(h, k, "") for k in self._FIELDS})
        return out

    def ensure_ready(self) -> None:
        """确保数据就绪。VectorStore 没有 ensure_ready，用 size 判定 + ingest_dir。"""
        try:
            if int(getattr(self._store, "size", 0) or 0) == 0:
                self._store.ingest_dir()
        except Exception as exc:
            warning("data_ensure_failed", error=str(exc))

    @property
    def backend(self) -> str:
        return str(getattr(self._store, "backend", "local"))


# ---------------------------------------------------------------- 检测中台


def get_inspector() -> InspectorPort:
    """取检测中台。默认懒装配规则校验器。"""
    global _inspector
    if _inspector is not None:
        return _inspector
    with _lock:
        if _inspector is not None:
            return _inspector
        from infra.inspector.validator import Inspector
        _inspector = Inspector()
        info("inspector_port_bound", impl="Inspector")
        return _inspector


def set_inspector(impl: Optional[InspectorPort]) -> None:
    """注入自定义检测中台实现。"""
    global _inspector
    with _lock:
        _inspector = impl
        info("inspector_port_rebound", impl=type(impl).__name__ if impl else "none")


# ---------------------------------------------------------------- 会话库


def get_session():
    """取会话仓储（数据中台·会话库）。默认本地分文件实现。"""
    global _session
    if _session is not None:
        return _session
    with _lock:
        if _session is not None:
            return _session
        from infra.data_base import session_store
        from infra.ports.session_port import SessionPort

        class _SessAdapter:
            """session_store 模块 -> SessionPort 的薄适配（模块本就是单例语义）。"""

            def get(self, sid):
                return session_store.get_state(sid)

            def save(self, sid, state):
                session_store.save_state(sid, state)

            def reset(self, sid):
                session_store.reset(sid)

            def all_sessions(self):
                return session_store.all_sessions()

        _session = _SessAdapter()
        if not isinstance(_session, SessionPort):   # pragma: no cover
            warning("session_port_mismatch", impl=type(_session).__name__)
        info("session_port_bound", impl="session_store")
        return _session


def set_session(impl) -> None:
    """注入自定义会话仓储（PG / Redis / mock）。"""
    global _session
    with _lock:
        _session = impl
        info("session_port_rebound", impl=type(impl).__name__ if impl else "none")


# ---------------------------------------------------------------- LLM


def get_llm() -> Any:
    """取 LLM 客户端。未配置密钥时返回 NullLLM（恒返回 None，不抛异常）。"""
    global _llm, _llm_ready
    if _llm_ready:
        return _llm
    with _lock:
        if _llm_ready:
            return _llm
        from infra.llm.client import NullLLM, build_llm
        try:
            _llm = build_llm()
        except Exception as exc:
            warning("llm_build_failed", error=str(exc))
            _llm = NullLLM()
        _llm_ready = True
        info("llm_bound", impl=type(_llm).__name__)
        return _llm


def set_llm(impl: Any) -> None:
    """注入自定义 LLM（测试 mock）。"""
    global _llm, _llm_ready
    with _lock:
        _llm = impl if impl is not None else NullLLM()
        _llm_ready = True


def reset() -> None:
    """复位全部绑定（测试用）。"""
    global _data, _inspector, _llm, _llm_ready, _session
    with _lock:
        _data = None
        _inspector = None
        _llm = None
        _llm_ready = False
        _session = None


__all__ = ["get_data", "set_data", "get_inspector", "set_inspector",
           "get_llm", "set_llm", "get_session", "set_session", "reset",
           "DataPort", "InspectorPort", "SessionPort"]
