"""步骤 4：景观规范检索工具 —— 技能库的第一个真工具。"""
from __future__ import annotations

from typing import Any, Dict,  Optional, Sequence

from common.logger import trace, timed

from infra.data_center.vector_store import VectorStore

from .base import BaseTool, ToolResult


_store: Optional[VectorStore] = None


def get_store() -> VectorStore:
    """模块级单例：embedding 模型与索引只加载一次。"""
    global _store
    if _store is None:
        _store = VectorStore(backend="auto")
    return _store


def set_store(store: Optional[VectorStore]) -> None:
    """测试注入 / 切换后端用；传 None 表示注销。"""
    global _store
    _store = store


def _g(h: Any, key: str, default: Any = "") -> Any:
    """兼容 SpecHit 对象与 dict 两种形态。"""
    if isinstance(h, dict):
        return h.get(key, default)
    return getattr(h, key, default)


def hit_to_dict(h: Any) -> Dict[str, Any]:
    """统一序列化：SpecHit → dict；dict 原样返回。"""
    if isinstance(h, dict):
        return dict(h)
    if hasattr(h, "model_dump"):
        return h.model_dump()
    if hasattr(h, "__dict__"):
        return dict(h.__dict__)
    return dict(h)


def format_hits(hits: Sequence[Any], with_content: bool = True) -> str:
    """把命中条文化成可引用文本块。"""
    if not hits:
        return "（未检索到相关规范条文）"
    lines: List[str] = []
    for i, h in enumerate(hits, 1):
        head = f"[{i}] 《{_g(h, 'source')}》第 {_g(h, 'clause_id')} 条 {_g(h, 'title')}".rstrip()
        lines.append(head + f"（相关度 {float(_g(h, 'score', 0) or 0):.2f}）")
        if with_content:
            lines.append(f"    {_g(h, 'content')}")
    return "\n".join(lines)


def cite(h: Any) -> str:
    return f"《{_g(h, 'source')}》{_g(h, 'clause_id')} {_g(h, 'title')}".strip()


from typing import Any, Dict, List, Optional, Sequence, cast

def _retrieve(store: VectorStore, query: str, top_k: Optional[int],
              where: Optional[Dict[str, str]], strict: bool) -> List[Any]:
    """统一取检索结果，返回 List[Any] 消 IDE 的 object 告警。"""
    if strict and hasattr(store, "search_with_threshold"):
        # 显式分支：不走 getattr(...)+callable(...)，避免返回类型被推成 object
        raw = store.search_with_threshold(query, top_k, where=where)  # type: ignore[attr-defined]
        return list(cast(Sequence[Any], raw)) if raw is not None else []
    hits = store.search(query, top_k, where=where)
    hits_list = list(cast(Sequence[Any], hits)) if hits is not None else []
    if strict:
        from common.config import get_settings
        min_score = float(getattr(get_settings().retrieval, "rerank_min_score", 0.40))
        return [h for h in hits_list if float(_g(h, "score", 0) or 0) >= min_score]
    return hits_list


class SpecSearchTool(BaseTool):
    name = "spec_search"
    description = (
        "检索景观/园林行业规范条文。输入自然语言问题或条号，"
        "返回带条号、来源、相关度的条文原文。凡引用规范必须先调本工具。"
    )
    risk = "read"
    required = ("query",)
    parameters = {
        "query": {"type": "string", "description": "检索问题或条号，如『居住区绿地率』『3.0.2』"},
        "top_k": {"type": "integer", "description": "返回条数，默认取配置值", "default": 5},
        "source": {"type": "string", "description": "限定规范来源（文件名/标准号），可选"},
        "strict": {"type": "boolean", "description": "true=低于阈值时返回空（拒答）", "default": False},
    }

    def __init__(self, store: Optional[VectorStore] = None) -> None:
        self._injected = store

    @property
    def store(self) -> VectorStore:
        return self._injected or get_store()

    def _backend(self) -> str:
        return str(getattr(self.store, "backend_name", None)
                   or getattr(self.store, "backend", "unknown"))

    async def _run(self, args: Dict[str, Any], ctx: Any) -> ToolResult:
        query = str(args["query"]).strip()
        top_k = int(args.get("top_k") or 0) or None
        where = {"source": str(args["source"])} if args.get("source") else None
        strict = bool(args.get("strict"))

        with timed("spec_search", query=query) as box:
            hits = _retrieve(self.store, query, top_k, where, strict)

        backend = self._backend()
        trace.log_retrieval(query=query, hits=len(hits),
                            latency_ms=box.get("latency_ms", 0.0),
                            backend=backend,
                            top1=(float(_g(hits[0], "score", 0) or 0) if hits else 0.0))
        data = {
            "query": query,
            "count": len(hits),
            "hits": [hit_to_dict(h) for h in hits],
            "text": format_hits(hits),
            "citations": [cite(h) for h in hits],
            "backend": backend,
            "latency_ms": box.get("latency_ms", 0.0),
        }
        return ToolResult(ok=True, data=data)


# 供 ToolRegistry / contracts 登记使用
TOOL = SpecSearchTool()


async def search(query: str, top_k: int = 5, strict: bool = False,
                 source: Optional[str] = None, ctx: Any = None) -> ToolResult:
    """函数式入口：测试与 core/router 直接调用，免走 Registry。"""
    return await TOOL.run({"query": query, "top_k": top_k,
                           "strict": strict, "source": source}, ctx)


__all__ = ["SpecSearchTool", "TOOL", "search", "format_hits", "cite",
           "get_store", "set_store", "hit_to_dict"]