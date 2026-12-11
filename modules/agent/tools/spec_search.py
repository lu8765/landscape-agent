"""步骤 4：景观规范检索工具 —— 技能库的第一个真工具。

这是整个项目「能跑的景观检索工具」的对外门面：
    输入自然语言问题 → 条文级命中 → 带条号 + 来源 + 分数
它同时是检测中台取证的唯一入口：凡引用规范，必须经过这里，
所以「幻觉条文」在架构上就没有产生路径。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from common.logger import trace, timed
from common.types import SpecHit
from infra.data_center.vector_store import VectorStore

from .base import BaseTool

_store: Optional[VectorStore] = None


def get_store() -> VectorStore:
    """模块级单例：embedding 模型与索引只加载一次。"""
    global _store
    if _store is None:
        _store = VectorStore(backend="auto")
    return _store


def set_store(store: VectorStore) -> None:
    """测试注入 / 切换后端用。"""
    global _store
    _store = store


def _g(h: Any, key: str, default: Any = "") -> Any:
    """兼容 SpecHit 对象与 dict 两种形态（工具边界处会序列化成 dict）。"""
    if isinstance(h, dict):
        return h.get(key, default)
    return getattr(h, key, default)


def format_hits(hits: Sequence[Any], with_content: bool = True) -> str:
    """把命中条文化成可引用的文本块，供 LLM 上下文或前端直接展示。"""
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

    async def _run(self, args: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        query = str(args["query"]).strip()
        top_k = int(args.get("top_k") or 0) or None
        where = {"source": str(args["source"])} if args.get("source") else None
        strict = bool(args.get("strict"))

        with timed("spec_search", query=query) as box:
            hits = (self.store.search_with_threshold(query, top_k) if strict
                    else self.store.search(query, top_k, where=where))

        trace.log_retrieval(query=query, hits=len(hits),
                            latency_ms=box["latency_ms"],
                            backend=self.store.backend_name,
                            top1=(hits[0].score if hits else 0.0))
        return {
            "query": query,
            "count": len(hits),
            "hits": [h.__dict__ for h in hits],
            "text": format_hits(hits),
            "citations": [cite(h) for h in hits],
            "backend": self.store.backend_name,
            "latency_ms": box["latency_ms"],
        }


# 供 ToolRegistry / contracts 登记使用
TOOL = SpecSearchTool()


async def search(query: str, top_k: int = 5, strict: bool = False,
                 source: Optional[str] = None, ctx: Any = None) -> Dict[str, Any]:
    """函数式入口：测试与 core/router 直接调用，免走 Registry。"""
    return await TOOL.run({"query": query, "top_k": top_k,
                           "strict": strict, "source": source}, ctx)


__all__ = ["SpecSearchTool", "TOOL", "search", "format_hits", "cite",
           "get_store", "set_store"]
