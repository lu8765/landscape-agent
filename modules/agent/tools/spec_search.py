"""规范检索工具：通过数据中台知识库端口取证，不直接依赖任何向量库实现。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Optional

from common.config import get_settings
from common.logger import timed, trace
from kernel.registry import get_knowledge

from .base import BaseTool, ToolResult


def _g(hit: object, key: str, default: object = "") -> object:
    """兼容 Mapping 对象与属性对象两种结果形态。"""
    if isinstance(hit, Mapping):
        return hit.get(key, default)
    return getattr(hit, key, default)


def hit_to_dict(hit: object) -> Mapping[str, object]:
    if isinstance(hit, Mapping):
        return dict(hit)
    if hasattr(hit, "model_dump"):
        dumped = hit.model_dump()
        return dict(dumped) if isinstance(dumped, Mapping) else {}
    if hasattr(hit, "__dict__"):
        return dict(hit.__dict__)
    return {}


def format_hits(hits: Sequence[object], with_content: bool = True) -> str:
    if not hits:
        return "（未检索到相关规范条文）"
    lines: list[str] = []
    for index, hit in enumerate(hits, 1):
        head = (f"[{index}] 《{_g(hit, 'source')}》第 "
                f"{_g(hit, 'clause_id')} 条 {_g(hit, 'title')}").rstrip()
        score = float(_g(hit, "score", 0) or 0)
        lines.append(head + f"（相关度 {score:.2f}）")
        if with_content:
            lines.append(f"    {_g(hit, 'content')}")
    return "\n".join(lines)


def cite(hit: object) -> str:
    return (f"《{_g(hit, 'source')}》{_g(hit, 'clause_id')} "
            f"{_g(hit, 'title')}").strip()


class SpecSearchTool(BaseTool):
    name = "spec_search"
    description = (
        "检索景观/园林行业规范条文。输入自然语言问题或条号，"
        "返回带条号、来源、相关度的条文原文。凡引用规范必须先调本工具。"
    )
    risk = "read"
    required = ("query",)
    parameters = {
        "query": {"type": "string", "description": "检索问题或条号，如『居住区绿地率』『2.2.3』"},
        "top_k": {"type": "integer", "description": "返回条数，默认取配置值", "default": 5},
        "source": {"type": "string", "description": "限定规范来源（文件名/标准号），可选"},
        "strict": {"type": "boolean", "description": "true=低于阈值时返回空（拒答）", "default": False},
    }

    def __init__(self, knowledge: Optional[object] = None) -> None:
        self._injected = knowledge

    def _knowledge(self) -> object:
        knowledge = self._injected or get_knowledge()
        if knowledge is None:
            raise RuntimeError("知识库未装配")
        return knowledge

    @staticmethod
    def _backend(knowledge: object) -> str:
        attr = getattr(knowledge, "backend", "unknown")
        return str(attr() if callable(attr) else attr)

    async def _run(self, args: Mapping[str, object], ctx: object) -> ToolResult:
        _ = ctx
        query = str(args["query"]).strip()
        source_arg = args.get("source")
        source = str(source_arg) if source_arg else None
        top_k = int(args.get("top_k") or 0) or int(get_settings().retrieval.top_k)
        strict = bool(args.get("strict"))
        knowledge = self._knowledge()

        with timed("spec_search", query=query) as box:
            hits = await knowledge.search(query, top_k=top_k, source=source, strict=strict)

        backend = self._backend(knowledge)
        trace.log_retrieval(
            query=query, hits=len(hits),
            latency_ms=box.get("latency_ms", 0.0),
            backend=backend,
            top1=(float(_g(hits[0], "score", 0) or 0) if hits else 0.0),
        )
        data = {
            "query": query,
            "count": len(hits),
            "hits": [hit_to_dict(hit) for hit in hits],
            "text": format_hits(hits),
            "citations": [cite(hit) for hit in hits],
            "backend": backend,
            "latency_ms": box.get("latency_ms", 0.0),
        }
        return ToolResult(ok=True, data=data)


TOOL = SpecSearchTool()


async def search(query: str, top_k: int = 5, strict: bool = False,
                 source: Optional[str] = None, ctx: object = None) -> ToolResult:
    """函数式入口：测试与路由直接调用，免走 Registry。"""
    return await TOOL.run({"query": query, "top_k": top_k,
                           "strict": strict, "source": source}, ctx)


__all__ = ["SpecSearchTool", "TOOL", "search", "format_hits", "cite", "hit_to_dict"]
