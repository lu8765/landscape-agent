"""GET /api/specs —— 规范条文检索端点（只读，经数据中台知识库端口）。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

from fastapi import APIRouter, Query

from common.logger import info
from kernel.registry import get_center, get_data
from modules.agent.tools.spec_search import cite, format_hits, hit_to_dict

router = APIRouter()


def _knowledge():
    center = get_center()
    if center is not None:
        return center.knowledge
    return get_data()


async def _ensure_ready(knowledge) -> None:
    if knowledge is None:
        return
    if int(getattr(knowledge, "size", 1) or 0) == 0:
        ready = knowledge.ensure_ready()
        if hasattr(ready, "__await__"):
            await ready


@router.get("/specs")
async def specs(
    q: str = Query(..., min_length=1, max_length=500, description="检索问题或条号"),
    top_k: int = Query(5, ge=1, le=50, description="返回条数"),
    source: Optional[str] = Query(None, description="限定来源文件名"),
    with_content: bool = Query(True, description="是否带回条文原文"),
) -> Mapping[str, object]:
    """条文检索。返回 {total, hits, citations, formatted, backend}。"""
    knowledge = _knowledge()
    if knowledge is None:
        return {"total": 0, "hits": [], "citations": [],
                "formatted": "（知识库未装配）", "backend": ""}
    await _ensure_ready(knowledge)
    hits_raw = await knowledge.search(q, top_k=top_k, source=source)
    hits = [hit_to_dict(hit) for hit in hits_raw]
    citations = [cite(hit) for hit in hits]
    backend = getattr(knowledge, "backend", "")
    backend_name = str(backend() if callable(backend) else backend or "")
    info("api_specs_search", q=q[:48], total=len(hits), backend=backend_name)
    return {
        "total": len(hits),
        "hits": hits,
        "citations": citations,
        "formatted": format_hits(hits, with_content=with_content),
        "backend": backend_name,
    }


@router.get("/specs/sources")
async def specs_sources() -> Mapping[str, object]:
    """列出已入库的来源文件，便于前端做来源筛选。"""
    knowledge = _knowledge()
    if knowledge is None:
        return {"total": 0, "sources": []}
    await _ensure_ready(knowledge)
    rows = await knowledge.search("绿地率", top_k=200)
    hits = [hit_to_dict(row) for row in rows]
    names = sorted({str(hit.get("source") or "") for hit in hits if hit.get("source")})
    return {"total": len(names), "sources": names}


__all__ = ["router"]
