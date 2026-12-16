"""GET /api/specs —— 规范条文检索端点。

只读、无副作用、不碰会话态。与 /api/chat 的区别：
    /api/specs 纯检索取证，返回条文 hits；
    /api/chat  走完整路由闭环（路由 → 计算 → 检索 → 检测 → 意见）。

E 组 test_specs_ok / test_specs_bad_param 依赖本文件。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query

from common.logger import info
from modules.agent.tools.spec_search import format_hits, get_store, hit_to_dict

router = APIRouter()


def _ensure_store() -> Any:
    """取向量库句柄。库为空时尝试落盘加载/建索引（幂等）。"""
    store = get_store()
    try:
        if int(store.size) == 0:
            store.ingest_dir()
    except Exception:
        pass
    return store


@router.get("/specs")
async def specs(
    q: str = Query(..., min_length=1, max_length=500, description="检索问题或条号"),
    top_k: int = Query(5, ge=1, le=50, description="返回条数"),
    source: Optional[str] = Query(None, description="限定来源文件名"),
    with_content: bool = Query(True, description="是否带回条文原文"),
) -> Dict[str, Any]:
    """条文检索。返回 {total, hits, citations, formatted, backend}。"""
    store = _ensure_store()

    where: Dict[str, str] = {}
    if source:
        where["source"] = source

    raw: List[Any] = list(store.search(q, top_k=top_k, where=where or None) or [])
    hits = [hit_to_dict(h) for h in raw]

    citations: List[str] = []
    for h in hits:
        from modules.agent.tools.spec_search import cite
        citations.append(cite(h))

    info("api_specs_search", q=q[:48], total=len(hits),
         backend=getattr(store, "backend", ""))

    return {
        "total": len(hits),
        "hits": hits,
        "citations": citations,
        "formatted": format_hits(hits, with_content=with_content),
        "backend": str(getattr(store, "backend", "") or ""),
    }


@router.get("/specs/sources")
async def specs_sources() -> Dict[str, Any]:
    """列出已入库的来源文件，便于前端做来源筛选。"""
    store = _ensure_store()
    hits = [hit_to_dict(h) for h in list(store.search("绿地率", top_k=200) or [])]
    names = sorted({str(h.get("source") or "") for h in hits if h.get("source")})
    return {"total": len(names), "sources": names}


__all__ = ["router"]
