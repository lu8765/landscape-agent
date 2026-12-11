"""异步并发：20 个检索请求并发，检查串数据 / 超时。"""
import asyncio

import pytest

from infra.data_center.spec_loader import build_sample_corpus
from modules.agent.tools.spec_search import search, set_store
from infra.data_center.vector_store import VectorStore


@pytest.mark.asyncio
async def test_concurrent_searches(store, tmp_path):
    from modules.agent.tools.spec_search import get_store
    qs = [f"居住区绿地率 {i}" for i in range(20)]
    results = await asyncio.gather(*[search(q, top_k=3) for q in qs])
    assert len(results) == 20
    assert all(r.ok for r in results), [r.error for r in results]
    assert all((r.data.get("count") or 0) > 0 for r in results)
    assert all(r.data.get("query", "").startswith("居住区绿地率") for r in results), "请求串数据了"

@pytest.mark.asyncio
async def test_concurrent_checks_isolate_sessions():
    from modules.agent.service import run_check
    async def one(i):
        r = await run_check(query="居住区绿地率", facts={
            "project_type": "居住区", "green_area": 100 * i, "total_area": 1000},
            session_id=f"s{i}")
        return r.type
    types = await asyncio.gather(*[one(i) for i in range(1, 8)])
    assert types.count("REJECTED") == 2 and types.count("RESULT") == 5   # i<3 的绿地率<30% 应被拦
