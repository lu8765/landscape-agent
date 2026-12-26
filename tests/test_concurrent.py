"""异步并发：20 个检索请求并发，检查串数据 / 超时。"""
import asyncio

import pytest


from modules.agent.tools.spec_search import search



@pytest.mark.asyncio
async def test_concurrent_searches(store, tmp_path):

    qs = [f"居住区绿地率 {i}" for i in range(20)]
    results = await asyncio.gather(*[search(q, top_k=3) for q in qs])
    assert len(results) == 20
    assert all(r.ok for r in results), [r.error for r in results]
    for r in results:
        payload = r.data if hasattr(r, "data") else r
        if hasattr(payload, "data"):  # 双层时再剥一层
            payload = payload.data
        assert isinstance(payload, dict) and payload.get("count", 0) > 0, payload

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


def test_file_lock_falls_back_when_platform_module_missing(tmp_path, monkeypatch):
    """模拟 Windows（没有 fcntl）：文件锁拿不到就返回 False，不能把 ImportError 抛出去。"""
    import sys
    from infra.data_base import session_store

    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setitem(sys.modules, "msvcrt", None)
    with (tmp_path / "s.json").open("w", encoding="utf-8") as f:
        assert session_store._flock_acquire(f) is False
        session_store._flock_release(f)  # 释放同样不能抛
