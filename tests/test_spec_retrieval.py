"""B 组（6）：条文级检索召回。"""
import pytest

from tests.fixtures.spec_fixtures import B_CASES


@pytest.mark.parametrize("query,expect_clause", B_CASES,
                         ids=[c[0] for c in B_CASES])
def test_top5_contains_expected_clause(store, query, expect_clause):
    hits = store.search(query, top_k=5)
    assert hits, f"{query} 无命中"
    assert expect_clause in {h.clause_id for h in hits}, \
        f"{query} 未召回 {expect_clause}，实际 {[h.clause_id for h in hits]}"


def test_clause_number_query_ranks_first(store):
    """问条号时，条号精确匹配必须排第一（这是合规场景的硬要求）。"""
    hits = store.search("3.0.2", top_k=3)
    assert hits[0].clause_id == "3.0.2"


def test_threshold_rejects_when_nothing_relevant(store):
    """库里没有的内容必须返回空，不能硬凑（拒答）。"""
    store.cfg.retrieval.rerank_min_score = 0.99
    assert store.search_with_threshold("火星基地大气压强标准") == []


def test_hit_carries_source_and_clause(store):
    h = store.search("绿地率", top_k=1)[0]
    assert h.clause_id and h.source and 0 <= h.score <= 1


def test_ingest_is_idempotent(store):
    from infra.data_center.spec_loader import build_sample_corpus
    n1 = store.size
    store.ingest(build_sample_corpus())
    assert store.size == n1, "重复导入不应产生重复条文"
