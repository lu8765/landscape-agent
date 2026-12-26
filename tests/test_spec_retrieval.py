"""B 组（6）：条文级检索召回；以及路由层改写后的检索词能否召回期望条文。"""
import pytest

from modules.agent.contracts import build_retrieval_query
from modules.agent.schema import catalog_for
from tests.fixtures.spec_fixtures import B_CASES

CATALOG = catalog_for("landscape")


@pytest.mark.parametrize("query,expect_clause", B_CASES,
                         ids=[c[0] for c in B_CASES])
def test_top5_contains_expected_clause(store, query, expect_clause):
    hits = store.search(query, top_k=5)
    assert hits, f"{query} 无命中"
    assert expect_clause in {h.clause_id for h in hits}, \
        f"{query} 未召回 {expect_clause}，实际 {[h.clause_id for h in hits]}"


def test_clause_number_query_ranks_first(store):
    """问条号时，条号精确匹配必须排第一（这是合规场景的硬要求）。"""
    hits = store.search("2.2.3", top_k=3)
    assert hits[0].clause_id == "2.2.3"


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


# ---------------------------------------------------------------- 路由层检索改写 → 黄金集
def test_rewrite_hits_expected_clauses(store):
    hits_top1 = 0
    for query, expect in B_CASES:
        topic = CATALOG.topic_of(query)
        text = build_retrieval_query(query, {}, topic, CATALOG).text
        ids = [h.clause_id for h in store.search(text, top_k=3)]
        assert expect in ids, f"{query} → {text}，top-3={ids}，缺 {expect}"
        hits_top1 += int(ids[0] == expect)
    assert hits_top1 >= 10, f"top-1 命中 {hits_top1}/12"


# ---------------------------------------------------------------- 数据中台回归：过滤/增量/能力报告
from infra.data_center.center import KnowledgeLibrary
from infra.data_center.spec_loader import Chunk, build_sample_corpus
from infra.data_center.vector_store import VectorStore
from kernel.registry import get_center


@pytest.mark.asyncio
async def test_source_filter_and_strict_where(store):
    knowledge = get_center().knowledge
    assert await knowledge.search("绿地率", top_k=5, source="__no_such_source__") == []
    source_name = str(store.all_docs()[0]["source"])
    hits = await knowledge.search("绿地率", top_k=5, source=source_name)
    assert hits and all(hit["source"] == source_name for hit in hits)
    # strict + where 不再抛 TypeError，且 where 生效
    strict_hits = await knowledge.search("2.2.3", top_k=1, strict=True, source=source_name)
    assert strict_hits and strict_hits[0]["clause_id"] == "2.2.3"
    assert await knowledge.search("2.2.3", top_k=1, strict=True,
                                  source="__no_such_source__") == []


def test_ingest_updates_same_clause_without_duplicate(store):
    before = store.size
    old = Chunk(clause_id="2.2.3", title="绿地率", content="旧正文不应低于30%。",
                source="unit_test.txt")
    store.ingest([old])
    assert store.size == before + 1
    new = Chunk(clause_id="2.2.3", title="绿地率", content="新正文不应低于35%。",
                source="unit_test.txt")
    store.ingest([new])
    assert store.size == before + 1, "同 source+clause_id 更新应覆盖，不应追加副本"
    rows = [doc for doc in store.all_docs() if doc.get("source") == "unit_test.txt"]
    assert len(rows) == 1 and "35%" in str(rows[0].get("content"))


def test_sync_incremental_update_and_remove(tmp_path):
    specs = tmp_path / "specs"
    specs.mkdir()
    doc = specs / "a.txt"
    doc.write_text(
        "2.2.3 绿化率\n新建居住区绿地率不应低于30%。\n\n"
        "6.0.3 人均公园\n新建居住区人均公园绿地不应小于1平方米每人。\n",
        encoding="utf-8",
    )
    local = VectorStore(backend="local")
    local._local.path = tmp_path / "vs.json"
    local._legacy_path = None
    knowledge = KnowledgeLibrary(local, specs_dir=specs,
                                 manifest_path=tmp_path / "manifest.json")
    first = knowledge.sync()
    assert first["changed"] == 1 and first["errors"] == 0
    assert local.size == 2
    assert knowledge.sync()["changed"] == 0, "文件未变时不应重复切片"
    assert knowledge.capability().stage == "degraded"  # hash 向量
    assert "knowledge.sync_incremental" in knowledge.capability().capabilities

    doc.write_text("2.2.3 绿化率\n新建居住区绿地率不应低于35%。\n", encoding="utf-8")
    assert knowledge.capability().stage == "stale"
    second = knowledge.sync()
    assert int(second["changed"]) == 1 and int(second["removed"]) >= 1
    docs = local.all_docs()
    assert len(docs) == 1
    assert docs[0]["clause_id"] == "2.2.3" and "35%" in str(docs[0]["content"])


def test_embedding_space_mismatch_refuses_ingest(tmp_path):
    local = VectorStore(backend="local")
    local._local.path = tmp_path / "vs.json"
    local._legacy_path = None
    local.ingest(build_sample_corpus())
    local._local.embedding_space = "other-model:1024"
    with pytest.raises(ValueError):
        local.ingest(build_sample_corpus()[:1])


def test_capability_stages_and_center_report(tmp_path):
    specs = tmp_path / "specs"
    specs.mkdir()
    doc = specs / "a.txt"
    doc.write_text("2.2.3 绿化率\n新建居住区绿地率不应低于30%。\n", encoding="utf-8")
    local = VectorStore(backend="local")
    local._local.path = tmp_path / "vs.json"
    local._legacy_path = None
    local.embedder.real = True  # 测试空间门禁/ready 分支，不发起网络请求
    knowledge = KnowledgeLibrary(local, specs_dir=specs,
                                 manifest_path=tmp_path / "manifest.json")
    assert knowledge.capability().stage == "empty"
    knowledge.sync()
    assert knowledge.capability().stage == "ready"
    doc.write_text("2.2.3 绿化率\n新建居住区绿地率不应低于31%。\n", encoding="utf-8")
    import os
    stat = doc.stat()
    os.utime(doc, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert knowledge.capability().stage == "stale"
    (tmp_path / "manifest.json").write_text("not-json", encoding="utf-8")
    broken = knowledge.capability()
    assert broken.stage == "error" and broken.issues

    center = get_center()
    assert center is not None
    report = center.capability_report()
    assert report.overall_stage in ("stale", "degraded")
    assert report.libraries and all(lib.name and lib.stage for lib in report.libraries)
    codes = set(report.capabilities)
    assert {"knowledge.exact_clause", "knowledge.natural_search",
            "knowledge.source_filter", "knowledge.strict_reject",
            "business.limit_lookup", "business.catalog_lookup",
            "business.slot_questions", "business.deprecated_check",
            "skill.catalog", "session.merge_write", "session.turn_snapshot",
            "center.capability_report"} <= codes
    assert center.supports("center.capability_report")
    assert isinstance(center.data_health(), list)


# ---------------------------------------------------------------- 知识库重建（rebuild）


def _local_knowledge(tmp_path):
    specs = tmp_path / "specs"
    specs.mkdir()
    doc = specs / "a.txt"
    doc.write_text(
        "2.2.3 绿化率\n新建居住区绿地率不应低于30%。\n\n"
        "6.0.3 人均公园\n新建居住区人均公园绿地不应小于1平方米每人。\n",
        encoding="utf-8",
    )
    local = VectorStore(backend="local")
    local._local.path = tmp_path / "vs.json"
    local._legacy_path = None
    knowledge = KnowledgeLibrary(local, specs_dir=specs,
                                 manifest_path=tmp_path / "manifest.json")
    knowledge.sync()
    return knowledge, local


def test_rebuild_plan_hash_guard_and_preflight(tmp_path, monkeypatch):
    """默认只给计划；离线 hash 无授权拒绝；预检失败不动旧数据。"""
    from infra.data_center.embeddings import EmbeddingError

    knowledge, local = _local_knowledge(tmp_path)
    before = local.size
    assert before == 2

    plan = knowledge.rebuild()
    assert plan["cleared"] is False and plan["errors"] == 0
    assert plan["previous_docs"] == before
    assert local.size == before

    refused = knowledge.rebuild(confirm=True)
    assert refused["errors"] == 1 and refused["cleared"] is False
    assert "hash" in str(refused["message"])
    assert local.size == before

    def quota_exhausted(*_args, **_kwargs):
        raise EmbeddingError("Free quota exhausted")

    monkeypatch.setattr(local.embedder, "embed", quota_exhausted)
    failed = knowledge.rebuild(confirm=True, allow_hash=True)
    assert failed["errors"] == 1 and failed["cleared"] is False
    assert local.size == before, "预检失败不得清空旧知识库"


def test_rebuild_resolves_embedding_space_change(tmp_path):
    """换 embedding 空间后，rebuild 清空旧空间并在同一把锁下全量重建。"""
    knowledge, local = _local_knowledge(tmp_path)
    before = local.size

    local.embedder.real = True  # 模拟已经切到真实模型空间，离线不发起网络请求
    local.embedder.model = "text-embedding-v4"
    assert knowledge.capability().stage == "degraded"

    result = knowledge.rebuild(confirm=True)
    assert result["errors"] == 0 and result["cleared"] is True
    assert result["written"] == before
    assert result["after_docs"] == before
    assert result["after_space"] == "text-embedding-v4:1024"
    assert local.size == before
    assert knowledge.capability().stage == "ready"
    assert knowledge.sync()["changed"] == 0, "重建后的清单应可直接增量复用"


def test_rebuild_lock_failure_does_not_clear(tmp_path, monkeypatch):
    """与 sync 共用的锁获取失败时直接返回，不执行清空。"""
    knowledge, local = _local_knowledge(tmp_path)
    before = local.size

    def lock_failed():
        raise RuntimeError("lock unavailable")

    monkeypatch.setattr(local, "acquire_sync_lock", lock_failed)
    result = knowledge.rebuild(confirm=True, allow_hash=True)
    assert result["errors"] == 1 and result["cleared"] is False
    assert "同步锁获取失败" in str(result["message"])
    assert local.size == before


def test_sync_db_error_returns_error_summary(tmp_path, monkeypatch):
    """同步主体抛数据错误时 CLI 收到 errors=1，而不是未捕获异常。"""
    knowledge, _ = _local_knowledge(tmp_path)

    def broken_sync(target, summary, *, full=False):
        raise ValueError("embedding 空间不一致")

    monkeypatch.setattr(knowledge, "_sync_locked", broken_sync)
    result = knowledge.sync()
    assert result["errors"] == 1
    assert "同步失败" in str(result.get("message", ""))


def test_embedding_health_cached_and_merges_into_data_health(tmp_path, monkeypatch):
    """真实 embedding 探针失败要进 data_health；60 秒内复用结果，过期后重探。"""
    from infra.data_center.embeddings import EmbeddingError

    knowledge, local = _local_knowledge(tmp_path)
    local.embedder.real = True
    calls = {"count": 0}
    fail = {"on": True}

    def fake_probe():
        calls["count"] += 1
        if fail["on"]:
            raise EmbeddingError("quota exhausted")

    monkeypatch.setattr(local, "probe_embedding", fake_probe)
    first = knowledge.embedding_health()
    assert first["status"] == "error" and "quota exhausted" in str(first["detail"])
    assert calls["count"] == 1
    second = knowledge.embedding_health()
    assert second["status"] == "error"
    assert calls["count"] == 1, "60 秒 TTL 内应复用缓存，不重复请求 embedding"

    center = get_center()
    original = center.knowledge
    center.knowledge = knowledge
    try:
        problems = center.data_health()
    finally:
        center.knowledge = original
    assert any("embedding 探针失败" in item for item in problems)

    fail["on"] = False
    monkeypatch.setattr("infra.data_center.center.EMBEDDING_HEALTH_TTL_SECONDS", 0.0)
    third = knowledge.embedding_health()
    assert third["status"] == "ok"
    assert calls["count"] == 2


def test_embedding_health_skips_hash(tmp_path):
    knowledge, _ = _local_knowledge(tmp_path)
    health = knowledge.embedding_health()
    assert health["status"] == "skipped"


def test_spec_loader_keeps_body_only_and_caps_pre():
    """正文之外的用词说明/条文说明不入库；前置说明截断；条号中的空格归一化。"""
    from infra.data_center.spec_loader import MAX_PRE_CHARS, split_pages

    text = (
        "封面说明" * 500 + "\n"
        "1 总则\n"
        "1. 0. 1 为规范园林绿化工程，制定本规范。\n"
        "1. 0. 1 续表内容。\n"
        "1.0.2 本规范适用于园林绿化工程。\n"
        "本规范用词说明\n"
        "1 为便于在执行本规范条文时区别对待，对要求严格程度不同的用词说明如下。\n"
        "条文说明\n"
        "9.9.9 条文说明里的内容不应进入知识库。\n"
    )
    chunks = split_pages([(1, text)], "demo.txt")
    by_id = {chunk.clause_id: chunk for chunk in chunks}
    assert set(by_id) == {"PRE", "1.0.1", "1.0.2"}
    assert len(by_id["PRE"].content) <= MAX_PRE_CHARS
    assert "续表内容" in by_id["1.0.1"].content
    assert "条文说明" not in by_id["1.0.1"].content


def test_probes_use_real_clause_without_sample_fixture(tmp_path):
    """检索探针从真实库选条文，不再写死样例 2.2.3；能力报告也不依赖样例条号。"""
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "custom.txt").write_text(
        "7.7.7 居住区绿化\n新建居住区绿地率不应低于30%。\n", encoding="utf-8")
    local = VectorStore(backend="local")
    local._local.path = tmp_path / "vs.json"
    local._legacy_path = None
    knowledge = KnowledgeLibrary(local, specs_dir=specs,
                                 manifest_path=tmp_path / "manifest.json")
    result = knowledge.sync()
    assert result["errors"] == 0
    cap = knowledge.capability()
    assert cap.counts["documents"] == 1
    assert "knowledge.exact_clause" in cap.capabilities
    assert "knowledge.natural_search" in cap.capabilities
    assert knowledge.run_probes() == []
