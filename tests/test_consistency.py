"""一致性守门测试：规则表 / 限值表 / 条文库 / 向量库 四者条号口径必须对齐。

背景：历史上出现过三类漂移——规则挂了条文库不存在的条号、
限值表 dict 字面量重复键导致限值被静默覆盖、条文库与向量库正文不一致。
本文件把这些口径固化成断言，任何一处漂移都在这里直接失败。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from infra.inspector.rules import RULES, validate_rule_table
from modules.agent.analysis import LIMITS

ROOT = Path(__file__).resolve().parents[1]
VEC = ROOT / "data" / "vector_store.json"
#: 已删除的同名 txt 摘要中标记为「转引」的条号：正文不在 GB 55014 原文本体，
#: 由内置样例语料承载；其余 GB 55014 规则条号必须能在语料中找到。
#: 3.2.4（铺装场地/地表排水坡度）已在 10 份 PDF 实测核对，但内置样例语料未收录该条；
#: 真实规范库 data/specs/GB55014-2021.pdf 中存在，此处登记避免样例语料误报。
TRANSFERRED_CLAUSES = {"3.0.3", "3.2.4", "5.0.4", "8.0.3"}

#: 条号写法归一："GB 55014-2021 3.0.2" / "3.0.2" → "3.0.2"
def _plain(clause_id: str) -> str:
    c = (clause_id or "").strip()
    return c.rsplit(None, 1)[-1] if " " in c else c


def _corpus_clauses() -> set[str]:
    """内置样例语料（data/specs 已不再保留同名 txt 摘要）。"""
    from tests.fixtures.spec_fixtures import SAMPLE_CLAUSES
    return {str(item.get("clause_id") or "") for item in SAMPLE_CLAUSES}


def test_rule_table_self_ok():
    assert validate_rule_table() == []


def test_rule_clause_exists_in_corpus():
    corpus = _corpus_clauses()
    missing = [(r.rule_id, r.clause_id) for r in RULES
               if r.clause_id.startswith("GB 55014-2021")
               and _plain(r.clause_id) not in corpus
               and _plain(r.clause_id) not in TRANSFERRED_CLAUSES]
    assert not missing, f"规则引用了条文库不存在的条号: {missing}"


def test_limits_keys_unique_in_source():
    """业务库 JSON 不得出现重复键，且限值校验通过（历史重复键静默覆盖 bug）。"""
    text = (ROOT / "data" / "business.json").read_text(encoding="utf-8")
    duplicates: list[str] = []

    def _pairs(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                duplicates.append(key)
            out[key] = value
        return out

    json.loads(text, object_pairs_hook=_pairs)
    assert not duplicates, f"business.json 存在重复键: {sorted(set(duplicates))}"
    from infra.data_center.business_store import BusinessLibrary
    assert BusinessLibrary().validate() == []


def test_limits_rule_id_valid():
    ids = {r.rule_id for r in RULES}
    bad = [k for k, v in LIMITS.items() if v.rule_id not in ids]
    assert not bad, f"限值表 rule_id 不在规则表: {bad}"


def test_vector_store_clauses_align_corpus():
    if not VEC.exists():
        pytest.skip("向量库未构建")
    docs = json.loads(VEC.read_text(encoding="utf-8")).get("docs") or []
    vec_clauses = {_plain(d.get("clause_id", "")) for d in docs if d.get("clause_id")}
    corpus = _corpus_clauses()
    extra = vec_clauses - corpus
    assert not extra, f"向量库存在条文库没有的条号，需重建: {sorted(extra)}"


def test_rate_limit_scope_not_empty():
    for k, v in LIMITS.items():
        assert v.scope, f"限值 {k} 缺 scope，会跨项目类型误判"
        assert v.display and v.rule_id


# ---------------------------------------------------------------- 业务库/技能库/能力报告一致性
def test_business_and_skill_catalog_snapshot():
    from infra.data_center.business_store import BusinessLibrary
    from infra.data_center.skill_store import SkillLibrary
    from modules.agent.schema import catalog_for

    business = BusinessLibrary()
    assert business.validate() == []
    limits = business.limits()
    assert set(limits) == {"2.2.3", "6.0.3", "2.2.3#park", "7.0.2"}
    assert limits["2.2.3"].threshold == 30.0 and limits["2.2.3"].rule_id == "LR-001"
    assert limits["6.0.3"].metric == "park_area_per_capita"
    assert limits["2.2.3#park"].op == ">" and limits["2.2.3#park"].threshold == 65.0
    assert limits["7.0.2"].metric == "road_green_rate"
    catalog = catalog_for("landscape")
    assert catalog.retrieval_tool == "spec_search"
    assert "green_area" in catalog.names() and "total_area" in catalog.names()
    questions = business.slot_questions()
    assert set(questions) == {"project_type", "city", "green_area", "total_area", "green_rate"}
    assert business.is_deprecated("GB50420-2007 城市绿地设计规范")

    skills = SkillLibrary()
    assert {item["name"] for item in skills.list_skills()} == {"spec_search", "calculator"}
    assert skills.validate() == []
