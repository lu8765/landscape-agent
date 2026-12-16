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
SPEC_TXT = ROOT / "data" / "specs" / "GB_55014-2021_园林绿化工程项目规范.txt"
VEC = ROOT / "data" / "vector_store.json"

#: 条号写法归一："GB 55014-2021 3.0.2" / "3.0.2" → "3.0.2"
def _plain(clause_id: str) -> str:
    c = (clause_id or "").strip()
    return c.rsplit(None, 1)[-1] if " " in c else c


def _corpus_clauses() -> set[str]:
    out: set[str] = set()
    if SPEC_TXT.exists():
        for line in SPEC_TXT.read_text(encoding="utf-8").splitlines():
            head = line.strip().split()[0] if line.strip() else ""
            if head and head[0].isdigit() and "." in head:
                out.add(head.rstrip("：:"))
    return out


def test_rule_table_self_ok():
    assert validate_rule_table() == []


def test_rule_clause_exists_in_corpus():
    corpus = _corpus_clauses()
    missing = [(r.rule_id, r.clause_id) for r in RULES
               if r.clause_id.startswith("GB 55014-2021")
               and _plain(r.clause_id) not in corpus]
    assert not missing, f"规则引用了条文库不存在的条号: {missing}"


def test_limits_keys_unique_in_source():
    """源码字面量里不得出现重复限值键（Python 重复键静默覆盖，是历史 bug）。"""
    src = (ROOT / "modules" / "agent" / "analysis.py").read_text(encoding="utf-8")
    import ast
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            dup = {k for k in keys if keys.count(k) > 1}
            assert not dup, f"analysis.py 存在重复 dict 键: {dup}"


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
        assert v.scope or v.scopes, f"限值 {k} 缺 scope，会跨项目类型误判"
        assert v.display and v.rule_id
