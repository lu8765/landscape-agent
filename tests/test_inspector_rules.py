"""A 组（6+）：纯规则拦截，不依赖 LLM、不依赖检索。"""
import pytest

from tests.fixtures.spec_fixtures import A_CASES
from infra.inspector.validator import Inspector


@pytest.mark.parametrize("name,facts,expect_pass,rule_id",
                         A_CASES, ids=[c[0] for c in A_CASES])
def test_rule_cases(inspector, name, facts, expect_pass, rule_id):
    passed, vs = inspector.inspect(facts)
    assert passed is expect_pass, f"{name}: {[v.message for v in vs]}"
    if rule_id:
        assert rule_id in {v.rule_id for v in vs}, f"{name} 未命中 {rule_id}"


def test_fatal_blocks_but_warn_passes_in_lax_mode():
    lax = Inspector(strict=False)
    passed, vs = lax.inspect({"project_type": "公园", "bench_count": 0})  # WARN 项
    assert passed is True and vs


def test_violation_carries_clause_id(inspector):
    _, vs = inspector.inspect({"project_type": "居住区", "green_area": 100, "total_area": 1000})
    assert vs and all(v.clause_id and v.clause_id != "-" for v in vs)


def test_missing_required_asks_instead_of_rejecting(inspector):
    # 缺数据要反问，不能被当成不合规
    assert inspector.missing_required({}) == ["project_type"]
    assert inspector.missing_required({"project_type": "公园"}) == []
    assert "total_area" in inspector.missing_required({"green_area": 100})


def test_rule_table_selfcheck():
    assert Inspector().rules, "规则表不能为空"
