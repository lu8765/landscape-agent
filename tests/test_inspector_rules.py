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
    # FC-001 现按 GB51192-2016 3.5.4 检查座椅容纳量占比（>=20%），15% 触发 WARN
    passed, vs = lax.inspect({"project_type": "公园", "seat_ratio": 15})  # WARN 项
    assert passed is True and vs and {v.rule_id for v in vs} == {"FC-001"}


def test_policy_lookup_by_climate_and_building():
    ins = Inspector(strict=True)
    # GB50180-2018 表4.0.2：III/IV/V 区低层 25%，26% 应通过；I/VII 区低层 30%，26% 不通过
    ok, vs = ins.inspect({"project_type": "居住区", "green_rate": 26,
                          "climate_zone": "III", "building_class": "低层"})
    assert ok is True and not vs
    bad, vs2 = ins.inspect({"project_type": "居住区", "green_rate": 26,
                            "climate_zone": "I", "building_class": "低层"})
    assert bad is False and {v.rule_id for v in vs2} == {"LR-001"}


def test_hint_rules_do_not_fail_and_carry_no_hard_basis():
    ins = Inspector(strict=True)
    result = ins.check({"project_type": "居住区", "green_rate": 30,
                        "evergreen_ratio": 20, "tree_shrub_ratio": 40}, record=False)
    assert result.passed is True
    hints = [v for v in result.violations if v.level == "INFO"]
    assert {v.rule_id for v in hints} == {"PL-002", "PL-003"}
    assert all(v.clause_id == "待核定" for v in hints)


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


def test_audit_jsonl_and_langsmith_metadata(tmp_path, monkeypatch):
    import json

    import requests

    from infra.inspector.audit import AuditPlane, JsonlAuditSink, LangSmithSink

    path = tmp_path / "audit.jsonl"
    captured = {}

    class FakeResp:
        status_code = 200

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResp()

    monkeypatch.setattr(requests, "post", fake_post)
    ls = LangSmithSink(api_key="test-key", project="landscape-agent",
                       endpoint="https://api.smith.langchain.com", mode="metadata")
    audit = AuditPlane(sinks=[JsonlAuditSink(path), ls])
    ins = Inspector(audit=audit)
    result = ins.check({"project_type": "居住区", "green_rate": 30, "query": "用户原文不应外送"})
    assert result.passed is True
    assert audit.flush(timeout=2.0) is True
    audit.close()

    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["run"]["passed"] is True
    assert record["policy"]["version"] == result.policy_version
    assert "query" not in json.dumps(record, ensure_ascii=False)
    assert captured["url"].endswith("/runs")
    body = captured["json"]
    meta = body["extra"]["metadata"]
    assert meta["trace_mode"] == "metadata"
    assert meta["policy_version"] == result.policy_version
    assert "用户原文不应外送" not in json.dumps(body, ensure_ascii=False)


def test_hook_bus_stage_isolation_and_sync_guard():
    from infra.inspector.hooks import HookBus, HookCtx, HookRejected, Stage

    def _deny(ctx):
        raise HookRejected("denied")

    bus = HookBus()
    seen = []
    bus.on(Stage.PRE_ROUTE, lambda ctx: seen.append(ctx.stage))
    bus.on(Stage.PRE_CHECK, _deny)
    try:
        bus.guard_sync(Stage.PRE_CHECK, HookCtx())
        raised = False
    except HookRejected:
        raised = True
    assert raised is True
    assert seen == []


def test_policy_derivations_loaded_from_json_and_bad_policy_rejected(tmp_path):
    import json
    from pathlib import Path
    from infra.inspector.rules import DEFAULT_POLICY_PATH, load_policy

    passed, vs = Inspector(strict=True).inspect(
        {"project_type": "居住区", "green_area": 100, "total_area": 1000})
    assert passed is False
    assert {v.rule_id for v in vs} == {"LR-001"}
    assert all(v.clause_id and v.clause_id != "-" for v in vs)

    pack = load_policy(DEFAULT_POLICY_PATH)
    derived = {rule.metric: rule.derivation for rule in pack.rules if rule.derivation}
    assert set(derived) == {"green_rate", "planting_ratio", "building_ratio"}
    assert derived["green_rate"].inputs == ("green_area", "total_area")

    raw = json.loads(Path(DEFAULT_POLICY_PATH).read_text(encoding="utf-8"))
    raw["derivations"]["green_rate"]["inputs"] = ["green_area"]
    bad_path = tmp_path / "bad-policy.json"
    bad_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="inputs"):
        load_policy(bad_path)


def test_bus_detection_failure_is_fail_closed():
    from infra.inspector.contracts import CheckResult
    from kernel import bus

    class BrokenInspector:
        def check(self, facts, session_id="", trace_id=""):
            raise ValueError("policy broken")

        def validate_output(self, draft, hits=None):
            raise ValueError("validator broken")

    result = bus.check({"project_type": "公园", "green_rate": 30},
                       inspector=BrokenInspector())
    assert isinstance(result, CheckResult)
    assert result.passed is False
    assert result.violations and result.violations[0].rule_id == "SYS-CHECK"

    passed, violations = bus.validate("答复", [], inspector=BrokenInspector())
    assert passed is False
    assert violations and violations[0].rule_id == "SYS-OUTPUT"


def test_output_validation_failure_rejects_business_result(monkeypatch):
    import asyncio
    from modules.agent import service

    class BrokenInspector:
        hooks = None

        def missing_required(self, slots, required=None):
            return []

        def validate_output(self, draft, hits=None):
            raise RuntimeError("validator broken")

    result = asyncio.run(service.run_check(
        "居住区绿地率合规检查",
        {"project_type": "居住区", "green_area": 2100, "total_area": 6000},
        session_id="fail-closed-output",
        inspector=BrokenInspector(),
        auto_ingest=False,
    ))
    assert result.type == "REJECTED"
    assert any("SYS-OUTPUT" in v.get("rule_id", "") for v in result.violations)
