"""GET /api/eval —— 评测端点（只读，无副作用）。

复用 tests/eval_report.py 的口径：
    A 组 拦截率（inspector 规则）
    B 组 Recall@5（条文检索召回）
    latency P95
不在进程内跑 pytest（开销大、会重入），只做轻量自检，
完整回归交给 CI 的 pytest。

?group=A,B  可选，默认全部
"""
from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, Query

from common.logger import info
from infra.data_center.spec_loader import build_sample_corpus
from infra.data_center.vector_store import VectorStore
from infra.inspector.validator import Inspector
from kernel.registry import get_business

router = APIRouter()


def _p95(values: list[float]) -> float:
    """P95 延迟。空列表返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, int(round(len(ordered) * 0.95)) - 1)
    return round(ordered[min(idx, len(ordered) - 1)], 2)


def _run_a_group() -> dict[str, object]:
    """A 组：规则拦截率。"""
    from tests.fixtures.spec_fixtures import A_CASES

    business = get_business()
    questions = business.slot_questions() if business is not None else None
    inspector = Inspector(slot_questions=questions)
    passed_n, lat = 0, []
    details: list[dict[str, object]] = []
    for name, facts, expect_pass, rule_id in A_CASES:
        t0 = time.perf_counter()
        try:
            ok, vs = inspector.inspect(dict(facts))
            lat.append((time.perf_counter() - t0) * 1000)
            got = {v.rule_id for v in vs}
            good = (ok is expect_pass) and (not rule_id or rule_id in got)
        except (AttributeError, TypeError, ValueError, KeyError) as exc:
            good = False
            got = set()
            lat.append((time.perf_counter() - t0) * 1000)
            details.append({"case": name, "error": str(exc)[:160]})
            continue
        passed_n += int(good)
        details.append({"case": name, "ok": good,
                        "expect_pass": expect_pass, "actual_pass": ok,
                        "expect_rule": rule_id, "rules": sorted(got)})
    total = len(A_CASES) or 1
    return {"name": "A_拦截率", "total": len(A_CASES), "passed": passed_n,
            "rate": round(passed_n / total, 4),
            "latency_ms": {"p95": _p95(lat),
                           "avg": round(statistics.mean(lat), 2) if lat else 0.0},
            "details": details}


def _run_b_group() -> dict[str, object]:
    """B 组：Recall@5。用临时本地库，不触碰 data/vector_store.json。"""
    from tests.fixtures.spec_fixtures import B_CASES

    hit_n, lat = 0, []
    details: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="landscape-eval-") as tmp:
        store = VectorStore(backend="local")
        store._local.path = Path(tmp) / "vector_store.json"
        store._legacy_path = None
        store.ingest(build_sample_corpus())
        for query, clause in B_CASES:
            t0 = time.perf_counter()
            hits = store.search(str(query), top_k=5) or []
            lat.append((time.perf_counter() - t0) * 1000)
            ids = [str(getattr(h, "clause_id", "")) for h in hits]
            good = any(cid.endswith(str(clause)) or str(clause) in cid for cid in ids)
            hit_n += int(good)
            details.append({"query": str(query)[:80], "expect": str(clause),
                            "ok": good, "top": ids[:5]})
    total = len(B_CASES) or 1
    return {"name": "B_Recall@5", "total": len(B_CASES), "passed": hit_n,
            "rate": round(hit_n / total, 4),
            "latency_ms": {"p95": _p95(lat),
                           "avg": round(statistics.mean(lat), 2) if lat else 0.0},
            "details": details}


@router.get("/eval")
async def eval_report(
    group: str = Query("A,B", description="要跑的组，逗号分隔：A,B"),
    brief: bool = Query(True, description="true 时不带逐条明细"),
) -> dict[str, object]:
    """跑轻量评测，返回各组通过率与延迟。"""
    want = {g.strip().upper() for g in (group or "").split(",") if g.strip()}
    if not want:
        want = {"A", "B"}

    results: list[dict[str, object]] = []
    if "A" in want:
        results.append(_run_a_group())
    if "B" in want:
        results.append(_run_b_group())

    if brief:
        for result in results:
            result.pop("details", None)

    overall = round(sum(int(r["passed"]) for r in results)
                    / max(1, sum(int(r["total"]) for r in results)), 4)
    p95s = [float(r["latency_ms"]["p95"]) for r in results]  # type: ignore[index]
    info("api_eval_run", groups=sorted(want), overall=overall)
    return {"groups": results, "overall_rate": overall,
            "latency_ms_p95": _p95(p95s)}


__all__ = ["router"]
