"""评测报告：跑 20 条用例，输出召回率 / 拦截率 / P95 延迟。

用法：
    python -m tests.eval_report            # 打印 Markdown 表
    python -m tests.eval_report --out README_EVAL.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infra.data_base.session_store import SessionLibrary          # noqa: E402
from infra.data_center.business_store import BusinessLibrary      # noqa: E402
from infra.data_center.center import DataCenter, KnowledgeLibrary # noqa: E402
from infra.data_center.skill_store import SkillLibrary            # noqa: E402
from infra.data_center.spec_loader import build_sample_corpus      # noqa: E402
from infra.data_center.vector_store import VectorStore            # noqa: E402
from infra.inspector.validator import Inspector                   # noqa: E402
from kernel.registry import set_center, set_inspector             # noqa: E402
from modules.agent.service import run_check                       # noqa: E402
from tests.fixtures.spec_fixtures import A_CASES, B_CASES        # noqa: E402


async def main() -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="landscape-eval-"))
    store = VectorStore(backend="local")
    store._local.path = tmp / "vector_store.json"
    store._legacy_path = None
    store.ingest(build_sample_corpus())
    business = BusinessLibrary()
    inspector = Inspector(slot_questions=business.slot_questions())
    center = DataCenter(
        KnowledgeLibrary(store, specs_dir=tmp / "specs",
                         manifest_path=tmp / "knowledge_manifest.json"),
        business, SkillLibrary(), SessionLibrary(),
    )
    set_center(center)
    set_inspector(inspector)

    # A 组：拦截率
    a_ok, a_lat = 0, []
    for name, facts, expect_pass, rule_id in A_CASES:
        t0 = time.perf_counter()
        passed, vs = inspector.inspect(facts)
        a_lat.append((time.perf_counter() - t0) * 1000)
        ok = (passed is expect_pass) and (not rule_id or rule_id in {v.rule_id for v in vs})
        a_ok += ok
        print(f"  A {'✓' if ok else '✗'} {name}")

    # B 组：Recall@5
    b_ok, b_lat = 0, []
    for query, clause in B_CASES:
        t0 = time.perf_counter()
        hits = store.search(query, top_k=5)
        b_lat.append((time.perf_counter() - t0) * 1000)
        ok = clause in {h.clause_id for h in hits}
        b_ok += ok
        print(f"  B {'✓' if ok else '✗'} {query} → {clause}")

    # D 组：端到端闭环
    d_ok, d_lat = [], []
    cases = [
        ({"project_type": "居住区", "green_area": 2100, "total_area": 6000}, "RESULT"),
        ({"project_type": "居住区", "green_area": 100, "total_area": 1000}, "REJECTED"),
        ({"project_type": "公园", "building_ratio": 5}, "REJECTED"),
    ]
    for facts, expect in cases:
        t0 = time.perf_counter()
        r = await run_check(query="合规检查", facts=facts, session_id="eval")
        d_lat.append((time.perf_counter() - t0) * 1000)
        ok = r.type == expect
        d_ok.append(ok)
        print(f"  D {'✓' if ok else '✗'} {facts} → {r.type}")

    def p95(xs):
        xs = sorted(xs)
        return xs[int(0.95 * (len(xs) - 1))]

    report = {
        "A_规则拦截": {"通过": f"{a_ok}/{len(A_CASES)}",
                       "拦截率": round(a_ok / len(A_CASES), 3),
                       "P95延迟ms": round(p95(a_lat), 2)},
        "B_条文召回": {"Recall@5": round(b_ok / len(B_CASES), 3),
                       "P95延迟ms": round(p95(b_lat), 2)},
        "D_端到端": {"通过": f"{sum(d_ok)}/{len(cases)}",
                     "P95延迟ms": round(p95(d_lat), 2)},
        "后端": store.backend_name,
        "embedding": "openai" if store.embedder.real else "hash(离线兜底)",
    }
    print("\n" + json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, help="输出 Markdown 文件路径")
    args = parser.parse_args()
    rep = asyncio.run(main())
    if args.out:
        lines = ["| 指标 | 结果 |", "|---|---|"]
        for k, v in rep.items():
            lines.append(f"| {k} | {v} |")
        Path(args.out).write_text("\n".join(lines), encoding="utf-8")
