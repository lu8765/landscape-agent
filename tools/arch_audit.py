"""架构审计：量化「三中台解耦」与「冗余」两个维度的真实状况。

不做静态臆测，按 import 图 + 文件规模说话。
    python tools/arch_audit.py
"""
from __future__ import annotations

import ast
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LAYERS = {
    "core": "core/",
    "modules.agent": "modules/agent/",
    "modules.chat": "modules/chat/",
    "modules.conversation": "modules/conversation/",
    "infra.inspector(检测中台)": "infra/inspector/",
    "infra.data_center(数据中台)": "infra/data_center/",
    "infra.llm": "infra/llm/",
    "infra.data_base": "infra/data_base/",
    "common": "common/",
    "api": "api/",
}


def owner(mod: str) -> str:
    """把 import 名映射到架构层。"""
    m = mod.replace("/", ".").lstrip(".")
    for name, prefix in LAYERS.items():
        p = prefix.strip("/").replace("/", ".")
        if m == p or m.startswith(p + "."):
            return name
    top = m.split(".")[0]
    return top if top in LAYERS else "external"


def scan() -> dict:
    edges: dict[str, set[str]] = defaultdict(set)
    loc: dict[str, int] = defaultdict(int)
    files: dict[str, list[str]] = defaultdict(list)
    tests = 0

    for py in ROOT.rglob("*.py"):
        rel = py.relative_to(ROOT).as_posix()
        if any(p in rel for p in ("__pycache__", ".venv", "data/", "tools/")):
            continue
        if rel.startswith("tests/"):
            tests += 1
            continue
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except Exception:
            continue
        me = owner(rel[:-3] if rel.endswith(".py") else rel)
        files[me].append(rel)
        loc[me] += len([l for l in py.read_text(encoding="utf-8").splitlines()
                        if l.strip() and not l.strip().startswith("#")])
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    edges[me].add(owner(a.name))
            elif isinstance(n, ast.ImportFrom):
                if n.level and n.level > 0:
                    base = str(py.parent.relative_to(ROOT)).replace("/", ".")
                    mod = f"{base}.{n.module or ''}".strip(".")
                else:
                    mod = n.module or ""
                edges[me].add(owner(mod))

    return {"edges": {k: sorted(v) for k, v in edges.items()},
            "loc": dict(loc), "files": {k: len(v) for k, v in files.items()},
            "test_files": tests}


def violations(edges: dict) -> list[str]:
    """按架构图的分层契约检查越界依赖。"""
    bad: list[str] = []
    core = edges.get("core", set())
    # 意图路由 / 执行核 不应直连中台内部实现
    for forbidden in ("infra.data_center(数据中台)", "infra.inspector(检测中台)"):
        if forbidden in core:
            bad.append(f"core(路由/执行核) 直连 {forbidden}")
    ag = edges.get("modules.agent", set())
    if "infra.inspector(检测中台)" in ag and "modules.conversation" in ag:
        bad.append("modules.agent 同时直连检测中台与会话层（职责混合）")
    # 中台之间不应互依
    dc = edges.get("infra.data_center(数据中台)", set())
    ins = edges.get("infra.inspector(检测中台)", set())
    if "infra.inspector(检测中台)" in dc or "infra.data_center(数据中台)" in ins:
        bad.append("两中台互相依赖")
    return bad


def dup_check() -> dict:
    """查重复实现：同一职责在多处各写一份。"""
    pats = {
        "数值/槽位抽取正则": r"(绿地面积|用地面积|绿化率|_TURN_NUM|_NUM_KEY|RE_AREA|RE_TOTAL)",
        "会话态读写": r"(kept_slots|merge_slots|save_state)",
        "findings 组装": r"(finding_details|_build_findings|findings=)",
        "条号归一化": r"(norm_clause|clause_id)",
        "断路器/降级": r"(fallback|degrad| NullLLM|retry)",
    }
    import re
    hit: dict[str, dict[str, int]] = {}
    for py in ROOT.rglob("*.py"):
        rel = py.relative_to(ROOT).as_posix()
        if any(p in rel for p in ("__pycache__", ".venv", "data/", "tools/", "tests/")):
            continue
        txt = py.read_text(encoding="utf-8", errors="ignore")
        for name, p in pats.items():
            n = len(re.findall(p, txt))
            if n:
                hit.setdefault(name, {})[rel] = n
    return {k: v for k, v in hit.items() if len(v) > 1}


if __name__ == "__main__":
    r = scan()
    print("=" * 70)
    print("【规模】")
    tot = 0
    for k, n in sorted(r["loc"].items(), key=lambda x: -x[1]):
        print(f"  {k:32s} {r['files'][k]:>3}文件 {n:>5}行")
        tot += n
    print(f"  {'合计(非测试)':32s} {sum(r['files'].values()):>3}文件 {tot:>5}行  测试文件 {r['test_files']}")

    print("=" * 70)
    print("【依赖图】谁依赖谁")
    for k in sorted(r["edges"]):
        deps = [d for d in r["edges"][k] if d != "external"]
        if deps:
            print(f"  {k:32s} -> {', '.join(deps)}")

    print("=" * 70)
    print("【分层契约违规】")
    v = violations(r["edges"])
    print("\n".join(f"  ✗ {x}" for x in v) if v else "  无")

    print("=" * 70)
    print("【重复实现（同一职责多处各写一份）】")
    for name, m in dup_check().items():
        print(f"  · {name}: {len(m)} 处")
        for f, n in sorted(m.items(), key=lambda x: -x[1])[:5]:
            print(f"      {n:>3}次  {f}")

    print("=" * 70)
    print("【冗余候选：>200行的模块文件】")
    for f in sorted(ROOT.rglob("*.py")):
        rel = f.relative_to(ROOT).as_posix()
        if any(p in rel for p in ("__pycache__", ".venv", "data/", "tools/", "tests/")):
            continue
        n = len([l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()])
        if n > 200:
            print(f"  {n:>5}行  {rel}")
