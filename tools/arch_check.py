"""架构图对齐自检：三中台可切换 / 双闭环经总线 / 钩子 / 调用池 / 层依赖。离线可跑。"""
import asyncio
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("DETECTION_AUDIT_JSONL", "")
os.environ.setdefault("DETECTION_AUDIT_PG", "0")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import get_settings

# 架构自检固定离线：不读 .env 的真实 embedding key，也不发 rerank 请求
_ARCH_SETTINGS = get_settings()
_ARCH_SETTINGS.embedding.provider = "hash"
_ARCH_SETTINGS.rerank.enabled = False

from infra.data_base.session_store import SessionLibrary
from infra.data_center.business_store import BusinessLibrary
from infra.data_center.center import DataCenter, KnowledgeLibrary
from infra.data_center.skill_store import SkillLibrary
from infra.data_center.spec_loader import build_sample_corpus
from infra.data_center.vector_store import VectorStore
from infra.inspector.hooks import HookRejected, Stage
from kernel import (bus, registry, stats, set_center, set_data,
                    get_data, get_inspector, get_session)

OK = []


def chk(n, c):
    print(("OK  " if c else "NG  ") + n)
    OK.append(bool(c))


def grep(path, pat):
    """跨平台文本搜索（替代 Windows 专用 findstr）。"""
    target = ROOT / path
    files = [target] if target.is_file() else sorted(target.rglob("*.py"))
    regex = re.compile(pat)
    matches = []
    for file in files:
        for lineno, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            if regex.search(line):
                matches.append(f"{file}:{lineno}:{line.strip()}")
    return "\n".join(matches)


def isolated_center(tmp: Path):
    store = VectorStore(backend="local")
    store._local.path = tmp / "vector_store.json"
    store._legacy_path = None
    store.ingest(build_sample_corpus())
    business = BusinessLibrary()
    knowledge = KnowledgeLibrary(
        store, specs_dir=tmp / "specs",
        manifest_path=tmp / "knowledge_manifest.json",
    )
    return DataCenter(knowledge, business, SkillLibrary(), SessionLibrary())


async def main():
    import kernel.bootstrap as bs
    tmp = Path(tempfile.mkdtemp(prefix="landscape-arch-"))
    set_center(isolated_center(tmp))
    bs.setup()
    inspector = get_inspector()
    hooks = getattr(inspector, "hooks", None)
    chk("数据中台可切换(注册表)", get_data() is not None)
    chk("检测中台可切换(注册表)", inspector is not None)
    chk("会话库可切换(注册表)", get_session() is not None)
    chk("检测中台自包含(不 import common/kernel/modules)",
        grep("infra/inspector/", r"^\s*(from|import)\s+(common|kernel|modules)\b") == "")
    chk("检测策略包已加载(15条)",
        getattr(inspector, "policy_version", "") not in ("", "custom")
        and len(getattr(inspector, "rules", ())) >= 15)

    class Fake:
        def __init__(self):
            self.backend = "fake"

        async def search(self, q, top_k=5, source=None):
            return [{"clause_id": "9.9.9", "title": "t", "content": "c", "source": "FAKE"}]

        async def ensure_ready(self):
            return True

    set_data(Fake())
    registry.register_factory("data", lambda: Fake())
    r = await bus.retrieve("x", top_k=1)
    chk("换数据中台实现→业务口径不变(解耦)",
        bool(r) and r[0]["clause_id"] == "9.9.9" and bus.data_backend() == "fake")
    registry.reset()
    set_center(isolated_center(tmp))
    bs.setup()
    inspector = get_inspector()
    hooks = inspector.hooks
    h = []
    hooks.on(Stage.POST_DATA, lambda ctx: h.append(ctx.stage))
    await bus.retrieve("绿地率", top_k=2)
    chk("钩子挂点生效(POST_DATA审计)", len(h) > 0)

    # 阶段隔离：PRE_ROUTE 的 handler 不能被 PRE_CHECK guard 顺带执行
    leaked = []
    hooks.on(Stage.PRE_ROUTE, lambda ctx: leaked.append(ctx.stage))

    async def _deny(ctx):
        raise HookRejected("denied")

    hooks.on(Stage.PRE_CHECK, _deny)
    try:
        bus.inspect({"project_type": "居住区"})
        chk("钩子可否决(PRE_CHECK·钩子制裁)", False)
    except HookRejected as exc:
        chk("钩子可否决(PRE_CHECK·钩子制裁)", str(exc) == "denied")
    chk("钩子阶段严格隔离(不串台)", all(s == Stage.PRE_CHECK.value for s in leaked) and not leaked)

    hooks.clear()
    p = bus.inspect({"project_type": "居住区", "green_area": 100, "total_area": 1000})
    chk("闭环A 执行核<->检测中台 经总线", isinstance(p, tuple) and len(p) == 2)
    r2 = await bus.retrieve("绿地率", top_k=2)
    chk("闭环B 执行核<->数据中台 经总线", isinstance(r2, list) and bool(r2) and "clause_id" in r2[0])
    snap = inspector.metrics()
    chk("检测审计指标可用", int(snap.get("runs", 0)) >= 1 and "p95_ms" in snap)
    chk("调用池统计可用", isinstance(stats(), dict))
    chk("kernel 不依赖业务层",
        grep("kernel/", r"^\s*from modules|^\s*import modules") == "")
    chk("service 不直连中台实现",
        grep("modules/agent/service.py",
             r"infra\.data_center\.vector_store|infra\.inspector\.validator") == "")
    print("\n%d/%d 通过" % (sum(OK), len(OK)))


asyncio.run(main())