"""全局 fixture：config / inspector / vector_store。

整个测试套件不发网络、不连数据库：
    vector_store 强制 local 后端 + 样例语料（embedding 用哈希向量）
"""
import os
import sys
from pathlib import Path

# 测试默认关闭外部审计 sink：不写日志文件、不连 PG、不发 LangSmith
os.environ.setdefault("DETECTION_AUDIT_JSONL", "")
os.environ.setdefault("DETECTION_AUDIT_PG", "0")
os.environ.setdefault("LANGSMITH_ENABLED", "false")

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import get_settings                       # noqa: E402
# 测试固定离线 hash 向量：即使本地 .env 配了真实 key，也不改变测试的向量空间基线
get_settings().embedding.provider = "hash"
from infra.data_base.session_store import SessionLibrary    # noqa: E402
from infra.data_center.business_store import BusinessLibrary  # noqa: E402
from infra.data_center.skill_store import SkillLibrary      # noqa: E402
from infra.data_center.vector_store import VectorStore      # noqa: E402
from infra.inspector.validator import Inspector             # noqa: E402
from kernel import registry as _registry                    # noqa: E402
from modules.agent.tools import ToolRegistry                # noqa: E402

# 测试收集阶段（fixture 之前）个别模块会调用 catalog_for()；
# 这里先把默认工厂指向离线业务库，运行期 facade 仍固定 PostgreSQL。
_registry.register_factory("business", lambda: BusinessLibrary())
_registry.register_factory("skills", lambda: SkillLibrary())
_registry.register_factory("sessions", lambda: SessionLibrary())


# ==================== 网络封禁 ====================
SAFE_HOSTS = {"127.0.0.1", "localhost", "::1"}
_real_send = requests.Session.send
_real_request = requests.api.request


def _guard_send(*args, **kwargs):
    url = kwargs.get("url") or (args[1] if len(args) > 1 else "")
    if any(h in str(url) for h in SAFE_HOSTS):
        return _real_send(*args, **kwargs)
    raise AssertionError(
        f"\n[A组约束违规] 测试发起了真实网络请求：{url}\n"
        f"修复：mock 掉 Embeddings.embed / Reranker.rerank，或改用 local 后端。"
    )


def _guard_request(method, url, *args, **kwargs):
    if any(h in str(url) for h in SAFE_HOSTS):
        return _real_request(method, url, *args, **kwargs)
    raise AssertionError(
        f"\n[A组约束违规] requests.{method.lower()} 真实请求：{url}"
    )


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """全局封网：任何测试碰外网立刻失败，而不是等超时。"""
    monkeypatch.setattr(requests.Session, "send", _guard_send)
    monkeypatch.setattr("requests.request", _guard_request)
    yield


@pytest.fixture(autouse=True)
def _force_offline(monkeypatch):
    """双保险：即使某处 new 了默认后端，也强制走 hash/不联网。"""
    monkeypatch.setattr(
        "infra.data_center.embeddings.Embeddings.embed",
        lambda self, texts, **kw: [[0.0] * 1024 for _ in texts],
        raising=False,
    )
    monkeypatch.setattr(
        "infra.data_center.rerank.Reranker.rerank",
        lambda self, q, docs, **kw: [],      # 返回 [] → 调用方退回粗排
        raising=False,
    )
    yield


# ==================== 隔离逻辑 ====================
@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    """每个测试：独立本地向量库 + 独立会话目录，互不串数据。"""
    from infra.data_base import session_store
    # 会话目录 → tmp_path：测试不再往仓库 data/sessions 写文件
    (tmp_path / "sessions").mkdir(exist_ok=True)
    monkeypatch.setattr(session_store, "_base_dir", lambda: tmp_path / "sessions")
    monkeypatch.setattr(session_store, "_legacy_path", lambda: tmp_path / "sessions.json")
    monkeypatch.setattr(session_store, "_MIGRATED", False)
    session_store._STORE.clear()

    import main as _main
    from infra.data_center.center import DataCenter, KnowledgeLibrary
    from kernel.registry import set_center
    from infra import facade as _facade
    monkeypatch.setattr(_facade, "build_business", lambda: BusinessLibrary())
    monkeypatch.setattr(_facade, "build_skills", lambda: SkillLibrary())
    monkeypatch.setattr(_facade, "build_sessions", lambda: SessionLibrary())

    s = VectorStore(backend="local")
    s._local.path = tmp_path / "vs.json"
    from infra.data_center.spec_loader import build_sample_corpus
    s.ingest(build_sample_corpus())
    center = DataCenter(
        knowledge=KnowledgeLibrary(s, specs_dir=tmp_path / "specs",
                                   manifest_path=tmp_path / "knowledge_manifest.json"),
        business=BusinessLibrary(),
        skills=SkillLibrary(),
        sessions=SessionLibrary(),
    )
    set_center(center)
    _main._REGISTRY = ToolRegistry()          # main 处理器改用隔离库
    yield s


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture()
def inspector() -> Inspector:
    from infra.data_center.business_store import BusinessLibrary
    return Inspector(strict=True, slot_questions=BusinessLibrary().slot_questions())


@pytest.fixture()
def store(_isolated_env) -> VectorStore:
    return _isolated_env


@pytest.fixture()
def registry(store) -> ToolRegistry:
    return ToolRegistry()