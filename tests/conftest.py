"""全局 fixture：config / inspector / vector_store。

整个测试套件不发网络、不连数据库：
    vector_store 强制 local 后端 + 样例语料（embedding 用哈希向量）
"""
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import get_settings                       # noqa: E402
from infra.data_center.vector_store import VectorStore      # noqa: E402
from infra.inspector.validator import Inspector             # noqa: E402
from modules.agent.tools import ToolRegistry                # noqa: E402
from modules.agent.tools.spec_search import set_store       # noqa: E402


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
    from common.config import ROOT_DIR
    monkeypatch.setattr(ROOT_DIR / "data" if False else __import__(
        "pathlib", fromlist=["Path"]).Path, "cwd", lambda: tmp_path, raising=False)
    import main as _main
    s = VectorStore(backend="local")
    s._local.path = tmp_path / "vs.json"
    from infra.data_center.spec_loader import build_sample_corpus
    s.ingest(build_sample_corpus())
    set_store(s)
    _main._REGISTRY = ToolRegistry()          # main 处理器改用隔离库
    yield s
    set_store(None)


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture()
def inspector() -> Inspector:
    return Inspector(strict=True)


@pytest.fixture()
def store(_isolated_env) -> VectorStore:
    return _isolated_env


@pytest.fixture()
def registry(store) -> ToolRegistry:
    return ToolRegistry()