"""全局 fixture：config / inspector / vector_store。

整个测试套件不发网络、不连数据库：
    vector_store 强制 local 后端 + 样例语料（embedding 用哈希向量）
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import get_settings                       # noqa: E402
from infra.data_center.vector_store import VectorStore      # noqa: E402
from infra.inspector.validator import Inspector             # noqa: E402
from modules.agent.tools import ToolRegistry                # noqa: E402
from modules.agent.tools.spec_search import set_store       # noqa: E402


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
