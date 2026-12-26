import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infra.llm.client import (  # noqa: E402
    NullLLM,
    OpenAICompatLLM,
    build_llm,
)
from infra.llm import draft as d  # noqa: E402

HITS = [{
    "standard": "《GB 55014-2021 园林绿化工程项目规范（内置）》",
    "clause": "2.2.3",
    "title": "绿地率",
    "text": "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。",
}]

GOOD = ("结论：合规。依据《GB 55014-2021 园林绿化工程项目规范（内置）》第 2.2.3 条，"
        "实测 30%，满足不应低于30%的要求。建议同步核查海绵设施设置。")

BAD = ("结论：不合规。依据《GB 55014-2021 园林绿化工程项目规范（内置）》第 9.9.9 条，"
       "绿地率应不低于 45.0%。")


class _Msg:
    def __init__(self, c):
        self.content = c


class _Choice:
    def __init__(self, c):
        self.message = _Msg(c)


class _Resp:
    def __init__(self, c):
        self.choices = [_Choice(c)]


class FakeLLM:
    """模拟 LLM：不联网、可断言入参。"""

    def __init__(self, out):
        self.out = out
        self.calls = []

    async def complete(self, system, user, temperature=0.2):
        # 显式“使用”形参，消掉 PyCharm 未使用告警
        _ = (system, user, temperature)
        self.calls.append((system, user, temperature))
        await asyncio.sleep(0)
        return self.out


# ---------------- 幻觉拦截 ----------------

def test_validate_pass():
    assert d.validate_output(GOOD, HITS) == []


def test_validate_blocks_fake_clause():
    problems = d.validate_output(BAD, HITS)
    assert any("未知条号" in p for p in problems)


def test_validate_blocks_empty():
    assert d.validate_output("   ", HITS) == ["empty_output"]


def test_allowed_tokens_from_hits():
    allow = d.allowed_tokens(HITS)
    assert "2.2.3" in allow["clause"]
    assert any("GB55014" in s.replace(" ", "") for s in allow["std"])


# ---------------- prompt 组装 ----------------

def test_facts_block_contains_only_given():
    blk = d.build_facts_block(HITS, {"value": 30.0, "unit": "%"}, [])
    assert "2.2.3" in blk and "30.0" in blk
    assert "规范条文" in blk and "检测结果" not in blk


def test_facts_block_empty_hits():
    blk = d.build_facts_block([], None, [])
    assert "无检索结果" in blk
    assert "未执行计算" in blk


# ---------------- 降级链路 ----------------

@pytest.mark.asyncio
async def test_null_llm_returns_none():
    assert await NullLLM().complete("s", "u") is None


@pytest.mark.asyncio
async def test_opinion_fallback_when_no_llm():
    assert await d.llm_opinion("q", HITS, None, []) is None


@pytest.mark.asyncio
async def test_opinion_returns_when_valid():
    out = await d.llm_opinion("q", HITS, {"value": 30.0}, [], llm=FakeLLM(GOOD))
    assert out == GOOD


@pytest.mark.asyncio
async def test_opinion_blocked_when_hallucinated():
    out = await d.llm_opinion("q", HITS, None, [], llm=FakeLLM(BAD))
    assert out is None


@pytest.mark.asyncio
async def test_opinion_blocked_when_llm_error():
    class Broken:
        async def complete(self, system, user, temperature=0.2):
            _ = (self, system, user, temperature)  # 消 static 误报 + 未用形参
            return None

    assert await d.llm_opinion("q", HITS, None, [], llm=Broken()) is None


@pytest.mark.asyncio
async def test_clarify_ok():
    out = await d.llm_clarify(["用地面积"], "q", llm=FakeLLM("请补充用地面积。"))
    assert "用地面积" in out


@pytest.mark.asyncio
async def test_clarify_no_missing():
    assert await d.llm_clarify([], "q", llm=FakeLLM("x")) is None


# ---------------- 客户端降级（不联网） ----------------

def test_build_llm_without_key(monkeypatch):
    class Cfg:
        api_key = ""          # ← 改成实例值，别用 Field（避免 FieldInfo）
        base_url = ""
        model = "deepseek-flash"
        timeout = 30.0

    class S:
        llm = Cfg()

    # 关键：屏蔽环境变量兜底，保证"无 key"场景纯净
    for k in ("LLM_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("infra.llm.client.get_settings", lambda: S())

    assert isinstance(build_llm(), NullLLM)

def test_build_llm_with_key(monkeypatch):
    class Cfg:
        api_key = "sk-test"
        base_url = "https://api.deepseek.com"
        model = "deepseek-flash"
        timeout = 30.0

    class S:
        llm = Cfg()

    monkeypatch.setattr("infra.llm.client.get_settings", lambda: S())
    assert isinstance(build_llm(), OpenAICompatLLM)

def test_llm_settings_reads_env(monkeypatch):
    from common.config import LLMSettings

    monkeypatch.setenv("LLM_API_KEY", "sk-env-test")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("LLM_MODEL", "deepseek-env")
    monkeypatch.setenv("LLM_TIMEOUT", "12.5")
    cfg = LLMSettings()
    assert cfg.api_key == "sk-env-test"
    assert cfg.base_url == "https://api.deepseek.com"
    assert cfg.model == "deepseek-env"
    assert cfg.timeout == 12.5


def test_client_defaults():
    c = OpenAICompatLLM(api_key="k", base_url="https://api.deepseek.com/",
                        model="deepseek-flash")
    assert c._base_url == "https://api.deepseek.com"


@pytest.mark.asyncio
async def test_client_no_key_returns_none():
    c = OpenAICompatLLM(api_key="", base_url="x", model="y")
    assert await c.complete("s", "u") is None


@pytest.mark.asyncio
async def test_prompt_has_no_extra_facts():
    fake = FakeLLM(GOOD)
    await d.llm_opinion("居住区绿地率", HITS, {"value": 30.0}, [], llm=fake)
    user = fake.calls[0][1]
    assert "2.2.3" in user and "【规范条文】" in user
    assert "【规范条文】" in user and "【计算结果】" in user