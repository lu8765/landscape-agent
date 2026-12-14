"""LLM 客户端：OpenAI 兼容协议（DeepSeek / 通义 / Ollama 通用）。

设计原则（承接 1-5 步）：
1. 依赖方向：infra 不 import modules / core，只被上层注入使用。
2. 优雅降级：没配 key、没装 SDK、超时、任何异常 → 返回 None，
   由调用方回退到模板话术。系统断网时必须与第 5 步行为一致。
3. 不抛异常到业务层：所有失败都在本文件内吞掉并记日志。
"""
from __future__ import annotations

import asyncio
from typing import Optional, Protocol, runtime_checkable

from common.config import get_settings
from common.logger import info, warn

#: 单次生成超时（秒）
_TIMEOUT = 30.0


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        """生成文本；任何失败返回 None，绝不抛异常。"""


class NullLLM:
    """空实现：未配置 LLM 时的默认注入对象，恒返回 None。"""

    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        return None


class OpenAICompatLLM:
    """OpenAI /v1/chat/completions 兼容实现。"""

    def __init__(self, api_key: str, base_url: str, model: str,
                 timeout: float = _TIMEOUT) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._client = None  # 惰性创建，避免无 key 时导入即崩

    def _get_client(self):  # pragma: no cover - 网络相关
        if self._client is None:
            from openai import AsyncOpenAI  # 延迟导入：未装 SDK 不影响测试
            self._client = AsyncOpenAI(
                api_key=self._api_key, base_url=self._base_url)
        return self._client

    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        if not self._api_key:
            return None
        try:
            client = self._get_client()
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    temperature=temperature,
                    stream=False,
                    # deepseek-flash 默认思考模式，这里关闭：合规文书要直出正文
                    extra_body={"thinking": {"type": "disabled"}},
                ),
                timeout=self._timeout,
            )
            text = (resp.choices[0].message.content or "").strip()
            return text or None
        except asyncio.TimeoutError:
            warn("llm_timeout", model=self._model, timeout=self._timeout)
            return None
        except Exception as exc:  # 网络/鉴权/限流：统一降级，不外抛
            warn("llm_failed", model=self._model, err=type(exc).__name__)
            return None


def build_llm() -> LLMClient:
    """按配置组装 LLM；未配置则返回 NullLLM（全系统仍可用）。"""
    s = get_settings()
    llm_cfg = getattr(s, "llm", None)
    if llm_cfg is None:
        return NullLLM()
    api_key = (getattr(llm_cfg, "api_key", None) or "").strip()
    if not api_key:
        info("llm_disabled", reason="no api key")
        return NullLLM()
    base_url = getattr(llm_cfg, "base_url", None) or "https://api.deepseek.com"
    model = getattr(llm_cfg, "model", None) or "deepseek-flash"
    info("llm_enabled", base_url=base_url, model=model)
    return OpenAICompatLLM(api_key=api_key, base_url=base_url, model=model)
