"""LLM 客户端：OpenAI 兼容协议（DeepSeek / 通义 / Ollama 通用）。

设计原则（承接 1-5 步）：
1. 依赖方向：infra 不 import modules / core，只被上层注入使用。
2. 优雅降级：没配 key、没装 SDK、超时、任何异常 → 返回 None，
   由调用方回退到模板话术。系统断网时必须与第 5 步行为一致。
3. 不抛异常到业务层：所有失败都在本文件内吞掉并记日志。
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional, Protocol, runtime_checkable

from common.config import get_settings
from common.logger import info, warning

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
        _ = (self, system, user, temperature)
        return None


class OpenAICompatLLM:
    """OpenAI /v1/chat/completions 兼容实现。"""

    def __init__(self, api_key: str, base_url: str, model: str,
                 timeout: float = _TIMEOUT) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._client: Any = None

    def _get_client(self) -> Any:  # pragma: no cover
        if self._client is None:
            from openai import AsyncOpenAI
            # 显式传命名参数，消掉形参未使用误报
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._client

    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        if not self._api_key:
            return None

        client = self._get_client()
        # 显式绑定实例属性到局部变量，PyCharm 认“用了 self”→ 不再提示可为 static
        model = self._model
        timeout = self._timeout

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        try:
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=messages,  # noqa: type-ignore
                    temperature=temperature,
                    stream=False,
                    extra_body={"thinking": {"type": "disabled"}},
                ),
                timeout=timeout,
            )
            text = (resp.choices[0].message.content or "").strip()
            return text or None
        except asyncio.TimeoutError:
            warning("llm_timeout", model=model, timeout=timeout)
            return None
        except Exception as exc:
            warning("llm_failed", model=model, err=type(exc).__name__)
            return None


import os

def _as_text(v: Any) -> str:
    """安全取字符串：FieldInfo/None/非字符串 一律返回空串。"""
    if isinstance(v, str):
        return v.strip()
    return ""

def build_llm() -> LLMClient:
    s = get_settings()
    llm_cfg = getattr(s, "llm", None)
    api_key = (_as_text(_as_text(getattr(llm_cfg, "api_key", None)))
              or os.getenv("LLM_API_KEY", "").strip()
              or os.getenv("DEEPSEEK_API_KEY", "").strip())
    if not api_key:
        info("llm_disabled", reason="no api key")
        return NullLLM()
    base_url = (_as_text(getattr(llm_cfg, "base_url", None))
               or os.getenv("LLM_BASE_URL", "").strip()
               or "https://api.deepseek.com")
    model = (_as_text(getattr(llm_cfg, "model", None))
            or os.getenv("LLM_MODEL", "").strip()
            or "deepseek-flash")
    timeout_raw = getattr(llm_cfg, "timeout", None)
    try:
        timeout = float(timeout_raw) if timeout_raw else 30.0
    except (TypeError, ValueError):
        timeout = 30.0
    info("llm_enabled", base_url=base_url, model=model)
    return OpenAICompatLLM(api_key=api_key, base_url=base_url,
                          model=model, timeout=timeout)