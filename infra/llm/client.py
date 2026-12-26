"""LLM 客户端：OpenAI 兼容协议（DeepSeek / 通义 / Ollama 通用）。

文件后半部分是模型调用池（ModelPool）：业务只说「要哪个角色的模型」，
不写模型名；角色 → 模型名的解析、超时、降级与留痕都在那里。

设计原则：
1. 依赖方向：infra 不 import modules / core，只被上层注入使用。
2. 优雅降级：没配 key、没装 SDK、超时、任何异常 → 返回 None，
   由调用方回退到模板话术。
3. 不抛异常到业务层：所有失败都在本文件内吞掉并记日志。
"""
from __future__ import annotations

import asyncio
from typing import MutableMapping, Optional, Protocol, runtime_checkable

from common.config import get_settings
from common.logger import info, warning

#: 单次生成超时（秒）
_TIMEOUT = 30.0


def _llm_errors() -> tuple[type[BaseException], ...]:
    """模型 SDK 的错误类型；没装 SDK 时为空（只剩标准库错误）。"""
    try:
        import openai
    except ImportError:
        return ()
    return (openai.APIError,)


#: 调模型可能出的错：SDK 自身的错、网络、没装 SDK、解析返回值
LLM_ERRORS = (ImportError, OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) + _llm_errors()


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        """生成文本；默认空实现返回 None，任何失败也返回 None，绝不抛异常。"""
        return None


class NullLLM(LLMClient):
    """空实现：直接复用 LLMClient 的默认空实现，不调用模型，恒返回 None。"""


class OpenAICompatLLM:
    """OpenAI /v1/chat/completions 兼容实现。"""

    def __init__(self, api_key: str, base_url: str, model: str,
                 timeout: float = _TIMEOUT) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout

    async def complete(self, system: str, user: str,
                       temperature: float = 0.2) -> Optional[str]:
        if not self._api_key:
            return None

        # 显式绑定实例属性到局部变量，PyCharm 认“用了 self”→ 不再提示可为 static
        model = self._model
        timeout = self._timeout

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        try:
            # 每次调用新建并随用随关：SDK 客户端绑定事件循环，跨循环复用会报
            # “Event loop is closed”（测试多循环、多 worker 都会踩到）
            from openai import AsyncOpenAI

            async with AsyncOpenAI(api_key=self._api_key, base_url=self._base_url) as client:
                resp = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=model,
                        messages=messages,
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
        except LLM_ERRORS as exc:
            warning("llm_failed", model=model, err=type(exc).__name__)
            return None


def _text(value: object) -> str:
    """安全取字符串：None/非字符串一律返回空串。"""
    return value.strip() if isinstance(value, str) else ""


def _build_client(model: str) -> LLMClient:
    """按给定模型名建客户端；没配 key 返回 NullLLM。"""
    cfg = get_settings().llm
    if not cfg.api_key:
        info("llm_disabled", model=model, reason="no api key")
        return NullLLM()
    info("llm_enabled", base_url=cfg.base_url, model=model)
    return OpenAICompatLLM(api_key=cfg.api_key, base_url=cfg.base_url,
                           model=model, timeout=cfg.timeout)


def build_llm() -> LLMClient:
    """按默认模型（LLM_MODEL）建客户端。"""
    return _build_client(get_settings().llm.model)


class ModelPool:
    """按角色缓存客户端实例（建连成本只在首次）。"""

    def __init__(self) -> None:
        self._clients: MutableMapping[str, LLMClient] = {}

    def for_role(self, role: str) -> LLMClient:
        if role not in self._clients:
            client = _build_client(self._model_name(role))
            self._clients[role] = client
            info("model_pool_bound", role=role, impl=type(client).__name__)
        return self._clients[role]

    async def complete(self, role: str, system: str, user: str,
                       temperature: float = 0.2,
                       timeout: Optional[float] = None) -> Optional[str]:
        """按角色生成文本。超时/异常一律降级为 None，不把异常抛到业务层。"""
        client = self.for_role(role)
        try:
            if timeout is None:
                return await client.complete(system, user, temperature)
            return await asyncio.wait_for(
                client.complete(system, user, temperature), timeout=timeout)
        except asyncio.TimeoutError:
            warning("model_timeout", role=role, timeout=timeout)
            return None
        except (ConnectionError, OSError) as exc:
            warning("model_network_error", role=role, error=str(exc))
            return None

    def _model_name(self, role: str) -> str:
        """route 角色用路由模型（APP_ROUTER_MODEL），其余角色用默认模型（LLM_MODEL）。"""
        s = get_settings()
        if role == "route":
            return s.app.router_model or s.llm.model
        return s.llm.model


_POOL: Optional[ModelPool] = None


def get_pool() -> ModelPool:
    """进程内单例。测试可 reset_pool() 后重新装配。"""
    global _POOL
    if _POOL is None:
        _POOL = ModelPool()
    return _POOL


def reset_pool() -> None:
    """复位（测试用）。"""
    global _POOL
    _POOL = None
