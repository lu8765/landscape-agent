"""闲聊旁路服务：零治理、零工具、零检索。

架构意义：这是唯一被允许「轻」的通道 —— 闲聊不该付检索和检测的成本，
但也不允许它碰任何私有数据。若注入了 llm_client 就走模型，
没有则用确定性兜底回复，保证离线可跑、单测不发网络请求。
"""
from __future__ import annotations

from typing import Any

from common.config import get_settings

_SYSTEM = (
    "你是景观合规助手的闲聊通道。只做简短友好的日常对话，"
    "不扩展业务需求，不编造规范条文。用户有业务需求时，"
    "引导他说清项目类型和用地面积。"
)

_FALLBACK = (
    "你好，我是景观合规助手。可以说「/规范查 居住区绿地率」查条文，"
    "或直接告诉我项目类型和用地面积，我帮你核算绿地率并对照规范。"
)


async def chat_reply(text: str, ctx: Any) -> str:
    client = getattr(ctx, "llm_client", None)
    if client is None:
        return _FALLBACK
    try:
        resp = await client.chat.completions.create(
            model=get_settings().app.router_model,
            messages=[{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": text}],
            temperature=0.7,
            max_tokens=512,
        )
        return resp.choices[0].message.content or _FALLBACK
    except Exception:
        return _FALLBACK
