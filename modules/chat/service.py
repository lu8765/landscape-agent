"""闲聊旁路服务：零治理、零工具、零检索。

架构意义：这是唯一被允许「轻」的通道 —— 闲聊不该付检索和检测的成本，
但也不允许它碰任何私有数据。若注入了 llm_client 就走模型（统一走 complete()），
没有则用确定性兜底回复，保证离线可跑、单测不发网络请求。

本文件还放路线提议（RouteProposer）：模型只提议路线和置信度，
路线仍由 core.router.decide 按规则决定。
"""
from __future__ import annotations

import json
import re
from typing import Optional

from common.logger import info, warning
from core.router import Route, RouteProposal
from infra.llm.client import LLMClient

_SYSTEM = (
    "你是景观合规助手的闲聊通道。只做简短友好的日常对话，"
    "不扩展业务需求，不编造规范条文。用户有业务需求时，"
    "引导他说清项目类型和用地面积。"
)

_FALLBACK = (
    "你好，我是景观合规助手。可以说「/规范查 居住区绿地率」查条文，"
    "或直接告诉我项目类型和用地面积，我帮你核算绿地率并对照规范。"
)


async def chat_reply(text: str, ctx: object) -> str:
    """闲聊回复：模型可用就用模型，否则返回兜底话术。"""
    client = getattr(ctx, "llm_client", None)
    if not isinstance(client, LLMClient) or type(client).__name__ == "NullLLM":
        return _FALLBACK
    try:
        reply = await client.complete(_SYSTEM, text, temperature=0.7)
    except (ConnectionError, OSError, TimeoutError) as exc:
        warning("chat_llm_failed", error=str(exc))
        return _FALLBACK
    return reply or _FALLBACK

# ---------------------------------------------------------------- 路线提议：模型只提议，路线仍由 core.router.decide 决定
SYSTEM = (
    "你是景观合规助手的意图判定器。根据用户这句话判断下一步该怎么走，"
    "只输出一行 JSON，不要解释：\n"
    '{"route": "CHAT|BUSINESS|CLARIFY", "confidence": 0到1的小数, "reason": "不超过20字"}\n'
    "CHAT=寒暄闲聊；BUSINESS=景观规范、合规、指标、条文相关的业务问题；"
    "CLARIFY=看不出要做什么，需要反问。"
)

_RE_JSON = re.compile(r"\{[^{}]*\}")


class RouteProposer:
    """RouteLLMClient 的实现：文本 → 模型 → RouteProposal（或 None）。"""

    def __init__(self, model: Optional[LLMClient], timeout: float = 8.0) -> None:
        self._model = model
        self._timeout = timeout

    async def propose_route(self, text: str, topic_hint: str) -> Optional[RouteProposal]:
        if self._model is None or type(self._model).__name__ == "NullLLM":
            return None
        import asyncio

        try:
            raw = await asyncio.wait_for(
                self._model.complete(SYSTEM, f"话题提示：{topic_hint or '无'}\n用户：{text}"),
                timeout=self._timeout)
        except asyncio.TimeoutError:
            warning("route_model_timeout", timeout=self._timeout)
            return None
        except (ConnectionError, OSError) as exc:
            warning("route_model_network_error", error=str(exc))
            return None
        return parse_proposal(raw)


def parse_proposal(raw: Optional[str]) -> Optional[RouteProposal]:
    """把模型输出解析成提议；格式不对就返回 None（规则结论兜底）。"""
    if not raw:
        return None
    m = _RE_JSON.search(raw)
    if m is None:
        warning("route_model_bad_json", raw=raw[:80])
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        warning("route_model_bad_json", error=str(exc), raw=raw[:80])
        return None
    if not isinstance(data, dict):
        return None
    route_name = str(data.get("route", "")).strip().upper()
    try:
        route = Route(route_name)
    except ValueError:
        warning("route_model_bad_route", route=str(data.get("route")))
        return None
    if route is Route.COMMAND:
        return None                      # 模型不允许提议命令
    try:
        confidence = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    reason = str(data.get("reason", ""))[:40]
    confidence = min(1.0, confidence)      # 置信度只允许在 0 ~ 1 之间
    confidence = max(0.0, confidence)
    info("route_model_proposal", route=route.value, confidence=confidence)
    return RouteProposal(route=route, confidence=confidence, reason=reason)
