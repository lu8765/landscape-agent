"""POST /api/chat —— 对话入口（走 core.router 三路分发 + 第六步闭环）。

铁律：本文件不写业务逻辑，也不写第二套抽槽正则。
    「文本 → 槽位」唯一口径：core.router.extract_slots
    「显式事实 → kept_slots」唯一入口：modules.conversation.service.merge_facts
    「会话态读写」唯一入口：infra.data_base/session_store（多进程安全版）
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter
from pydantic import BaseModel, Field

from common.logger import info
from core.router import DispatchContext, dispatch
from modules.agent.schema import BusinessResult
from modules.agent.service import run_graph_check
from modules.conversation.service import get_state, merge_facts, save_state, summarize

from ..deps import get_deps

router = APIRouter()


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户本轮输入")
    session_id: str = Field("default", max_length=64, description="会话 ID；同 ID 多轮复用槽位")
    #: 显式给定的槽位，值可为数值或字符串，merge_facts 内部统一 str() 归一化
    facts: Dict[str, Any] = Field(default_factory=dict,
                                  description='显式槽位，如 {"green_area":1800,"total_area":6000}')


async def _business(dec: Any, state: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
    """BUSINESS / COMMAND(spec_search) 分支：走第六步 LangGraph 闭环。"""
    text = str(getattr(dec, "intent", "") or "").strip()
    if getattr(dec, "command", None) == "spec_search":
        text = text or str(getattr(dec, "mode", "") or "")

    deps = get_deps()
    result: BusinessResult = await run_graph_check(
        query=text or str(state.get("query") or ""),
        facts=dict(state.get("kept_slots") or {}),
        session_id=str(state.get("session_id") or "default"),
        tools=deps.tools,
        inspector=deps.inspector,
        llm=deps.llm,
    )
    out: Dict[str, Any] = result.to_dict()
    # 槽位累积与 CLI 同一出口（conv.accumulate_slots 在 handle 内调用），
    # 这里只回传候选，不在 API 内另写提交逻辑
    out["_slots_to_commit"] = dict(state.get("kept_slots") or {})
    info("api_chat_business", type=out.get("type"), sid=state.get("session_id"))
    return out


def _ctx() -> DispatchContext:
    """装配路由上下文。

    刻意不 `from main import build_context`：main 是 CLI 入口，API 反向
    依赖它属分层倒挂，且 main 的模块级单例在 reload / 测试下无法回收。
    这里直接用 core.router.DispatchContext 装配，业务闭环走 _business
    （已注册为 business_handler），闲聊与反问各有独立 handler。
    """
    from modules.chat.service import chat_reply
    from modules.chat.main import _clarify

    deps = get_deps()
    return DispatchContext(
        llm_client=deps.llm,
        business_handler=_business,
        chat_handler=chat_reply,
        clarify_handler=_clarify,   # 与 CLI 同一实现，禁止另写一份（口径唯一）
    )


@router.post("/chat")
async def chat(req: ChatRequest) -> Dict[str, Any]:
    sid = req.session_id or "default"
    # ① 显式 facts 先落 kept_slots（唯一入口），router 只读不写 facts
    merge_facts(sid, req.facts)
    # ② 取会话态：kept_slots 已含本次 facts + 历史槽位
    state = get_state(sid)
    state["session_id"] = sid
    state["history_summary"] = summarize(sid)
    out = await dispatch(req.query, session_state=state,
                         industry=getattr(req, "industry", None) or "landscape", ctx=_ctx())
    # ③ 与 CLI handle 同一收口：累积槽位 + 追问计数（口径唯一，不另写一份）
    from modules.chat.main import handle as _handle
    out = await _handle(sid, req.query, getattr(req, "industry", None) or "landscape", _ctx())
    out.pop("_slots_to_commit", None)
    info("api_chat_done", session=sid, type=out.get("type"),
         slots=sorted((state.get("kept_slots") or {}).keys()))
    return out


__all__ = ["router", "ChatRequest"]
