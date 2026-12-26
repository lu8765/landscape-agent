"""POST /api/chat —— 对话入口（薄壳）。唯一逻辑在 modules.chat.main.handle。

铁律：本文件不写业务逻辑、不抽槽、不分流、不写会话库。
    一次请求只走一遍：handle（分流 + 闭环 + 快照写回）；显式 facts 随请求交给 handle，
    历史上这里 dispatch 一次、再调 handle 一次，一次请求跑两遍，现已删除。
"""
from __future__ import annotations

from typing import Mapping

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from common.logger import info, warning
from modules.chat.main import build_app_context, handle

router = APIRouter()


def _db_errors() -> tuple[type[BaseException], ...]:
    """只捕获 PostgreSQL 驱动错误，不吞业务代码的 ValueError/KeyError。"""
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户本轮输入")
    session_id: str = Field("default", max_length=64, description="会话 ID；同 ID 多轮复用槽位")
    industry: str = Field("landscape", max_length=32, description="行业（决定槽位目录）")
    #: 显式给定的槽位，值可为数值或字符串，handle 内部统一 str() 归一化
    facts: Mapping[str, int | float | str] = Field(
        default_factory=dict,
        description='显式槽位，如 {"green_area":1800,"total_area":6000}')


@router.post("/chat")
async def chat(req: ChatRequest) -> object:
    sid = req.session_id or "default"
    try:
        # 唯一入口：显式 facts 落库 → 分流 → 闭环 → 追问轮数 → 快照写回
        out = await handle(sid, req.query, req.industry or "landscape",
                           build_app_context(), facts=req.facts)
    except _db_errors() as exc:
        warning("api_chat_data_center_unavailable", session=sid, error=str(exc))
        return JSONResponse(status_code=503, content={
            "code": "DATA_CENTER_UNAVAILABLE",
            "message": "数据中台数据库暂不可用，请稍后重试",
        })
    info("api_chat_done", session=sid, type=out.get("type"))
    return out


__all__ = ["router", "ChatRequest"]
