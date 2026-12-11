"""应用入口：组装依赖、注入业务处理器、串起全链路。

依赖方向：main -> core/router（只认识 RouteDecision）
                 -> modules/*（业务实现）
                 -> infra/*（双中台）
core 与 infra 都不 import modules，全部由这里注入。

用法：
    python main.py                 # 跑内置 5 条 demo
    python -m pytest tests -q      # 跑评测
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from common.logger import info
from core.router import DispatchContext, RouteDecision, dispatch
from modules.agent.service import run_check
from modules.agent.tools import ToolRegistry
from modules.chat.service import chat_reply
from modules.conversation import service as conv

_REGISTRY = ToolRegistry()


async def _business(dec: RouteDecision, state: dict,
                    ctx: DispatchContext) -> Dict[str, Any]:
    """BUSINESS / COMMAND 路线的唯一实现。"""
    # 命令通道：/规范查 <query> —— 只检索，不做槽位反问
    if dec.command == "spec_search":
        if not dec.intent:
            return {"type": "CLARIFY", "ask": "想查哪条规范？例如：/规范查 居住区绿地率"}
        from modules.agent.tools.spec_search import get_store
        if get_store().size == 0:
            get_store().ingest_dir()
        data = await _REGISTRY.call("spec_search", {"query": dec.intent, "top_k": 5})
        from modules.agent.tools.spec_search import format_hits
        return {"type": "RESULT", "draft": format_hits(data["hits"]),
                "sources": [h["source"] for h in data["hits"]],
                "citations": data["citations"],
                "trace": {"backend": data["backend"],
                          "latency_ms": data["latency_ms"]}}

    facts = dict(dec.kept_slots)  # 会话历史槽位

    if dec.intent:
        facts.setdefault("query", dec.intent)
    result = await run_check(
        query=str(facts.get("query") or dec.intent or ""),
        facts=facts,
        session_id=str(state.get("session_id") or "default"),
        tools=_REGISTRY,
    )
    out = result.to_dict()
    # 执行核确认后的全部槽位回写会话，供下一轮复用
    if out.get("type") in ("RESULT", "REJECTED"):
        merged = dict(state.get("kept_slots") or {})
        for k, v in facts.items():
            if v not in (None, ""):
                merged[k] = v
        # out.slots 只补 merged 里还没有的键，避免清空已确认值
        for k, v in (out.get("slots") or {}).items():
            if v not in (None, "") and k not in merged:
                merged[k] = v
        state["kept_slots"] = merged
    return out


async def _clarify(dec: RouteDecision, text: str, ctx: DispatchContext) -> str:
    """反问生成：规则版取路由预生成的问题；步骤 5 接 LLM 改写更自然的话术。"""
    if dec.clarify_questions:
        return dec.clarify_questions[0]
    return "能再说具体点吗？比如项目类型和用地面积。"


def build_context(llm_client: Any = None, **kwargs) -> DispatchContext:
    return DispatchContext(
        llm_client=llm_client,
        business_handler=_business,
        chat_handler=chat_reply,
        clarify_handler=_clarify,
        **kwargs,
    )


async def handle(session_id: str, text: str, industry: str = "landscape",
                 ctx: Optional[DispatchContext] = None) -> Dict[str, Any]:
    ctx = ctx or build_context()
    state = conv.get_state(session_id)
    state["session_id"] = session_id
    state["history_summary"] = conv.summarize(session_id)

    out = await dispatch(text, session_state=state, industry=industry, ctx=ctx)

    # 统一回写：任何分支（含反问轮）都把本轮已知槽位落进会话态
    merged = dict(state.get("kept_slots") or {})
    # 路由层已把本轮抽取合进 session_state["kept_slots"] 时不需再取 dec；
    # 这里再兜一次：从 out.slots 补，不覆盖已有非空值
    for k, v in (out.get("slots") or {}).items():
        if v not in (None, "") and k not in merged:
            merged[k] = v
    state["kept_slots"] = merged

    # 会话态维护：反问计数 / 成功即清零
    if out.get("type") == "CLARIFY":
        n = conv.bump_clarify(session_id)
        limit = __import__("common.config", fromlist=["get_settings"]).get_settings().app.clarify_max_round
        if n >= limit:
            out = {**out, "type": "CLARIFY_LIMIT",
                   "ask": f"已连续追问 {n} 轮，先按现有信息给你一版，可随时补充："
                          + (out.get("ask") or "")}
    else:
        conv.reset_clarify(session_id)
    conv.save_state(session_id, state)
    info("request_done", session=session_id, type=out.get("type"))
    return out


# ---------------------------------------------------------------- demo


DEMO_CASES = [
    ("你好呀", "landscape"),
    ("/规范查 居住区绿地率最低要求", "landscape"),
    ("苏州某居住区，绿地面积1800㎡，用地面积6000㎡，帮我查合规", "landscape"),
    ("做个景观方案", "landscape"),
    ("综合公园绿化用地占比有没有要求", "landscape"),
]


async def _demo() -> None:
    c = build_context()
    for text, ind in DEMO_CASES:
        r = await handle("demo-session", text, ind, c)
        body = r.get("draft") or r.get("reply") or r.get("ask") or r.get("note", "")
        print("\n" + "=" * 78)
        print(f"输入: {text}   [{ind}]")
        print(f"路由: {r.get('type')}   trace={r.get('trace', {})}")
        print("-" * 78)
        print(str(body)[:1200])


if __name__ == "__main__":
    asyncio.run(_demo())
