"""CLI 入口（薄壳）：装配与请求处理统一复用 modules.chat.main。

架构对齐：CLI 与 API（api/routes/chat.py）共用同一条链路
    输入 → core.router 意图路由 → 执行核（工具调用池）→ 数据中台 / 检测中台 → 输出
这里只负责「进程级依赖装配 + 终端交互」，不含任何业务逻辑；
历史上本文件曾与 modules/chat/main.py 各存一份 handle/load_slots/commit_slots
（约 260 行逐行重复，且两处行为已出现分叉），现已收敛为唯一实现。
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from common.logger import info
from infra.llm.client import build_llm
from modules.agent.tools import ToolRegistry
from modules.chat.main import build_context, handle          # noqa: F401  (re-export)
from modules.conversation import service as conv

_REGISTRY = ToolRegistry()


def _ctx():
    return build_context(llm_client=build_llm())


async def ask(session_id: str, text: str,
              industry: str = "landscape") -> Dict[str, Any]:
    """单次问答（供脚本/评测调用）。"""
    return await handle(session_id, text, industry, _ctx())


DEMO_CASES = [
    ("你好呀", "landscape"),
    ("/规范查 居住区绿地率最低要求", "landscape"),
    ("苏州某居住区，绿地面积1800㎡，用地面积6000㎡，帮我查合规", "landscape"),
    ("那绿地面积改成 2200㎡ 呢", "landscape"),
    ("综合公园绿化用地占比有没有要求", "landscape"),
    ("做个景观方案", "landscape"),
]


async def _demo() -> None:
    c = _ctx()
    for text, ind in DEMO_CASES:
        r = await handle("demo-session", text, ind, c)
        body = r.get("draft") or r.get("reply") or r.get("ask") or r.get("note", "")
        print("\n" + "=" * 78)
        print(f"输入: {text}   [{ind}]")
        print(f"路由: {r.get('type')}   trace={r.get('trace', {})}")
        print("-" * 78)
        print(str(body)[:900])


if __name__ == "__main__":
    asyncio.run(_demo())
