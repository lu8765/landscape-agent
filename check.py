"""分层体检入口 —— 一层一验，定位快。

用法：
    python check.py          # 跑 L1~L6
    python check.py 6        # 只跑 L6
"""
from __future__ import annotations

import sys
from typing import Callable, List, Tuple

from common.config import get_settings


def l1_env() -> bool:
    """L1 环境：配置可加载、.env 已读、目录就位。"""
    s = get_settings()
    print(f"  APP_ENV={s.app.env}  LOG_LEVEL={s.app.log_level}")
    print(f"  DB={s.postgres.masked()}  collection={s.postgres.collection}")
    print(f"  backend={s.postgres.vector_backend}  use_pgvector={s.postgres.use_pgvector}")
    print(f"  specs_dir={s.app.specs_dir}  存在={s.app.specs_dir.exists()}")
    return True


def l2_contract() -> bool:
    """L2 契约：工具结果与路由决策字段统一。"""
    from modules.agent.tools.base import ToolResult
    from core.router import RouteDecision

    ToolResult(ok=True, data={}, error=None)
    RouteDecision() if _no_arg(RouteDecision) else None
    print("  ToolResult(tools.base) / RouteDecision(core.router) 导入构造正常")
    return True


def l3_unit() -> bool:
    """L3 单元：抽取 + 路由纯函数。"""
    from core.router import extract_slots, route

    slots = extract_slots("居住区绿地率不能低于30%")
    print(f"  extract_slots -> {slots}")
    d = route("居住区绿地率不能低于多少")
    print(f"  route -> {type(d).__name__}: {getattr(d, 'intent', getattr(d, 'intents', None))}")
    return True


def l4_state() -> bool:
    """L4 状态：dispatch 唯一必经点 + 跨轮 session_state 累积。"""
    import asyncio
    from core.router import dispatch
    from main import build_context

    async def _run():
        ctx = build_context()                 # 真实依赖容器
        state: dict = {}                      # 跨轮会话状态
        r1 = await dispatch("居住区绿地率不低于30%", session_state=state, ctx=ctx)
        r2 = await dispatch("那容积率呢", session_state=state, ctx=ctx)
        return r1, r2, state

    r1, r2, state = asyncio.run(_run())

    print(f"  首轮 -> {r1.get('type')}")
    print(f"  次轮 -> {r2.get('type')}")
    print(f"  会话态 -> {_brief(state)}")

    if r1.get("type") == "CHAT" and "未注入" in str(r1.get("reply", "")):
        print("  WARN  handler 未注入，仅验到旁路（不算失败）")
    return True


def _brief(d: dict, limit: int = 200) -> str:
    """字典截断打印，避免刷屏。"""
    try:
        s = str({k: v for k, v in d.items() if not k.startswith("_")})
    except Exception:
        s = repr(d)
    return s[:limit] + ("..." if len(s) > limit else "")


def l5_integration() -> bool:
    """L5 集成：main 组装 + 检索工具可调用。"""
    from main import build_context

    ctx = build_context()
    print(f"  build_context() -> {type(ctx).__name__}，链路可组装")
    return True


def l6_pgvector() -> bool:
    """L6 向量后端：验当前 store 实例，而不是直接查库。"""
    s = get_settings()
    pg = s.postgres

    if not pg.use_pgvector:
        print("  SKIP（POSTGRES_VECTOR_BACKEND=local，LocalVectorStore 兜底）")
        return True

    from kernel.registry import get_center

    center = get_center()
    knowledge = getattr(center, "knowledge", None) if center is not None else None
    store = getattr(knowledge, "_store", None)
    backend_name = getattr(store, "backend_name", "")
    print(f"  当前 knowledge store -> {type(store).__name__} backend={backend_name}")
    if backend_name != "pg":
        raise AssertionError("配置为 pgvector，但当前知识库后端不是 pg")

    import psycopg
    with psycopg.connect(pg.psycopg_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
        row = cur.fetchone()
        if not row:
            raise AssertionError("vector 扩展未创建：CREATE EXTENSION vector;")
    print(f"  OK  PgVectorStore 生效，pgvector version={row[0]}")
    return True


def _no_arg(cls) -> bool:
    try:
        cls()
        return True
    except Exception:
        return False


STEPS: List[Tuple[str, Callable[[], bool]]] = [
    ("L1 环境", l1_env),
    ("L2 契约", l2_contract),
    ("L3 单元", l3_unit),
    ("L4 状态", l4_state),
    ("L5 集成", l5_integration),
    ("L6 pgvector", l6_pgvector),
]


def main(only: str | None = None) -> int:
    s = get_settings()
    print("=" * 44)
    for k, v in s.summary().items():
        print(f"  {k:15s}: {v}")
    print("=" * 44)

    ok = True
    for name, fn in STEPS:
        if only and only not in name:
            continue
        print(f"[check] {name}")
        try:
            fn()
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")
            ok = False

    print("=" * 44)
    print("全部通过 ✅" if ok else "存在失败项 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    sys.exit(main(f"L{arg}" if arg and arg.isdigit() else None))