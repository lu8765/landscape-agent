"""PG / Docker 路径的离线自检（沙盒无 PG、无 docker 时也能跑）。

做的三件事：
  1. 用假驱动驱动 PostgresCheckpointer，覆盖 ready / 异常降级 / lg 属性三条分支
  2. 校验 deploy/pg/init SQL 的括号配平与关键对象
  3. 对 Dockerfile 做指令级 lint（USER/HEALTHCHECK/CMD/reload）
不连真库、不建镜像；真库验证请用 tools/smoke_pg.sh。
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAIL: list[str] = []


def ok(name: str, cond: bool, extra: str = "") -> None:
    print(("  OK   " if cond else "  FAIL ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        FAIL.append(name)


def install_fake_langgraph_raise() -> None:
    mod = types.ModuleType("langgraph.checkpoint.postgres")

    class _Boom:
        @staticmethod
        def from_conn_string(_dsn):
            raise RuntimeError("fake: connection refused")

    mod.PostgresSaver = _Boom
    lg = types.ModuleType("langgraph.checkpoint")
    lg.postgres = mod
    top = types.ModuleType("langgraph")
    top.checkpoint = lg
    sys.modules["langgraph"] = top
    sys.modules["langgraph.checkpoint"] = lg
    sys.modules["langgraph.checkpoint.postgres"] = mod


def install_fake_langgraph_ok() -> None:
    calls: dict[str, int] = {"setup": 0}

    class _Saver:
        def setup(self):
            calls["setup"] += 1

    mod = types.ModuleType("langgraph.checkpoint.postgres")

    class _Factory:
        @staticmethod
        def from_conn_string(dsn):
            assert "postgresql" in dsn, "DSN 未透传"
            return _Saver()

    mod.PostgresSaver = _Factory
    lg = types.ModuleType("langgraph.checkpoint")
    lg.postgres = mod
    top = types.ModuleType("langgraph")
    top.checkpoint = lg
    sys.modules.update({"langgraph": top, "langgraph.checkpoint": lg,
                        "langgraph.checkpoint.postgres": mod})
    return calls


def t_checkpointer() -> None:
    print("\n[1] PostgresCheckpointer 分支")
    from modules.conversation.checkpointer import PostgresCheckpointer, MemoryCheckpointer

    calls = install_fake_langgraph_ok()
    c = PostgresCheckpointer("postgresql://u:p@localhost:5432/landscape")
    c.setup()
    ok("setup 建表被调用", calls["setup"] == 1)
    ok("backend=postgres", c.backend == "postgres", c.backend)
    ok("lg 非 None", c.lg is not None)
    try:
        c.put("k", "v"); c.get("k"); c.clear(); r = True
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        r = False
    ok("put/get/clear 不抛异常", r)

    install_fake_langgraph_raise()
    c2 = PostgresCheckpointer("postgresql://bad:5432/x")
    c2.setup()                                    # 必须吞异常、不崩
    ok("连接失败降级不抛异常", True)
    ok("backend 降级标记", c2.backend.startswith("memory"), c2.backend)
    ok("lg 为 None（不启用持久化）", c2.lg is None)

    m = MemoryCheckpointer()
    m.setup(); m.put("a", 1)
    ok("Memory 往返", m.get("a") == 1 and m.backend == "memory")


def t_sql() -> None:
    print("\n[2] deploy/pg/init SQL")
    p = ROOT / "deploy" / "pg" / "init" / "01_extensions.sql"
    ok("文件存在", p.exists())
    if not p.exists():
        return
    s = p.read_text(encoding="utf-8")
    ok("括号配平", s.count("(") == s.count(")"), f"{s.count('(')}/{s.count(')')}")
    ok("含 pgvector 扩展", "vector" in s)
    ok("失败不阻断(IF NOT EXISTS/EXCEPTION)",
       "IF NOT EXISTS" in s or "EXCEPTION" in s)


def t_dockerfile() -> None:
    print("\n[3] Dockerfile / compose 指令级 lint")
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    lines = [l.strip() for l in df.splitlines() if l.strip() and not l.strip().startswith("#")]
    ok("多阶段构建", df.count("FROM ") >= 2)
    ok("非 root USER", any(l.startswith("USER ") and "root" not in l for l in lines))
    ok("HEALTHCHECK 存在", any(l.startswith("HEALTHCHECK") for l in lines))
    ok("CMD 存在", any(l.startswith("CMD") for l in lines))
    cmd = " ".join(l for l in lines if l.startswith("CMD"))
    ok("CMD 为单进程非 reload", "uvicorn" in cmd and "serve:app" in cmd and "--reload" not in cmd, cmd[:70])
    compose_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    ok("compose 未开 --reload", "--reload" not in compose_text.lower())
    ok("无明文密钥", not any(k in df for k in ("SECRET_KEY=", "PASSWORD=")))
    # 只用标准库做存在性与服务段检查；不引入 PyYAML 新依赖
    for f in ("docker-compose.yml", "docker-compose.override.yml"):
        p = ROOT / f
        text = ""
        if p.exists():
            try:
                text = p.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                text = ""
        ok(f"{f} 存在且含 services 段", "services:" in text)


if __name__ == "__main__":
    t_checkpointer()
    t_sql()
    t_dockerfile()
    print("\n" + ("全部通过" if not FAIL else f"失败 {len(FAIL)} 项: {FAIL}"))
    sys.exit(1 if FAIL else 0)
