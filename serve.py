"""服务启动入口（uvicorn serve:app）。

本文件只做一件事：把 api/app.py 装配好的 FastAPI 实例暴露给 uvicorn。
不写任何业务逻辑——业务全在 modules/agent（第六步闭环），这里只是进程外壳。

本地起服务（推荐，开发带热重载）：
    uvicorn serve:app --host 0.0.0.0 --port 8000 --reload

本地起服务（单进程，行为与生产一致）：
    python serve.py

容器/生产（reload 必须关）：
    docker build -t landscape-agent . && docker run -p 8000:8000 landscape-agent

关于 reload 的三条硬约束（踩过的坑，别改回去）：
1. uvicorn.run 第一个参数传字符串 "serve:app" 时，uvicorn 会重新 import
   本模块，模块级的 app = create_app() 会执行两次 → startup 日志打两遍、
   依赖容器与限流滑窗各持一份。开发期可接受，生产必须 reload=False。
2. reload=True 时 uvicorn 忽略 port 以外的部分配置，且 StatReload 会多起
   一个 reloader 父进程，Ctrl+C 会看到两遍 shutdown 日志，属正常现象。
3. 容器里一律 reload=False：Dockerfile 的 CMD 直接调 uvicorn，不走本文件。

⚠️ 与会话持久化的关系（已加固，但调试期仍建议关闭 reload）：
    session_store 已改为「分文件 + 原子写 + mtime 感知」，跨进程改动可见、
    不会写出半截文件、写冲突面降到单会话。残留限制：同一 session_id 被两
    个进程同时写仍是 last-write-wins，reload 恰好卡在两次写之间可能丢一轮
    更新。步骤 6 换 PG checkpointer 后彻底解决；在此之前调试槽位/facts 相
    关问题请用 APP_RELOAD=0。
"""
from __future__ import annotations

import os

import uvicorn

from api.app import create_app

app = create_app()


if __name__ == "__main__":
    # 只在这里读配置，不在模块级读——避免被 import 时重复触发
    from common.config import get_settings

    cfg = get_settings().app
    # env=dev 才开 reload；生产/容器强制关闭
    enable_reload = cfg.env == "dev" and os.getenv("APP_RELOAD", "1") == "1"

    uvicorn.run(
        "serve:app" if enable_reload else app,
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=int(os.getenv("APP_PORT", "8000")),
        reload=enable_reload,
        log_level=cfg.log_level.lower(),
    )
