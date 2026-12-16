# 生产镜像：docker build -t landscape-agent .
# 运行：docker run -p 8000:8000 --env-file .env landscape-agent
#
# 设计要点（改之前先读）
#   1. 多阶段：builder 装编译型依赖（psycopg / pgvector 需要 pg 头文件），
#      runtime 只带运行产物，镜像体积显著小于单阶段。
#   2. 非 root 运行：appuser(10001)，只读根文件系统也能跑，
#      需要落盘的目录（data/）单独给写权限。
#   3. reload 必须关闭：容器内一律 APP_RELOAD=0。
#      session_store 是进程内缓存 + 文件落盘，reload 会多起 reloader 父进程，
#      两进程各持一份 _STORE，写全量时会互相覆盖。
#   4. 会话持久化：默认 session_backend=memory（文件落盘到 data/sessions）。
#      多副本部署必须切 postgres，否则副本间会话不共享。
#   5. 不内置规范条文之外的东西：data/specs 下的 TXT 会随镜像进库，
#      换条文改 data/specs/*.txt 后重建镜像即可。

# ---------------------------------------------------------------- builder
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# psycopg[binary] 有 wheel 时无需编译；保留 pg 头文件以便源码兜底编译
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv && . /opt/venv/bin/activate \
    && pip install --upgrade pip \
    && pip install -r requirements.txt

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="landscape-agent" \
      org.opencontainers.image.description="景观规范合规检查 Agent（步骤7 服务化）"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH=/opt/venv/bin:$PATH \
    APP_RELOAD=0 \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    TZ=Asia/Shanghai

# 运行时只需 libpq（psycopg）+ curl（健康检查）
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r appuser -g 10001 \
    && useradd -r -u 10001 -g appuser -d /app -s /sbin/nologin appuser

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# 先拷依赖描述与配置，再拷源码，利于分层缓存
COPY requirements.txt pytest.ini .env.example ./
COPY common/ ./common/
COPY core/ ./core/
COPY infra/ ./infra/
COPY modules/ ./modules/
COPY api/ ./api/
COPY data/ ./data/
COPY tests/ ./tests/
COPY main.py serve.py check.py ./

# 会话文件与向量库落盘目录：非 root 用户需可写
RUN mkdir -p /app/data/sessions /app/data/pg \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# 健康检查走 /healthz（不鉴权、不查库、不计入限流）
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${APP_PORT}/healthz" || exit 1

# 容器里不走 serve.py 的 __main__（那里会读 reload 配置），直接起 uvicorn
CMD ["uvicorn", "serve:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--no-access-log"]
