#!/usr/bin/env bash
# ============================================================
# 本地“盖章”一键脚本：PG 路径 + Docker 镜像 + 条文库口径
# 沙盒无 docker / PG，这三项只能在有 Docker 的本机跑一次。
#   bash tools/seal_check.sh           # 预检 + PG 冒烟
#   bash tools/seal_check.sh build     # 额外 build 镜像
#   bash tools/seal_check.sh all       # build + 起 compose + 冒烟 + 清理
# ============================================================
set -uo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-}"
FAIL=0
ok(){ echo "  ✅ $1"; }
ng(){ echo "  ❌ $1"; FAIL=1; }

echo "== 0) 预检 =="
command -v docker >/dev/null && ok "docker 存在: $(docker --version|head -1)" || ng "docker 不存在，先装 Docker Desktop"
docker compose version >/dev/null 2>&1 && ok "compose 可用" || ng "docker compose 不可用"
python -c "import psycopg" 2>/dev/null && ok "psycopg 已装（数据中台 PG 路径可用）" || ng "psycopg 未装（数据中台 PG 路径不可用）"
[ -f data/policies/landscape.json ] && ok "检测策略数据存在" || ng "检测策略数据缺失"
grep -rq "50420" --include=*.py infra modules core common api && ng "仍有 py 引用旧标准号（DEPRECATED/注释除外需人工确认）" || ok "代码无旧标准号残留"

echo "== 1) 配置与离线自检 =="
python tools/verify_pg_path.py || ng "离线 PG 路径自检失败"
docker build --check . 2>&1 | tail -3 || true

if [ "$MODE" = "build" ] || [ "$MODE" = "all" ]; then
  echo "== 2) 镜像 build =="
  docker build -t landscape-agent:seal . && ok "镜像 build 成功" || { ng "镜像 build 失败"; FAIL=1; }
fi

if [ "$MODE" = "all" ]; then
  echo "== 3) 起 compose =="
  POSTGRES_SESSION_BACKEND=postgres docker compose up -d
  sleep 10; docker compose ps
  echo "== 4) 容器内健康 =="
  for i in 1 2 3 4 5; do curl -sf localhost:${APP_PORT:-8000}/readyz && break; sleep 3; done; echo
  echo "== 5) 多轮会话（PG 跨轮）=="
  S=seal-$RANDOM
  curl -s -XPOST localhost:${APP_PORT:-8000}/api/chat -H 'Content-Type: application/json' \
    -d "{\"query\":\"绿地面积1800㎡\",\"session_id\":\"$S\",\"facts\":{\"project_type\":\"居住区\"}}" | head -c 400; echo
  curl -s -XPOST localhost:${APP_PORT:-8000}/api/chat -H 'Content-Type: application/json' \
    -d "{\"query\":\"用地面积6000㎡ 合规吗\",\"session_id\":\"$S\"}" | head -c 600; echo
  echo "== 6) 直接查 PG 会话表 =="
  docker compose exec -T postgres psql -U "${POSTGRES_USER:-postgres}" -d "${POSTGRES_DB:-LandscapeAgent}" \
    -c "select table_name from information_schema.tables where table_schema='public';" || ng "psql 查询失败"
  echo "== 7) 清理 =="
  docker compose down -v && ok "已停止并删除卷" || true
fi

if [ "$MODE" != "all" ]; then
  echo "== PG 路径冒烟（复用 smoke_pg.sh）=="
  bash tools/smoke_pg.sh || ng "smoke_pg 失败"
fi
echo "=============================="
[ "$FAIL" = 0 ] && echo "盖章通过 ✅" || echo "存在失败项 ❌（见上）"
exit $FAIL
