#!/usr/bin/env bash
# 真 PG / 真镜像验证脚本（在有 docker 与 PG 的机器上跑，沙盒跑不了）
#   bash tools/smoke_pg.sh            # 起 PG + 跑 PG 路径冒烟
#   bash tools/smoke_pg.sh build      # 额外 build 镜像
set -uo pipefail
cd "$(dirname "$0")/.."
command -v docker >/dev/null 2>&1 || { echo "⚠️ 无 docker，跳过（本地盖章请 bash tools/seal_check.sh all）"; exit 0; }
C="${1:-}"
echo "== 1) 起 PG =="
docker compose up -d postgres
echo "   等待 healthy..."; sleep 8
docker compose ps
echo "== 2) PG 路径冒烟（SESSION_BACKEND=postgres）=="
export SESSION_BACKEND=postgres
export PG_DSN="${PG_DSN:-postgresql://landscape:landscape@127.0.0.1:5432/landscape}"
python - <<'PY'
import asyncio, sys
sys.path.insert(0, ".")
from modules.conversation.checkpointer import get_checkpointer
from modules.conversation import service as conv
cp = get_checkpointer()
cp.setup()
print("   checkpointer backend =", cp.backend)
sid = "pg-smoke"
conv.merge_facts(sid, {"project_type": "居住区"})
st = conv.get_state(sid)
print("   kept_slots =", st.get("kept_slots"))
conv.merge_facts(sid, {"green_area": 1800, "total_area": 6000})
st = conv.get_state(sid)
ks = st.get("kept_slots") or {}
assert ks.get("green_area") == "1800" and ks.get("total_area") == "6000", ks
print("   ✅ PG 会话跨轮读写 OK:", ks)
PY
echo "== 3) HTTP 冒烟 =="
( python -m uvicorn serve:app --host 127.0.0.1 --port 8010 >/tmp/uv.log 2>&1 & ) ; sleep 4
curl -s localhost:8010/readyz; echo
curl -s -XPOST localhost:8010/api/chat -H 'Content-Type: application/json' \
  -d '{"query":"绿地率1800/6000合规吗","session_id":"pg-http","facts":{"project_type":"居住区"}}' \
  | python -c "import sys,json;d=json.load(sys.stdin);print('   type=',d.get('type'),'slots=',d.get('slots'))"
pkill -f "uvicorn serve:app" || true
if [ "$C" = "build" ]; then
  echo "== 4) build 镜像 =="
  docker build -t landscape-agent:test . && echo "   ✅ 镜像构建成功"
  docker run --rm -p 8000:8000 --env-file .env landscape-agent:test &
  sleep 6; curl -s localhost:8000/healthz; echo
fi
echo "== 完成 =="
