#!/usr/bin/env bash
# 真 PG / 真镜像验收脚本（有 docker 与 PG 的机器上跑）
#   bash tools/smoke_pg.sh            # 起 PG + 数据迁移 + 会话归档 + HTTP + 备份恢复
#   bash tools/smoke_pg.sh build      # 额外 build 镜像
set -uo pipefail
cd "$(dirname "$0")/.."
command -v docker >/dev/null 2>&1 || { echo "⚠️ 无 docker，跳过（离线自查请 bash tools/seal_check.sh all / python tools/verify_pg_path.py）"; exit 0; }
C="${1:-}"

export POSTGRES_HOST=127.0.0.1
export POSTGRES_PORT="${POSTGRES_PORT:-5432}"
export POSTGRES_DB="${POSTGRES_DB:-LandscapeAgent}"
export POSTGRES_USER="${POSTGRES_USER:-postgres}"
export POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-postgres}"

echo "== 1) 起 PG =="
docker compose up -d postgres
echo "   等待 healthy..."; sleep 8
docker compose ps

echo "== 2) 数据中台迁移 + 规范同步 + 能力报告 =="
python -m infra.data_center.center migrate
python -m infra.data_center.center sync
python -m infra.data_center.center report | head -40

echo "== 3) 会话热缓存 / 归档 / 重启恢复 / 清理（真实 PG）=="
python - <<'PY'
import time
from infra.data_base.session_store import PgSessionLibrary

sid = "pg-acceptance-session"
s = PgSessionLibrary(ttl_seconds=1, flush_turns=3)
s.reset(sid)
for i in range(1, 6):
    s.save_turn(sid, {"project_type": "居住区", "green_area": str(1800 + i)},
                {"last_text": f"第{i}轮原话", "topic": "绿地率", "history_summary": ""},
                0, turn={"user_text": f"第{i}轮原话",
                         "assistant_text": f"第{i}轮回复",
                         "meta": {"type": "RESULT"}})
turns = s.list_turns(sid, 20)
assert len(turns) == 10, turns
assert s.latest_summary(sid), "摘要未生成"
state = s.get(sid)
assert state["kept_slots"].get("project_type") == "居住区"
s.close()
s2 = PgSessionLibrary(ttl_seconds=1, flush_turns=3)
assert s2.get(sid)["kept_slots"].get("green_area") == "1805"
s2.save_turn(sid, s2.get(sid)["kept_slots"],
             {"last_text": "待归档", "topic": "绿地率", "history_summary": ""}, 0,
             turn={"user_text": "待归档原话", "assistant_text": "待归档回复", "meta": {}})
assert s2.flush(sid)["archived_turns"] == 1
print("   ✅ 会话缓存/归档/重启恢复 OK: turns =", len(s2.list_turns(sid, 20)),
      "summary =", s2.latest_summary(sid)[:60].replace("\n", " "))
s2.reset(sid)
s2.close()
PY

echo "== 4) HTTP 冒烟 =="
( python -m uvicorn serve:app --host 127.0.0.1 --port 8010 >/tmp/uv.log 2>&1 & ) ; sleep 4
curl -fsS localhost:8010/readyz; echo
curl -sS -XPOST localhost:8010/api/chat -H 'Content-Type: application/json' \
  -d '{"query":"居住区绿地面积1800㎡、用地面积6000㎡合规吗","session_id":"pg-http","facts":{"project_type":"居住区","green_area":1800,"total_area":6000}}' \
  | python -c "import sys,json;d=json.load(sys.stdin);print('   type=',d.get('type'),'slots=',d.get('slots'))"
pkill -f "uvicorn serve:app" || true

echo "== 5) 备份恢复（pg_dump → 空库 → 应用可查）=="
RESTORE_DB="${POSTGRES_DB}_restore"
docker compose exec -T postgres pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --no-owner > /tmp/landscape_pg_backup.sql
docker compose exec -T postgres psql -U "$POSTGRES_USER" -d postgres -v ON_ERROR_STOP=1 \
  -c "DROP DATABASE IF EXISTS \"${RESTORE_DB}\";" \
  -c "CREATE DATABASE \"${RESTORE_DB}\";"
docker compose exec -T postgres psql -U "$POSTGRES_USER" -d "$RESTORE_DB" -v ON_ERROR_STOP=1 -f - \
  < /tmp/landscape_pg_backup.sql > /tmp/landscape_pg_restore.log
docker compose exec -T postgres psql -U "$POSTGRES_USER" -d "$RESTORE_DB" -Atc \
  "SELECT 'chunks=' || count(*) FROM dc_knowledge.spec_chunks; SELECT 'business=' || count(*) FROM dc_business.business_catalogs; SELECT 'sessions=' || count(*) FROM dc_sessions.sessions;"
POSTGRES_DB="$RESTORE_DB" python -m infra.data_center.center report | head -12
docker compose exec -T postgres psql -U "$POSTGRES_USER" -d postgres -v ON_ERROR_STOP=1 \
  -c "DROP DATABASE \"${RESTORE_DB}\";" >/dev/null
echo "   ✅ 备份恢复 OK"

if [ "$C" = "build" ]; then
  echo "== 6) build 镜像 =="
  docker build -t landscape-agent:test . && echo "   ✅ 镜像构建成功"
  docker run --rm -p 8000:8000 --env-file .env landscape-agent:test &
  sleep 6; curl -s localhost:8000/healthz; echo
fi
echo "== 完成 =="
