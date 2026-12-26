-- PG 首启自动执行（仅数据目录为空时跑一次；挂载在 /docker-entrypoint-initdb.d）
-- checkpointer 表由应用侧 PostgresCheckpointer.setup() 幂等创建，这里只负责扩展。
-- 扩展装不上时应用启动会明确报错 / readyz 503，不静默降级本地。
-- 业务/技能/会话/知识四个 schema 由应用各 store 的 ensure_schema 幂等创建。

-- pgvector：POSTGRES_VECTOR_BACKEND=pgvector 时需要
CREATE EXTENSION IF NOT EXISTS vector;

-- 三元组索引：条文关键词检索加速
CREATE EXTENSION IF NOT EXISTS pg_trgm;
