-- PG 首启自动执行（仅数据目录为空时跑一次；挂载在 /docker-entrypoint-initdb.d）
-- checkpointer 表由应用侧 PostgresCheckpointer.setup() 幂等创建，这里只负责扩展。
-- 扩展装不上不阻断启动：向量后端会降级 local，会话仍可用 PG。

-- pgvector：VECTOR_BACKEND=pgvector 时需要
CREATE EXTENSION IF NOT EXISTS vector;

-- 三元组索引：条文关键词检索加速
CREATE EXTENSION IF NOT EXISTS pg_trgm;
