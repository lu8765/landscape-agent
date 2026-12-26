-- 检测中台 PostgreSQL 权限模板（复用现有 LandscapeAgent 库，新建 detection schema）
-- 默认情况下应用使用库 owner（POSTGRES_USER）连接，ensure_schema 自动建表，无需执行本文件。
-- 仅当应用使用独立低权限角色（例如 landscape_app）时，由 DBA 在初始化后执行一次：
--   1) 把下面的 landscape_app 替换为实际应用角色；
--   2) 先应用启动一次（或执行 psql -f 本文件后让应用 ensure_schema 建表）；
--   3) 本脚本不改动 dc_knowledge / dc_business / dc_skills / dc_sessions 四个 schema。

CREATE SCHEMA IF NOT EXISTS detection;

-- 允许应用读写 detection schema（表由 PgAuditSink.ensure_schema 幂等创建）
GRANT USAGE ON SCHEMA detection TO landscape_app;
GRANT CREATE ON SCHEMA detection TO landscape_app;

-- 若表已存在，补齐现有对象的权限（未建表时下列语句为空操作）
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA detection TO landscape_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA detection TO landscape_app;

-- 之后新建的表/序列也自动授权
ALTER DEFAULT PRIVILEGES IN SCHEMA detection
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO landscape_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA detection
    GRANT USAGE, SELECT ON SEQUENCES TO landscape_app;

-- 迁移登记表允许插入版本号（若应用角色不是 public.schema_migrations 的 owner）
GRANT INSERT, SELECT ON TABLE public.schema_migrations TO landscape_app;

-- 备份恢复：整库备份即可覆盖 detection（与四库同库）
--   pg_dump -Fc -d LandscapeAgent -f LandscapeAgent_$(date +%F).dump
-- 恢复后校验：
--   psql -d LandscapeAgent -c "SELECT version FROM public.schema_migrations ORDER BY version;"
--   psql -d LandscapeAgent -c "SELECT count(*) FROM detection.detection_runs;"