# 文件组织与发布说明

## 目录约定

    landscape-agent/
    ├── README.md                  # 项目门面：是什么、怎么跑、链接到文档
    ├── docs/
    │   ├── BUILD_JOURNEY.md       # 搭建历程：决策 + 踩坑（面试重点）
    │   ├── architecture.png       # 架构图（英文名，避免 URL 编码问题）
    │   └── RELEASE_NOTES.md       # 本文件
    ├── kernel/                    # 契约层：Port 接口 + 注册表 + 总线
    ├── infra/                     # 适配层：PG / 向量库 / 检测 / LLM
    ├── modules/                   # 执行层：路由、闭环、模板
    ├── api/                       # 接口层
    ├── common/                    # 配置与共享类型
    ├── core/                      # 路由与执行核内部实现
    ├── data/                      # 策略、初始化数据与规范源文件
    └── tools/                     # 离线自检与 PG 验收脚本

## 文件放置原则

1. README 必须在根目录 —— GitHub 只在根目录自动渲染。
2. 补充文档统一进 `docs/` —— 根目录只留门面文件，避免杂乱。
3. 图片资源与引用它的 md 同目录 —— 相对路径短，不易断。
4. 资源文件名用英文 + 小写 + 连字符；规范 PDF 保留原名，源文件放 `data/specs/`，原始件放 `data/specs/originals/`。
5. 架构目录与 `.py` 文件不擅自增删；确需调整（如清理空壳占位）单独说明并保留备份。

## 本轮变更摘要（相对上传版）

### 1. LLM 与配置
- `common/config.py`：`LLMSettings` 改为 `BaseSettings` + `SettingsConfigDict(env_prefix="LLM_", extra="ignore")`，保留字段别名。
- `infra/llm/client.py`：保留上传版 ModelPool / 角色模型 / NullLLM 降级逻辑，不在本轮覆盖。
- `tests/test_llm_draft.py`：测试桩 `Cfg` 补 `timeout=30.0`；新增 `LLM_*` 环境变量进入配置的回归测试。
- `.env.example`：`VECTOR_BACKEND` 改为 `POSTGRES_VECTOR_BACKEND`。
- `tools/arch_check.py`：导入 infra 前固定离线配置，不读取真实 embedding key、不发 rerank 请求。

### 2. 数据中台
- `infra/data_center/center.py`：
  - `KnowledgeLibrary.embedding_health()`：真实 embedding 最小探针，60 秒 TTL 缓存，hash 模式返回 `skipped`；
  - `sync()` 捕获 `_DB_ERRORS`，返回 `errors=1` 与 `message`；
  - `DataCenter.embedding_health()` 转发探针，`data_health()` 合并 embedding 问题。
- `infra/ports/data_port.py`：`KnowledgePort` 与 `DataCenterPort` 增加 `embedding_health()` 声明。
- `api/app.py`：`/readyz` 返回 `embedding` 状态；异常时 `status=degraded` 且 `degraded_reasons` 写明原因（保持 HTTP 200）；数据中台 overall 为 `degraded` 时同样显示 `degraded`。
- 清理旧数据：`data/sessions/`、`data/sessions.json`、`data/sessions.json.migrated`、`data/vector_store.json`、重复的 `data/specs/GB_55014-2021_园林绿化工程项目规范.txt`、空目录 `data/specs_legacy/`。

### 3. 检测中台
- `data/policies/landscape.json`：新增顶层 `derivations`，声明三组派生指标（`green_rate / planting_ratio / building_ratio`）。
- `infra/inspector/rules.py`：新增 `Derivation` 数据类与通用解析/校验；移除 `metric_value` 中三组硬编码派生。
- `infra/inspector/validator.py`：`validate_output` 参数名统一为 `hits`，与 `InspectorPort` 契约一致。
- `kernel/bus.py`：检测中台未装配或抛异常时，`check()` 返回 `SYS-CHECK` 失败结果，`validate()` 返回 `SYS-OUTPUT` 失败结果，业务路线 fail-closed；闲聊路线不受影响。

### 4. 清理与文档工具
- 删除空壳文件（已备份）：`infra/observability/{__init__,hooks,metrics,tracer}.py`、`modules/agent/decomposer.py`；空目录 `infra/observability/` 可手动删除。
- `tools/verify_pg_path.py`、`tools/seal_check.sh`：去掉 PyYAML 依赖与已删除旧规范文本检查；修正检验逻辑，离线自检全通过。
- `README.md`、`docs/BUILD_JOURNEY.md`、`docs/RELEASE_NOTES.md`：更新到当前真实状态（Python 3.13、PG 四 schema、181 passed / 1 skipped、arch 15-15）。

## 本地执行清理（按顺序）

1. 先备份本机待删文件（本轮已提供 `landscape-agent-清理项备份.zip`，也可自行复制）。
2. 关闭 PyCharm / 运行中的服务，删除旧运行数据与空壳文件：
   - `data/sessions/`
   - `data/sessions.json`
   - `data/sessions.json.migrated`
   - `data/vector_store.json`
   - `data/specs/GB_55014-2021_园林绿化工程项目规范.txt`
   - `data/specs_legacy/`
   - `infra/observability/*.py`（若目录为空可一并删除）
   - `modules/agent/decomposer.py`
3. 清理缓存：删除项目下所有 `__pycache__/`、`.pytest_cache/`；PyCharm 执行 File → Invalidate Caches / Restart。
4. 覆盖本轮修复包中的文件（不要覆盖本机 `.env`、`.venv`、`.git`，不要删除 `data/specs/` 下 PDF 与 `originals/`）。
5. 修改本机 `.env`：`VECTOR_BACKEND` → `POSTGRES_VECTOR_BACKEND`；按需补 `DETECTION_AUDIT_*`、`LANGSMITH_*`（默认关闭）。不要把 `.env` 提交到 Git 或打包分享。
6. 执行验收（见下）。

## 发布前检查清单

- [ ] `git ls-files` 不含 `.idea` / `.iml` / `__pycache__` / `.env` / `*.zip` / `.venv`
- [ ] `git log --all --full-history -- .env` 无输出
- [ ] `pytest tests -q` → 181 passed, 1 skipped
- [ ] `python tools/arch_check.py` → 15/15
- [ ] `python tools/verify_pg_path.py` → 全部通过
- [ ] `python -m infra.data_center.center report` / `check`（真实 PG）
- [ ] `bash tools/smoke_pg.sh`（本机有 Docker / PG 时）
- [ ] README 中的相对链接指向正确

## 版本

- 当前维护版：三中台分层 + PostgreSQL 数据中台 + 检测 fail-closed；183 passed, 1 skipped / arch 15/15
- 历史基线 v1.0.0 的 89 passed / arch 12/12 已过时，不再作为验收口径

## v1.1.0 — 数据中台真实 PostgreSQL 验收与知识库正文修复

- 知识库切片只保留规范正文，用词说明和条文说明不入库；同一文档同条号去重
- 能力探针改用真实库正文条，不再依赖样例条号 2.2.3
- `rebuild --yes`：10 个规范来源、1137 条正文切片、errors=0，`report` 为 `ready`
- 真实 `/api/chat`：引用、原文命中、来源数量一致，violations=0
- 优雅重启后会话与槽位可恢复：1 个会话、2 轮对话（4 条原话）、2 条摘要
- 本机 PostgreSQL 18.6 备份恢复演练通过：`pg_dump` → 恢复库，关键表计数一致且恢复库 `report` 为 `ready`
- 验收基线：`183 passed, 1 skipped`；`arch_check` 15/15；`verify_pg_path`（离线自检）全部通过
