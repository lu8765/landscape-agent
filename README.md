# 景观合规助手 (landscape-agent)

![tests](https://img.shields.io/badge/tests-183%20passed%2C%201%20skipped-brightgreen)
![arch-check](https://img.shields.io/badge/arch--check-15%2F15-brightgreen)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-blue)
![License](https://img.shields.io/badge/license-MIT-green)

面向景观设计合规审查的 Agent 应用：执行层负责路由与 LangGraph 闭环编排，数据层把知识库 / 业务库 / 技能库 / 会话库封装到 PostgreSQL 并通过 DataCenter 唯一入口访问，检测层负责输入规则校验、输出溯源体检与审计。

整体以 **L3 为底线、向 L4 靠拢**：稳定契约与门禁，节点和能力可替换。

## 架构

![架构图](docs/architecture.png)



依赖方向：`modules → kernel ← infra`，`api` 调用 kernel，`kernel` 不依赖业务层与外部驱动。

| 层 | 职责 | 关键实现 |
|---|---|---|
| 执行层 | 路由分流（聊天 / 业务 / 反问）、查询理解、LangGraph 闭环（compute → retrieve → check → opinion） | `modules/`、`core/`、`kernel/` |
| 数据层 | 单 PostgreSQL + 四 schema（`dc_knowledge` / `dc_business` / `dc_skills` / `dc_sessions`）、DataCenter 唯一入口、知识库同步/重建门禁、能力报告 | `infra/data_center/`、`infra/data_base/`、`infra/ports/data_port.py` |
| 检测中台 | 独立可插拔的 `InspectorPort` 实现：策略包加载、实例级钩子、输入校验、输出溯源、审计与 `SYS-*` fail-closed | `infra/inspector/`、`infra/ports/inspector_port.py`、`kernel/bus.py` |

## 三中台与可插拔设计

- **执行层**：路由分流、查询理解、LangGraph 闭环；模型和工具统一走调用池与能力目录，不直接绑定具体实现。
- **数据中台**：知识库、业务库、技能库、会话库封装为整体，通过 `DataCenter` 统一暴露；数据读写在 PostgreSQL 的 `dc_knowledge / dc_business / dc_skills / dc_sessions` 四个 schema 中完成。
- **检测中台**：不是执行层内部的校验函数，而是独立的 `InspectorPort` 实现，内部包含策略加载、规则校验、钩子总线、审计和输出体检。

检测中台的可插拔方式：

1. **契约独立**：执行核只通过 `kernel/bus.py` 调用检测中台，不直接依赖 `infra/inspector` 的具体实现。
2. **注册表装配**：检测中台以 `inspector` 名称注册到 `kernel/registry.py`，默认实现由 `infra/facade.py` 懒加载；测试或运行期可通过 `set_inspector`、`register_factory("inspector", ...)` 注入其他实现。
3. **内部自包含**：`infra/inspector/` 不反向依赖 `common / kernel / modules`，策略规则和派生指标放在 `data/policies/landscape.json`，新增规则优先改数据而不改流程。
4. **钩子隔离**：钩子挂在每个检测中台实例自己的 `HookBus` 上，更换检测中台实例时按实例重新安装，不会串台。
5. **故障策略**：检测中台异常时业务路线 fail-closed，返回 `SYS-*` 拒绝，不会把“没检成”当成“通过”。



运行期数据中台固定走 PostgreSQL，不再静默降级到本地 JSON 会话文件或旧向量库。检测中台异常时业务路线 fail-closed，不会把“没检成”当成“通过”。

## 快速开始

    git clone https://github.com/lu8765/landscape-agent.git
    cd landscape-agent
    python -m venv .venv
    .venv\Scripts\activate             # Windows
    pip install -r requirements.txt
    Copy-Item .env.example .env        # 填入 PG / embedding / LLM 配置；不要提交 .env
    python tools/arch_check.py         # 离线架构自检：15/15
    pytest tests -q                    # 离线测试：183 passed, 1 skipped

数据中台首次使用（需要真实 PostgreSQL）：

    python -m infra.data_center.center migrate
    python -m infra.data_center.center sync          # 首次导入或增量同步
    # 如需彻底清空并全量重建，改用：
    # python -m infra.data_center.center rebuild --yes
    python -m infra.data_center.center report
    python -m infra.data_center.center check
    python serve.py
    # 启动后打开 http://127.0.0.1:8000/docs

## 配置要点

- `common/config.py` 使用 pydantic-settings：`LLMSettings` 读取 `LLM_*` 环境变量（`LLM_API_KEY / LLM_BASE_URL / LLM_MODEL / LLM_TIMEOUT`），`POSTGRES_*` 读取 PostgreSQL 配置与 `POSTGRES_VECTOR_BACKEND`。
- 旧键 `VECTOR_BACKEND` 不再生效；如本地 `.env` 仍用旧键，请改为 `POSTGRES_VECTOR_BACKEND=pgvector`。
- 检测审计与 LangSmith 开关在 `.env.example` 中已列出：`DETECTION_AUDIT_JSONL / DETECTION_AUDIT_PG / LANGSMITH_*`（默认关闭）。
- 依赖以 `requirements.txt` 为准；测试与 `arch_check.py` 固定离线，不访问外网。

## 健康检查

- `GET /healthz`：进程存活。
- `GET /readyz`：返回数据中台总体阶段、检测策略状态和 `embedding` 探针状态；真实 embedding 探针结果缓存 60 秒，异常时 HTTP 200 + `status=degraded`，并在 `degraded_reasons` 中给出明确原因。
- `GET /detection/status`：检测策略版本、审计 sink 与最近钩子事件。

## 数据与目录

- `data/policies/landscape.json`：检测策略包，规则与派生指标（`green_rate / planting_ratio / building_ratio`）都在策略数据中声明，代码只做通用解析。
- `data/specs/`：现行规范 PDF / 文本源文件；运行期知识库内容落在 PostgreSQL `dc_knowledge`。
- `data/business.json`、`data/skills.json`：业务库/技能库初始化数据；运行期由 PostgreSQL 承载。
- `data/sessions/`、`data/vector_store.json` 等旧版本地运行数据已清理，不再混用。

## 文档

- [搭建历程](docs/BUILD_JOURNEY.md)
- [文件组织与发布说明](docs/RELEASE_NOTES.md)

## 能力等级与当前水平（L1–L4）

本项目按“能否给小团队真实使用、能否在稳定契约下持续替换和扩展”划分四级；**L3 是验收底线，L4 是演进目标**。

| 等级 | 标准 | 本项目状态 |
|---|---|---|
| L1 可运行原型 | 单进程演示；规则、提示词或样例数据硬编码；本地内存/JSON 存储；能跑通基本问答或演示流程；不要求真实依赖、失败兜底和持久化 | 已超过 |
| L2 可配置单机应用 | 分层清晰、配置走环境变量；具备 RAG 检索、规则校验和基础测试；仍以本地向量库/会话文件为主；重启持久化、真实模型依赖、检测门禁和备份恢复不完整 | 已超过 |
| L3 小团队真实运行基线 | 真实 PostgreSQL + pgvector；真实 embedding / rerank / LLM；四库统一由 DataCenter 管理；会话跨重启不丢；检测层有 hooks、输出溯源和 fail-closed；外部故障有明确降级或报错；具备迁移、能力报告/体检、审计、备份恢复、架构门禁和验收基线 | **已达标（本轮验收）** |
| L4 可插拔可演进平台 | 在 L3 之上，三中台、执行节点、策略、模型和工具均通过稳定端口与注册表装配，可在不改业务代码的前提下替换实现或扩展能力；检测中台可独立插拔；具备替换/扩展验证与持续评测 | **接口与骨架已就绪，持续演进** |


## 当前验收基线

- `pytest tests -q`：183 passed, 1 skipped（跳过项为旧向量库清理后 `tests/test_consistency.py` 的“向量库未构建”分支）
- `python tools/arch_check.py`：15/15 通过（离线 hash 向量，不读取真实 embedding key）
- `python tools/verify_pg_path.py`：全部通过（离线自检，不连接真实 PG）
- 真实 PostgreSQL 18.6 + pgvector 1.0.0 本机验收：
  - `rebuild --yes`：10 个规范来源、1137 条正文切片、`errors=0`；`report` 为 `overall_stage=ready`；`check` 体检通过
  - 真实 `POST /api/chat`：`citations`、`raw_hits`、`sources` 数量一致，`violations=0`
  - 优雅重启后同一 `session_id` 继续提问：槽位继承成功；归档 1 个会话、2 轮对话（4 条原话）、2 条摘要
  - 备份恢复：`pg_dump` → 恢复库 → 关键表计数一致，恢复库 `report` 为 `overall_stage=ready`

## License

MIT