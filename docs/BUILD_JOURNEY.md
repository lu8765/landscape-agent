# 搭建历程：从脚本原型到三中台分层应用

> 景观合规助手 · 执行层 / 数据层 / 检测层
> 当前基线：181 passed, 1 skipped / arch_check 15-15 / Python 3.13 / PostgreSQL

## 一、为什么要做这个

景观设计方案的合规审查依赖人工翻规范条文，GB 55014-2021、GB 50180-2018、CJJ/T 85-2017 等规范条目多、交叉引用复杂。项目把规范结构化入库，用 RAG 检索取证 + 规则校验 + LangGraph 闭环做自动预审。

工程目标不是做一个演示 Demo，而是小团队内部可真实使用的 Agent 应用：接真实 PostgreSQL、真实模型服务和小规模并发，重启不丢数据，常见外部故障有明确降级或报错，具备迁移、备份恢复、权限边界、可观测和验收脚本。

## 二、架构分层

    kernel/    契约层：Port 接口 + 注册表 + 总线，不碰具体实现，不依赖外部驱动
    infra/     适配层：PG / 向量库 / LLM / 检测策略 / 审计 hooks
    modules/   执行层：路由、查询理解、LangGraph 闭环节点、确定性模板
    core/      路由与执行核内部编排
    api/       接口层：FastAPI 路由与依赖容器
    common/    全局配置、日志、共享类型（纯工具，不含业务规则）
    tools/     离线架构门禁与 PG/Docker 验收工具

依赖方向：`modules → kernel ← infra`，`api` 只调用 kernel；检测中台自包含，不 import common/kernel/modules。

### 三中台

- **执行层**：路由分三条路线——常规聊天、业务闭环、缺料反问；业务路线走 compute → retrieve → check → opinion 固定拓扑，节点通过 `GraphCtx.handlers` 可替换，为 L4 多 Agent 预留接口。
- **数据层**：单个 PostgreSQL 承载四个 schema（`dc_knowledge` / `dc_business` / `dc_skills` / `dc_sessions`），`DataCenter` 作为唯一入口，四库可拆拔替换，能力报告说明当前阶段、可完成事项和保证边界。
- **检测层**：策略文件驱动规则与派生指标，钩子分阶段隔离（PRE_CHECK 可否决，POST_DATA/POST_CHECK 只审计），输出侧做条号溯源体检，异常时 fail-closed。

## 三、关键设计决策

### 3.1 注册表 + 工厂，而不是直接 import
换实现不改业务代码。测试里 `set_center` / `set_inspector` 即可切桩。`arch_check` 的“换数据中台实现→业务口径不变”就是在验这条。

### 3.2 契约稳定，节点与能力灵活
“该稳定的契约和门禁要稳定，该灵活的节点和能力不能写死”：`contracts.py` 不硬编码“算哪些值、调哪些工具”，派生关系来自目录/策略声明；检测规则的派生指标从 `data/policies/landscape.json` 的 `derivations` 解析，新增派生只需改策略数据，不动判定代码。

### 3.3 配置必须真正读环境变量
pydantic 的 `BaseModel` 不会读取环境变量；`LLMSettings` 必须继承 `BaseSettings` 并设置 `env_prefix="LLM_"`，同时保留字段别名。测试桩补齐 `timeout`，并增加环境变量回归测试，避免“配置写了但运行时还是 NullLLM”。

### 3.4 检测故障 fail-closed
检测中台没装配、策略损坏或抛出异常时，`kernel/bus.py` 返回 `SYS-CHECK` / `SYS-OUTPUT` FATAL 违规并让业务请求进入 `REJECTED`；闲聊路线不受影响。检测结果不完整不能被包装成“通过”。

### 3.5 embedding 健康探针与降级原因
真实 embedding 额度耗尽（如 400 quota exhausted）时，`KnowledgeLibrary.embedding_health()` 执行最小探针，结果缓存 60 秒（`EMBEDDING_HEALTH_TTL_SECONDS`），`DataCenter.data_health()` 合并问题，`/readyz` 返回 `status=degraded` 与 `degraded_reasons`，不会误导用户以为“没查到条文”。离线 hash 模式标记为 `skipped`，不发起网络请求。

### 3.6 数据中台写操作共用互斥
`sync` 与 `rebuild` 共用进程内锁 + PG advisory lock；`sync` 对锁失败和数据库错误都返回 `errors=1` 与 `message`，不再让 CLI 被未捕获异常打断；`rebuild` 清空前先做 embedding 预检，失败不动旧数据。

### 3.7 测试与工具离线
测试套件封禁网络、强制 hash 向量；`arch_check.py` 在导入 infra 前固定离线配置，即使本机 `.env` 配了真实 key 也不发外网；验收工具不引入 PyYAML 新依赖。

## 四、踩过的坑（真实排查记录）

### 坑 1：跨层导入 + 宽泛异常掩盖真 bug
现象：`get_store` 调用返回 None，只有一条 WARN 日志。
根因：从 facade 导入，但 facade 未导出该符号，`except Exception` 把 ImportError 吞掉并回退 Fake。
修复：从正确模块直接导入；异常收窄到具体类型；禁止宽泛 `Exception` 和补丁式兜底。
教训：宽泛捕获 + 静默回退，会把“配置错误”伪装成“运行正常”。

### 坑 2：新旧文件混用
旧版文件残留时，PyCharm 会对已删除符号、旧端口声明标红，运行也会出现新旧模块互相覆盖。修复方式不是加兼容转出，而是按最新架构归位唯一实现、清理旧文件和空壳占位、清掉 `__pycache__` 与 `.pytest_cache` 后重启 IDE。

### 坑 3：旧数据与当前后端混用
上传包里同时存在旧版 `data/sessions/*.json`、`data/sessions.json`、旧格式 `data/vector_store.json`、重复规范文本和空目录。运行期四库已经固定走 PG，这些本地旧数据只造成日志告警和误判；清理前先备份，清理后 `test_consistency` 在缺少旧库文件时跳过，属于预期。

### 坑 4：embedding 额度失败被显示成“未检索到”
检索层捕获异常后返回空列表，若无健康探针，`/readyz` 仍然正常。修复：探针缓存 + `degraded_reasons` + `data_health` 合并问题，异常原因可见。

### 坑 5：工具脚本的隐藏依赖
验收脚本里直接 `import yaml`，但项目依赖清单没有 PyYAML，且规范要求不引入新库。修复：工具改用标准库做存在性和结构检查，不再新增依赖。

## 五、质量门禁

- `pytest tests -q`：181 passed, 1 skipped（离线，禁止真实网络请求）
- `python tools/arch_check.py`：15/15（分层依赖、端口契约、注册表切换、闭环总线、检测策略加载）
- `python tools/verify_pg_path.py`：离线 PG checkpointer / SQL / Dockerfile / compose 检查
- 真实 PG / Docker 验收：`bash tools/smoke_pg.sh` 或 `bash tools/seal_check.sh`

## 六、L3 边界与 L4 扩展点

**L3 已保证：**
- 三条路由与固定闭环拓扑；
- 单 PostgreSQL 四 schema + DataCenter 唯一入口；
- 策略文件驱动的检测与审计；
- 异常显式失败/降级、健康探针与验收脚本。

**向 L4 预留但暂不追求：**
- `GraphCtx.handlers` 可替换任意节点为独立 Agent；
- 检测策略 `derivations` 与业务目录声明支持新增指标，不改判定骨架；
- 审计 sink 可插拔（JSONL / PG / LangSmith metadata）；
- 数据中台四库可拆拔替换。

## 七、已知欠账

- 真实模型服务与真实 PG 的端到端冒烟需在具备 Docker/PostgreSQL 的本机执行，离线环境只验证了假驱动与隔离测试。
- 多租户、高可用集群、公有云大流量不在本项目目标范围内。
- LangGraph 未安装时仍有 `SimpleStateGraph` 兜底，但生产路径按官方 LangGraph 验收。