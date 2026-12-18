# 搭建历程：从 0 到 v1.0.0

> 景观合规助手 · 分层架构 + LangGraph 闭环
> 基线：89 tests passed / arch_check 12-12

## 一、为什么要做这个

景观设计方案的合规审查依赖人工翻规范条文，
GB 55014-2021 等规范条目多、交叉引用复杂。
本项目把规范结构化入库，用 RAG + 规则校验做自动预审。

## 二、架构分层

kernel/    契约层：Port 接口 + 注册表 + 钩子机制，不碰具体实现
infra/     适配层：PG / 向量库 / 外部服务
modules/   业务层：只依赖 kernel 的 Port，不直连中台
api/       接口层：FastAPI 路由
common/    纯工具：无业务依赖

依赖方向：modules → kernel ← infra（依赖倒置）

## 三、关键设计决策

### 3.1 注册表 + 工厂，而不是直接 import
换实现不改业务代码。测试里 set_data(Fake()) 即可切桩。
arch_check 的"换数据中台实现→业务口径不变"就是在验这条。

### 3.2 钩子分两类
PRE_CHECK  能否决（合规校验不通过直接拦）
POST_DATA  只审计（记录耗时、留痕）
职责分离，避免"审计逻辑影响主流程"。

### 3.3 规范语料按国标编号存文件
data/specs/GB_55014-2021_园林绿化工程项目规范.txt
文件名即规范号，便于溯源引用。

## 四、踩过的坑（真实排查记录）

### 坑 1：跨层导入 + 宽泛异常掩盖真 bug
现象：get_store 调用返回 None，只有一条 WARN 日志。
根因：从 facade 导入，但 facade 未导出该符号，
     except Exception 把 ImportError 吞掉并回退 Fake。
修复：改为从 spec_search 直接导入；
     except 收窄为 (ImportError, AttributeError, TypeError, ValueError) + raise。
教训：宽泛捕获 + 静默回退，会把"配置错误"伪装成"运行正常"。

### 坑 2：中文文件名编码
现象：解压后语料文件名乱码，测试按正确名找不到文件。
根因：zip 用 UTF-8 存文件名，Windows 资源管理器按 GBK 解析。
修复：文件名还原 + 测试增加存在性校验。
教训：测试不能只验内容，也要验"文件在不在"。

### 坑 3：平台兼容
现象：arch_check.py 在 Windows 直接崩。
根因：脚本里调 grep（Windows 无此命令）；文案含 ⇄（GBK 控制台无法编码）。
修复：grep → findstr；⇄ → <->；stdout 强制 UTF-8。
教训：跨平台项目必须在目标环境实跑，不能只在开发机验证。

## 五、质量门禁

- pytest：89 passed
- arch_check：12/12（分层依赖、命名、端口契约）
- 分层违规即 CI 失败

## 六、已知欠账

- registry 工厂失败仍会记录但不降级（已改为 raise）
- 向量检索未做增量索引
- 未接真实 PG，当前用 SQLite/Fake 实现