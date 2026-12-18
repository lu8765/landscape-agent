# 文件组织与发布说明

## 目录约定

    landscape-agent/
    ├── README.md                  # 项目门面：是什么、怎么跑、链接到文档
    ├── docs/
    │   ├── BUILD_JOURNEY.md       # 搭建历程：决策 + 踩坑（面试重点）
    │   ├── architecture.png       # 架构图（英文名，避免 URL 编码问题）
    │   └── RELEASE_NOTES.md       # 本文件
    ├── kernel/                    # 契约层：Port 接口 + 注册表
    ├── infra/                     # 适配层：PG / 向量库
    ├── modules/                   # 业务层：只依赖 kernel
    ├── api/                       # 接口层
    └── tools/arch_check.py        # 分层门禁

## 文件放置原则

1. README 必须在根目录 —— GitHub 只在根目录自动渲染。
2. 补充文档统一进 docs/ —— 根目录只留门面文件，避免杂乱。
3. 图片资源与引用它的 md 同目录 —— 相对路径短，不易断。
4. **所有资源文件名用英文 + 小写 + 连字符** —— 规避跨平台编码问题。

## 架构图替换规则

替换架构图时，**保持文件名与路径不变**，README 引用无需改动：

    Copy-Item -Force "新图.png" docs\architecture.png

若改了文件名，必须同步改 README 中的引用路径。

## 发布前检查清单

- [ ] `git ls-files` 不含 .idea / .iml / __pycache__ / .env / *.zip
- [ ] `git log --all --full-history -- .env` 无输出
- [ ] `pytest tests -q` → 89 passed
- [ ] `python tools/arch_check.py` → 12/12
- [ ] 图片在仓库内且为英文文件名
- [ ] README 中的相对链接指向正确

## 版本

- v1.0.0 — 基线全绿：89 passed / arch 12-12
