# 景观合规助手 (landscape-agent)

![tests](https://img.shields.io/badge/tests-89%20passed-brightgreen)
![arch-check](https://img.shields.io/badge/arch--check-12%2F12-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangGraph](https://img.shields.io/badge/LangGraph%E9%97%AD%E7%8E%AF-blueviolet)
![License](https://img.shields.io/badge/license-MIT-green)
![Platform](https://img.shields.io/badge/platform-Windows-lightgrey)

分层架构的景观设计合规审查助手：RAG 规范检索 + 规则校验 + LangGraph 闭环。

## 架构

![架构图](docs/architecture.png)

依赖方向：`modules → kernel ← infra`（依赖倒置，kernel 零外部依赖）

| 层 | 职责 |
|---|---|
| `kernel` | 领域模型与端口接口，无任何外部依赖 |
| `infra` | 端口实现：PGVector 检索、规则仓库、LLM 客户端 |
| `modules` | 业务编排：审查流程、合规规则、报告生成 |

## 快速开始

    git clone https://github.com/lu8765/landscape-agent.git
    cd landscape-agent
    python -m venv .venv
    .venv\Scripts\activate             # Windows
    pip install -r requirements.txt
    Copy-Item .env.example .env        # 填入你的配置
    pytest tests -q                    # 89 passed
    python tools/arch_check.py         # 12/12

## 文档

- [架构说明](docs/architecture.md)
- [搭建历程](docs/BUILD_JOURNEY.md)  

## 架构

    modules/  ──依赖──▶  kernel/  ◀──实现──  infra/
                          ▲
                          └── api/ 调用

## 版本

- v1.0.0 — 基线全绿：89 passed, arch 12/12