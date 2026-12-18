# 景观合规助手 (landscape-agent)

[![tests](https://img.shields.io/badge/tests-89%20passed-brightgreen)]()
[![arch](https://img.shields.io/badge/arch--check-12%2F12-brightgreen)]()
[![version](https://img.shields.io/v1.0.0-blue)](https://github.com/你的用户名/landscape-agent/releases/tag/v1.0.0)

分层架构的景观设计合规审查助手：RAG 检索 + 规则校验 + LangGraph 闭环。

## 快速开始

    git clone https://github.com/你的用户名/landscape-agent.git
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