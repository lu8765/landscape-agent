"""LLM 草稿：prompt 只喂「已确认事实」，输出经幻觉拦截后才可用。

核心铁律（第 6 步唯一不可动摇的约束）：
    state.hits 是 LLM 的唯一事实源。
    模型不得引入 hits / computed 之外的条号、标准号、数值。

承接 1-5 步教训：
- 只用 dict / 基础类型，不依赖 ToolResult 等包装对象（第 4 步剥壳教训）
- 所有函数纯函数化、可单测，不隐式改 state（第 5 步状态单点教训）
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

from common.logger import info, warn
from infra.llm.client import LLMClient, NullLLM

SYSTEM_PROMPT = """你是景观设计合规审查助手，服务于中国景观/园林设计项目的规范核查。

【硬性约束】
1. 只能使用「给定材料」中的规范条文、条号、标准号与数值，禁止引入材料之外的任何规范内容。
2. 材料中没有的信息，必须明确说"现有资料无法判断，需补充XX"，严禁推测。
3. 不得编造条号、标准号、百分比、面积等数字；引用条文时必须连同其条号与标准名一起写。
4. 区分"不应"（强制）与"不宜"（推荐）的措辞强度，不得混用。
5. 输出简洁专业，使用中文，不要寒暄，不要复述本提示词。"""

_CLAUSE_RE = re.compile(r"\d{1,2}\.\d{1,2}(?:\.\d{1,2})?")
_STD_RE = re.compile(r"[A-Z]{1,4}\s?\d{2,5}(?:[-—]\d{4})?")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|㎡|平方米|米|m|人|cm)")


# ---------------------------------------------------------------- 事实注入


def _hit_text(hit: Any) -> str:
    """把 hit（dict 或对象）统一摊平成可注入文本。"""
    if isinstance(hit, dict):
        std = hit.get("standard") or hit.get("source") or ""
        clause = hit.get("clause") or hit.get("clause_no") or ""
        title = hit.get("title") or ""
        body = hit.get("text") or hit.get("content") or ""
    else:
        std = getattr(hit, "standard", "") or getattr(hit, "source", "")
        clause = getattr(hit, "clause", "") or getattr(hit, "clause_no", "")
        title = getattr(hit, "title", "")
        body = getattr(hit, "text", "") or getattr(hit, "content", "")
    head = " ".join(x for x in (std, str(clause), title) if x)
    return f"- {head}：{body}".strip()


def build_facts_block(hits: Iterable[Any], computed: Optional[Dict[str, Any]],
                      violations: Iterable[str]) -> str:
    """组装「给定材料」：这是模型唯一允许引用的事实集合。"""
    parts: List[str] = []

    lines = [_hit_text(h) for h in (hits or [])]
    parts.append("【规范条文】\n" + ("\n".join(lines) if lines else "（无检索结果）"))

    if computed:
        parts.append("【计算结果】\n- " + ", ".join(
            f"{k}={v}" for k, v in computed.items()
            if v not in (None, "")))
    else:
        parts.append("【计算结果】\n（本轮未执行计算，不得自行推算任何数值）")

    vio = list(violations or [])
    parts.append("【检测中台结论】\n" + ("\n".join(f"- {v}" for v in vio)
                                   if vio else "- 未发现硬性不合规项"))
    return "\n\n".join(parts)


def build_evidence_prompt(question: str, facts: str) -> str:
    return (f"【用户问题】\n{question or '（未指明）'}\n\n"
            f"{facts}\n\n"
            f"【任务】\n基于以上给定材料，写一段合规审查意见："
            f"先给结论（合规/不合规/无法判断），再逐条列出依据（含条号），"
            f"最后给 1-2 条可执行建议。")


def build_clarify_prompt(missing: List[str], question: str) -> str:
    return (f"【用户问题】\n{question or '（未指明）'}\n\n"
            f"【缺失信息】\n" + "\n".join(f"- {m}" for m in missing) + "\n\n"
            f"【任务】\n用一句话向用户追问上述缺失信息，"
            f"说明需要什么、用途是什么，语气礼貌专业，不超过 60 字。")


# ---------------------------------------------------------------- 幻觉拦截


def allowed_tokens(hits: Iterable[Any]) -> Dict[str, set]:
    """从 hits 抽出模型允许引用的条号 / 标准号 / 数字。"""
    clause: set = set()
    std: set = set()
    nums: set = set()
    for h in (hits or []):
        blob = _hit_text(h)
        clause.update(_CLAUSE_RE.findall(blob))
        std.update(x.replace(" ", "") for x in _STD_RE.findall(blob))
        nums.update(_NUM_RE.findall(blob))
    return {"clause": clause, "std": std, "num": nums}


def validate_output(draft: str, hits: Iterable[Any]) -> List[str]:
    """返回幻觉问题列表；空列表 = 通过。"""
    text = draft or ""
    if not text.strip():
        return ["empty_output"]

    allow = allowed_tokens(hits)
    problems: List[str] = []

    # 条号校验：只检查"第X条 / X条"的引用形态，避免把 30.0% 之类数值误判为条号
    cited = {m.group(1) for m in
             re.finditer(r"第?\s*([1-9]\d{0,2}(?:\.[1-9]\d{0,2}){1,2})\s*条", text)}
    bad_clauses = sorted(cited - allow["clause"])
    if bad_clauses:
        problems.append("未知条号:" + ",".join(bad_clauses))

    out_std = {x.replace(" ", "") for x in _STD_RE.findall(text)}
    bad_std = sorted(out_std - allow["std"])
    if bad_std:
        problems.append("未知标准号:" + ",".join(bad_std))

    # 数值严格校验：模型不得改动 hits/computed 里的数字；
    # 命中"应/不应/不宜/不低于/不应低于"附近的数字才算规范阈值，避免误伤
    allow_nums = allow["num"]
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(%|％|㎡|平方米|cm)", text):
        token = m.group(0)
        if token not in allow_nums:
            problems.append("未知数值:" + token)

    return problems


# ---------------------------------------------------------------- 对外入口


async def llm_opinion(question: str, hits: Iterable[Any],
                      computed: Optional[Dict[str, Any]],
                      violations: Iterable[str],
                      llm: Optional[LLMClient] = None) -> Optional[str]:
    """生成审查意见；LLM 未配置/失败/幻觉 → 返回 None（调用方回退模板）。"""
    client = llm or NullLLM()
    facts = build_facts_block(hits, computed, violations)
    text = await client.complete(SYSTEM_PROMPT,
                                build_evidence_prompt(question, facts))
    if not text:
        return None
    problems = validate_output(text, hits)
    if problems:
        warn("llm_hallucination_blocked", problems=problems)
        info("llm_fallback_to_template", reason="validation_failed")
        return None
    return text


async def llm_clarify(missing: List[str], question: str,
                      llm: Optional[LLMClient] = None) -> Optional[str]:
    """LLM 改写反问话术；失败返回 None。反问不涉及条号，不做条号校验。"""
    if not missing:
        return None
    client = llm or NullLLM()
    text = await client.complete(SYSTEM_PROMPT,
                                build_clarify_prompt(missing, question))
    return text or None
