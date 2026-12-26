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
from collections.abc import Iterable, Mapping
from typing import Optional

from common.logger import info, warning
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

# prompt 分段标题（单测断言依赖「【规范条文】」，勿改名）
_H_title = "【规范条文】"
_C_title = "【计算结果】"
_V_title = "【检测中台结论（不得推翻）】"


# ---------------------------------------------------------------- 小工具


def _norm_num(s: str) -> str:
    """数值归一化：30.0% / 30% / 30.0 ％ → '30'"""
    t = str(s).replace("％", "").replace("%", "").strip()
    try:
        return str(float(t)).rstrip("0").rstrip(".")
    except ValueError:
        return t


def _fmt_src(src: str) -> str:
    """标准名统一包一层书名号；已带《》时先剥掉再包，避免《《…》》。"""
    s = (src or "").strip()
    if not s:
        return ""
    s = s.strip("《》").strip()
    return f"《{s}》" if s else ""


# ---------------------------------------------------------------- 事实注入


def _hit_text(hit: object) -> str:
    """按真实字段拼装注入文本：必须带原文与限值，否则模型只能瞎猜。"""
    if not isinstance(hit, Mapping):
        return "- " + str(hit)
    src = _fmt_src(hit.get("source") or hit.get("standard") or "")
    cid = hit.get("clause_id") or hit.get("clause") or ""
    title = hit.get("title") or ""
    body = hit.get("content") or hit.get("text") or ""
    head = " ".join(x for x in (src, f"第{cid}条" if cid else "", title) if x)
    return f"- {head}：{body}".strip()


def build_facts_block(hits, computed, violations, inspector_draft: str = "",
                      assumptions=None, metric_label: str = "") -> str:
    parts: list[str] = []
    if assumptions:
        parts.append("【口径说明】\n" + "\n".join(f"- {a}" for a in assumptions))
    lines = [_hit_text(h) for h in (hits or [])]
    parts.append(_H_title + "\n"
                 + ("\n".join(lines) if lines else "（无检索结果）"))

    if computed:
        val = computed.get("value")
        unit = computed.get("unit") or ""
        extra = computed.get("formula") or ""
        label = metric_label or str(computed.get("metric") or "计算结果")
        body = f"- {label} = {val}{unit}" if val is not None else "- " + str(computed)
        if extra:
            body += f"\n- 计算式：{extra}"
        parts.append(_C_title + "（已确认事实，必须直接采用）\n" + body)
    else:
        parts.append(_C_title + "\n（本轮未执行计算，不得自行推算任何数值）")

    vio = [str(v) for v in (violations or [])]
    parts.append(_V_title + "\n"
                 + ("\n".join(f"- {v}" for v in vio) if vio else "- 未发现硬性不合规项"))
    if inspector_draft:
        parts.append("【执行核已确认的判定（只需专业表述，不要重新判定）】\n"
                     + inspector_draft.strip())
    return "\n\n".join(parts)


def build_evidence_prompt(question: str, facts: str) -> str:
    return (f"【用户问题】\n{question or '（未指明）'}\n\n{facts}\n\n"
            f"【任务】\n基于给定材料写合规审查意见：先结论，再逐条依据"
            f"（条号+标准名+原文限值），最后 1-2 条建议。\n"
            f"【禁止】\n"
            f"- 禁止声称材料未提供条文正文或限值（材料已附原文）\n"
            f"- 禁止声称未执行计算（结果已给出）\n"
            f"- 禁止推翻检测中台结论；仅材料确无的项目才写「需补充」")


# ---------------------------------------------------------------- 幻觉拦截


def _limit_tokens(hits: Iterable[object]) -> set[str]:
    """从 hits 抽允许的「规范限值」集合（归一化后）。"""
    allow: set[str] = set()
    for h in (hits or []):
        body = _hit_text(h)
        for m in re.finditer(
            r"(?:不应低于|不宜低于|不应大于|不宜小于|不小于|不大于|不应超过|不宜超过)"
            r"\s*([0-9.]+)\s*[%％]", body):
            allow.add(_norm_num(m.group(1)))
        for m in re.finditer(r"([0-9.]+)\s*(?:㎡|平方米|cm|m)", body):
            allow.add(_norm_num(m.group(1)))
    return allow


def validate_output(draft: str, hits) -> list[str]:
    """幻觉拦截：条号 / 标准号 / 规范限值 + 事实否认自检。

    计算值（如 36.67%）与用户输入值本就不在条文里，不当幻觉拦；
    只有「规范要求 X%」这类阈值型陈述才核对。
    """
    text = draft or ""
    if not text.strip():
        return ["empty_output"]

    allow_clause: set[str] = set()
    allow_std: set[str] = set()
    for h in (hits or []):
        blob = _hit_text(h)
        allow_clause.update(_CLAUSE_RE.findall(blob))
        allow_std.update(x.replace(" ", "") for x in _STD_RE.findall(blob))

    problems: list[str] = []
    cited = {m.group(1) for m in re.finditer(
        r"第?\s*([1-9]\d{0,2}(?:\.[1-9]\d{0,2}){1,2})\s*条", text)}
    bad = sorted(c for c in cited if c not in allow_clause)
    if bad:
        problems.append("未知条号:" + ",".join(bad))

    out_std = {x.replace(" ", "") for x in _STD_RE.findall(text)}
    bad_std = sorted(x for x in out_std if x not in allow_std)
    if bad_std:
        problems.append("未知标准号:" + ",".join(bad_std))

    allow_limit = _limit_tokens(hits)
    for m in re.finditer(
        r"(?:不应低于|不应大于|不宜小于|不宜低于|不应超过|不宜超过|规定|要求|标准)"
        r"\s*([0-9.]+)\s*[%％]", text):
        if _norm_num(m.group(1)) not in allow_limit:
            problems.append("未知限值:" + m.group(1) + "%")

    # 关键：模型否认已给事实 → 判幻觉，回退执行核模板
    deny = ["未提供条文正文", "未给出具体限值", "未载明", "未给出任何条文",
            "本轮未执行计算", "未执行绿地率计算", "材料未提供计算结果"]
    if (hits or []) and any(d in text for d in deny):
        problems.append("事实否认:材料已含条文/计算结果却称未提供")
    return problems


def allowed_tokens(hits: Iterable[object]) -> Mapping[str, set[str]]:
    """从 hits 抽出模型允许引用的条号 / 标准号 / 数字。"""
    clause: set[str] = set()
    std: set[str] = set()
    nums: set[str] = set()
    for h in (hits or []):
        blob = _hit_text(h)
        clause.update(_CLAUSE_RE.findall(blob))
        std.update(x.replace(" ", "") for x in _STD_RE.findall(blob))
        nums.update(_NUM_RE.findall(blob))
    return {"clause": clause, "std": std, "num": nums}


def check_limits(text: str, hits: Iterable[object]) -> list[str]:
    """只校验『规范限值』类数值，放行计算值与用户输入值。"""
    allow = _limit_tokens(hits)
    problems: list[str] = []
    for m in re.finditer(
        r"(?:不应低于|不应大于|不宜小于|不宜低于|不应超过|不宜超过|规定|要求|标准)"
        r"\s*([0-9.]+)\s*[%％]", text or ""):
        if _norm_num(m.group(1)) not in allow:
            problems.append("未知限值:" + m.group(1) + "%")
    return problems


# ---------------------------------------------------------------- 对外入口


def build_clarify_prompt(missing: list[str], question: str) -> str:
    return (f"【用户问题】\n{question or '（未指明）'}\n\n"
            "【缺失信息】\n" + "\n".join(f"- {m}" for m in missing) + "\n\n"
            "【任务】\n用一句话向用户追问上述缺失信息，"
            "说明需要什么、用途是什么，语气礼貌专业，不超过 60 字。")


async def llm_opinion(question: str, hits: Iterable[object],
                      computed: Optional[Mapping[str, object]],
                      violations: Iterable[str],
                      llm: Optional[LLMClient] = None,
                      assumptions: Optional[Iterable[str]] = None,
                      metric_label: str = "") -> Optional[str]:
    """生成审查意见；LLM 未配置/失败/幻觉 → 返回 None（调用方回退模板）。"""
    client = llm or NullLLM()
    facts = build_facts_block(hits, computed, violations,
                              assumptions=assumptions, metric_label=metric_label)
    text = await client.complete(SYSTEM_PROMPT,
                                build_evidence_prompt(question, facts))
    if not text:
        return None
    problems = validate_output(text, hits)
    if problems:
        warning("llm_hallucination_blocked", problems=problems)
        info("llm_fallback_to_template", reason="validation_failed")
        return None
    return text


async def llm_clarify(missing: list[str], question: str,
                      llm: Optional[LLMClient] = None) -> Optional[str]:
    """LLM 改写反问话术；失败返回 None。反问不涉及条号，不做条号校验。"""
    if not missing:
        return None
    client = llm or NullLLM()
    text = await client.complete(SYSTEM_PROMPT,
                                build_clarify_prompt(missing, question))
    return text or None