"""执行核契约：工序计划、输出契约、检索改写。

把「能调什么工具、输出长什么样」集中在一处：
- 工序计划由行业目录的派生关系 + 工具登记的计算能力组装，代码不写指标名；
- 权限闸门唯一实现在 tools.registry（本模块只转出，避免两份 gate 漂移）；
- 输出契约对所有出口（RESULT / CLARIFY / REJECTED）统一校验。

service 层只按契约走，规则变化不改流程代码。
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from common.exceptions import ContractError
from common.types import RegisteredCalculation, SlotCatalog

from .tools import gate

__all__ = ["PlanStep", "plan_for", "validate_output", "gate",
           "build_retrieval_query", "RetrievalQuery"]

#: 输出契约：最终答复必须带这些字段，缺一即 ContractError
REQUIRED_OUTPUT_KEYS: Sequence[str] = (
    "type", "draft", "ask", "sources", "citations", "slots", "new_slots",
    "findings", "finding_details", "violations", "raw_hits", "trace",
)
VALID_OUTPUT_TYPES: Sequence[str] = ("RESULT", "CLARIFY", "REJECTED", "NEED_CONFIRM")


@dataclass(frozen=True)
class PlanStep:
    """一道工序：计算类或检索类，由契约与目录组装。"""

    kind: str                 # compute / retrieve
    tool: str
    args: Mapping[str, object]


def _has_value(value: object) -> bool:
    return value is not None and str(value).strip() != ""


def _find_calculation(calculations: Sequence[RegisteredCalculation],
                      metric: str, inputs: tuple[str, ...]) -> RegisteredCalculation | None:
    """按指标名 + 输入槽位匹配已登记计算能力。"""
    for item in calculations:
        if item.metric == metric and item.inputs == inputs:
            return item
    return None


def _build_calc_args(item: RegisteredCalculation,
                     inputs: tuple[str, ...],
                     facts: Mapping[str, object]) -> Mapping[str, object]:
    """把槽位值按工具登记的参数名装进计算入参。"""
    args: Mapping[str, object] = {"op": item.op, "metric": item.metric}
    arg_names = item.arg_names or inputs
    for slot_name, arg_name in zip(inputs, arg_names):
        args[arg_name] = facts[slot_name]
    return args


def plan_for(facts: Mapping[str, object], catalog: SlotCatalog,
             calculations: Sequence[RegisteredCalculation]) -> tuple[PlanStep, ...]:
    """按目录派生关系 + 已登记计算能力组装工序。

    规则：
    1. 目录声明「指标 ← 哪些输入」；工具登记「哪个指标由哪个工具怎么算」；
    2. 输入齐、且用户没直接给该指标时，才插入计算工序（确定性优先）；
    3. 最后插入检索工序，检索工具名同样取自目录；
    4. 新增派生指标 = 目录加一行 + 工具登记一项计算，本函数不动。
    """
    steps: list[PlanStep] = []
    for metric, inputs in catalog.derived:
        if _has_value(facts.get(metric)):
            continue
        if not all(_has_value(facts.get(name)) for name in inputs):
            continue
        item = _find_calculation(calculations, metric, inputs)
        if item is None:
            continue
        args = _build_calc_args(item, inputs, facts)
        steps.append(PlanStep(kind="compute", tool=item.tool, args=args))

    query = str(facts.get("query") or "") or _default_query(facts, catalog)
    steps.append(PlanStep(
        kind="retrieve",
        tool=catalog.retrieval_tool,
        args={"query": query, "top_k": int(facts.get("top_k") or 5)},
    ))
    return tuple(steps)


def _default_query(facts: Mapping[str, object], catalog: SlotCatalog) -> str:
    """默认检索问题：范围 + 话题规范用词，全部来自目录。"""
    city = str(facts.get("city") or "")
    ptype = str(facts.get("project_type") or "")
    raw_query = str(facts.get("query") or "")
    topic = str(facts.get("topic") or catalog.topic_of(raw_query))
    terms = catalog.search_terms_of(topic) if topic else catalog.default_terms
    prefix = f"{city}{ptype}".strip()
    return " ".join(part for part in (prefix, *terms) if part)


def validate_output(out: Mapping[str, object]) -> None:
    """输出契约校验：所有出口共用同一份字段与语义检查。"""
    if not isinstance(out, Mapping):
        raise ContractError("输出契约失败：必须是 Mapping")
    for key in REQUIRED_OUTPUT_KEYS:
        if key not in out:
            raise ContractError(f"输出契约失败：缺字段 {key}")
    out_type = str(out.get("type") or "")
    if out_type not in VALID_OUTPUT_TYPES:
        raise ContractError(f"输出契约失败：未知 type={out_type}")
    if out_type == "RESULT" and not str(out.get("draft") or "").strip():
        raise ContractError("输出契约失败：RESULT 必须有 draft")
    if out_type == "CLARIFY" and not str(out.get("ask") or "").strip():
        raise ContractError("输出契约失败：CLARIFY 必须有 ask")
    if out_type == "REJECTED" and not str(out.get("draft") or "").strip():
        raise ContractError("输出契约失败：REJECTED 必须有打回说明 draft")


# ---------------------------------------------------------------- 检索改写：原话 + 槽位 + 话题 → 检索问题（查询理解留在路由内）
#: 标准号（GB 55014-2021 / JGJ 155-2013 …）与条号（2.2.3 / 3.3.5）：原样保留
RE_STANDARD = re.compile(
    r"(?:GB|JGJ|CJJ|DB)\s?/?\s?[A-Z]{0,4}\s?\d{3,5}(?:\s?[-—]\s?\d{2,4})?", re.I)
RE_CLAUSE = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d{1,2}){1,3})(?![\d.])")
#: 数值 + 单位：对查条文是噪声
RE_NUMBER = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|％|㎡|平方米|平米|平方|m2|M2|米|m|cm|组|个|人|户)?")
#: 口语、改值词、通用业务词：删掉不参与检索
RE_FILLER = re.compile(
    r"(那|呢|吗|吧|呀|啊|一下|帮我|给我|查查|查一下|看看|看一下|合不合规|合规吗|合规检查|"
    r"有没有要求|有没有规定|是什么|是多少|改成|改为|调整为|换成|这个|那个|某|项目|工程|"
    r"最低要求|要求|规定|标准|规范|条文)")


@dataclass(frozen=True)
class RetrievalQuery:
    """改写结果。text 是真正送进数据中台的问题；其余字段给留痕与测试看。"""

    text: str
    original: str
    topic: str
    scope: str
    kept_refs: tuple[str, ...]       # 原句里点名的条号 / 标准号
    used_terms: tuple[str, ...]      # 用到的规范用词
    assumptions: tuple[str, ...]     # 改写时做的假设，答复里要如实告诉用户
    topic_terms: tuple[str, ...] = ()  # 话题的规范用词（弱重试只保留这部分）

    def weak_retry_text(self) -> str:
        """第一次查空时的第二次尝试：只留话题规范用词，去掉范围与条号。"""
        if self.topic_terms:
            return " ".join(self.topic_terms)
        if not self.topic:
            return self.original.strip()
        return " ".join(term for term in self.used_terms
                        if term not in self.kept_refs and term != self.scope)


def _computable_derivation(slots: Mapping[str, str], catalog: SlotCatalog) -> bool:
    """目录里有任一派生指标「未给值但输入齐全」→ 具备默认口径核算条件。"""
    for metric, inputs in catalog.derived:
        if str(slots.get(metric) or "").strip():
            continue
        if all(str(slots.get(name) or "").strip() for name in inputs):
            return True
    return False


def build_retrieval_query(text: str, slots: Mapping[str, str], topic: str,
                          catalog: SlotCatalog) -> RetrievalQuery:
    """原话 + 槽位 + 话题 → 检索问题。

    例：「那绿地面积改成 2200㎡ 呢」  slots={project_type: 居住区, ...}  topic=绿地率
        → 「居住区 绿地率 不应低于 新建」
    """
    refs = tuple(m.group(0) for m in RE_STANDARD.finditer(text))
    refs += tuple(RE_CLAUSE.findall(text))

    scope = str(slots.get("project_type") or "")
    terms = [scope] if scope else []
    topic_terms: tuple[str, ...] = ()
    # 认出话题 → 用话题的规范用词；没认出 → 保留原话，让检索器按关键词自己找
    if topic:
        topic_terms = catalog.search_terms_of(topic)
        terms += list(topic_terms)
    else:
        terms.append(text.strip())
    terms += list(refs)

    used: list[str] = []
    for term in terms:                     # 去重，保留出现顺序
        if term and term not in used:
            used.append(term)
    assumptions: list[str] = []
    if (not scope and catalog.assumption_without_type
            and _computable_derivation(slots, catalog)):
        # 检测中台允许「没说类型但能算」直接核算；答复里要说明按什么口径算的
        assumptions.append(catalog.assumption_without_type)
    return RetrievalQuery(
        text=" ".join(used), original=text, topic=topic, scope=scope,
        kept_refs=refs, used_terms=tuple(used), assumptions=tuple(assumptions),
        topic_terms=topic_terms,
    )