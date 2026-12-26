"""数值计算工具：绿地率、比例、面积换算。

为什么不让 LLM 自己算：
    合规场景里「绿地率 32.5%」这种数字必须可复现、可追溯到公式。
    模型口算既不稳定也没法写进 trace，一律交给确定性代码。

能力登记：
    calculations 声明「工具能算哪些指标」；执行核按目录派生关系匹配登记项，
    新增一个派生指标只需在目录加派生关系 + 在本工具（或新工具）登记一条能力。
"""
from __future__ import annotations

from collections.abc import Mapping

from common.types import CalculationSpec

from .base import BaseTool


def _f(v: object) -> float | None:
    try:
        if v is None or isinstance(v, bool):
            return None
        return float(str(v).strip().replace("％", "").replace("%", ""))
    except (TypeError, ValueError):
        return None


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "确定性数值计算：支持 green_rate（绿地率）、ratio（占比）、mul、div、sub。"
    risk = "read"
    required = ("op",)
    parameters = {
        "op": {"type": "string",
               "enum": ["green_rate", "ratio", "mul", "div", "sub"]},
        "metric": {"type": "string", "description": "本次计算对应的指标名"},
        "green_area": {"type": "number", "description": "绿地面积（㎡）"},
        "total_area": {"type": "number", "description": "用地总面积（㎡）"},
        "a": {"type": "number"}, "b": {"type": "number"},
        "unit": {"type": "string", "default": "%"},
    }
    calculations = (
        CalculationSpec(metric="green_rate", op="green_rate",
                        inputs=("green_area", "total_area"),
                        arg_names=("green_area", "total_area")),
        CalculationSpec(metric="planting_ratio", op="ratio",
                        inputs=("planting_area", "park_area"),
                        arg_names=("a", "b")),
        CalculationSpec(metric="building_ratio", op="ratio",
                        inputs=("building_area", "park_area"),
                        arg_names=("a", "b")),
    )

    async def _run(self, args: Mapping[str, object], ctx: object) -> Mapping[str, object]:
        _ = ctx
        op = str(args["op"])
        metric = str(args.get("metric") or "")
        if op == "green_rate":
            g, t = _f(args.get("green_area")), _f(args.get("total_area"))
            if g is None or t is None or t == 0:
                return {"ok": False, "error": "green_rate 需要 green_area 与 total_area（非 0）"}
            value = round(g / t * 100, 2)
            return {"ok": True, "metric": "green_rate", "value": value, "unit": "%",
                    "formula": f"绿地面积{g}㎡ / 用地面积{t}㎡ × 100% = {value}%"}
        a, b = _f(args.get("a")), _f(args.get("b"))
        if a is None or b is None:
            return {"ok": False, "error": "该运算需要参数 a、b"}
        if op == "ratio":
            if b == 0:
                return {"ok": False, "error": "除数 b 不能为 0"}
            v = round(a / b * 100, 2)
            return {"ok": True, "metric": metric, "value": v, "unit": "%",
                    "formula": f"{a} / {b} × 100% = {v}%"}
        if op == "mul":
            return {"ok": True, "metric": metric, "value": round(a * b, 4),
                    "formula": f"{a} × {b} = {round(a * b, 4)}"}
        if op == "div":
            if b == 0:
                return {"ok": False, "error": "除数 b 不能为 0"}
            return {"ok": True, "metric": metric, "value": round(a / b, 4),
                    "formula": f"{a} ÷ {b} = {round(a / b, 4)}"}
        if op == "sub":
            return {"ok": True, "metric": metric, "value": round(a - b, 4),
                    "formula": f"{a} - {b} = {round(a - b, 4)}"}
        return {"ok": False, "error": f"未知运算：{op}"}


TOOL = CalculatorTool()


async def calc(op: str, **kw: object) -> object:
    return await TOOL.run({"op": op, **kw}, None)


__all__ = ["CalculatorTool", "TOOL", "calc"]