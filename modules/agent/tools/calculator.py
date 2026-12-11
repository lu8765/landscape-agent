"""数值计算工具：绿地率、比例、面积换算。

为什么不让 LLM 自己算：
    合规场景里「绿地率 32.5%」这种数字必须可复现、可追溯到公式。
    模型口算既不稳定也没法写进 trace，一律交给确定性代码。
"""
from __future__ import annotations

from typing import Any, Dict

from .base import BaseTool


def _f(v: Any) -> float | None:
    try:
        if v is None or isinstance(v, bool):
            return None
        return float(str(v).strip().replace("％", "").replace("%", ""))
    except (TypeError, ValueError):
        return None


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "确定性数值计算：支持 green_rate（绿地率）、ratio（占比）、mul、div。"
    risk = "read"
    required = ("op",)
    parameters = {
        "op": {"type": "string",
               "enum": ["green_rate", "ratio", "mul", "div", "sub"]},
        "green_area": {"type": "number", "description": "绿地面积（㎡）"},
        "total_area": {"type": "number", "description": "用地总面积（㎡）"},
        "a": {"type": "number"}, "b": {"type": "number"},
        "unit": {"type": "string", "default": "%"},
    }

    async def _run(self, args: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        op = str(args["op"])
        if op == "green_rate":
            g, t = _f(args.get("green_area")), _f(args.get("total_area"))
            if g is None or t is None or t == 0:
                return {"ok": False, "error": "green_rate 需要 green_area 与 total_area（非 0）"}
            value = round(g / t * 100, 2)
            return {"ok": True, "value": value, "unit": "%",
                    "formula": f"绿地面积{g}㎡ / 用地面积{t}㎡ × 100% = {value}%"}
        a, b = _f(args.get("a")), _f(args.get("b"))
        if a is None or b is None:
            return {"ok": False, "error": "该运算需要参数 a、b"}
        if op == "ratio":
            if b == 0:
                return {"ok": False, "error": "除数 b 不能为 0"}
            v = round(a / b * 100, 2)
            return {"ok": True, "value": v, "unit": "%",
                    "formula": f"{a} / {b} × 100% = {v}%"}
        if op == "mul":
            return {"ok": True, "value": round(a * b, 4), "formula": f"{a} × {b} = {round(a*b,4)}"}
        if op == "div":
            if b == 0:
                return {"ok": False, "error": "除数 b 不能为 0"}
            return {"ok": True, "value": round(a / b, 4), "formula": f"{a} ÷ {b} = {round(a/b,4)}"}
        if op == "sub":
            return {"ok": True, "value": round(a - b, 4), "formula": f"{a} - {b} = {round(a-b,4)}"}
        return {"ok": False, "error": f"未知运算：{op}"}


TOOL = CalculatorTool()


async def calc(op: str, **kw: Any) -> Dict[str, Any]:
    return await TOOL.run({"op": op, **kw}, None)


__all__ = ["CalculatorTool", "TOOL", "calc"]
