"""
Calculator & Unit Conversion Skill for Z.O.E.
==============================================
Demonstrates how a skill parses user input, performs safe computation,
and formats a clean voice-friendly response. Supports arithmetic, square roots,
powers, percentages, unit conversions, and contextual resolution ("just do the maths").
"""

import re
import ast
import math
import operator
from typing import Dict, Any, Optional
from .base_skill import BaseSkill

# Supported mathematical operators
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def _safe_eval(node):
    """Safely evaluates an abstract syntax tree (AST) expression without using unsafe eval()."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Unsupported constant type")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type in _SAFE_OPERATORS:
            left = _safe_eval(node.left)
            right = _safe_eval(node.right)
            return _SAFE_OPERATORS[op_type](left, right)
        raise ValueError(f"Unsupported operator: {op_type}")
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[op_type](_safe_eval(node.operand))
        raise ValueError(f"Unsupported unary operator: {op_type}")
    raise ValueError("Invalid math expression")


class CalculatorSkill(BaseSkill):
    name = "Calculator & Unit Converter"
    description = "Evaluates arithmetic, square roots, powers, and unit conversions (Celsius/Fahrenheit, km/miles)."
    triggers = [
        "calculate", "what is", "how much is", "convert", "square root", "sqrt",
        "+", "-", "*", "/", "divided by", "times", "plus", "minus", "maths", "math",
        "celsius", "fahrenheit", "km to miles", "miles to km"
    ]
    author = "Z.O.E Core Team"
    version = "1.1.0"

    def can_handle(self, message: str) -> bool:
        msg = message.lower().strip()
        
        # 1. Check for unit conversions
        if ("convert" in msg and any(u in msg for u in ["celsius", "fahrenheit", "km", "miles", "c to f", "f to c"])) or \
           any(phrase in msg for phrase in ["c to f", "f to c", "celsius to fahrenheit", "fahrenheit to celsius"]):
            return True

        # 2. Check for square root / powers / roots
        if any(term in msg for term in ["square root", "sqrt", "cube root", "cbrt", "squared", "cubed", "power of", "to the power"]):
            if any(ch.isdigit() for ch in msg):
                return True

        # 3. Check for contextual math requests: "just do the maths", "do the math", "calculate it"
        if any(phrase in msg for phrase in [
            "just do the maths", "do the maths", "just do the math", "do the math",
            "calculate it", "what is the answer", "do the calculation", "compute it"
        ]):
            return True

        # 4. Check for arithmetic questions like "what is 15 * 8?" or "calculate 45 + 12"
        if ("what is" in msg or "calculate" in msg or "how much is" in msg or "solve" in msg or "compute" in msg) and \
           any(ch.isdigit() for ch in msg) and \
           any(op in msg for op in ["+", "-", "*", "/", "plus", "minus", "times", "divided by", "x", "^", "%"]):
            return True

        # 5. Direct standalone math expressions like "145 + 23", "12 * 8"
        if re.match(r'^\s*[-+]?[0-9.]+\s*[\+\-\*\/\^x×÷]\s*[-+]?[0-9.]+', msg):
            return True

        return False

    def execute(self, message: str, context: Optional[Dict[str, Any]] = None) -> str:
        msg = message.lower().strip()

        # 0. Contextual resolution: "just do the maths", "do the math"
        if any(phrase in msg for phrase in [
            "just do the maths", "do the maths", "just do the math", "do the math",
            "calculate it", "what is the answer", "do the calculation", "compute it"
        ]):
            if context and "history" in context:
                for past_turn in reversed(context["history"]):
                    if isinstance(past_turn, dict) and past_turn.get("role") == "user":
                        past_msg = past_turn.get("content", "").lower()
                        if any(k in past_msg for k in ["square root", "sqrt", "+", "-", "*", "/", "times", "plus", "minus", "divided by"]):
                            return self.execute(past_msg, context=None)
                    elif isinstance(past_turn, (list, tuple)) and len(past_turn) == 2:
                        past_msg = str(past_turn[0]).lower()
                        if any(k in past_msg for k in ["square root", "sqrt", "+", "-", "*", "/", "times", "plus", "minus", "divided by"]):
                            return self.execute(past_msg, context=None)

        # 1. Temperature Conversion: Celsius <-> Fahrenheit
        c_to_f_match = re.search(r'([-\d.]+)\s*(?:degrees?\s*)?(?:c|celsius)\s*(?:to|in)\s*(?:f|fahrenheit)', msg)
        if c_to_f_match:
            try:
                c = float(c_to_f_match.group(1))
                f = (c * 9 / 5) + 32
                return f"{c:g} degrees Celsius is {f:g} degrees Fahrenheit."
            except Exception:
                pass

        f_to_c_match = re.search(r'([-\d.]+)\s*(?:degrees?\s*)?(?:f|fahrenheit)\s*(?:to|in)\s*(?:c|celsius)', msg)
        if f_to_c_match:
            try:
                f = float(f_to_c_match.group(1))
                c = (f - 32) * 5 / 9
                return f"{f:g} degrees Fahrenheit is {c:g} degrees Celsius."
            except Exception:
                pass

        # 2. Distance Conversion: km <-> miles
        km_to_mi_match = re.search(r'([\d.]+)\s*(?:km|kilometres?|kilometers?)\s*(?:to|in)\s*miles?', msg)
        if km_to_mi_match:
            try:
                km = float(km_to_mi_match.group(1))
                miles = km * 0.621371
                return f"{km:g} kilometers is approximately {miles:.2f} miles."
            except Exception:
                pass

        mi_to_km_match = re.search(r'([\d.]+)\s*miles?\s*(?:to|in)\s*(?:km|kilometres?|kilometers?)', msg)
        if mi_to_km_match:
            try:
                miles = float(mi_to_km_match.group(1))
                km = miles / 0.621371
                return f"{miles:g} miles is approximately {km:.2f} kilometers."
            except Exception:
                pass

        # 3. Square Root: "square root of 145", "sqrt(145)", "sqrt of 145"
        sqrt_match = re.search(r'(?:square\s+root\s+of|sqrt\s+of|sqrt)\s*([-\d.]+)', msg)
        if sqrt_match:
            try:
                val = float(sqrt_match.group(1))
                if val < 0:
                    imag = math.sqrt(abs(val))
                    return f"The square root of {val:g} is an imaginary number, approximately {imag:.4f}i."
                res = math.sqrt(val)
                if res.is_integer():
                    return f"The square root of {val:g} is {int(res)}."
                return f"The square root of {val:g} is approximately {res:.4f}."
            except Exception:
                pass

        # 4. Cube Root: "cube root of 27"
        cbrt_match = re.search(r'(?:cube\s+root\s+of|cbrt\s+of|cbrt)\s*([-\d.]+)', msg)
        if cbrt_match:
            try:
                val = float(cbrt_match.group(1))
                res = math.cbrt(val) if hasattr(math, 'cbrt') else (val ** (1/3))
                if res.is_integer():
                    return f"The cube root of {val:g} is {int(res)}."
                return f"The cube root of {val:g} is approximately {res:.4f}."
            except Exception:
                pass

        # 5. Arithmetic Evaluation
        clean_expr = msg
        for prefix in ["what is", "calculate", "how much is", "solve", "please", "can you", "compute", "evaluate"]:
            clean_expr = clean_expr.replace(prefix, "")

        clean_expr = clean_expr.replace("?", "").replace("!", "").strip()
        clean_expr = clean_expr.replace("times", "*").replace("multiplied by", "*")
        clean_expr = clean_expr.replace("divided by", "/").replace("over", "/")
        clean_expr = clean_expr.replace("plus", "+").replace("minus", "-")
        clean_expr = clean_expr.replace("x", "*").replace("^", "**")

        # Sanitize so only digits, decimals, operators, and parentheses remain
        sanitized = re.sub(r'[^0-9+\-*/(). ]', '', clean_expr).strip()
        if not sanitized:
            return "I couldn't detect a valid mathematical expression to calculate."

        try:
            tree = ast.parse(sanitized, mode='eval')
            result = _safe_eval(tree.body)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            elif isinstance(result, float):
                result = round(result, 4)
            return f"{sanitized} equals {result}."
        except ZeroDivisionError:
            return "Division by zero is undefined."
        except Exception:
            return "I had trouble calculating that expression. Please check the format."
