"""Safe calculator tool.

The calculator parses the expression with ast.parse(mode="eval") and walks a
strict allowlist of arithmetic nodes and math functions. It never calls eval()
or exec() and never exposes Python names, attributes or calls beyond the
allowlist. Length, AST complexity, depth, exponent, intermediate magnitude and
result size limits are checked before expensive operations.
"""

import ast
import math

from documind.agent.base import TOOL_CALCULATOR, ToolError, ToolResult

MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 60
MAX_AST_DEPTH = 16
MAX_ABS_EXPONENT = 100
MAX_ABS_VALUE = 1e12
MAX_LOG10_VALUE = math.log10(MAX_ABS_VALUE)
MAX_EXP_ARGUMENT = math.log(MAX_ABS_VALUE)

ALLOWED_FUNCTIONS = (
    "abs",
    "ceil",
    "cos",
    "exp",
    "floor",
    "log",
    "log10",
    "log2",
    "round",
    "sin",
    "sqrt",
    "tan",
)

_ALLOWED_FUNCTIONS = set(ALLOWED_FUNCTIONS)

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
)

_DISPLAY_FUNCTIONS = ", ".join(ALLOWED_FUNCTIONS)
_ERROR_LIMIT = (
    f"The result is too large. The calculator limit is {MAX_ABS_VALUE:.0e}."
)


def _check_text_limits(normalized: str) -> None:
    depth = 0
    max_depth = 0
    for character in normalized:
        if character == "(":
            depth += 1
            max_depth = max(max_depth, depth)
            if depth > MAX_AST_DEPTH:
                raise ToolError("The expression is nested too deeply.")
        elif character == ")":
            depth = max(0, depth - 1)
    if max_depth > MAX_AST_DEPTH:
        raise ToolError("The expression is nested too deeply.")


def _check_structure(tree: ast.AST) -> None:
    count = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal count
        if depth > MAX_AST_DEPTH:
            raise ToolError("The expression is nested too deeply.")
        if not isinstance(node, _ALLOWED_NODES):
            raise ToolError(
                f"Unsupported expression part: {type(node).__name__}. "
                "Only numbers, arithmetic operators and allowed math "
                "functions are accepted."
            )
        count += 1
        if count > MAX_AST_NODES:
            raise ToolError("The expression is too complex.")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ToolError("Only real numeric constants are allowed.")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ToolError("Only direct calls to allowed math functions are allowed.")
            if node.keywords:
                raise ToolError("Keyword arguments are not allowed.")
            name = node.func.id.lower()
            if name not in _ALLOWED_FUNCTIONS:
                raise ToolError(
                    f"Function '{node.func.id}' is not allowed. "
                    f"Allowed functions: {_DISPLAY_FUNCTIONS}."
                )
        if isinstance(node, ast.Name):
            if node.id.lower() not in _ALLOWED_FUNCTIONS:
                raise ToolError(
                    f"Name '{node.id}' is not allowed. Only numbers and allowed "
                    "math functions are allowed."
                )
        for child in ast.iter_child_nodes(node):
            walk(child, depth + 1)

    walk(tree, 0)


def _check_value(value) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError("Only real numeric results are supported.")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ToolError(_ERROR_LIMIT) from exc
    if not math.isfinite(number):
        raise ToolError("The result is not a finite number.")
    if abs(number) > MAX_ABS_VALUE:
        raise ToolError(_ERROR_LIMIT)
    return value


def _call_function(name: str, args: list) -> int | float:
    for arg in args:
        _check_value(arg)
    if name == "sqrt":
        if len(args) != 1:
            raise ToolError("sqrt() takes exactly one argument.")
        if args[0] < 0:
            raise ToolError("sqrt() needs a non-negative number.")
        return _check_value(math.sqrt(args[0]))
    if name == "sin":
        if len(args) != 1:
            raise ToolError("sin() takes exactly one argument.")
        return _check_value(math.sin(args[0]))
    if name == "cos":
        if len(args) != 1:
            raise ToolError("cos() takes exactly one argument.")
        return _check_value(math.cos(args[0]))
    if name == "tan":
        if len(args) != 1:
            raise ToolError("tan() takes exactly one argument.")
        return _check_value(math.tan(args[0]))
    if name in ("log", "log10", "log2"):
        if name == "log" and len(args) == 2:
            value, base = args
            if value <= 0:
                raise ToolError("log() needs a positive number.")
            if base <= 0 or base == 1:
                raise ToolError("log() base must be positive and not 1.")
            return _check_value(math.log(value, base))
        if len(args) != 1:
            raise ToolError(f"{name}() takes one argument (log also takes an optional base).")
        if args[0] <= 0:
            raise ToolError(f"{name}() needs a positive number.")
        if name == "log":
            return _check_value(math.log(args[0]))
        if name == "log10":
            return _check_value(math.log10(args[0]))
        return _check_value(math.log2(args[0]))
    if name == "exp":
        if len(args) != 1:
            raise ToolError("exp() takes exactly one argument.")
        if args[0] > MAX_EXP_ARGUMENT:
            raise ToolError("exp() result is too large.")
        return _check_value(math.exp(args[0]))
    if name == "floor":
        if len(args) != 1:
            raise ToolError("floor() takes exactly one argument.")
        return _check_value(math.floor(args[0]))
    if name == "ceil":
        if len(args) != 1:
            raise ToolError("ceil() takes exactly one argument.")
        return _check_value(math.ceil(args[0]))
    if name == "abs":
        if len(args) != 1:
            raise ToolError("abs() takes exactly one argument.")
        return _check_value(abs(args[0]))
    if name == "round":
        if len(args) not in (1, 2):
            raise ToolError("round() takes one or two arguments.")
        if len(args) == 1:
            return _check_value(round(args[0]))
        ndigits = args[1]
        if isinstance(ndigits, bool) or not isinstance(ndigits, int):
            raise ToolError("round() needs an integer number of digits.")
        if abs(ndigits) > 10:
            raise ToolError("round() digits must be between -10 and 10.")
        return _check_value(round(args[0], ndigits))
    raise ToolError(f"Function '{name}' is not allowed.")


def _power(left: int | float, right: int | float) -> int | float:
    if abs(right) > MAX_ABS_EXPONENT:
        raise ToolError(
            f"The exponent is too large. The limit is {MAX_ABS_EXPONENT}."
        )
    is_fractional = isinstance(right, float) and not float(right).is_integer()
    if left < 0 and is_fractional:
        raise ToolError("A negative base with a fractional exponent is not supported.")
    if left == 0 and right < 0:
        raise ToolError("Division by zero is not allowed.")
    if left != 0:
        # Check the expected magnitude before Python computes the power.
        log10_magnitude = float(right) * math.log10(abs(float(left)))
        if log10_magnitude > MAX_LOG10_VALUE:
            raise ToolError(_ERROR_LIMIT)
    try:
        result = left ** right
    except (OverflowError, ZeroDivisionError, ValueError) as exc:
        if isinstance(exc, ZeroDivisionError):
            raise ToolError("Division by zero is not allowed.") from exc
        raise ToolError(_ERROR_LIMIT if isinstance(exc, OverflowError) else "Invalid power operation.") from exc
    return _check_value(result)


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        return _check_value(node.value)
    if isinstance(node, ast.UnaryOp):
        value = _eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _check_value(+value)
        if isinstance(node.op, ast.USub):
            return _check_value(-value)
        raise ToolError("Unsupported unary operator.")
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return _check_value(left + right)
        if isinstance(node.op, ast.Sub):
            return _check_value(left - right)
        if isinstance(node.op, ast.Mult):
            if abs(float(left)) * abs(float(right)) > MAX_ABS_VALUE:
                raise ToolError(_ERROR_LIMIT)
            return _check_value(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ToolError("Division by zero is not allowed.")
            return _check_value(left / right)
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ToolError("Division by zero is not allowed.")
            return _check_value(left // right)
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ToolError("Division by zero is not allowed.")
            return _check_value(left % right)
        if isinstance(node.op, ast.Pow):
            return _power(left, right)
        raise ToolError("Unsupported binary operator.")
    if isinstance(node, ast.Call):
        args = [_eval_node(arg) for arg in node.args]
        return _call_function(node.func.id.lower(), args)
    if isinstance(node, ast.Name):
        raise ToolError(
            f"Name '{node.id}' is only allowed as a math function call."
        )
    raise ToolError("Unsupported expression.")


def normalize_expression(expression: str) -> str:
    """Normalise display characters without changing arithmetic meaning."""
    text = expression.strip()
    text = text.replace("^", "**")
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    return text


def evaluate_expression(expression: str) -> int | float:
    """Evaluate one arithmetic expression safely. Raises ToolError if invalid."""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("Type a mathematical expression.")
    if len(expression.strip()) > MAX_EXPRESSION_LENGTH:
        raise ToolError(
            f"The expression is too long. Maximum length is "
            f"{MAX_EXPRESSION_LENGTH} characters."
        )
    normalized = normalize_expression(expression)
    _check_text_limits(normalized)
    try:
        tree = ast.parse(normalized, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise ToolError("The expression is not valid arithmetic.") from exc
    _check_structure(tree)
    result = _eval_node(tree.body)
    result = _check_value(result)
    if isinstance(result, float) and result.is_integer() and abs(result) <= MAX_ABS_VALUE:
        return int(result)
    return result


def format_number(value: int | float) -> str:
    """Short, clean text for a numeric result."""
    if isinstance(value, int):
        return str(value)
    return format(value, ".12g")


def validate_arguments(arguments: dict) -> dict:
    expression = arguments.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("Type a mathematical expression for the calculator.")
    # Full validation catches syntax, limits and domain errors early.
    evaluate_expression(expression)
    return {"expression": expression.strip()}


def execute(arguments: dict, context: dict) -> ToolResult:
    expression = arguments["expression"]
    result = evaluate_expression(expression)
    formatted = format_number(result)
    answer_text = f"{expression} = {formatted}"
    return ToolResult(
        tool=TOOL_CALCULATOR,
        answer_text=answer_text,
        message=(
            "Calculator result from a safe AST evaluator with a strict "
            "allowlist. No eval() or exec() is used."
        ),
        mode_label="Safe calculator (AST allowlist)",
        data={
            "expression": expression,
            "normalized_expression": normalize_expression(expression),
            "result": result,
            "formatted_result": formatted,
            "limits": {
                "max_expression_length": MAX_EXPRESSION_LENGTH,
                "max_ast_nodes": MAX_AST_NODES,
                "max_ast_depth": MAX_AST_DEPTH,
                "max_abs_exponent": MAX_ABS_EXPONENT,
                "max_abs_value": MAX_ABS_VALUE,
            },
            "allowed_functions": list(ALLOWED_FUNCTIONS),
        },
    )


__all__ = [
    "ALLOWED_FUNCTIONS",
    "MAX_ABS_EXPONENT",
    "MAX_ABS_VALUE",
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "MAX_EXPRESSION_LENGTH",
    "evaluate_expression",
    "execute",
    "format_number",
    "normalize_expression",
    "validate_arguments",
]
