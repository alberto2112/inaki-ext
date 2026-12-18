"""math_calculator — Realiza cálculos matemáticos: aritmética, álgebra, trigonometría, logaritmos, exponenciales, y evaluaciones de expresiones matemáticas."""

from __future__ import annotations

import ast
import logging
import math
import operator

from inaki.tools import ITool, ToolResult

logger = logging.getLogger(__name__)

# Nombres permitidos para evaluar expresiones. Constantes (no-callables) y
# funciones matemáticas (callables). El walker SOLO resuelve nombres que estén
# acá: cualquier otro identificador es rechazado.
_SAFE_NAMES = {
    # Constantes
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
    "nan": math.nan,
    # Funciones
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "degrees": math.degrees,
    "radians": math.radians,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "pow": pow,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "comb": math.comb,
    "perm": math.perm,
    "hypot": math.hypot,
    "modf": math.modf,
    "fmod": math.fmod,
    "fabs": math.fabs,
    "copysign": math.copysign,
    "isclose": math.isclose,
    "isfinite": math.isfinite,
    "isinf": math.isinf,
    "isnan": math.isnan,
    "erf": math.erf,
    "erfc": math.erfc,
    "gamma": math.gamma,
    "lgamma": math.lgamma,
}

# Operadores permitidos: nodo AST → función de `operator`. Lo que no esté acá
# (p.ej. desplazamientos de bits, matmul) se rechaza con un mensaje claro.
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_COMPARE_OPS = {
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}

# Guard defensivo barato contra DoS por exponenciación gigante: `2 ** 10**9`
# congelaría el daemon. No pretende ser exhaustivo (factorial(1e6) también es
# caro) — cubre el caso más obvio y trivial de disparar.
_MAX_EXPONENT = 1000


class _UnsafeExpression(Exception):
    """La expresión contiene un nodo u operación que el evaluador no permite."""


def _eval_node(node: ast.AST) -> object:
    """Evalúa recursivamente un nodo del AST contra el whitelist.

    Seguro por construcción: NO existe rama para `ast.Attribute`, `ast.Subscript`,
    `ast.Lambda`, comprehensions, etc. Sin acceso a atributos ni a nombres fuera
    de `_SAFE_NAMES`, no hay forma de trepar a `__class__`/`__subclasses__` ni de
    alcanzar builtins. Todo nodo no contemplado cae en el `raise` final.
    """
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, complex)):
            return node.value
        raise _UnsafeExpression(f"constante no permitida: {node.value!r}")

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise _UnsafeExpression(f"operador no permitido: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if type(node.op) is ast.Pow and isinstance(right, (int, float)) and abs(right) > _MAX_EXPONENT:
            raise _UnsafeExpression(f"exponente demasiado grande (máx {_MAX_EXPONENT})")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise _UnsafeExpression(f"operador unario no permitido: {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left)
        for op_node, comparator in zip(node.ops, node.comparators):
            op = _COMPARE_OPS.get(type(op_node))
            if op is None:
                raise _UnsafeExpression(f"comparador no permitido: {type(op_node).__name__}")
            right = _eval_node(comparator)
            if not op(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _UnsafeExpression("solo se permiten llamadas a funciones matemáticas por nombre")
        func = _SAFE_NAMES.get(node.func.id)
        if func is None or not callable(func):
            raise _UnsafeExpression(f"función no permitida: {node.func.id}")
        if node.keywords:
            raise _UnsafeExpression("no se permiten argumentos con nombre")
        args = [_eval_node(arg) for arg in node.args]  # `*args` (ast.Starred) cae en el raise final
        return func(*args)

    if isinstance(node, ast.Name):
        value = _SAFE_NAMES.get(node.id)
        if value is None or callable(value):
            # callable → es una función; solo es válida llamándola, no como valor suelto.
            raise _UnsafeExpression(f"nombre no permitido: {node.id}")
        return value

    raise _UnsafeExpression(f"construcción no permitida: {type(node).__name__}")


class MathCalculatorTool(ITool):
    name = "math_calculator"
    description = "Realiza cálculos matemáticos: aritmética, álgebra, trigonometría, logaritmos, exponenciales, y evaluaciones de expresiones matemáticas. Usa esta tool cuando necesites hacer cálculos precisos que no quieras hacer mentalmente."
    parameters_schema = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Expresión matemática a evaluar. Soporta aritmética, funciones (sqrt, sin, log...), constantes (pi, e) y comparaciones. Ej: '2+2', 'sqrt(16)', 'sin(pi/2)', 'log(100,10)', '3**4 + 5*2', '2 > 1'",
            },
            "precision": {
                "type": "integer",
                "description": "Número de decimales en el resultado (default: 6)",
                "default": 6,
            },
        },
        "required": ["expression"],
    }

    async def execute(self, **kwargs) -> ToolResult:
        expression = kwargs.get("expression", "")

        if not expression or not isinstance(expression, str):
            return ToolResult(
                tool_name="math_calculator",
                output="",
                success=False,
                error="El parámetro 'expression' es obligatorio y debe ser un string.",
            )

        try:
            precision = int(kwargs.get("precision", 6))
        except (TypeError, ValueError):
            precision = 6

        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as e:
            return ToolResult(
                tool_name="math_calculator",
                output="",
                success=False,
                error=f"Error de sintaxis en la expresión: {e}",
            )

        try:
            result = _eval_node(tree)
        except _UnsafeExpression as e:
            return ToolResult(
                tool_name="math_calculator",
                output="",
                success=False,
                error=(
                    f"Expresión no permitida ({e}). Solo se aceptan números, operadores "
                    "(+, -, *, /, %, **, //), comparaciones, paréntesis y funciones matemáticas."
                ),
            )
        except (ArithmeticError, ValueError) as e:
            # ZeroDivisionError, OverflowError, dominio inválido (sqrt(-1)), etc.
            return ToolResult(
                tool_name="math_calculator",
                output="",
                success=False,
                error=f"Error al evaluar la expresión: {e}",
            )
        except Exception as e:  # noqa: BLE001 — red de seguridad: nunca propagar fuera de la tool.
            logger.exception("math_calculator: error inesperado evaluando %r", expression)
            return ToolResult(
                tool_name="math_calculator",
                output="",
                success=False,
                error=f"Error al evaluar la expresión: {e}",
            )

        # Formateo. OJO: bool es subclase de int en Python, por eso se chequea
        # PRIMERO — si no, una comparación devolvería "1"/"0" en vez de "True"/"False".
        if isinstance(result, bool):
            output = str(result)
        elif isinstance(result, int):
            output = str(result)
        elif isinstance(result, float):
            output = str(round(result, precision))
        else:
            # complex, tuplas (modf), etc.
            output = str(result)

        return ToolResult(tool_name="math_calculator", output=output, success=True)
