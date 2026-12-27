from __future__ import annotations

from .errors import control_refusal


import ast
import math
import operator
import re
from fractions import Fraction
from functools import lru_cache
from typing import Any, Callable, Literal, Mapping

import numpy as np
from numpy.typing import NDArray


_DEFAULTS = {
    "k": 1.0,
    "n": 4.0,
    "q": 0.995,
    "m": 0.85,
    "r": 0.4,
    "b": 0.2,
}

def _bounded_pow(base: Any, exponent: Any) -> float:
    """``pow`` for config expressions, evaluated in floating point.

    Python's integer power is exact and unbounded, so a nine-character
    expression such as ``10**10**7`` would spend seconds building a
    ten-million-digit integer before anything could reject it -- one line in a
    shared config could stall a preview or solve worker. Evaluating in floating
    point turns every such request into an immediate overflow instead, and
    changes nothing a geometry parameter can legitimately need (the result is
    converted to ``float`` anyway).
    """

    try:
        return float(base) ** float(exponent)
    except OverflowError as exc:
        raise ValueError(
            f"exponentiation {base!r} ** {exponent!r} overflows"
        ) from exc


def _superformula(m: float, n1: float, n2: float, n3: float,
                  a: float, b: float, p: float) -> float:
    """ATH sf(m, n1, n2, n3, a, b, p), verified by V2026-09a exports."""
    return (abs(math.cos(m * p / 4) / a) ** n2
            + abs(math.sin(m * p / 4) / b) ** n3) ** (-1 / n1)


def _c99_round(x: float) -> float:
    # Adding 0.5 can round a value just below the tie up to the tie itself.
    if not math.isfinite(x):
        return x
    magnitude = abs(x)
    integral = math.floor(magnitude)
    return math.copysign(integral + (magnitude - integral >= 0.5), x)


def _fma_fallback(x: float, y: float, z: float) -> float:
    """Single rounding for finite inputs on Python versions before 3.13."""
    if not all(math.isfinite(v) for v in (x, y, z)):
        return x * y + z
    return float(Fraction(x) * Fraction(y) + Fraction(z))


def _ath_transition_up(start: float, end: float, power: float, x: float) -> float:
    """ATH's ``trwu``: 0 below ``start``, 1 from ``end`` on, and a power of a quarter sine between."""
    if x < start:
        return 0.0
    if x >= end:  # also a plain step at ``start`` when ``end`` is not above it
        return 1.0
    return _bounded_pow(math.sin(math.pi / 2.0 * (x - start) / (end - start)), power)


def _ath_transition_down(start: float, end: float, power: float, x: float) -> float:
    """ATH's ``trwd``: 1 below ``start``, 0 from ``end`` on, and a power of a quarter cosine between."""
    if x < start:
        return 1.0
    if x >= end:
        return 0.0
    return _bounded_pow(math.cos(math.pi / 2.0 * (x - start) / (end - start)), power)


_EVAL_GLOBALS = {
    "__builtins__": {},
    "abs": abs,
    "min": min,
    "max": max,
    "pow": _bounded_pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    **{name: getattr(math, name) for name in (
        "acosh", "asinh", "atanh", "ceil", "copysign", "cosh", "erf", "erfc",
        "exp", "expm1", "floor", "fmod", "gamma", "hypot", "ldexp", "lgamma",
        "log", "log10", "log1p", "log2", "nextafter", "remainder", "sinh",
        "tanh", "trunc",
    )},
    "cbrt": getattr(math, "cbrt", lambda x: math.copysign(abs(x) ** (1 / 3), x)),
    "exp2": getattr(math, "exp2", lambda x: 2.0 ** x),
    "deg": math.degrees,
    "rad": math.radians,
    "fdim": lambda x, y: max(x - y, 0.0),
    "fma": getattr(math, "fma", _fma_fallback),
    "logb": lambda x: abs(x) if not math.isfinite(x) else float(math.frexp(abs(x))[1] - 1) if x else math.log(0),
    # C converts the finite exponent to int by truncating toward zero.
    "ldexp": lambda x, exponent: math.ldexp(x, int(exponent)),
    "nearbyint": lambda x: float(round(x)),
    "round": _c99_round,
    "scalbn": lambda x, exponent: math.ldexp(x, int(exponent)),
    "sf": _superformula,
    "trwd": _ath_transition_down,
    "trwu": _ath_transition_up,
    "pi": math.pi,
    "e": math.e,
}

_EVAL_NAMES = {
    name: value for name, value in _EVAL_GLOBALS.items() if name != "__builtins__"
}
_EVAL_FUNCTIONS = {
    name: value for name, value in _EVAL_NAMES.items() if callable(value)
}
_EVAL_CONSTANTS = {
    name: value for name, value in _EVAL_NAMES.items() if not callable(value)
}
_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _bounded_pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_COMPARE_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


class _ParamExpressionValidator(ast.NodeVisitor):
    def visit_Expression(self, node: ast.Expression) -> None:
        self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric literals are allowed")

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if type(node.op) not in _BINARY_OPS:
            raise ValueError(f"unsupported operator {type(node.op).__name__}")
        self.visit(node.left)
        self.visit(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if type(node.op) not in _UNARY_OPS:
            raise ValueError(f"unsupported unary operator {type(node.op).__name__}")
        self.visit(node.operand)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise ValueError(f"unsupported boolean operator {type(node.op).__name__}")
        for value in node.values:
            self.visit(value)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        self.visit(node.body)
        self.visit(node.orelse)

    def visit_Compare(self, node: ast.Compare) -> None:
        self.visit(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            if type(op) not in _COMPARE_OPS:
                raise ValueError(f"unsupported comparison {type(op).__name__}")
            self.visit(comparator)

    def visit_Call(self, node: ast.Call) -> None:
        if node.keywords:
            raise ValueError("keyword arguments are not allowed")
        if not isinstance(node.func, ast.Name):
            raise ValueError("only direct whitelisted function calls are allowed")
        name = node.func.id
        if name in {"frexp", "modf"}:
            raise ValueError(f"function {name!r} returns two values and is not supported")
        if "__" in name or name not in _EVAL_FUNCTIONS:
            raise ValueError(f"unknown function {name!r}")
        for arg in node.args:
            self.visit(arg)

    def visit_Name(self, node: ast.Name) -> None:
        name = node.id
        if "__" in name:
            raise ValueError("dunder names are not allowed")
        if name == "p" or name in _EVAL_NAMES:
            return
        raise ValueError(f"unknown name {name!r}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        raise ValueError("attribute access is not allowed")

    def generic_visit(self, node: ast.AST) -> None:
        raise ValueError(f"unsupported expression node {type(node).__name__}")


_PARAM_EXPRESSION_VALIDATOR = _ParamExpressionValidator()


def _evaluator(node: ast.AST) -> Callable[[float], Any]:
    """A validated expression as a function of ``p``.

    The tree is walked once here instead of once for every value: a check of a
    whole turn asks for tens of thousands. The operations and their order are
    those of the text, so no value changes, and whatever cannot be evaluated is
    reported when it is asked for.
    """
    if isinstance(node, ast.Expression):
        return _evaluator(node.body)
    if isinstance(node, ast.Constant):
        value = node.value
        return lambda p: value
    if isinstance(node, ast.Name):
        if node.id == "p":
            return lambda p: p
        if node.id in _EVAL_CONSTANTS:
            constant = _EVAL_CONSTANTS[node.id]
            return lambda p: constant
        message = f"name {node.id!r} is not a numeric value"

        def not_a_number(p: float) -> Any:
            raise ValueError(message)
        return not_a_number
    if isinstance(node, ast.BinOp):
        operation, left_of, right_of = _BINARY_OPS[type(node.op)], _evaluator(node.left), _evaluator(node.right)
        return lambda p: operation(left_of(p), right_of(p))
    if isinstance(node, ast.UnaryOp):
        sign, operand = _UNARY_OPS[type(node.op)], _evaluator(node.operand)
        return lambda p: sign(operand(p))
    if isinstance(node, ast.BoolOp):
        parts = [_evaluator(value) for value in node.values]
        stops_at = isinstance(node.op, ast.Or)

        def boolean(p: float) -> Any:
            for part in parts:
                result = part(p)
                if bool(result) is stops_at:
                    break
            return result
        return boolean
    if isinstance(node, ast.IfExp):
        test, body, orelse = _evaluator(node.test), _evaluator(node.body), _evaluator(node.orelse)
        return lambda p: body(p) if test(p) else orelse(p)
    if isinstance(node, ast.Compare):
        first = _evaluator(node.left)
        rest = [(_COMPARE_OPS[type(op)], _evaluator(comparator)) for op, comparator in zip(node.ops, node.comparators)]

        def compare(p: float) -> bool:
            left = first(p)
            for holds, right_of in rest:
                right = right_of(p)
                if not holds(left, right):
                    return False
                left = right
            return True
        return compare
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("only direct whitelisted function calls are allowed")
        function = _EVAL_FUNCTIONS[node.func.id]
        arguments = [_evaluator(argument) for argument in node.args]
        if len(arguments) == 1:
            argument = arguments[0]
            return lambda p: function(argument(p))
        return lambda p: function(*[argument(p) for argument in arguments])
    raise ValueError(f"unsupported expression node {type(node).__name__}")


@lru_cache(maxsize=128)
def _validated_param_expression(expr: str) -> Callable[[float], Any]:
    """Share one validated expression across the existing scalar evaluations."""
    if "__" in expr:
        raise ValueError("dunder names are not allowed")
    tree = ast.parse(expr, mode="eval")
    _PARAM_EXPRESSION_VALIDATOR.visit(tree)
    return _evaluator(tree)


@lru_cache(maxsize=16384)
def _eval_text_param(text: str, p: float) -> float:
    try:
        return float(text)
    except ValueError:
        pass
    expr = text.replace("^", "**")
    try:
        return float(_validated_param_expression(expr)(p))
    except Exception as exc:
        # Name the reason when it is ours to give (an overflowing power, an
        # unknown name); arithmetic faults keep the plain message.
        reason = f": {exc}" if isinstance(exc, ValueError) and str(exc) else ""
        raise control_refusal(f"invalid parameter expression {text!r}{reason}", 'Profile', "Correct the expression in the edited parameter; use numbers, p and the supported math functions.", message="A parameter expression could not be evaluated.") from exc


def eval_param(value: Any, p: float = 0.0, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return float(default)
    return _eval_text_param(text, float(p))


# ATH matches an automatic source-cap radius to the "(average) throat opening
# angle" (Ath 4.8.2 User Guide p.22). Measured against ATH's own meshes for four
# designs with an azimuthally varying a0 (the 250906asro* family), that average
# is the plain arithmetic mean of a0 over one full turn: inverting the cap height
# ATH built recovers the mean to 0.004 deg, while a0 at p=0, (H+V)/2,
# mean(1/sin a0) and mean(sin a0) all miss by degrees.
#
# 144 samples is exact to well under ATH's own precision even for absurdly peaked
# expressions (sin(p)**256 lands within 1e-5 deg), and the count is fixed rather
# than derived from the mesh density so the eval cache stays warm across previews.
AZIMUTHAL_MEAN_SAMPLES = 144


def azimuthal_mean(
    value: Any, default: float = 0.0, *, samples: int = AZIMUTHAL_MEAN_SAMPLES
) -> float:
    """Mean of a possibly p-dependent parameter over one full turn of azimuth."""

    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return float(default)
    try:
        return float(text)
    except ValueError:
        pass
    step = 2.0 * math.pi / samples
    return math.fsum(_eval_text_param(text, i * step) for i in range(samples)) / samples


def _deg(value: Any, p: float = 0.0, default: float = 0.0) -> float:
    return math.radians(eval_param(value, p, default))


def _osse_undefined_message(z: float, p: float, a_deg: float, a0_deg: float) -> str:
    return (
        f"the OS-SE profile is undefined at phi={math.degrees(p) % 360.0:.1f} deg, "
        f"z={z:.4g} mm: with throat angle a0={a0_deg:g} deg and coverage angle "
        f"a={a_deg:g} deg its throat term takes the square root of a negative "
        "number (a negative a0 steeper than the coverage angle closes the "
        "profile); reduce |a0| or widen a"
    )


def _osse_radius_by_coverage(
    z: float, p: float, params: Mapping[str, Any], *, r0: float, a0_deg: float
) -> Callable[[float], float]:
    """The OSSE radius at one station as a function of the coverage angle alone.

    The search for a guiding curve's angle asks for dozens of angles at one
    station. Everything else is worked out once, in the same order of
    operations, so every radius keeps its last bit.
    """

    L = eval_param(params.get("L"), p, 120.0)
    k = eval_param(params.get("k"), p, _DEFAULTS["k"])
    n = eval_param(params.get("n"), p, _DEFAULTS["n"])
    q = eval_param(params.get("q"), p, _DEFAULTS["q"])
    s = eval_param(params.get("s"), p, 0.0)
    without_coverage = (k * r0) ** 2 + 2 * k * r0 * z * math.tan(math.radians(a0_deg))
    z_squared = z**2
    terminated = not (z <= 0 or n <= 0 or q <= 0 or L <= 0)
    term: float | None = None

    def radius(a_deg: float) -> float:
        nonlocal term
        radicand = without_coverage + z_squared * (math.tan(math.radians(a_deg)) ** 2)
        if radicand < 0.0:
            raise control_refusal(_osse_undefined_message(z, p, a_deg, a0_deg), "Throat angle", "Increase Throat angle or shorten Horn length so the profile stays real through its full length.", message="The OSSE profile cannot form a real radius with this throat angle and length.")
        base = math.sqrt(radicand)
        base += r0 * (1 - k)
        if not terminated:
            return base
        if term is None:
            z_norm = q * z / L
            if z_norm > 1.0:
                term = s * L / q
            else:
                term = (s * L / q) * (1 - (1 - z_norm**n) ** (1 / n))
        return base + term

    return radius


def _osse_radius(z: float, p: float, params: Mapping[str, Any], *, r0: float, a_deg: float, a0_deg: float) -> float:
    return _osse_radius_by_coverage(z, p, params, r0=r0, a0_deg=a0_deg)(a_deg)


def _osse_radius_curve(
    z: NDArray[np.float64],
    p: float,
    params: Mapping[str, Any],
    *,
    r0: float,
    a_deg: float,
    a0_deg: float,
) -> NDArray[np.float64]:
    """Array form of :func:`_osse_radius` along one meridian.

    Same expressions in the same association order.  The two ``z``-dependent
    branches are evaluated on their own stations rather than everywhere and
    selected afterwards, because the superellipse term's ``(1 - z_norm**n)``
    is negative past saturation and would raise on the stations it does not
    apply to.
    """

    L = eval_param(params.get("L"), p, 120.0)
    k = eval_param(params.get("k"), p, _DEFAULTS["k"])
    n = eval_param(params.get("n"), p, _DEFAULTS["n"])
    q = eval_param(params.get("q"), p, _DEFAULTS["q"])
    s = eval_param(params.get("s"), p, 0.0)
    a = math.radians(a_deg)
    a0 = math.radians(a0_deg)

    radicand = (
        (k * r0) ** 2 + 2 * k * r0 * z * math.tan(a0) + (z**2) * (math.tan(a) ** 2)
    )
    negative = radicand < 0.0
    if negative.any():
        # The scalar path raises here (math.sqrt); NumPy would return NaN with
        # only a RuntimeWarning, and that NaN geometry travelled all the way
        # to OCC/gmsh before failing with an unrelated message.
        raise control_refusal(_osse_undefined_message(float(z[np.argmax(negative)]), p, a_deg, a0_deg), "Throat angle", "Increase Throat angle or shorten Horn length so the profile stays real through its full length.", message="The OSSE profile cannot form a real radius with this throat angle and length.")
    base = np.sqrt(radicand)
    base += r0 * (1 - k)
    if n <= 0 or q <= 0 or L <= 0:
        return base
    flared = z > 0
    if not flared.any():
        return base
    z_norm = q * z[flared] / L
    saturated = z_norm > 1.0
    term = np.full(z_norm.shape, s * L / q)
    below = ~saturated
    if below.any():
        term[below] = (s * L / q) * (1 - (1 - z_norm[below] ** n) ** (1 / n))
    base[flared] += term
    return base


def _parse_number_list(
    value: Any,
    *,
    separators: str = ",",
    flatten: bool = False,
    allow_scalar: bool = False,
    finite_only: bool = False,
    invalid: Literal["raise", "skip", "empty"] = "raise",
    evaluate: bool = True,
) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (int, float)):
        if not allow_scalar:
            return []
        number = float(value)
        return [number] if not finite_only or math.isfinite(number) else []
    if isinstance(value, str):
        text = value
        primary = separators[0] if separators else ","
        for separator in separators[1:]:
            text = text.replace(separator, primary)
        parts = [part.strip() for part in text.split(primary)]
    else:
        try:
            parts = list(value)
        except TypeError:
            return []
    out: list[float] = []
    for part in parts:
        if flatten and isinstance(part, (list, tuple)):
            out.extend(
                _parse_number_list(
                    part,
                    separators=separators,
                    flatten=True,
                    allow_scalar=True,
                    finite_only=finite_only,
                    invalid=invalid,
                    evaluate=evaluate,
                )
            )
            continue
        if part == "":
            continue
        try:
            number = float(eval_param(part, 0.0, 0.0) if evaluate else float(part))
        except (TypeError, ValueError):
            if invalid == "empty":
                return []
            if invalid == "skip":
                continue
            raise
        if finite_only and not math.isfinite(number):
            continue
        out.append(number)
    return out



def _lossless_key_value(value: Any, *, overflow_is_error: bool = False) -> Any:
    """Recursively coerce a param value into a *lossless*, hashable-as-JSON form.

    Shared by the ICW curve and FREEFORM geometry memo keys. ``json.dumps(...,
    default=str)`` stringified numpy arrays via ``str()``, which summarises large
    arrays ("[a b ... y z]") and rounds to ~8 significant figures -- so two
    genuinely different coefficient arrays could collapse to the SAME key and a
    memo would return a stale curve.

    Arrays and numeric sequences are encoded with their exact bytes (shape +
    dtype + ``tobytes().hex()``); mixed sequences and nested mappings recurse;
    numpy scalars become exact Python scalars; other scalars pass through.

    An integer too large for a float raises ``OverflowError`` from the array
    conversion. FREEFORM tolerates it (falls back to an element-wise key); the ICW
    memo key always propagated it, which ``overflow_is_error=True`` preserves.
    """
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return ["__ndarray__", list(array.shape), str(array.dtype), array.tobytes().hex()]
    if isinstance(value, (list, tuple)):
        try:
            array = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
        except (OverflowError, TypeError, ValueError) as exc:
            if overflow_is_error and isinstance(exc, OverflowError):
                raise
            return ["__seq__", [_lossless_key_value(item, overflow_is_error=overflow_is_error) for item in value]]
        if array.ndim >= 1:
            return ["__ndarray__", list(array.shape), str(array.dtype), array.tobytes().hex()]
        return ["__seq__", [_lossless_key_value(item, overflow_is_error=overflow_is_error) for item in value]]
    if isinstance(value, Mapping):
        return {
            str(key): _lossless_key_value(value[key], overflow_is_error=overflow_is_error)
            for key in sorted(value, key=str)
        }
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalise_formula(value: Any) -> str:
    raw = str(value or "OSSE").strip().upper().replace("_", "-")
    if raw == "ROSSE":
        raw = "R-OSSE"
    if raw not in {"OSSE", "R-OSSE", "LOOKUP", "ICW", "FREEFORM"}:
        raise ValueError(
            "formula must be OSSE, R-OSSE/ROSSE, LOOKUP, ICW, or FREEFORM, "
            f"got {value!r}"
        )
    return raw


_QUADRANTS_LEADING_INT_RE = re.compile(r"[+-]?\d+")


def _quadrants_leading_int(value: Any) -> int:
    """Read Mesh.Quadrants the way Ath does: as a leading integer.

    Ath parses the value with C ``atoi`` / Pascal ``Val`` semantics -- skip leading
    whitespace, take an optional sign and the run of digits that follows, and stop at
    the first non-digit (``0`` when there is no leading digit). Trailing junk is
    ignored, so ``"1234x" -> 1234`` and ``"1,2" -> 1``, while ``"x1234"``, ``""`` and
    ``None`` all read as ``0``. Crucially Ath does NOT reorder digits, so ``"21" ->
    21`` (a quarter model), never the set ``{1, 2}``. Verified against ath.exe under
    Wine over the full 1..1234 value sweep.
    """
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    match = _QUADRANTS_LEADING_INT_RE.match(str(value).strip())
    return int(match.group(0)) if match else 0


def _normalise_quadrants(value: Any) -> str:
    """Normalise Mesh.Quadrants to Ath's canonical coverage.

    Ath recognises exactly three integer values -- ``1234`` (full model, no
    symmetry), ``12`` (top half, xz mirror) and ``14`` (right half, yz mirror); every
    other value, including the missing/empty/garbage default of ``0``, is a
    quadrant-1 quarter model (both mirrors). We reproduce that mapping verbatim,
    including Ath's atoi parsing quirks (see :func:`_quadrants_leading_int`), so a
    mesher build and a real Ath run agree for every Mesh.Quadrants string. Unlike the
    earlier set-based logic this never raises and never reorders digits -- Ath itself
    silently treats unrecognised values as the quarter default.
    """
    n = _quadrants_leading_int(value)
    if n == 1234:
        return "1234"
    if n == 12:
        return "12"
    if n == 14:
        return "14"
    return "1"


def _symmetry_planes_for_quadrants(value: Any) -> tuple[str, ...]:
    return {
        "1": ("x", "y"),
        "12": ("y",),
        "14": ("x",),
    }.get(_normalise_quadrants(value), ())


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)
