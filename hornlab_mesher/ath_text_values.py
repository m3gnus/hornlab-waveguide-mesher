"""How ATH reads the values of a text config, for a fresh import.

ATH reads some settings as formulas and others as one leading number, limits
several of them, and passes over names that belong to another form of the
file. This module rewrites a fresh import to what ATH reads, so that the horn
is ATH's, and refuses by name what cannot be read that way. Measured on
exported walls of ATH V2026-09a, and of V2025-06 for the older form without a
profile block.

Saved designs must not pass through here: they keep the reading they had.
"""

from __future__ import annotations

import ast
import math
import re
from contextlib import contextmanager
from typing import Iterator, Mapping, MutableMapping, NamedTuple

from .errors import UserRefusal, ath_refusal, join_ath_refusals, with_remedy
from .profile_morph import ATH_MAX_MORPH_FIXED_PART, ATH_MAX_MORPH_TARGET_MM, ATH_MIN_MORPH_RATE

Note = tuple[str, str, str]

#: ATH's rounded-rectangle corner when Morph.CornerRadius is left out (User Guide 4.1.2).
ATH_DEFAULT_CORNER_MM = 35

_LEADING_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?", re.ASCII)


#: 1_000, 0b11 and 0o17, which the formula reader takes for numbers.
_FOREIGN_NUMBER = re.compile(r"(?<!\w)(?:0[bBoO]|\d[\w.]*_)", re.ASCII)


class _Limits(NamedTuple):
    low: float = -math.inf
    high: float = math.inf


#: Settings read as one leading number ("40+5" is 40, "x" is 0), with the
#: limits ATH applies to it.
_MORPH_NUMBERS = {
    "Morph.TargetWidth": _Limits(0, ATH_MAX_MORPH_TARGET_MM),
    "Morph.TargetHeight": _Limits(0, ATH_MAX_MORPH_TARGET_MM),
    "Morph.CornerRadius": _Limits(1, 250),
    "Morph.Rate": _Limits(ATH_MIN_MORPH_RATE, 10),
    "Morph.FixedPart": _Limits(0, ATH_MAX_MORPH_FIXED_PART),
}
_GCURVE_NUMBERS = {
    "GCurve.Width": _Limits(),
    "GCurve.AspectRatio": _Limits(),
    "GCurve.Rot": _Limits(0, 360),
    "GCurve.SE.n": _Limits(2, 40),
}
_SF_MEMBERS = ("a", "b", "m1", "m2", "n1", "n2", "n3")

#: Settings read as a formula of p.
_TOP_FORMULAS = ("Scale", "Scale.Z", "Rot", "Slot.Length", "Throat.Ext.Angle")
_FLAT_FORMULAS = ("Length", "Coverage.Angle", "Throat.Angle", "OS.k", "Term.s", "Term.n", "Term.q")
_BLOCK_FORMULAS = {
    "OSSE": ("L", "a", "a0", "k", "s", "n", "q", "s1", "s2"),
    "R-OSSE": ("R", "r0", "a", "a0", "k", "r", "m", "b", "q", "tmax", "s1", "s2"),
}
#: Names ATH knows in a formula. Ours has a few more; ATH stops at those.
_FORMULA_NAMES = frozenset(
    "p pi abs acos asin asinh atan atan2 atanh cbrt ceil copysign cos cosh deg erf erfc exp exp2 expm1 fdim "
    "floor fma fmod gamma hypot ldexp lgamma log log10 log1p log2 logb max min nearbyint nextafter pow rad remainder "
    "round scalbn sf sin sinh sqrt tan tanh trunc trwd trwu".split())

_LONG_NAMES = ("Length", "Coverage.Angle", "Throat.Angle", "Throat.Diameter", "OS.k", "OS.h", "Term.s", "Term.n",
               "Term.q", "Term.k")
_SHORT_NAMES = ("L", "R", "r0", "a", "a0", "k", "s", "n", "q", "h", "r", "m", "b", "tmax")
_PROFILE_CHOICE = ("Throat.Profile", "CircArc.Radius", "CircArc.TermAngle")
#: Horn settings this importer knows but ATH passes over in that place.
_PASSED_OVER = {
    "flat": ("OS.h", "Os.k", "Term.k", *_SHORT_NAMES),
    "OSSE": (*_LONG_NAMES, *_PROFILE_CHOICE, "R", "h", "r", "m", "b", "tmax"),
    "R-OSSE": (*_LONG_NAMES, *_PROFILE_CHOICE, "L", "h", "s", "n"),
}
#: The circle that Throat.Profile = 3 puts in place of the OS-SE curve.
_ARC_FORMULAS = ("CircArc.Radius", "CircArc.TermAngle")
#: What only shapes the OS-SE curve.
_CURVE_SETTINGS = ("Throat.Angle", "OS.k", "Term.s", "Term.n", "Term.q", "Slot.Length")
#: A formula that means 0 may miss it by a rounding error.
_BELOW_ZERO = -1e-9
#: A circular arc this near to a right angle hangs on the last digits of ATH's arithmetic.
_ARC_MARGIN_DEG = 1.0e-3
_AZIMUTHS = tuple(math.radians(5 * i) for i in range(72))


def _format(number: float) -> str:
    return repr(int(number)) if number == int(number) and abs(number) < 1e15 else repr(number)


def _leading_number(value: str) -> float:
    match = _LEADING_NUMBER.match(value.strip().strip('"').strip())
    return float(re.sub("[dD]", "e", match[0])) if match else 0.0


def _is_plain(value: str) -> bool:
    return _LEADING_NUMBER.fullmatch(value) is not None and "d" not in value.lower()


def _is_whole_number(value: str) -> bool:
    written = value.strip().strip('"').strip()
    return _is_plain(written) and float(written).is_integer()


def _formula_part(value: str) -> str:
    """The part ATH evaluates: up to ``--`` or a comma outside parentheses."""
    text = value.strip().strip('"').strip()
    text = text.split("--", 1)[0]
    depth = 0
    for index, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if char == "," and depth == 0:
            text = text[:index]
            break
    return text.strip()


#: A character inside a setting that looks like a space or a digit, or like nothing, but is no such thing to ATH.
_INVISIBLE = frozenset("\u200b\u200c\u200d\u2060\ufeff")
#: Text and paths of the author's own; no part of the horn.
_FREE_TEXT = ("Output", "Report", "GridExport", "MeshCmd", "GnuplotPath", "_")


def check_ath_text_characters(content: str) -> None:
    """Refuse a setting that holds a pasted space or digit of another alphabet.

    ATH stops at it or reads the number as 0, and in a name it passes over the
    setting. The text readers would take it for an ordinary space or digit.

    Also refuse a value that starts with a brace: ATH opens a block there and
    takes the settings after it into that block.
    """
    blocks: list[str] = []
    refusals: list[UserRefusal] = []
    for line in content.removeprefix("\ufeff").split("\n"):
        setting = line.split(";", 1)[0]
        name, equals, value = setting.partition("=")
        if setting.strip() == "}":
            blocks = blocks[:-1]
        elif equals and value.strip() == "{":
            blocks.append(name.strip())
        elif equals and value.strip().startswith("{") and not any(block.startswith(_FREE_TEXT) for block in blocks):
            raise ath_refusal(f"The line {' '.join(setting.split())} puts a brace {{ before its value. ATH starts a block "
                              "there and does not use the settings after it. Write the value without braces, or put each "
                              "setting of a block on a line of its own")
        if (not equals or any(block.startswith(_FREE_TEXT) for block in (*blocks, name.strip()))):
            continue
        if any(ord(char) > 127 and (char.isspace() or char.isdigit()) or char in _INVISIBLE for char in setting):
            plain = "".join(" " if char.isspace() else "" if char in _INVISIBLE else char for char in setting)
            refusals.append(ath_refusal(
                f"The line {' '.join(plain.split())} holds a space or digit that is not an ordinary one, which "
                "happens when text is pasted from a page or document. ATH does not read it as it looks. "
                "Type the line again"))
    if refusals:
        raise join_ath_refusals(refusals)


#: What ATH calculates with. Text the formula reader does not take at all keeps that reader's refusal.
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_COMPARISONS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq)
_NUMBER = frozenset({"number"})
_YES_OR_NO = frozenset({"yes", "no"})


class _AthStopsHere(Exception):
    pass


class _NotOurs(Exception):
    """The formula reader refuses this itself."""


def _formula_kinds(node: ast.AST, tested: bool = False) -> frozenset[str]:
    """What a part of a formula can come out as in ATH: a number, a yes, a no.

    ``tested`` says that an ``and`` or an ``or`` decides on the part's value.
    """

    def number(part: ast.AST) -> None:
        if _formula_kinds(part) != _NUMBER:
            raise _AthStopsHere("it cannot calculate with the answer of a comparison; write (p > 1 and 5 or 0) for a number")

    if isinstance(node, ast.BoolOp):
        *deciding, last = node.values
        kinds: frozenset[str] = frozenset()
        for part in deciding:
            kinds |= _formula_kinds(part, tested=True)
        going_on = kinds - {"no"} if isinstance(node.op, ast.And) else kinds & {"no"}
        return (kinds - going_on) | _formula_kinds(last, tested) if going_on else kinds
    if isinstance(node, ast.Compare):
        if any(isinstance(op, ast.NotEq) for op in node.ops):
            raise _AthStopsHere("it does not know !=")
        if not all(isinstance(op, _COMPARISONS) for op in node.ops):
            raise _NotOurs
        if len(node.ops) > 1:
            raise _AthStopsHere("it compares only two values at a time; join two comparisons with and")
        number(node.left)
        number(node.comparators[0])
        return _YES_OR_NO
    if isinstance(node, ast.IfExp):
        raise _AthStopsHere("it does not know if and else; write (p > 1 and 45 or 40)")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        raise _AthStopsHere("it does not accept a + sign in front of a number")
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ARITHMETIC):
        number(node.left)
        number(node.right)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        number(node.operand)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        for argument in node.args:
            number(argument)
    elif not (isinstance(node, ast.Constant) and type(node.value) in {int, float} or isinstance(node, ast.Name)):
        raise _NotOurs
    if tested and any(abs(value) < 1.0e-9 for value in _values(ast.unparse(node))):
        part = ast.unparse(node).replace("**", "^")
        raise _AthStopsHere(f"ATH takes {part} in front of \"and\" or \"or\" for a yes also where it is 0, and this import takes "
                            f"0 for a no. Write a comparison there, for example {part} > 0")
    return _NUMBER


def _check_formula(name: str, value: str) -> None:
    """Refuse a formula ATH stops at. Malformed ones keep their own refusal."""
    if _is_plain(value) and not value.startswith("+"):
        return
    reason = None
    try:
        tree = ast.parse(value.replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError):
        tree = None
    if "**" in value:
        reason = "it does not know **; write ^ for a power"
    elif not value.isascii():
        reason = "it holds a character that is not part of a formula"
    elif "#" in value:
        reason = "it does not know #; write ; in front of a remark"
    elif _FOREIGN_NUMBER.search(value):
        reason = "it does not know a number written like that"
    elif tree is not None:
        # frexp and modf give two values; the formula reader says so.
        unknown = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
                         - _FORMULA_NAMES - {"frexp", "modf"})
        if unknown:
            reason = "it does not know " + ", ".join(unknown)
        else:
            try:
                if _formula_kinds(tree.body) != _NUMBER:
                    reason = "it gives the answer of a comparison and not a number"
            except _AthStopsHere as stop:
                reason = str(stop)
            except _NotOurs:
                pass
    if not value:
        reason = "it holds no number"
    if reason:
        raise ath_refusal(f"ATH cannot read {name} = {value}: {reason}")


class _Reader:
    def __init__(self) -> None:
        self.notes: list[Note] = []
        self.refusals: list[UserRefusal] = []

    @contextmanager
    def check(self, items: MutableMapping[str, str] | None = None, key: str = "") -> Iterator[None]:
        """Keep a refusal and go on, so that one message names every fault of the text.

        The refused setting is left out of ``items``: what comes after must not
        judge it a second time.
        """
        try:
            yield
        except UserRefusal as refusal:
            self.refusals.append(refusal)
            if items is not None:
                items.pop(key, None)

    def drop(self, items: MutableMapping[str, str], key: str, note: str, *, name: str | None = None) -> None:
        self.notes.append((name or key, items.pop(key), note))

    def number(self, items: MutableMapping[str, str], key: str, limits: _Limits = _Limits(),
               *, name: str | None = None) -> float:
        name = name or key
        written = items[key]
        read = _leading_number(written)
        used = min(max(read, limits.low), limits.high)
        if used != read:
            self.notes.append((name, written, f"ATH limits {name} and uses {_format(used)}. So does this import."))
        elif not _is_plain(written.strip()):
            if re.sub(r'["\s]', "", written) != _format(read):
                self.notes.append((name, written, f"ATH reads only the number at the start of {name} and uses "
                                                  f"{_format(used)}. So does this import."))
        else:
            return used
        items[key] = _format(used)
        return used

    def formula(self, items: MutableMapping[str, str], key: str, *, name: str | None = None) -> None:
        name = name or key
        written = items[key]
        read = _formula_part(written)
        _check_formula(name, read)
        if not all(map(math.isfinite, _values(read))):
            raise ath_refusal(f"{name} = {written} gives no finite number")
        if read != written:
            if read != written.strip().strip('"').strip():
                self.notes.append((name, written, f"ATH reads {name} up to -- or a comma and uses {read}. "
                                                  "So does this import."))
            items[key] = read

    def switch(self, items: MutableMapping[str, str], key: str) -> None:
        """ATH's yes is exactly 1, true or yes; everything else is no."""
        written = items[key]
        used = "1" if written.strip().strip('"').strip() in {"1", "true", "yes"} else "0"
        if used == "0" and written.strip().lower() not in {"0", "no", "false", "off", ""}:
            self.notes.append((key, written, f"ATH reads {key} = {written} as no. So does this import. "
                                             "Write 1 for yes."))
        items[key] = used


    def choice(self, items: MutableMapping[str, str], key: str, used: int) -> None:
        if _leading_number(items[key]) != used or not _is_plain(items[key].strip().strip('"').strip()):
            self.notes.append((key, items[key], f"ATH reads only the whole number at the start of {key} and uses "
                                                f"{used}. So does this import."))
        items[key] = str(used)

    def dormant(self, items: MutableMapping[str, str], prefix: str, switch: str, what: str,
                *, state: str = "0") -> None:
        """Leave out what is no plain number under a switch that is off; ATH never reads it."""
        for key in [key for key in items if key.startswith(prefix) and key != switch]:
            parts = items[key].split(",") if key == "GCurve.SF" else [items[key]]
            if not all(_is_plain(part.strip()) for part in parts):
                self.drop(items, key, f"ATH builds no {what} with {switch} = {state}, and does not read {key} then.")


def largest_corner(side: float) -> float:
    """The largest corner radius in tenths of a millimetre below half of a side."""
    return max(1, math.ceil(5 * side) - 1) / 10


def oversized_corner(corner: float, side_name: str, side: float, *, left_out: bool = False) -> str:
    written = " (ATH's value when it is left out)" if left_out else ""
    return (f"Morph.CornerRadius = {_format(corner)}{written} is more than half of {side_name}, and "
            f"a match with ATH has not been shown for that. Use at most {_format(largest_corner(side))}")


def _choice(items: Mapping[str, str], key: str) -> int:
    return int(_leading_number(items.get(key, "0")))


def _read_morph(reader: _Reader, flat: MutableMapping[str, str]) -> None:
    if "Morph.TargetShape" not in flat:
        for key in [key for key in flat if key in _MORPH_NUMBERS or key == "Morph.AllowShrinkage"]:
            reader.drop(flat, key, "ATH builds no morph without Morph.TargetShape.")
        return
    written, shape = flat["Morph.TargetShape"], _choice(flat, "Morph.TargetShape")
    if shape not in {0, 1, 2} or (shape == 0 and _LEADING_NUMBER.match(written.strip().strip('"').strip()) is None):
        raise ath_refusal(f"Morph.TargetShape = {written} is not supported: ATH knows 0 (none), 1 (rectangle) and "
                          f"2 (circle), and builds no morph for {written or 'an empty value'}")
    reader.choice(flat, "Morph.TargetShape", shape)
    if shape == 0:
        reader.dormant(flat, "Morph.", "Morph.TargetShape", "morph")
        return
    for key, limits in _MORPH_NUMBERS.items():
        if key in flat:
            reader.number(flat, key, limits)
    if "Morph.AllowShrinkage" in flat:
        reader.switch(flat, "Morph.AllowShrinkage")


def _read_guiding_curve(reader: _Reader, flat: MutableMapping[str, str], formula: str) -> None:
    keys = [key for key in flat if key.startswith("GCurve.")]
    if not keys:
        return
    kind = _choice(flat, "GCurve.Type")
    if kind not in {0, 1, 2}:
        with reader.check():
            raise ath_refusal(f"GCurve.Type = {flat['GCurve.Type']} is not supported: ATH knows 0 (none), "
                              "1 (superellipse) and 2 (superformula)")
        return
    if formula == "R-OSSE":
        for key in keys:
            reader.drop(flat, key, "ATH uses no guiding curve on an R-OSSE horn.")
        return
    if "GCurve.Type" in flat:
        reader.choice(flat, "GCurve.Type", kind)
    if kind == 0:
        reader.dormant(flat, "GCurve.", "GCurve.Type", "guiding curve")
        return
    if kind == 1:
        reader.dormant(flat, "GCurve.SF", "GCurve.Type", "superformula", state="1")
    for key, limits in _GCURVE_NUMBERS.items():
        if key in flat:
            reader.number(flat, key, limits)
    for key in ("GCurve.Width", "GCurve.AspectRatio"):
        if _leading_number(flat.get(key, "0" if key == "GCurve.Width" else "1")) <= 0:
            with reader.check():
                raise ath_refusal(f"{key} must be above 0 while GCurve.Type is {kind}: ATH builds no horn without it")
    if "GCurve.Dist" in flat:
        with reader.check(flat, "GCurve.Dist"):
            reader.formula(flat, "GCurve.Dist")
    if kind == 2:
        _read_superformula(reader, flat)


def _read_superformula(reader: _Reader, flat: MutableMapping[str, str]) -> None:
    """State all seven coefficients: ATH's value for one that is left out is 1."""
    written = flat.pop("GCurve.SF", None)
    members = {name: f"GCurve.SF.{name}" for name in _SF_MEMBERS}
    parts = (written or "").strip().strip('"').split(",")
    if len(parts) == 6:
        a, b, m, n1, n2, n3 = (_format(_leading_number(part)) for part in parts)
        for key in [key for key in members.values() if key in flat]:
            reader.drop(flat, key, f"ATH uses the six numbers of GCurve.SF and not {key}.")
        flat.update({members[name]: value for name, value in
                     {"a": a, "b": b, "m1": m, "m2": m, "n1": n1, "n2": n2, "n3": n3}.items()})
        return
    if written is not None and any(_LEADING_NUMBER.match(part.strip()) and _leading_number(part) for part in parts):
        reader.notes.append(("GCurve.SF", written, "ATH uses GCurve.SF only when it holds six numbers with commas "
                                                   "between them. This list is not used."))
    for key in members.values():
        if key in flat:
            reader.number(flat, key)
        else:
            flat[key] = "1"


def _values(formula: str) -> list[float]:
    """A formula around the horn; none when it cannot be evaluated everywhere."""
    from .profile_common import eval_param

    try:
        return [eval_param(formula, p) for p in _AZIMUTHS]
    except (ArithmeticError, ValueError):
        return []  # its own refusal names the formula


def _constant(items: MutableMapping[str, str], key: str, name: str, *, positive: bool = False) -> None:
    """Work out a formula that must be one number here."""
    values = _values(items[key]) if key in items else []
    if not values:
        return
    if not all(map(math.isfinite, values)):
        raise ath_refusal(f"{name} = {items[key]} gives no finite number")
    if max(values) - min(values) > 1e-9:
        raise ath_refusal(f"{name} = {items[key]} changes around the horn, and a match with ATH has not been shown "
                          "for that; use one number")
    if positive and not values[0] > 0:
        raise ath_refusal(f"{name} = {items[key]} must be above 0")
    if not _is_plain(items[key]):
        items[key] = _format(values[0])


def _read_throat_profile(reader: _Reader, flat: MutableMapping[str, str]) -> bool:
    """Whether a file without a profile block builds a circular arc."""
    shape = _choice(flat, "Throat.Profile") if "Throat.Profile" in flat else 1
    if shape not in {1, 3}:
        raise ath_refusal(f"Throat.Profile = {flat['Throat.Profile']} is not supported: ATH knows 1 (OS-SE) and "
                          "3 (circular arc), and builds no horn for another value")
    if "Throat.Profile" in flat:
        reader.choice(flat, "Throat.Profile", shape)
    if shape == 1:
        for key in _ARC_FORMULAS:
            if key in flat:
                reader.drop(flat, key, f"ATH uses {key} only with Throat.Profile = 3.")
    return shape == 3


def _arc_closes_the_throat(half_chord: float, half_turn: float, angle: float, throat: float) -> bool:
    """Whether an arc that first runs inwards comes down to the axis."""
    start = math.radians(angle - half_turn)
    return start < 0.0 and throat - half_chord / math.sin(math.radians(half_turn)) * (1.0 - math.cos(start)) <= 0.0


def _least_arc_radius(length: list[float], coverage: list[float], throat: float) -> str:
    """The smallest whole radius that ATH builds a sound wall for at every angle."""

    least = 0.0
    for reach, angle in zip(length, coverage):
        if 0.0 < angle < 90.0 - _ARC_MARGIN_DEG:
            turn = min(90.0, 90.0 - _ARC_MARGIN_DEG - angle)
            least = max(least, reach / math.cos(math.radians(angle)) / 2.0 / math.sin(math.radians(turn)))
    radius = max(1.0, math.ceil(least))

    def sound(radius: float) -> bool:
        for reach, angle in zip(length, coverage):
            half_chord = reach / math.cos(math.radians(angle)) / 2.0
            if radius < half_chord:
                return False
            half_turn = math.degrees(math.asin(half_chord / radius))
            if not -90.0 + _ARC_MARGIN_DEG < angle - half_turn or angle + half_turn >= 90.0 - _ARC_MARGIN_DEG:
                return False
            if _arc_closes_the_throat(half_chord, half_turn, angle, throat):
                return False
        return True

    # A larger radius is a straighter wall: once it is sound, it stays sound.
    low, high = radius - 1.0, radius
    while not sound(high):
        low, high = high, 2.0 * high
        if high > 1.0e7:
            return ""
    while high - low > 1.0:
        middle = math.floor((low + high) / 2.0)
        low, high = (low, middle) if sound(middle) else (middle, high)
    return f" Use {_format(float(high))} or more"


def _read_circular_arc(reader: _Reader, flat: MutableMapping[str, str]) -> None:
    """Check the arc that ATH draws through the throat and the mouth edge.

    The arc leaves the mouth ``CircArc.TermAngle`` short of a right angle to
    the axis, or has the radius ``CircArc.Radius``. ATH picks a branch of the
    circle by its sign, which goes wrong when the wall turns past a right
    angle or bends the other way; such arcs are refused.
    """
    for key in _CURVE_SETTINGS:
        if key in flat:
            reader.drop(flat, key, f"ATH does not use {key} with Throat.Profile = 3.")
    for key in _ARC_FORMULAS:
        if key in flat:
            reader.formula(flat, key)
    if _choice(flat, "GCurve.Type"):
        raise ath_refusal("GCurve.Type with a circular-arc throat (Throat.Profile 3) is not supported, because a match "
                          "with ATH has not been shown for the two together")
    length, coverage = _values(flat.get("Length", "0")), _values(flat.get("Coverage.Angle", "45"))
    if not length or not coverage or min(length) <= 0.0:
        return  # refused with its own reason
    fixed = _values(flat["CircArc.Radius"]) if "CircArc.Radius" in flat else []
    ends = _values(flat.get("CircArc.TermAngle", "1"))
    throat = (_leading_number(flat["Throat.Diameter"]) if "Throat.Diameter" in flat else 25.4) / 2.0
    for index, (reach, angle) in enumerate(zip(length, coverage)):
        if not 0.0 < angle < 90.0:
            raise ath_refusal(f"Coverage.Angle = {flat['Coverage.Angle']} must stay between 0 and 90 degrees with a "
                              "circular-arc throat (Throat.Profile 3)")
        half_chord = reach / math.cos(math.radians(angle)) / 2.0
        if fixed:
            if fixed[index] < half_chord:
                raise ath_refusal(f"CircArc.Radius = {flat['CircArc.Radius']} is too small to reach from the throat to "
                                  f"the mouth, and ATH builds no wall.{_least_arc_radius(length, coverage, throat)}")
            half_turn = math.degrees(math.asin(half_chord / fixed[index]))
            if angle + half_turn >= 90.0 - _ARC_MARGIN_DEG:
                raise ath_refusal(f"CircArc.Radius = {flat['CircArc.Radius']} turns the wall past a right angle at the "
                                  f"mouth, and ATH then builds a broken wall.{_least_arc_radius(length, coverage, throat)}")
        else:
            half_turn = 90.0 - ends[index] - angle
            if ends[index] < _ARC_MARGIN_DEG or half_turn < _ARC_MARGIN_DEG:
                raise ath_refusal(
                    f"CircArc.TermAngle = {flat.get('CircArc.TermAngle', '1')} must stay above 0 and below 90 minus "
                    "Coverage.Angle at every angle around the horn; ATH then builds a broken wall")
        if angle - half_turn <= -90.0 + _ARC_MARGIN_DEG:
            raise ath_refusal(f"Coverage.Angle = {flat['Coverage.Angle']} is too narrow at some angle for a circular-arc throat "
                              "(Throat.Profile 3): the wall would start behind the throat")
        # The lowest point of an arc that first runs inwards.
        if _arc_closes_the_throat(half_chord, half_turn, angle, throat):
            if fixed:
                raise ath_refusal(f"CircArc.Radius = {flat['CircArc.Radius']} closes the horn behind its throat at some angle."
                                  f"{_least_arc_radius(length, coverage, throat)}")
            raise ath_refusal("The circular-arc throat (Throat.Profile 3) closes the horn behind its throat at some angle. "
                              "Raise Coverage.Angle or CircArc.TermAngle")


def _read_newer_settings(reader: _Reader, flat: MutableMapping[str, str],
                         block: tuple[str, MutableMapping[str, str]] | None) -> None:
    """Settings that ATH V2025-06 passes over and later versions apply."""
    if block is None:
        if "Scale.Z" in flat:  # only the older versions read this form
            reader.drop(flat, "Scale.Z", "ATH does not read Scale.Z in a file without a profile block, and this "
                                         "import does not either.")
        return
    name, profile = block
    stretched = all(any(value != 0.0 for value in _values(profile.get(key, "0"))) for key in ("s1", "s2"))
    scaled = any(value != 1.0 for value in _values(flat.get("Scale.Z", "1")))
    used = ([f"{name}.s1 and {name}.s2"] if stretched else []) + (["Scale.Z"] if scaled else [])
    if used:
        raise ath_refusal(f"{' and '.join(used)}: the file says that ATH V2025-06 or earlier wrote it. That version "
                          "ignores this setting and later versions apply it, so the intended wall is not known. "
                          "Remove the setting, or remove the version comment at the top of the file to apply it")


_BOX = "Mesh.Enclosure"


def _read_enclosure(reader: _Reader, flat: MutableMapping[str, str],
                    blocks: MutableMapping[str, MutableMapping[str, str]]) -> None:
    """The box as ATH takes it: none in an infinite baffle, and only the number at the start of each size."""
    box = blocks.get(_BOX, {})
    dotted = [key for key in flat if key.startswith(_BOX + ".")]
    if not dotted and not any(not key.startswith("_") for key in box):
        return
    sim_type = flat.get("ABEC.SimType", flat.get("Simulation.SimType"))
    if sim_type is not None and _is_plain(sim_type.strip()) and float(sim_type) == 1:
        blocks.pop(_BOX, None)
        for key in dotted:
            del flat[key]
        reader.notes.append((_BOX, "", "ATH builds no enclosure with ABEC.SimType = 1, which puts the horn in an "
                                       "infinite baffle. Nor does this import. Use ABEC.SimType = 2 for the enclosure."))
        return
    for items, prefix in ((box, ""), (flat, _BOX + ".")):
        for key in ("Depth", "EdgeRadius"):
            if items.get(prefix + key, "").strip():
                reader.number(items, prefix + key, name=f"{_BOX}.{key}")
        spacing = items.get(prefix + "Spacing", "")
        sizes = [part.strip() for part in spacing.split(",")]
        if len(sizes) == 4 and not all(map(_is_plain, sizes)):
            read = [_leading_number(size) for size in sizes]
            if not all(map(math.isfinite, read)):
                raise ath_refusal(f"{_BOX}.Spacing = {spacing} is not a finite number")
            items[prefix + "Spacing"] = used = ",".join(map(_format, read))
            reader.notes.append((f"{_BOX}.Spacing", spacing, "ATH reads only the number at the start of each margin of "
                                                             f"{_BOX}.Spacing and uses {used}. So does this import."))


def read_ath_text_values(
    flat: MutableMapping[str, str], blocks: MutableMapping[str, MutableMapping[str, str]],
    *, legacy: bool = False, held: list[UserRefusal] | None = None,
) -> list[Note]:
    """Rewrite a fresh import in place to ATH's reading, and say what changed.

    ``legacy`` means that the file is one of ATH V2025-06 or earlier.

    With ``held``, a file whose only faults are point counts is read on with the
    counts that the refusals name, and the refusals go there instead.

    Each note is ``(setting, value as written, sentence)``. Applying this to
    its own result changes nothing.
    """
    block = next((name for name in ("R-OSSE", "ROSSE", "OSSE") if blocks.get(name)), None)
    formula = "R-OSSE" if block in {"R-OSSE", "ROSSE"} else "OSSE"
    form = "flat" if block is None else formula
    if block is None and not any(key in flat for key in ("Coverage.Angle", "Length", "Term.n")):
        return []  # no horn profile; the reader refuses the file
    reader = _Reader()
    _read_enclosure(reader, flat, blocks)
    flat.setdefault("Mesh.LengthSegments", "30")  # ATH's own count; this package's is 32

    # ATH reads the morph and the guiding curve only from dotted names.
    for prefix, names in (("Morph", ("Morph", "MORPH")), ("GCurve", ("GCurve", "GCURVE"))):
        for name in names:
            if any(not key.startswith("_") for key in blocks.get(name, {})):
                reader.notes.append((name, "", f"ATH does not use the {name} = {{...}} block, and this import does not "
                                               f"either. Write its settings as {prefix}.<name> = <value> to use them."))
                del blocks[name]
        for key in [key for key in flat if key.startswith(prefix.upper() + ".")]:
            reader.drop(flat, key, f"ATH does not know {key}. Write {prefix}.{key.split('.', 1)[1]} to use it.")

    profile = flat if block is None else blocks[block]
    where = "in a file without a profile block" if block is None else f"inside the {block} block"
    for key in _PASSED_OVER[form]:
        if key in profile:
            reader.drop(profile, key, f"ATH does not read {key} {where}, and this import does not either.",
                        name=key if block is None else f"{block}.{key}")

    if block in {"OSSE", "R-OSSE"}:  # ATH does not know the spelling ROSSE
        # A profile block owns the whole horn: ATH does not read these beside it, whatever they say.
        for key in (*_LONG_NAMES, "Os.k", *_PROFILE_CHOICE):
            if key in flat and not (key == "Throat.Profile" and _leading_number(flat[key]) == 1):
                own = f" It takes the length from the {block} block's L." if (key, block) == ("Length", "OSSE") else ""
                reader.drop(flat, key, f"ATH does not read {key} beside the {block} block, and this import does not "
                                       f"either.{own}")
    arc = block is None and _read_throat_profile(reader, flat)
    if block is None:
        for key in ("s1", "s2"):
            if key in flat:
                reader.drop(flat, key, f"ATH does not read {key} in a file without a profile block, and this "
                                       "import does not either.")
    for name, items in (("", flat), *(() if block is None else ((f"{block}.", profile),))):
        for key, value in list(items.items()):
            if not name and key.startswith(("Mesh.", "Source.", "ABEC.", "Output.", "_")):
                continue  # not of the wall
            if any(math.isinf(_leading_number(part)) for part in value.split(",")):
                with reader.check(items, key):
                    raise ath_refusal(f"{name}{key} = {value} is not a finite number")
    if _choice(flat, "Morph.TargetShape") != 1 and not _is_whole_number(flat.get("Mesh.CornerSegments", "0")):
        reader.drop(flat, "Mesh.CornerSegments", "ATH uses Mesh.CornerSegments only for a rectangular mouth "
                                                 "(Morph.TargetShape = 1), and does not use it here.")
    # ATH takes a whole number from the start of these; one that is written otherwise has no clear meaning.
    counts: list[UserRefusal] = []
    for key, parameter, usual in (("Mesh.AngularSegments", "angularSegments", 64), ("Mesh.LengthSegments", "lengthSegments", 20),
                                  ("Mesh.CornerSegments", "cornerSegments", 6)):
        if not _is_whole_number(flat.get(key, "0")):
            count = math.floor(min(_leading_number(flat[key]), 1000.0))
            if count < 4:
                count = usual
            counts.append(with_remedy(ath_refusal(f"{key} = {flat[key]} needs a whole number, for example {count}"),
                                      {parameter: count}))
            flat[key] = str(count)
    reader.refusals += counts
    if "Throat.Ext.Length" in flat:
        reader.number(flat, "Throat.Ext.Length", _Limits(0, 1000))
    radius_key = "Throat.Diameter" if block is None else "r0" if formula == "OSSE" else None
    if radius_key in profile:
        name = radius_key if block is None else f"{block}.{radius_key}"
        with reader.check(profile, radius_key):
            if _leading_number(profile[radius_key]) <= 0:
                raise ath_refusal(f"{name} = {profile[radius_key]} must start with a number above 0: ATH reads only the "
                                  "number at the start")
            reader.number(profile, radius_key, _Limits(1) if block is None else _Limits(), name=name)
    for key in _TOP_FORMULAS:
        if key in flat:
            with reader.check(flat, key):
                reader.formula(flat, key)
    for key in _FLAT_FORMULAS if block is None else _BLOCK_FORMULAS[formula]:
        if key in profile:
            with reader.check(profile, key):
                reader.formula(profile, key, name=key if block is None else f"{block}.{key}")

    if arc:
        _read_circular_arc(reader, flat)
    shape = "OS.k" if block is None else "k"
    with reader.check():
        if formula == "OSSE" and min(_values(profile.get(shape, "1")), default=1.0) < _BELOW_ZERO:
            raise ath_refusal(f"{shape if block is None else f'{block}.{shape}'} = {profile[shape]} is below 0 at some angle: "
                              "ATH then starts the horn wider than its throat, and this import does not build that. Use 0 or more")
    with reader.check():
        if any(abs(angle) >= 90 for angle in _values(flat.get("Throat.Ext.Angle", "0"))):
            raise ath_refusal(f"Throat.Ext.Angle = {flat['Throat.Ext.Angle']} must stay between -90 and 90 degrees")
    with reader.check():
        if (formula == "R-OSSE" and _choice(flat, "Morph.TargetShape") == 1
                and min(_values(profile.get("b", "0.4")), default=0.0) < _BELOW_ZERO):
            raise ath_refusal(f"{block}.b = {profile['b']} is below 0, and a match with ATH has not been shown for that "
                              "together with a rectangular mouth; use 0 or more")
    with reader.check():
        if legacy or block is None:
            _read_newer_settings(reader, flat, None if block is None else (block, profile))
    with reader.check():
        _read_morph(reader, flat)
    _read_guiding_curve(reader, flat, formula)
    for key in ("Scale", "Scale.Z"):
        with reader.check():
            _constant(flat, key, key, positive=True)
    for key in ("s1", "s2") if block is not None else ():
        with reader.check():
            _constant(profile, key, f"{block}.{key}")
    with reader.check():
        if formula == "R-OSSE":
            _constant(profile, "tmax", f"{block}.tmax", positive=True)
        elif min(_values(flat.get("Slot.Length", "0")), default=0.0) < _BELOW_ZERO:
            raise ath_refusal(f"Slot.Length = {flat['Slot.Length']} is below 0, and a match with ATH has not been shown "
                              "for that on an OSSE horn; use 0 or more")
    if held is not None and reader.refusals == counts:
        held += counts
    elif reader.refusals:
        raise join_ath_refusals(reader.refusals)
    return reader.notes
