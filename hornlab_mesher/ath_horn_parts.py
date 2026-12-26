"""ATH's two-profile horn: ``HornGeometry = 2`` with ``Horn.Adapter`` and ``Horn.Part:<tag>``.

The horn has a rectangular cross-section. An adapter takes the round throat to
the first rectangle; after it every part gives the half width (``H``) and the
half height (``V``) their own OS-SE profile over a common length. The walls are
flat between two rings of points.

Everything here follows what ATH V2026-09a exports. A setting whose effect is
not shown is refused by name. See docs/ath-horn-parts.md.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .errors import ath_refusal

_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\Z")
_BLOCK = re.compile(r"([^=\s]+)\s*=\s*\{\Z")
_ADAPTER_KEYS = {"L", "Width", "Height", "Segments", "NC", "k", "MatchSlopes", "ZMap"}
_PART_KEYS = {"L", "Segments", "ZMap"}
_PROFILE_KEYS = {"r0", "a0", "a", "k", "s", "n", "q"}
#: ATH places a row at the first of its 1000 curve steps that has come far enough.
_CURVE_STEP, _CURVE_STEPS = 0.001, 1000
_ADAPTER_MAP = (0.5, 0.3, 0.5, 0.3)
_PART_MAP = (0.5, 0.3, 0.5, 0.95)


@dataclass(frozen=True)
class PartProfile:
    """The OS-SE profile of one plane of a part. Angles are in degrees."""

    r0: float = 12.7
    a0: float = 0.0
    a: float = 45.0
    k: float = 0.0
    s: float = 0.0
    n: float = 4.0
    q: float = 0.996

    @property
    def start_angle(self) -> float:
        """The angle the wall starts with. Without ``k`` the wall is straight."""

        return math.radians(self.a0 if self.k else self.a)

    def rise(self, z: np.ndarray, length: float) -> np.ndarray:
        """How far the wall has moved outwards at ``z`` from the start of the part."""

        slope = math.tan(math.radians(self.a))
        if self.k:
            waist = self.k * self.r0
            radius = np.sqrt(waist * waist + 2.0 * waist * z * math.tan(math.radians(self.a0)) + (z * slope) ** 2) - waist
        else:
            radius = z * slope
        if self.s:
            radius = radius + self.s * length / self.q * (1.0 - (1.0 - (self.q * z / length) ** self.n) ** (1.0 / self.n))
        return radius


@dataclass(frozen=True)
class HornPart:
    tag: str
    length: float
    horizontal: PartProfile
    vertical: PartProfile
    segments: int = 1
    z_map: tuple[float, float, float, float] = _PART_MAP


@dataclass(frozen=True)
class ThroatAdapterSpec:
    length: float
    width: float
    height: float
    segments: int = 10
    corner: int | None = None
    k: float = 1.0
    match_slopes: bool = False
    z_map: tuple[float, float, float, float] = _ADAPTER_MAP


@dataclass(frozen=True)
class HornParts:
    """A complete two-profile horn; lengths are in mm."""

    throat_radius: float
    throat_angle: float
    adapter: ThroatAdapterSpec
    parts: tuple[HornPart, ...]
    angular_segments: int
    ignored: tuple[tuple[str, str], ...] = field(default=(), compare=False)

    @property
    def quarter_segments(self) -> int:
        return self.angular_segments // 4

    @property
    def corner_index(self) -> int:
        """The column of a quarter ring that sits in the corner of the rectangle."""

        if self.adapter.corner is not None:
            return self.adapter.corner
        return int(self.quarter_segments * math.atan(self.adapter.height / self.adapter.width) / (math.pi / 2.0))


def _curve(t: float, first: float, second: float) -> float:
    rest = 1.0 - t
    return 3.0 * rest * rest * t * first + 3.0 * rest * t * t * second + t * t * t


def _stations(length: float, count: int, z_map: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = z_map
    rows, t = [0.0], 0.0
    if count > 1:
        for _ in range(_CURVE_STEPS):
            if count * _curve(t, x1, x2) >= len(rows):
                rows.append(length * _curve(t, y1, y2))
                if len(rows) == count:
                    break
            t += _CURVE_STEP
    if len(rows) != count:
        raise ath_refusal(f"ZMap = {', '.join(f'{value:g}' for value in z_map)} does not reach every row of its {count} Segments. "
                          "Use values from 0 to 1, or fewer Segments")
    return np.array([*rows, length])


def _rectangle(half_width: float, half_height: float, quarter: int, corner: int) -> np.ndarray:
    side = [(half_width, half_height * j / corner) for j in range(corner + 1)]
    top = [(half_width * (quarter - j) / (quarter - corner), half_height) for j in range(corner + 1, quarter + 1)]
    return np.array(side + top)


def _end_term(throat: float, slope: float, k: float, length: float, target: float) -> float:
    """The quadratic term that brings an adapter line to ``target`` at its end."""

    if not k:
        return (target - throat) / length
    waist = k * throat
    return ((target - throat + waist) ** 2 - waist * waist - 2.0 * waist * slope * length) / (length * length)


def _fit_end_angle(throat: float, slope: float, k: float, length: float, target: float,
                   wanted: float, angle: float) -> tuple[float, float, float]:
    """``Horn.Adapter.MatchSlopes``: ATH's search for the ``k`` that ends a line at ``wanted``.

    It stops within 0.001 rad. When no usable ``k`` exists the last one stays,
    and only the end point is met.
    """

    term = 0.0
    for _ in range(49):
        if k:
            step = throat - target
            divisor = 2.0 * throat * (step + slope * length)
            found = (step * step - (math.tan(angle) * length) ** 2) / divisor if divisor else math.nan
            if not 0.0 <= found <= 100.0:
                term = _end_term(throat, slope, k, length, target)
                return k, math.atan(math.sqrt(term)) if term >= 0.0 else math.nan, term
            k = found
            waist, term = k * throat, math.tan(angle) ** 2
            end = (waist * slope + term * length) / math.sqrt(waist * waist + 2.0 * waist * slope * length + term * length * length)
        else:
            term = end = math.tan(angle)
        error = math.atan(end) - wanted
        angle -= error
        if abs(error) < 0.001:
            break
    return k, angle, math.tan(angle) ** 2 if k else math.tan(angle)


def _adapter_rings(horn: HornParts) -> np.ndarray:
    adapter, quarter, corner = horn.adapter, horn.quarter_segments, horn.corner_index
    end = _rectangle(adapter.width / 2.0, adapter.height / 2.0, quarter, corner)
    around, target = np.arctan2(end[:, 1], end[:, 0]), np.hypot(end[:, 0], end[:, 1])
    z = _stations(adapter.length, adapter.segments, adapter.z_map)
    throat, slope, k = horn.throat_radius, math.tan(math.radians(horn.throat_angle)), adapter.k
    lines = [(k, _end_term(throat, slope, k, adapter.length, float(radius))) for radius in target]
    if adapter.match_slopes:
        first = horn.parts[0]
        angle, lines = 0.0, []
        for column, (phi, radius) in enumerate(zip(around, target)):
            wanted = (math.atan(math.tan(first.horizontal.start_angle) / math.cos(phi)) if column <= corner
                      else math.atan(math.tan(first.vertical.start_angle) / math.sin(phi)))
            if column in (0, corner, quarter):
                term = _end_term(throat, slope, k, adapter.length, float(radius))
                angle = math.atan(term) if not k else math.atan(math.sqrt(term)) if term >= 0.0 else math.nan
            k, angle, term = _fit_end_angle(throat, slope, k, adapter.length, float(radius), wanted, angle)
            lines.append((k, term))
    rows = []
    for k, term in lines:
        waist = k * throat
        rows.append(np.sqrt(waist * waist + 2.0 * waist * slope * z + term * z * z) + throat - waist if k else throat + term * z)
    radii = np.array(rows)
    rings = np.stack([radii * np.cos(around)[:, None], radii * np.sin(around)[:, None], np.broadcast_to(z, radii.shape)], axis=2)
    rings[:, -1, :2] = end  # the last ring is the rectangle itself, whatever the lines reached
    return rings


def quarter_grid(horn: HornParts) -> np.ndarray:
    """The wall of the first quarter as ``(column, row, xyz)``, from the +x side to the +y side."""

    quarter, corner = horn.quarter_segments, horn.corner_index
    rings = [_adapter_rings(horn)]
    half_width, half_height, start = horn.adapter.width / 2.0, horn.adapter.height / 2.0, horn.adapter.length
    for part in horn.parts:
        z = _stations(part.length, part.segments, part.z_map)
        widths = half_width + part.horizontal.rise(z, part.length)
        heights = half_height + part.vertical.rise(z, part.length)
        rings.append(np.stack([
            np.column_stack((_rectangle(width, height, quarter, corner), np.full(quarter + 1, start + row)))
            for row, width, height in zip(z[1:], widths[1:], heights[1:])], axis=1))
        half_width, half_height, start = float(widths[-1]), float(heights[-1]), start + part.length
    grid = np.concatenate(rings, axis=1)
    if not np.isfinite(grid).all():
        raise ath_refusal("Horn.Adapter and the Horn.Part profiles give no finite wall. Check their angles and lengths")
    if grid[:, :, :2].min() < -1.0e-9 or grid[0, :, 0].min() <= 0.0 or grid[-1, :, 1].min() <= 0.0:
        raise ath_refusal("A Horn.Part or the Horn.Adapter narrows to nothing. Check their angles and lengths")
    return grid


def full_grid(horn: HornParts) -> np.ndarray:
    """The whole wall as ``(column, row, xyz)`` without a repeated closing column."""

    quarter = quarter_grid(horn)
    left = quarter[-2::-1] * (-1.0, 1.0, 1.0)
    upper = np.concatenate([quarter, left])
    lower = upper[-2:0:-1] * (1.0, -1.0, 1.0)
    return np.concatenate([upper, lower])


# --- reading the text -------------------------------------------------------


def uses_horn_parts(content: str) -> bool:
    """Whether ATH text describes a two-profile horn."""

    return re.search(r"(?m)^[ \t]*(?:HornGeometry[ \t]*=[ \t]*2\b|Horn\.(?:Adapter|Part:[^\s=]*)[ \t]*=)", content) is not None


def split_horn_blocks(content: str) -> tuple[dict[str, dict], str]:
    """The ``Horn.*`` blocks of ATH text, and the text without them."""

    horn: dict[str, dict] = {}
    rest: list[str] = []
    open_blocks: list[tuple[str, dict]] = []
    for raw in content.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not open_blocks:
            opened = _BLOCK.match(line)
            if opened is None or not opened[1].startswith("Horn."):
                rest.append(raw)
                continue
            if opened[1] in horn:
                raise ath_refusal(f"{opened[1]} is given twice. Keep one of them")
            horn[opened[1]] = {}
            open_blocks.append((opened[1], horn[opened[1]]))
            continue
        name, items = open_blocks[-1]
        if not line:
            continue
        if line == "}":
            open_blocks.pop()
            continue
        key, separator, value = (part.strip() for part in line.partition("="))
        if not separator or not key:
            raise ath_refusal(f"{name} holds a line that is not a setting: {line}")
        if key in items:
            raise ath_refusal(f"{name}.{key} is given twice. Keep one of them")
        if value == "{":
            items[key] = {}
            open_blocks.append((f"{name}.{key}", items[key]))
        else:
            items[key] = value.strip('"').strip()
    if open_blocks:
        raise ath_refusal(f"{open_blocks[-1][0]} has no closing bracket")
    return horn, "\n".join(rest) + "\n"


class _Items:
    """The settings of one block, read by name; what is left over is refused."""

    def __init__(self, name: str, items: Mapping[str, object]) -> None:
        self.name, self.items = name, {key: value for key, value in items.items() if not key.startswith("_")}

    def number(self, key: str, default: float | None = None) -> float:
        if key not in self.items:
            if default is None:
                raise ath_refusal(f"{self.name}.{key} is missing, and ATH builds no horn without it")
            return default
        value = self.items[key]
        if not isinstance(value, str) or _NUMBER.match(value) is None or not math.isfinite(float(value)):
            raise ath_refusal(f"{self.name}.{key} = {value} must be a plain number: a match with ATH has not been shown for anything else")
        return float(value)

    def positive(self, key: str, default: float | None = None) -> float:
        value = self.number(key, default)
        if value <= 0.0:
            raise ath_refusal(f"{self.name}.{key} = {value:g} must be above 0")
        return value

    def angle(self, key: str, default: float) -> float:
        value = self.number(key, default)
        if not -90.0 < value < 90.0:
            raise ath_refusal(f"{self.name}.{key} = {value:g} must stay between -90 and 90 degrees")
        return value

    def count(self, key: str, default: int) -> int:
        value = self.number(key, default)
        if value < 1.0 or value != int(value) or value > 1000.0:
            raise ath_refusal(f"{self.name}.{key} = {value:g} must be a whole number from 1 to 1000")
        return int(value)

    def z_map(self, default: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if "ZMap" not in self.items:
            return default
        values = [value.strip() for value in str(self.items["ZMap"]).split(",")]
        if len(values) != 4 or any(_NUMBER.match(value) is None or not 0.0 <= float(value) <= 1.0 for value in values):
            raise ath_refusal(f"{self.name}.ZMap = {self.items['ZMap']} needs four numbers from 0 to 1")
        return tuple(map(float, values))  # type: ignore[return-value]

    def only(self, known: set[str]) -> None:
        for key in self.items:
            if key not in known:
                raise ath_refusal(f"{self.name}.{key} is not supported for a horn of parts, because a match with ATH has not been "
                                  "shown for it. Remove it")


def _profile(name: str, items: object) -> PartProfile:
    if not isinstance(items, Mapping):
        raise ath_refusal(f"{name} is missing. A Horn.Part needs a block H and a block V")
    if "E" in items:
        raise ath_refusal(f"{name}.E (woofer entries in the horn wall) is not supported")
    read = _Items(name, items)
    read.only(_PROFILE_KEYS)
    profile = PartProfile(
        r0=read.positive("r0", 12.7), a0=read.angle("a0", 0.0), a=read.angle("a", 45.0), k=read.number("k", 0.0),
        s=read.number("s", 0.0), n=read.positive("n", 4.0), q=read.positive("q", 0.996))
    if profile.k < 0.0 or profile.s < 0.0:
        raise ath_refusal(f"{name}: k and s must be 0 or more")
    if profile.q > 1.0:
        raise ath_refusal(f"{name}.q = {profile.q:g} must be 1 or less")
    return profile


def _part(tag: str, name: str, items: Mapping[str, object], total: float, ignored: list[tuple[str, str]]) -> HornPart:
    if "D" in items:
        raise ath_refusal(f"{name}.D (a rolled-back mouth) is not supported: ATH does not place it the same way every time, "
                          "so the intended wall is not known. Remove D and give the part H and V blocks")
    read = _Items(name, {key: value for key, value in items.items() if key not in {"H", "V"}})
    for key in ("MatchSlopes", "Inclination"):
        if read.items.pop(key, None) is not None:
            ignored.append((f"{name}.{key}", "ATH reads this setting in Horn.Adapter, not in a part." if key == "MatchSlopes"
                            else "ATH does not use this setting in a part with H and V."))
    read.only(_PART_KEYS)
    length = read.positive("L")
    if length <= 1.0:  # a share of the horn; exactly 1 is all of it
        length *= total
    if length <= 0.0:
        raise ath_refusal(f"{name}.L is a share of Length, and Length is 0 or missing")
    return HornPart(tag, length, _profile(f"{name}.H", items.get("H")), _profile(f"{name}.V", items.get("V")),
                    read.count("Segments", 1), read.z_map(_PART_MAP))


def read_horn_parts(flat: Mapping[str, str], horn_blocks: Mapping[str, Mapping[str, object]]) -> HornParts:
    """The horn that ATH builds from these settings, or a refusal that names what is wrong.

    ``flat`` holds the settings outside the blocks.
    """

    top = _Items("the horn", {key: value for key, value in flat.items() if key in {
        "HornGeometry", "Length", "Throat.Diameter", "Throat.Angle", "Mesh.AngularSegments"}})

    def plain(key: str, default: float) -> float:
        value = top.items.get(key)
        if value is not None and _NUMBER.match(str(value).strip()) is None:
            raise ath_refusal(f"{key} = {value} must be a plain number for a horn of parts")
        return default if value is None else float(value)

    if plain("HornGeometry", 0.0) != 2.0:
        raise ath_refusal("Horn.Adapter and Horn.Part are given without HornGeometry = 2. Add that line")
    if "Horn.Adapter" not in horn_blocks:
        raise ath_refusal("Horn.Adapter is missing, and ATH builds no horn of parts without it")
    ignored: list[tuple[str, str]] = []
    total = plain("Length", 0.0)
    throat_radius, throat_angle = plain("Throat.Diameter", 25.4) / 2.0, plain("Throat.Angle", 0.0)
    around = plain("Mesh.AngularSegments", 64.0)
    if total < 0.0 or throat_radius <= 0.0 or not -90.0 < throat_angle < 90.0:
        raise ath_refusal("Length must be 0 or more, Throat.Diameter above 0, and Throat.Angle between -90 and 90 degrees")
    if around != int(around) or around < 8 or around % 4:
        raise ath_refusal(f"Mesh.AngularSegments = {around:g} must be a multiple of 4, and 8 or more, for a horn of parts")

    read = _Items("Horn.Adapter", horn_blocks["Horn.Adapter"])
    read.only(_ADAPTER_KEYS)
    length = read.positive("L", 0.25)
    if length < 1.0:  # a share of the horn; unlike in a part, exactly 1 is 1 mm
        length *= total
    if length <= 0.0:
        raise ath_refusal("Horn.Adapter.L is a share of Length, and Length is 0 or missing")
    adapter = ThroatAdapterSpec(
        length, read.positive("Width"), read.positive("Height"), read.count("Segments", 10),
        read.count("NC", 1) if "NC" in read.items else None, read.number("k", 1.0),
        read.number("MatchSlopes", 0.0) != 0.0, read.z_map(_ADAPTER_MAP))
    if adapter.k < 0.0:
        raise ath_refusal("Horn.Adapter.k must be 0 or more")

    parts = []
    for name in sorted(horn_blocks):  # ATH goes by the text of the tag: 1, 10, 2
        if name == "Horn.Adapter":
            continue
        if not re.fullmatch(r"Horn\.Part:[A-Za-z0-9]+", name):
            raise ath_refusal(f"{name} is not supported. A horn of parts has a Horn.Adapter and Horn.Part:<number> blocks")
        parts.append(_part(name.split(":", 1)[1], name, horn_blocks[name], total, ignored))
    if not parts:
        raise ath_refusal("Horn.Part is missing. A horn of parts needs at least one, with blocks H and V")
    horn = HornParts(throat_radius, throat_angle, adapter, tuple(parts), int(around), tuple(ignored))
    if not 0 < horn.corner_index < horn.quarter_segments:
        if adapter.corner is not None:
            raise ath_refusal(f"Horn.Adapter.NC = {adapter.corner} must be from 1 to {horn.quarter_segments - 1}")
        raise ath_refusal("Mesh.AngularSegments leaves no point for one side of this mouth. Use more, or set Horn.Adapter.NC")
    return horn
