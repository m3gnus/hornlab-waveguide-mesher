"""ATH's two-profile horn: ``HornGeometry = 2`` with ``Horn.Adapter`` and ``Horn.Part:<tag>``.

The horn has a rectangular cross-section. An adapter takes the round throat to
the first rectangle; after it every part gives the half width (``H``) and the
half height (``V``) their own OS-SE profile over a common length. The walls are
flat between two rings of points.

Everything here follows what ATH V2026-09a exports. A setting whose effect is
not shown is refused by name. See docs/ath-horn-parts.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

from .ath_text_values import _leading_number
from .errors import ath_refusal
from .geometry import PointGridHornGeometry

FORMULA = "ATH-HORN-PARTS"
KEY = "horn_parts"
REVISION = 1
MODES = ("infinite-baffle", "bare")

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

    def payload(self) -> dict[str, Any]:
        """The horn as plain JSON values: what a design file keeps."""

        values = asdict(self)
        del values["ignored"]
        return {"contract_revision": REVISION, **json.loads(json.dumps(values))}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "HornParts":
        """Read :meth:`payload` back; anything it would not write is refused."""

        try:
            values = dict(payload)
            if values.pop("contract_revision") != REVISION:
                raise ValueError("unknown contract_revision")
            adapter = {**values.pop("adapter")}
            parts = tuple(HornPart(**{
                **part, "horizontal": PartProfile(**part["horizontal"]), "vertical": PartProfile(**part["vertical"]),
                "z_map": tuple(part["z_map"])}) for part in values.pop("parts"))
            horn = cls(adapter=ThroatAdapterSpec(**{**adapter, "z_map": tuple(adapter["z_map"])}), parts=parts, **values)
            _check_numbers(horn.payload())
            same = horn.payload() == json.loads(json.dumps(payload))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"{KEY} is not a complete horn of parts: {exc}") from exc
        if not same or not parts or horn.angular_segments < 8 or not 0 < horn.corner_index < horn.quarter_segments:
            raise ValueError(f"{KEY} is not a complete horn of parts")
        return horn

    @property
    def fingerprint(self) -> str:
        def plain(value: Any) -> Any:  # an editor may write 100 for 100.0
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, list):
                return [plain(item) for item in value]
            return float(value) if type(value) is int else value

        return hashlib.sha256(json.dumps(plain(self.payload()), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def quarter_segments(self) -> int:
        """ATH gives every quarter an even number of segments, rounding up."""

        return 2 * math.ceil(self.angular_segments / 8)

    @property
    def corner_index(self) -> int:
        """The column of a quarter ring that sits in the corner of the rectangle."""

        if self.adapter.corner is not None:
            return self.adapter.corner
        return int(self.quarter_segments * math.atan(self.adapter.height / self.adapter.width) / (math.pi / 2.0))


def _check_numbers(value: Any, key: str = "") -> None:
    if isinstance(value, dict):
        for name, item in value.items():
            _check_numbers(item, name)
    elif isinstance(value, list):
        for item in value:
            _check_numbers(item, key)
    elif key == "tag" and isinstance(value, str) or key == "match_slopes" and isinstance(value, bool) or key == "corner" and value is None:
        return
    elif type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    elif key in {"segments", "angular_segments", "corner"} and (type(value) is not int or not 0 < value <= 10000):
        raise ValueError(f"{key} must be a whole number above 0")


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


def _term_angle(term: float, k: float) -> float:
    """The angle a line tends to; a line that bends back has none."""

    if not k:
        return math.atan(term)
    return math.atan(math.sqrt(term)) if term >= 0.0 else math.nan


def _fit_end_angle(throat: float, slope: float, k: float, length: float, target: float,
                   wanted: float, term: float, angle: float) -> tuple[float, float, float]:
    """``Horn.Adapter.MatchSlopes``: ATH's search for the ``k`` that ends a line at ``wanted``.

    It starts from the term of the line before and stops within 0.001 rad. When
    no usable ``k`` exists the last one stays, and only the end point is met.
    """

    for _ in range(49):
        if k:
            step = throat - target
            divisor = 2.0 * throat * (step + slope * length)
            found = (step * step - term * length * length) / divisor if divisor else math.nan
            if not 0.0 <= found <= 100.0:
                term = _end_term(throat, slope, k, length, target)
                return k, term, _term_angle(term, k)
            k = found
            waist = k * throat
            under = waist * waist + 2.0 * waist * slope * length + term * length * length
            end = (waist * slope + term * length) / math.sqrt(under) if under > 0.0 else math.nan
        else:
            end = term
        error = math.atan(end) - wanted
        angle -= error
        term = math.tan(angle) ** 2 if k else math.tan(angle)
        if abs(error) < 0.001:
            break
    return k, term, angle


def _adapter_rings(horn: HornParts) -> np.ndarray:
    adapter, quarter, corner = horn.adapter, horn.quarter_segments, horn.corner_index
    end = _rectangle(adapter.width / 2.0, adapter.height / 2.0, quarter, corner)
    around, target = np.arctan2(end[:, 1], end[:, 0]), np.hypot(end[:, 0], end[:, 1])
    if not adapter.length:  # a flat board around the throat; read_horn_parts allows it one segment
        angles = np.linspace(0.0, math.pi / 2.0, quarter + 1)
        circle = horn.throat_radius * np.column_stack((np.cos(angles), np.sin(angles)))
        return np.concatenate([np.stack([circle, end], axis=1), np.zeros((quarter + 1, 2, 1))], axis=2)
    z = _stations(adapter.length, adapter.segments, adapter.z_map)
    throat, slope, k = horn.throat_radius, math.tan(math.radians(horn.throat_angle)), adapter.k
    lines = [(k, _end_term(throat, slope, k, adapter.length, float(radius))) for radius in target]
    if adapter.match_slopes:
        first = horn.parts[0]
        term, angle, lines = 0.0, 0.0, []
        for column, (phi, radius) in enumerate(zip(around, target)):
            wanted = (math.atan(math.tan(first.horizontal.start_angle) / math.cos(phi)) if column <= corner
                      else math.atan(math.tan(first.vertical.start_angle) / math.sin(phi)))
            if column in (0, corner, quarter):
                term = _end_term(throat, slope, k, adapter.length, float(radius))
                angle = _term_angle(term, k)
            k, term, angle = _fit_end_angle(throat, slope, k, adapter.length, float(radius), wanted, term, angle)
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
    if np.diff(grid[0, 0 if horn.adapter.length else 1:, 2]).min() <= 1.0e-6:
        raise ath_refusal("ZMap in Horn.Adapter or a Horn.Part puts two rows of points at the same depth. Use a smoother ZMap or fewer Segments")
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


def sector_columns(horn: HornParts) -> list[list[int]]:
    """The columns of the eight sides of a ring: every axis and every corner starts a new one."""

    quarter, corner = horn.quarter_segments, horn.corner_index
    starts = [0, corner, quarter, 2 * quarter - corner, 2 * quarter, 2 * quarter + corner, 3 * quarter, 4 * quarter - corner,
              4 * quarter]
    return [[column % (4 * quarter) for column in range(first, last + 1)] for first, last in zip(starts, starts[1:])]


def display_grid(horn: HornParts, between: int = 4) -> tuple[np.ndarray, float]:
    """The wall with extra points on the curved sides of the adapter, and what still separates it from them in mm."""

    from scipy.interpolate import CubicSpline

    grid = full_grid(horn)
    columns, deviation = [], 0.0
    for side in sector_columns(horn):
        steps = np.linspace(0.0, len(side) - 1.0, (len(side) - 1) * between + 1)
        points = grid[side]
        fine = np.stack([np.stack([np.interp(steps, range(len(side)), points[:, row, axis]) for axis in range(3)], axis=1)
                         for row in range(points.shape[1])], axis=1)
        if len(side) > 2:
            for row in range(horn.adapter.segments):
                along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points[:, row], axis=0), axis=1))])
                curve = CubicSpline(along, points[:, row])
                fine[:, row] = curve(np.interp(steps, range(len(side)), along))
                bend = np.linalg.norm(curve(along, 2), axis=1).max()
                deviation = max(deviation, float(bend * (np.diff(along).max() / between) ** 2 / 8.0))
        columns.append(fine[:-1])
    return np.concatenate(columns), deviation


def dimensions(horn: HornParts) -> dict[str, list[float]]:
    points = full_grid(horn)
    size = np.ptp(points, axis=(0, 1))
    return {"source_diameter": [2.0 * horn.throat_radius] * 2, "mouth_opening": np.ptp(points[:, -1, :2], axis=0).tolist(),
            "horn_overall": size.tolist()}


@dataclass(frozen=True)
class HornPartsGeometry(PointGridHornGeometry):
    """A two-profile horn: its rings, and the parts that own them."""

    horn_parts: HornParts | None = None


# --- the native construction ------------------------------------------------


def configuration(config: Mapping[str, Any]) -> tuple[dict[str, Any], str, str] | None:
    """Resolve a config that holds ``horn_parts``; ``None`` for every other config."""

    from .config_parser import ConfigError
    from .native_boundary import validate_native_boundary

    if validate_native_boundary(config) != FORMULA:
        return None
    extra = set(config) - {"formula", "type", "mode", KEY, "mesh", "output", "path", "output_path"}
    extra |= {f"mesh.{key}" for key in set(config.get("mesh", {})) - {
        "quadrants", "vertical_offset_mm", "max_triangles", "allow_large_mesh", "scale_to_metres",
        "throat_res_mm", "mouth_res_mm", "rear_res_mm", "surface_deviation_mm"}}
    if extra:
        raise ConfigError(f"{FORMULA} does not support: {', '.join(sorted(extra))}")
    mode = config.get("mode")
    if mode not in MODES:
        raise ConfigError(f"{FORMULA} needs mode {' or '.join(MODES)}")
    if not isinstance(config.get(KEY), Mapping):
        raise ConfigError(f"{FORMULA} requires the root key {KEY}")
    try:
        horn = HornParts.from_payload(config[KEY])
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    full_grid(horn)
    return {"hornParts": horn.payload(), "hornPartsMode": mode, "type": FORMULA,
            "verticalOffset": float(config.get("mesh", {}).get("vertical_offset_mm", 0.0))}, FORMULA, mode


def resolve(config: Mapping[str, Any], params: Mapping[str, Any], allow_large_mesh: bool | None = None):
    from .config_builder import ResolvedGeometry, _mesh_density_from_config

    horn = HornParts.from_payload(params["hornParts"])
    mode = params["hornPartsMode"]
    # ATH drives a flat disc at the throat, whatever Throat.Angle says.
    geometry = HornPartsGeometry(
        inner_points=full_grid(horn), wall_thickness_mm=0.0, source_shape=0, infinite_baffle=mode == "infinite-baffle",
        closed=True, symmetry_planes=(), vertical_offset_mm=params["verticalOffset"], horn_parts=horn)
    return ResolvedGeometry(
        geometry, _mesh_density_from_config(config, allow_large_mesh=allow_large_mesh), FORMULA, mode, "1234", None,
        config.get("mesh", {}).get("scale_to_metres", True), {"construction_fingerprint": horn.fingerprint})


# --- reading the text -------------------------------------------------------


def uses_horn_parts(content: str) -> bool:
    """Whether ATH text describes a two-profile horn."""

    return re.search(r"(?m)^[ \t]*(?:HornGeometry[ \t]*=[ \t]*2(?:\.0*)?[ \t\r]*(?:;|$)|Horn\.(?:Adapter|Part:[^\s=]*)[ \t]*=)",
                     _outside_blocks(content)) is not None


def _outside_blocks(content: str) -> str:
    """The lines that stand in no block, and the lines that open one."""

    kept, depth = [], 0
    for raw in content.splitlines():
        line = raw.split(";", 1)[0].strip()
        if depth == 0:
            kept.append(raw)
        if _BLOCK.match(line):
            depth += 1
        elif line == "}" and depth:
            depth -= 1
    return "\n".join(kept)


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
                                  "shown for it")


def _profile(name: str, items: object, ignored: list[tuple[str, str]]) -> PartProfile:
    if not isinstance(items, Mapping):
        raise ath_refusal(f"{name} is missing. A Horn.Part needs a block H and a block V")
    if "E" in items:
        raise ath_refusal(f"{name}.E (woofer entries in the horn wall) is not supported")
    read = _Items(name, items)
    if read.items.pop("MatchSlopes", None) is not None:
        ignored.append((f"{name}.MatchSlopes", "ATH reads this setting in Horn.Adapter only"))
    read.only(_PROFILE_KEYS)
    profile = PartProfile(
        r0=read.positive("r0", 12.7), a0=read.angle("a0", 0.0), a=read.angle("a", 45.0), k=read.number("k", 0.0),
        s=read.number("s", 0.0), n=read.positive("n", 4.0), q=read.positive("q", 0.996))
    if profile.k < 0.0 or profile.s < 0.0:
        raise ath_refusal(f"{name}: k and s must be 0 or more")
    if profile.s and profile.q >= 1.0:
        raise ath_refusal(f"{name}.q = {profile.q:g} must be below 1: from 1 on, the rounding inside ATH decides where the mouth ends")
    return profile


def _part(tag: str, name: str, items: Mapping[str, object], total: float, ignored: list[tuple[str, str]]) -> HornPart:
    if "D" in items:
        raise ath_refusal(f"{name}.D (a rolled-back mouth) is not supported: ATH moves it sideways by an amount that is not in the file, "
                          "which breaks the wall where it starts. Remove D and give the part H and V blocks")
    read = _Items(name, {key: value for key, value in items.items() if key not in {"H", "V"}})
    for key in ("MatchSlopes", "Inclination"):
        if read.items.pop(key, None) is not None:
            ignored.append((f"{name}.{key}", "ATH reads this setting in Horn.Adapter only" if key == "MatchSlopes"
                            else "ATH does not use this setting in a part with H and V"))
    read.only(_PART_KEYS)
    length = read.positive("L")
    if length <= 1.0:  # a share of the horn; exactly 1 is all of it
        length *= total
    if length <= 0.0:
        raise ath_refusal(f"{name}.L is a share of Length, and Length is 0 or missing")
    return HornPart(tag, length, _profile(f"{name}.H", items.get("H"), ignored), _profile(f"{name}.V", items.get("V"), ignored),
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
        names = [*horn_blocks, *(key for key in flat if key.startswith("Horn."))]
        raise ath_refusal(f"{', '.join(names)} given without HornGeometry = 2. Add that line")
    if "Horn.Adapter" not in horn_blocks:
        raise ath_refusal("HornGeometry = 2 needs a Horn.Adapter block, and the file has none")
    ignored: list[tuple[str, str]] = []
    total = plain("Length", 0.0)
    throat_radius, throat_angle = plain("Throat.Diameter", 25.4) / 2.0, plain("Throat.Angle", 0.0)
    around = plain("Mesh.AngularSegments", 64.0)
    if total < 0.0 or throat_radius <= 0.0 or not -90.0 < throat_angle < 90.0:
        raise ath_refusal("Length must be 0 or more, Throat.Diameter above 0, and Throat.Angle between -90 and 90 degrees")
    if around != int(around) or around < 8:
        raise ath_refusal(f"Mesh.AngularSegments = {around:g} must be a whole number, and 8 or more, for a horn of parts")

    read = _Items("Horn.Adapter", horn_blocks["Horn.Adapter"])
    read.only(_ADAPTER_KEYS)
    board = read.number("L", 0.25) == 0.0
    length = 0.0 if board else read.positive("L", 0.25)
    if length < 1.0:  # a share of the horn; unlike in a part, exactly 1 is 1 mm
        length *= total
    if length <= 0.0 and not board:
        raise ath_refusal("Horn.Adapter.L is a share of Length, and Length is 0 or missing")
    adapter = ThroatAdapterSpec(
        length, read.positive("Width"), read.positive("Height"), read.count("Segments", 10),
        read.count("NC", 1) if "NC" in read.items else None, read.number("k", 1.0),
        read.number("MatchSlopes", 0.0) != 0.0, read.z_map(_ADAPTER_MAP))
    if board and adapter.segments != 1:
        raise ath_refusal("Horn.Adapter.L = 0 needs Horn.Adapter.Segments = 1: with more, ATH writes empty rows into its mesh")
    if board and throat_radius >= min(adapter.width, adapter.height) / 2.0:
        raise ath_refusal("Horn.Adapter.L = 0 needs a Width and a Height larger than Throat.Diameter")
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
        raise ath_refusal("HornGeometry = 2 needs at least one Horn.Part block, with blocks H and V")
    horn = HornParts(throat_radius, throat_angle, adapter, tuple(parts), int(around), tuple(ignored))
    if not 0 < horn.corner_index < horn.quarter_segments:
        if adapter.corner is not None:
            raise ath_refusal(f"Horn.Adapter.NC = {adapter.corner} must be from 1 to {horn.quarter_segments - 1}")
        raise ath_refusal("Mesh.AngularSegments leaves no point for one side of this mouth. Use more, or set Horn.Adapter.NC")
    return horn


# Read by ATH V2026-09a for a horn of parts without any effect on the wall or on
# the mesh file it writes.
_UNUSED_KEYS = frozenset("""
    Scale Scale.Z Rot Slot.Length Throat.Profile Coverage.Angle Coverage.AngleV CircArc.Radius CircArc.TermAngle
    Term.s Term.n Term.q OS.k OS.h GCurve.Type GCurve.Width GCurve.AspectRatio GCurve.Dist
    Morph.TargetShape Morph.TargetWidth Morph.TargetHeight Morph.CornerRadius Morph.FixedPart Morph.Rate
    Morph.AllowShrinkage Mesh.LengthSegments Mesh.CornerSegments Mesh.ZMapPoints Mesh.ThroatSegments
    Mesh.VerticalOffset Mesh.RearResolution Mesh.Roundover Mesh.RearShape MatchSlopes MEH NAC Conical
    Source.Shape Source.Radius Source.Velocity Mesh.Enclosure.Depth Mesh.Enclosure.Spacing
    Mesh.Enclosure.FrontResolution Mesh.Enclosure.BackResolution
""".split())
_UNUSED_BLOCKS = frozenset({"OSSE", "R-OSSE"})
_UNUSED = "ATH does not use this setting for a horn of parts"
_USED_KEYS = frozenset({"HornGeometry", "Length", "Throat.Diameter", "Throat.Angle", "Mesh.AngularSegments"})
_MESH_KEYS = {"Mesh.ThroatResolution": "throat_res_mm", "Mesh.MouthResolution": "mouth_res_mm"}


def _member(horn_blocks: Mapping[str, Mapping[str, object]], name: str) -> str:
    block, _, key = name.rpartition(".")
    if block in horn_blocks:
        return str(horn_blocks[block][key])
    part, _, plane = block.rpartition(".")
    return str(horn_blocks[part][plane][key])  # type: ignore[index]


def import_text(content: str) -> tuple[dict[str, Any], list[tuple[str, str, str]]]:
    """The config of a two-profile ATH file, and the settings that have no effect (name, value, reason)."""

    from .config_parser import _ath_ignore_reason, _parse_ath_blocks

    horn_blocks, rest = split_horn_blocks(content)
    blocks, flat, _nested = _parse_ath_blocks(rest, merge_profiles=True)
    own = _outside_blocks(rest)
    for key in _USED_KEYS:
        if len(re.findall(rf"(?m)^[ \t]*{re.escape(key)}[ \t]*=", own)) > 1:
            raise ath_refusal(f"{key} is given twice. Keep one of them")
    horn = read_horn_parts(flat, horn_blocks)
    full_grid(horn)
    notes, mesh = [(name, _member(horn_blocks, name), reason) for name, reason in horn.ignored], {}

    simulation = flat.get("ABEC.SimType", "1").strip()
    if simulation not in ("1", "2"):
        raise ath_refusal(f"ABEC.SimType = {simulation} is not supported for a horn of parts. Use 1 (infinite baffle) or 2 (free standing)")
    free = simulation == "2"
    wall = flat.get("Mesh.WallThickness", "").strip()
    if free and "Mesh.Enclosure" in blocks:
        raise ath_refusal("Mesh.Enclosure is not supported for a horn of parts yet")
    if free and not (_NUMBER.match(wall) and float(wall) == 0.0):
        raise ath_refusal("Mesh.WallThickness must be given as 0 for a free-standing horn of parts: its outer wall has not been matched "
                          "to ATH. Set it to 0 for a horn without an outer wall, or remove ABEC.SimType for an infinite baffle")
    for key, value in flat.items():
        if key in _USED_KEYS or key == "ABEC.SimType":
            continue
        if key in _MESH_KEYS:
            if _NUMBER.match(value) is None or not 0.01 <= float(value) <= 10000.0:
                raise ath_refusal(f"{key} = {value} must be a number from 0.01 to 10000")
            mesh[_MESH_KEYS[key]] = float(value)
        elif key == "Mesh.WallThickness":
            notes.append((key, value, "ATH still adds an outer wall of 0.1 mm here. This horn is built without one"
                          if free else "a horn in an infinite baffle has no outer wall"))
        elif key == "Mesh.Quadrants":
            if value.strip() != "1234":
                notes.append((key, value, "the whole horn is built; the wall is the same"))
        elif key == "Mesh.VerticalOffset" and free and _leading_number(value) != 0.0:
            raise ath_refusal(f"Mesh.VerticalOffset = {value} moves a free-standing horn of parts up in ATH, which is not supported here. "
                              "Set it to 0")
        elif key in _UNUSED_KEYS:
            notes.append((key, value, _UNUSED))
        elif (reason := _ath_ignore_reason(key, block=False)) is not None:
            notes.append((key, value, reason))
        else:
            raise ath_refusal(f"{key} is not supported for a horn of parts, because a match with ATH has not been shown for it")
    for name in blocks:
        if name in _UNUSED_BLOCKS:
            notes.append((name, "", _UNUSED))
        elif name == "Mesh.Enclosure":
            notes.append((name, "", "ATH builds a box only with ABEC.SimType = 2"))
        elif (reason := _ath_ignore_reason(name, block=True)) is not None:
            notes.append((name, "", reason))
        else:
            raise ath_refusal(f"{name} is not supported for a horn of parts, because a match with ATH has not been shown for it")
    return {"formula": FORMULA, "mode": "bare" if free else "infinite-baffle", KEY: horn.payload(), "mesh": mesh}, notes
