"""Config normalization and config-driven mesh build orchestration.

This module owns the conversion from external TOML/JSON/imported ATH config
names into profile parameters, `PointGridHornGeometry`, `MeshDensity`, and the
final `BuildResult`. The CLI imports these helpers but does not own this
translation layer.
"""

from __future__ import annotations

from .controls import control_label
from .errors import ath_refusal, family_refusal, UserRefusal, control_refusal, numeric_refusal

import tempfile

import logging
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import cost
from .config_parser import ConfigError
from .freeform import build_freeform_geometry, _validate_freeform_config
from .geometry import (
    HornGeometry,
    HornEnclosure,
    HornInterface,
    MeshDensity,
    PointGridHornGeometry,
    _StretchedPointGridHornGeometry,
    _RetryInterpolatingFit,
    validate_mesh_density,
)
from .mesher import MesherError, TriangleBudgetExceeded, build_mesh_with_info
from .profile_common import (
    _normalise_formula as _normalise_formula_common,
    _normalise_quadrants as _normalise_quadrants_common,
    _parse_number_list,
    _symmetry_planes_for_quadrants as _symmetry_planes_for_quadrants_common,
)
from .symmetry import native_symmetry_plane_for_quadrants
from .profile_sampling import (
    ACOUSTIC_AXIAL_STATIONS_KEY,
    ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY,
    ACOUSTIC_MORPH_START_KEY,
    retain_ath_morph_construction,
    ACOUSTIC_MORPH_DIMENSIONS_KEY,
    ACOUSTIC_MORPH_ANGLE_MAP_KEY,
    ACOUSTIC_EXTENSION_SEGMENTS_KEY,
    ACOUSTIC_ROSSE_MORPH_STATION_KEY,
    MORPH_KEEPS_SLOT_KEY,
    build_point_grid_arrays,
    FREEFORM_CONTINUOUS_COLLAPSE_KEY,
    GCURVE_CROSS_SECTION_CONFLICT,
    _classify_zmap_kind,
    _cross_section_is_circular,
    ath_angular_segments,
    freeform_azimuth_twist_note,
)
from .profiles import azimuthal_mean, eval_param
from .profiles import build_point_grid  # noqa: F401 - retained compatibility export
from .builders.point_grid_freestanding import (
    _restored_outer_throat_points,
)
from .rear_compatibility import freestanding_rear_ring, text_import_geometry_class
from .text_import import (
    ATH_DEFAULT_CORNER_SEGMENTS,
    uses_current_ath_axial_sampling,
    uses_v2_text_import_geometry,
    uses_v3_text_import_geometry,
    uses_v4_text_import_geometry,
    uses_v5_text_import_geometry,
)
from .throat_stretch import COMPOSITION_PROFILE_KEYS, COMPOSITION_GUIDE_KEYS, canonical_stretch_params, validate_stretch_composition, stretch_config_errors, stretch_is_inactive, validate_supplied_stretch
from .text_import import TEXT_IMPORT_VERSION_KEY, uses_text_import_geometry
from .text_import import ATH_AXIAL_RULE_KEY
from .throat_adapter import normalize_adapter, resolve_adapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildResult:
    mesh_path: Path
    formula: str
    mode: str
    n_vertices: int
    n_triangles: int
    units: str
    physical_groups: dict[int, str]
    # Quadrant coverage of the built grid and the solver symmetry flag a
    # reduced mesh requires (hornlab-metal-bem SolveConfig.native_symmetry_plane).
    quadrants: str = "1234"
    native_symmetry_plane: str | None = None
    # Whether the metal solver's cut-plane open-edge guard applies. Bare horns
    # are open shells whose free mouth rims are legitimate solve boundaries, so
    # the guard must be relaxed (hornlab-metal-bem
    # SolveConfig.native_check_open_edges=False). Closed/coupled modes cap the
    # mouth and keep the strict check.
    native_check_open_edges: bool = True
    # Realized per-group geometric edge statistics in millimetres.
    mesh_report: dict[str, dict[str, float]] = field(default_factory=dict)
    # Dense-BEM cost for the realized triangle count. See hornlab_mesher.cost.
    solve_cost: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mesh_path": str(self.mesh_path),
            "formula": self.formula,
            "mode": self.mode,
            "n_vertices": self.n_vertices,
            "n_triangles": self.n_triangles,
            "units": self.units,
            "physical_groups": {str(k): v for k, v in self.physical_groups.items()},
            "quadrants": self.quadrants,
            "native_symmetry_plane": self.native_symmetry_plane,
            "native_check_open_edges": self.native_check_open_edges,
            "mesh_report": self.mesh_report,
            "solve_cost": self.solve_cost,
            "metadata": self.metadata,
        }


def _number_list(value: Any) -> list[float]:
    return _parse_number_list(
        value,
        allow_scalar=True,
        finite_only=True,
        invalid="skip",
        evaluate=False,
    )


def _first_number(
    *sources: Mapping[str, Any], names: tuple[str, ...], default: float
) -> float:
    value = _pick(*sources, names=names, default=default)
    numbers = _number_list(value)
    return float(numbers[0]) if numbers else float(default)


def _section(config: Mapping[str, Any], *names: str) -> Mapping[str, Any]:
    for name in names:
        value = config.get(name)
        if isinstance(value, Mapping):
            return value
    return {}


def _pick(
    *sources: Mapping[str, Any], names: tuple[str, ...], default: Any = None
) -> Any:
    for source in sources:
        for name in names:
            if name in source and source[name] is not None:
                return source[name]
    return default


def _float(
    *sources: Mapping[str, Any], names: tuple[str, ...], default: float
) -> float:
    value = _pick(*sources, names=names, default=default)
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise numeric_refusal(names[0], f"{names[0]} must be numeric, got {value!r}", integer=False) from exc
    if not np.isfinite(out):
        raise numeric_refusal(names[0], f"{names[0]} must be finite, got {value!r}", integer=False)
    return out


def _optional_float(
    *sources: Mapping[str, Any], names: tuple[str, ...]
) -> float | None:
    value = _pick(*sources, names=names, default=None)
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise numeric_refusal(names[0], f"{names[0]} must be numeric, got {value!r}", integer=False) from exc
    if not np.isfinite(out):
        raise numeric_refusal(names[0], f"{names[0]} must be finite, got {value!r}", integer=False)
    return out


def _numeric_param(value: Any, *, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise numeric_refusal(name, f"{name} must be numeric when deriving a driver adapter, got {value!r}", integer=False) from exc
    if not np.isfinite(out):
        raise numeric_refusal(name, f"{name} must be finite, got {value!r}", integer=False)
    return out


def _scalar_or_expr(
    *sources: Mapping[str, Any], names: tuple[str, ...], default: Any
) -> Any:
    value = _pick(*sources, names=names, default=default)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            out = float(stripped)
        except ValueError:
            return stripped
        return int(out) if out.is_integer() else out
    return value


def _integer(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise numeric_refusal(name, f"{name} must be an integer, got {value!r}", integer=True)
    try:
        out = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise numeric_refusal(name, f"{name} must be an integer, got {value!r}", integer=True) from exc
    if not np.isfinite(numeric) or numeric != out:
        raise numeric_refusal(name, f"{name} must be an integer, got {value!r}", integer=True)
    return out


def _int(*sources: Mapping[str, Any], names: tuple[str, ...], default: int) -> int:
    value = _pick(*sources, names=names, default=default)
    return _integer(value, name=names[0])


def _bool(*sources: Mapping[str, Any], names: tuple[str, ...], default: bool) -> bool:
    value = _pick(*sources, names=names, default=default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def _normalise_formula(value: Any) -> str:
    """:func:`profile_common._normalise_formula`, raising :class:`ConfigError`."""

    try:
        return _normalise_formula_common(value)
    except ValueError as exc:
        if isinstance(exc, UserRefusal):
            raise
        raise ConfigError(str(exc)) from None


@lru_cache(maxsize=128)
def _coverage_angle_extrema(expression: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """Sample a full turn at 0.01 degrees, then refine every visible extremum.

    Independent of mesh density, quadrants and preview fidelity. Refining all
    local extrema also catches a narrow peak whose nearest sample is lower
    than a broad peak elsewhere. This is a numerical check, not a proof for
    arbitrary discontinuous expressions or peaks narrower than the sampling.
    Cache only measurements; never change the expression used by geometry.
    """
    def evaluate(p: float) -> float:
        angle = eval_param(expression, p)
        if not math.isfinite(angle):
            raise ValueError("the expression must give a finite angle everywhere")
        return angle

    # Numeric constants need no sampling (the usual saved-design path).
    try:
        constant = float(expression)
    except ValueError:
        pass
    else:
        return (evaluate(0.0), 0.0), (constant, 0.0)

    azimuths = np.linspace(0.0, 2.0 * math.pi, 36001)
    angles = np.array([evaluate(float(p)) for p in azimuths])
    extrema = []
    for sign in (1, -1):
        values = sign * angles
        index = int(np.argmin(values))
        best = (float(values[index]), float(azimuths[index]))
        # Retain endpoints too: expressions need not be periodic in p.
        for i in range(len(azimuths)):
            left, right = max(0, i - 1), min(len(azimuths) - 1, i + 1)
            if (values[i] <= values[left] and values[i] <= values[right]
                    and (values[i] < values[left] or values[i] < values[right])):
                # Refine to adjacent floating-point positions. A tolerance
                # based optimizer can stop short of a cusp at exactly 90 or
                # 0 degrees, incorrectly accepting a singular design.
                lo, hi = float(azimuths[left]), float(azimuths[right])
                ratio = (math.sqrt(5.0) - 1.0) / 2.0
                x1, x2 = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
                f1, f2 = sign * evaluate(x1), sign * evaluate(x2)
                for _ in range(128):
                    if not lo < x1 < x2 < hi:
                        break
                    if f1 <= f2:
                        hi, x2, f2 = x2, x1, f1
                        x1 = hi - ratio * (hi - lo)
                        f1 = sign * evaluate(x1)
                    else:
                        lo, x1, f1 = x1, x2, f2
                        x2 = lo + ratio * (hi - lo)
                        f2 = sign * evaluate(x2)
                candidate = min((sign * evaluate(p), p) for p in (lo, x1, x2, hi))
                # Rounded golden-section positions can coincide with a few
                # representable positions still between the final endpoints.
                p = lo
                for _ in range(16):
                    p = math.nextafter(p, hi)
                    candidate = min(candidate, (sign * evaluate(p), p))
                    if p == hi:
                        break
                if candidate[0] < best[0]:
                    best = candidate
        extrema.append((sign * best[0], best[1]))
    return extrema[0], extrema[1]


def _validate_coverage_angles(params: Mapping[str, Any], formula: str) -> None:
    if formula not in {"OSSE", "R-OSSE"}:
        return
    # Both families use tan(a)**2 and tan(a0). Zero and negative a0 describe
    # supported straight/inward throats; their singularities are at +/-90.
    for key, label, lower in (("a", "Mouth coverage angle", 0), ("a0", "Throat angle", -90)):
        try:
            minimum, maximum = _coverage_angle_extrema(str(params[key]))
        except ValueError as exc:
            raise control_refusal(f"{label} ({key}): {exc}. Change the expression.", label, f"Change {label} to a finite expression within its allowed angles.", message=f"{label} contains an expression WG cannot evaluate.") from exc
        offending = maximum if maximum[0] >= 90 else minimum if minimum[0] <= lower else None
        if offending is not None:
            angle, p = offending
            requirement = "below 90°" if key == "a" and angle >= 90 else f"above {lower}° and below 90°"
            raise control_refusal(f"{label} ({key}) reaches {angle:.1f}° near p = {math.degrees(p):.1f}°; "
                f"{formula} needs it {requirement} everywhere. "
                f"Change the expression so it stays {requirement}.", label, f"Change {label} so it stays {requirement}.", message=f"{label} reaches {angle:.1f}°; it must stay {requirement} everywhere.")


def _has_any(*sources: Mapping[str, Any], names: tuple[str, ...]) -> bool:
    for source in sources:
        for name in names:
            if name in source and source[name] is not None:
                return True
    return False



def _validate_formula_specific_keys(
    formula: str,
    profile: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    if formula == "FREEFORM":
        names = (
            "R_mm",
            "R",
            "r",
            "b",
            "m",
            "tmax",
            "L_mm",
            "L",
            "s",
            "n",
            "k",
            "q",
            "s1",
            "s2",
        )
        if _has_any(profile, config, names=names):
            raise family_refusal(
                "formula FREEFORM does not accept OSSE/R-OSSE profile coefficient keys"
            )
        if "h" in profile and profile["h"] is not None:
            raise family_refusal(
                "formula FREEFORM does not accept OSSE profile coefficient key h"
            )
        foreign_icw = sorted(
            {
                str(key)
                for source in (profile, config)
                for key, value in source.items()
                if str(key).startswith("icw_") and value is not None
            }
        )
        if foreign_icw:
            raise family_refusal(
                "formula FREEFORM does not accept ICW profile coefficient keys: "
                + ", ".join(foreign_icw)
            )
        return

    if formula == "OSSE":
        names = ("R_mm", "R", "tmax", "m", "r", "b")
        if _has_any(profile, config, names=names):
            raise family_refusal(
                "R-OSSE-only profile keys are not valid with formula OSSE"
            )
        return

    if formula == "LOOKUP":
        # LOOKUP carries only a precomputed profile; analytic coefficients of
        # either formula family are out of place.
        names = (
            "L_mm",
            "L",
            "n",
            "s",
            "rot_deg",
            "s1",
            "s2",
            "rot",
            "R_mm",
            "R",
            "tmax",
            "m",
            "r",
            "b",
        )
        if _has_any(profile, config, names=names):
            raise family_refusal("formula LOOKUP does not accept OSSE/R-OSSE profile keys")
        # The lookup profile is the whole meridian: nothing prepends a throat
        # extension, slot or driver adapter to it, and no coverage/flare
        # coefficient shapes it. These were accepted and then silently ignored
        # (a 25.4 -> 40 mm adapter still built the lookup's own 10 mm throat).
        # ``a0`` stays accepted: it sets the automatic source-cap angle.
        ignored = [
            name
            for name in ("a_deg", "a", "k", "q", "h")
            if _has_any(profile, config, names=(name,))
        ]
        ignored.extend(
            key
            for key, aliases in (
                ("throatExtLength", ("throat_ext_length_mm", "throatExtLength")),
                ("throatExtAngle", ("throat_ext_angle_deg", "throatExtAngle")),
                ("slotLength", ("slot_length_mm", "slotLength")),
            )
            if _param_is_nonzero(
                _pick(profile, config, names=aliases, default=None), name=key
            )
        )
        ignored.extend(
            name
            for name in _DRIVER_ADAPTER_KEYS
            if _has_any(profile, config, names=(name,))
        )
        if ignored:
            raise family_refusal(
                "formula LOOKUP does not support "
                + ", ".join(ignored)
                + ": the lookupProfile defines the whole meridian, so these keys "
                "would be ignored; build the extension or adapter into the "
                "lookupProfile instead"
            )
        return

    if formula == "ICW":
        # ICW accepts its own intrinsic-curvature keys (throat r0/a0, targets
        # L/R/theta1/x_aperture/depth/x_setback, kappa0, n_coeff, termination,
        # and the seed/direct inputs). Both L and R are legitimate ICW size
        # targets, so unlike OSSE/R-OSSE neither is rejected here. OSSE-only
        # shape coefficients (n, s, rot) and R-OSSE-only shape coefficients
        # (m, r, b, tmax) have no meaning on an ICW curve and are rejected at
        # the TOP LEVEL -- they may still appear nested inside icw_seed (a
        # separate OSSE/R-OSSE profile dict), which _has_any does not scan.
        # Coverage/manufacturability keys (coverage_angle, hold_*, kappa_abs_max,
        # dkappa_ds_abs_max, theta_max_deg, pin_mouth_radius) are valid ICW
        # top-level keys and are intentionally not part of this reject set.
        names = ("n", "s", "s1", "s2", "rot_deg", "rot", "m", "r", "b", "tmax")
        if _has_any(profile, config, names=names):
            raise family_refusal("OSSE/R-OSSE shape keys are not valid with formula ICW")
        return

    names = (("L_mm", "L", "n", "s") if uses_v3_text_import_geometry(config)
             else ("L_mm", "L", "n", "s", "rot_deg", "rot"))
    if not stretch_is_inactive({key: _pick(profile, config, names=(key,), default=0)
                                for key in ("s1", "s2")}):
        # The shared composition boundary already refused active R-OSSE Rot.
        # A numeric zero rotation is harmless, just as on the text path.
        names = ("L_mm", "L", "n", "s")
    if _has_any(profile, config, names=names):
        raise family_refusal("OSSE-only profile keys are not valid with formula R-OSSE")


def _static_float_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        raise ConfigError(f"numeric config value must be finite, got {value!r}")
    return out


def _gcurve_type_width(
    gcurve: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[int | None, float | None]:
    raw_type = _pick(gcurve, config, names=("gcurve_type", "gcurveType"), default=0)
    raw_width = _pick(
        gcurve, config, names=("gcurve_width_mm", "gcurveWidth"), default=0
    )
    type_value = _static_float_or_none(raw_type)
    width = _static_float_or_none(raw_width)
    curve_type = int(round(type_value)) if type_value is not None else None
    return curve_type, width


def _has_gcurve_keys(gcurve: Mapping[str, Any], config: Mapping[str, Any]) -> bool:
    names = (
        "gcurve_type",
        "gcurveType",
        "gcurve_width_mm",
        "gcurveWidth",
        "gcurve_aspect_ratio",
        "gcurveAspectRatio",
        "gcurve_dist",
        "gcurveDist",
        "gcurve_rot_deg",
        "gcurveRot",
        "gcurve_sf",
        "gcurveSf",
        "gcurveSF",
        "gcurve_se_n",
        "gcurveSeN",
        "gcurve_sf_a",
        "gcurveSfA",
        "gcurve_sf_b",
        "gcurveSfB",
        "gcurve_sf_m1",
        "gcurveSfM1",
        "gcurve_sf_m2",
        "gcurveSfM2",
        "gcurve_sf_n1",
        "gcurveSfN1",
        "gcurve_sf_n2",
        "gcurveSfN2",
        "gcurve_sf_n3",
        "gcurveSfN3",
    )
    return _has_any(gcurve, config, names=names)


def _gcurve_could_be_active(
    gcurve: Mapping[str, Any], config: Mapping[str, Any]
) -> bool:
    curve_type, width = _gcurve_type_width(gcurve, config)
    if curve_type is None or width is None:
        return _has_gcurve_keys(gcurve, config)
    return curve_type in {1, 2} and width > 0.0


def _validate_static_gcurve_type(
    gcurve: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    curve_type, _width = _gcurve_type_width(gcurve, config)
    if curve_type is not None and curve_type not in {0, 1, 2}:
        raise ConfigError(f"unsupported GCurve type {curve_type}")


def _validate_formula_features(
    formula: str,
    profile: Mapping[str, Any],
    cross: Mapping[str, Any],
    morph: Mapping[str, Any],
    gcurve: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    _validate_static_gcurve_type(gcurve, config)
    raw_morph_target = _pick(
        morph, config, names=("morph_target", "morphTarget"), default=0
    )
    static_morph_target = _static_float_or_none(raw_morph_target)
    if (
        static_morph_target is not None
        and int(round(static_morph_target)) not in {0, 1, 2, 3}
    ):
        raise ConfigError(
            "morphTarget must resolve to one of the valid values "
            f"0, 1, 2, or 3; got {raw_morph_target!r}"
        )
    if formula == "FREEFORM":
        if static_morph_target is None:
            raise ConfigError(
                "FREEFORM morphTarget expression cannot be proven inactive; "
                "crossSections owns the outline"
            )
        if _gcurve_could_be_active(gcurve, config):
            raise ConfigError(
                "FREEFORM does not support active guiding curves; "
                "use crossSections stations instead"
            )
        exponent = _float(
            cross,
            profile,
            config,
            names=("exponent", "cross_section_exponent"),
            default=2.0,
        )
        aspect_ratio = _float(
            cross,
            profile,
            config,
            names=("aspect_ratio", "aspectRatio"),
            default=1.0,
        )
        if not math.isclose(exponent, 2.0, rel_tol=0.0, abs_tol=1.0e-12):
            raise ConfigError("FREEFORM requires cross-section exponent=2")
        if not math.isclose(aspect_ratio, 1.0, rel_tol=0.0, abs_tol=1.0e-12):
            raise ConfigError("FREEFORM requires cross-section aspectRatio=1")
        for key, aliases in (
            ("rot", ("rot_deg", "rot")),
            ("h", ("h",)),
            ("throatExtLength", ("throat_ext_length_mm", "throatExtLength")),
            ("throatExtAngle", ("throat_ext_angle_deg", "throatExtAngle")),
            ("slotLength", ("slot_length_mm", "slotLength")),
        ):
            value = _pick(profile, config, names=aliases, default=0.0)
            if _param_is_nonzero(value, name=key):
                raise ConfigError(f"FREEFORM does not support active {key}")
        return
    if formula != "OSSE" and _gcurve_could_be_active(gcurve, config):
        raise ConfigError("guiding curves are only supported with formula OSSE")
    if formula == "OSSE" and _gcurve_could_be_active(gcurve, config):
        exponent = _float(
            cross, profile, config, names=("exponent", "cross_section_exponent"), default=2.0
        )
        aspect_ratio = _float(
            cross, profile, config, names=("aspect_ratio", "aspectRatio"), default=1.0
        )
        if not _cross_section_is_circular(exponent, aspect_ratio):
            raise control_refusal(GCURVE_CROSS_SECTION_CONFLICT, "Guiding curve mode", "Set Cross-section exponent to 2 and Cross-section aspect ratio to 1, or disable Guiding curve mode.", message="Guiding curves need a circular base cross-section.")


def _enc_depth_mm(
    config: Mapping[str, Any],
    mesh: Mapping[str, Any],
    enclosure: Mapping[str, Any],
    formula: str,
) -> float:
    """Resolve the enclosure depth (mm); 0.0 means "no enclosure".

    A bare ``depth`` is read straight from the ``enclosure`` / ``mesh`` sections, where it is
    unambiguous. At the TOP LEVEL of the config a bare ``depth`` is NOT treated as enclosure depth
    for an ICW profile -- there it is the rollback axial target (a profile param), and letting it
    trip enclosure mode silently wrapped a free-standing rollback ICW in a box. ICW enclosures must
    therefore name the depth explicitly (``encDepth`` / ``depth_mm``) or nest it under the
    ``enclosure`` section; other formulas keep the historical top-level bare-``depth`` fallback.
    """
    sectioned = _optional_float(
        enclosure, mesh, names=("depth_mm", "depth", "encDepth")
    )
    if sectioned is not None:
        return sectioned
    top_names = (
        ("depth_mm", "encDepth")
        if formula == "ICW"
        else ("depth_mm", "depth", "encDepth")
    )
    return _float(config, names=top_names, default=0.0)


def _normalise_mode(
    config: Mapping[str, Any],
    mesh: Mapping[str, Any],
    enclosure: Mapping[str, Any],
    formula: str = "OSSE",
) -> str:
    raw = (
        str(_pick(config, mesh, names=("mode",), default=""))
        .strip()
        .lower()
        .replace("_", "-")
    )
    enc_depth = _enc_depth_mm(config, mesh, enclosure, formula)
    if raw in {"enclosure", "enclosed"}:
        return "enclosure"
    if enc_depth > 0:
        if raw == "":
            # An enclosure depth implies enclosure mode when no mode is given.
            return "enclosure"
        raise ConfigError(
            f"mode {raw!r} contradicts the configured enclosure depth {enc_depth:g} mm; "
            "drop the enclosure or use mode='enclosure'"
        )
    if raw in {"bare", "inner", "open"}:
        return "bare"
    if raw in {"infinite-baffle", "infinitebaffle", "ib", "baffle"}:
        return "infinite-baffle"
    if raw == "":
        # Imported ATH text configs carry ABEC.SimType (1 = infinite baffle,
        # 2 = free standing); native configs without a mode stay freestanding.
        sim_type = _pick(config, mesh, names=("simType", "sim_type"), default=None)
        if sim_type is not None:
            try:
                sim_int = _integer(sim_type, name="simType")
            except ConfigError as exc:
                raise ConfigError(f"simType must be 1 or 2, got {sim_type!r}") from exc
            if sim_int == 1:
                return "infinite-baffle"
            if sim_int == 2:
                return "freestanding"
            raise ConfigError(f"simType must be 1 or 2, got {sim_type!r}")
        return "freestanding"
    if raw in {"free-standing", "freestanding", "free"}:
        return "freestanding"
    raise ConfigError(
        f"mode must be freestanding, enclosure, bare, or infinite-baffle, got {raw!r}"
    )


def _enclosure_from_config(
    config: Mapping[str, Any],
    mesh: Mapping[str, Any],
    enclosure: Mapping[str, Any],
    formula: str = "OSSE",
) -> HornEnclosure | None:
    depth = _enc_depth_mm(config, mesh, enclosure, formula)
    if depth <= 0.0:
        if enclosure.get("woofers"):
            raise control_refusal("enclosure.woofers requires positive enclosure depth", 'Enclosure depth', 'Increase Enclosure depth above zero, or disable the woofers.', message='Woofers need an enclosure with positive depth.')
        return None
    from .enclosure_woofers import woofer_from_config

    if "spike_woofers" in enclosure:
        raise ConfigError("enclosure.spike_woofers was experimental; use enclosure.woofers")

    return HornEnclosure(
        depth_mm=depth,
        dim_mm=enclosure.get("dim_mm"),
        ath_lf_envelope=_bool(enclosure, names=("ath_lf_envelope",), default=False),
        front_at_first_profile=_bool(enclosure, names=("front_at_first_profile",), default=False),
        woofers=tuple(woofer_from_config(row) for row in enclosure.get("woofers", [])),
        space_l_mm=_float(
            enclosure, names=("space_l_mm", "space_l", "left_margin_mm"), default=25.0
        ),
        space_t_mm=_float(
            enclosure, names=("space_t_mm", "space_t", "top_margin_mm"), default=25.0
        ),
        space_r_mm=_float(
            enclosure, names=("space_r_mm", "space_r", "right_margin_mm"), default=25.0
        ),
        space_b_mm=_float(
            enclosure, names=("space_b_mm", "space_b", "bottom_margin_mm"), default=25.0
        ),
        edge_mm=_float(enclosure, names=("edge_mm", "edge", "encEdge"), default=18.0),
        edge_type=_int(
            enclosure, names=("edge_type", "edgeType", "encEdgeType"), default=1
        ),
        plan_type=_int(
            enclosure, names=("plan_type", "planType", "encPlanType"), default=1
        ),
        plan_n=_float(enclosure, names=("plan_n", "planN", "encPlanN"), default=2.0),
        depth_margin_mm=_float(
            enclosure,
            names=("depth_margin_mm", "depth_margin", "encDepthMargin"),
            default=1.0,
        ),
        front_mesh_size_mm=_first_number(
            enclosure,
            names=(
                "front_mesh_size_mm",
                "frontMeshSize",
                "enc_front_resolution",
                "encFrontResolution",
            ),
            default=0.0,
        ),
        back_mesh_size_mm=_first_number(
            enclosure,
            names=(
                "back_mesh_size_mm",
                "backMeshSize",
                "enc_back_resolution",
                "encBackResolution",
            ),
            default=0.0,
        ),
    )


_DRIVER_ADAPTER_KEYS = (
    "driver_throat_diameter_mm",
    "driver_throat_diameter",
    "driverThroatDiameterMm",
    "driverThroatDiameter",
    "driver_throat_diameter_in",
    "driverThroatDiameterIn",
    "waveguide_throat_diameter_mm",
    "waveguide_throat_diameter",
    "waveguideThroatDiameterMm",
    "waveguideThroatDiameter",
    "waveguide_throat_diameter_in",
    "waveguideThroatDiameterIn",
)


def _diameter_radius_mm(
    *sources: Mapping[str, Any],
    mm_names: tuple[str, ...],
    inch_names: tuple[str, ...],
) -> float | None:
    diameter_mm = _optional_float(*sources, names=mm_names)
    if diameter_mm is not None:
        return 0.5 * diameter_mm
    diameter_in = _optional_float(*sources, names=inch_names)
    if diameter_in is not None:
        return 0.5 * diameter_in * 25.4
    return None


def _apply_driver_adapter(
    common: dict[str, Any],
    profile: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    driver_radius = _diameter_radius_mm(
        profile,
        config,
        mm_names=(
            "driver_throat_diameter_mm",
            "driver_throat_diameter",
            "driverThroatDiameterMm",
            "driverThroatDiameter",
        ),
        inch_names=("driver_throat_diameter_in", "driverThroatDiameterIn"),
    )
    waveguide_radius = _diameter_radius_mm(
        profile,
        config,
        mm_names=(
            "waveguide_throat_diameter_mm",
            "waveguide_throat_diameter",
            "waveguideThroatDiameterMm",
            "waveguideThroatDiameter",
        ),
        inch_names=("waveguide_throat_diameter_in", "waveguideThroatDiameterIn"),
    )
    if driver_radius is None and waveguide_radius is None:
        return
    if driver_radius is None or waveguide_radius is None:
        raise ConfigError(
            "driver adapter requires both driver and waveguide throat diameters"
        )
    if driver_radius <= 0.0 or waveguide_radius <= 0.0:
        raise control_refusal("driver and waveguide throat diameters must be > 0", 'Driver exit diameter', 'Enter positive Driver exit diameter and Body throat radius.', message='The driver or throat diameter is zero or negative.')
    if waveguide_radius < driver_radius:
        raise ConfigError(
            "driver adapter cannot shrink from waveguide throat to driver throat"
        )

    delta_radius = waveguide_radius - driver_radius
    # Both formulas anchor r0 (Throat.Diameter) at the MAIN waveguide throat
    # and taper the extension BACK to the driver end (r0 - ext*tan == driver
    # radius) — the ATH convention. Setting r0 to the driver radius here (the
    # old forward-expansion assumption) built a horn whose requested waveguide
    # throat diameter appeared nowhere in the geometry.
    common["r0"] = waveguide_radius
    if delta_radius <= 1.0e-12:
        common["throatExtLength"] = 0.0
        common["throatExtAngle"] = 0.0
        return

    ext_len = _numeric_param(common.get("throatExtLength", 0.0), name="throatExtLength")
    ext_angle_deg = _numeric_param(
        common.get("throatExtAngle", 0.0), name="throatExtAngle"
    )
    if ext_len <= 0.0 and abs(ext_angle_deg) <= 1.0e-12:
        raise control_refusal("driver adapter requires throatExtLength or throatExtAngle", 'Throat extension length', 'Set Throat extension length or Throat extension angle.', message='The driver adapter needs a length or angle.')
    if ext_len <= 0.0:
        tan_angle = np.tan(np.deg2rad(ext_angle_deg))
        if tan_angle <= 1.0e-12:
            raise ConfigError(
                "throatExtAngle must be > 0 when deriving driver adapter length"
            )
        common["throatExtLength"] = delta_radius / tan_angle
        return
    if abs(ext_angle_deg) <= 1.0e-12:
        common["throatExtAngle"] = float(np.rad2deg(np.arctan(delta_radius / ext_len)))
        return

    derived_radius = driver_radius + ext_len * np.tan(np.deg2rad(ext_angle_deg))
    if abs(derived_radius - waveguide_radius) > 1.0e-6:
        raise ConfigError(
            "driver adapter throatExtLength/throatExtAngle do not reach waveguide throat diameter"
        )


def _param_is_nonzero(value: Any, *, name: str) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    try:
        out = float(value)
    except (TypeError, ValueError):
        return True
    if not np.isfinite(out):
        raise ConfigError(f"{name} must be finite, got {value!r}")
    return abs(out) > 1.0e-12


def _reject_icw_throat_extension(common: Mapping[str, Any]) -> None:
    names = [
        key
        for key in ("throatExtLength", "throatExtAngle")
        if _param_is_nonzero(common.get(key), name=key)
    ]
    if names:
        joined = "/".join(names)
        raise control_refusal(f"formula ICW does not support throat extension ({joined})", 'Throat extension length', 'Clear Throat extension length and Throat extension angle, or choose a different horn family.', message='ICW cannot use a throat extension.')


def _uses_import_geometry_defaults(config: Mapping[str, Any]) -> bool:
    """Text defaults belong to its profile families, not native authored types."""
    if not uses_text_import_geometry(config):
        return False
    raw_formula = _pick(config, _section(config, "profile", "parameters"),
                        names=("formula", "type"), default="OSSE")
    return str(raw_formula).strip().upper() in {"OSSE", "R-OSSE", "ROSSE"}


@stretch_config_errors
def build_geometry_params(config: Mapping[str, Any], *, _native_expressions: bool = True) -> tuple[dict[str, Any], str, str]:
    imported_geometry = uses_text_import_geometry(config)
    imported_defaults = _uses_import_geometry_defaults(config)
    v2_defaults = imported_defaults and uses_v2_text_import_geometry(config)
    v3_defaults = imported_defaults and uses_v3_text_import_geometry(config)
    from .native_boundary import validate_native_boundary
    native_marker = validate_native_boundary(config)
    if native_marker == "ATH-HORN-PARTS":
        from .ath_horn_parts import configuration as horn_parts_configuration
        return horn_parts_configuration(config)
    if native_marker is not None and _native_expressions:
        from .native_expressions import configuration as expression_configuration
        expressions = expression_configuration(config, lambda scalar: build_geometry_params(scalar, _native_expressions=False))
        if expressions is not None:
            return expressions
    from .adapter_controls import configuration as controls_configuration
    controls = controls_configuration(config, build_geometry_params)
    if controls is not None:
        return controls
    from .terminating_arc import configuration as arc_configuration
    arc = arc_configuration(config, build_geometry_params)
    if arc is not None:
        return arc
    from .source_body import configuration as source_configuration
    standalone = source_configuration(config)
    if standalone is not None:
        return standalone
    from .adapter_axial import configuration as adapter_axial_configuration
    composed = adapter_axial_configuration(config, build_geometry_params)
    if composed is not None:
        return composed
    # The roundover owns Roundover x Axial, so it reads axial_scale first.
    from .mouth_roundover import configuration
    roundover = configuration(config, build_geometry_params)
    if roundover is not None:
        return roundover
    from .axial_scale import configuration as axial_configuration
    axial = axial_configuration(config, build_geometry_params)
    if axial is not None:
        return axial
    profile = _section(config, "profile", "parameters")
    mesh = _section(config, "mesh")
    enclosure = _section(config, "enclosure")
    cross = _section(config, "cross_section", "crossSection")
    morph = _section(config, "morph", "MORPH")
    gcurve = _section(config, "gcurve", "GCurve", "GCURVE")
    source = _section(config, "source", "Source")
    if "throat_adapter" in config and "throat_adapter" in profile:
        raise ConfigError("Curved adapter refused: supply throat_adapter in one location only.")
    try:
        adapter = normalize_adapter(_pick(config, profile, names=("throat_adapter",), default=None))
    except ValueError as exc:
        if isinstance(exc, UserRefusal):
            raise
        raise ConfigError(str(exc)) from exc
    if adapter is not None:
        straight_aliases = (
            "driver_throat_diameter_mm", "driver_throat_diameter", "driverThroatDiameterMm",
            "driverThroatDiameter", "driver_throat_diameter_in", "driverThroatDiameterIn",
            "waveguide_throat_diameter_mm", "waveguide_throat_diameter", "waveguideThroatDiameterMm",
            "waveguideThroatDiameter", "waveguide_throat_diameter_in", "waveguideThroatDiameterIn",
        )
        if _has_any(config, profile, names=straight_aliases):
            raise ConfigError("Curved adapter refused: clear the straight adapter diameter aliases before enabling authored mode.")
        supplied_wall = _pick(mesh, config, names=("wall_thickness_mm", "wall_thickness", "wallThickness"), default=0)
        if _numeric_param(supplied_wall, name="wall thickness") != 0:
            raise ConfigError("Curved adapter refused: positive walls are not supported in authored mode.")
        if _mesh_topology_mode(mesh) != "acoustic":
            raise ConfigError("Curved adapter refused: authored mode requires acoustic topology.")
        if _mesh_surface_fit(mesh) == "approximate":
            raise ConfigError("Curved adapter refused: approximate surface fitting is not supported.")

    requested_formula = _pick(config, profile, names=("formula", "type"), default="OSSE")
    adapter_marker = str(requested_formula).strip().upper() == "OSSE-ADAPTER"
    if adapter is not None and not adapter_marker:
        raise ConfigError("Curved adapter refused: active designs require formula='OSSE-ADAPTER' so older readers fail closed.")
    if adapter_marker and adapter is None:
        raise ConfigError("Curved adapter refused: formula='OSSE-ADAPTER' requires an active authored throat_adapter.")
    formula = _normalise_formula("OSSE" if adapter_marker else requested_formula)
    if adapter is not None:
        for key in ("s1", "s2"):
            supplied = _pick(profile, config, names=(key,), default=0)
            if _numeric_param(supplied, name=key) != 0:
                raise ConfigError(f"Curved adapter refused: {key} has no qualified construction in authored mode.")
    validate_supplied_stretch(config, formula)
    if formula in {"OSSE", "R-OSSE"}:
        composition = {key: _pick(profile, config, names=(key,), default=0.0)
                       for key in ("s1", "s2")}
        for section, keys in ((profile, COMPOSITION_PROFILE_KEYS), (gcurve, COMPOSITION_GUIDE_KEYS)):
            for key, (_, aliases) in keys.items():
                for supplied in (section, config):
                    matches = [name for name in aliases if name in supplied]
                    if matches:
                        composition[key] = supplied[matches[0]]
                        break
        validate_stretch_composition(
            composition, formula,
            length_supplied=_has_any(profile, config, names=("L_mm", "L", "Length")),
        )
    _validate_formula_specific_keys(formula, profile, config)
    _validate_formula_features(formula, profile, cross, morph, gcurve, config)
    if uses_text_import_geometry(config):
        depth_names = ("depth_mm", "encDepth") if formula == "ICW" else ("depth_mm", "depth", "encDepth")
        explicit_depth = (_has_any(enclosure, mesh, names=("depth_mm", "depth", "encDepth"))
                          or _has_any(config, names=depth_names))
        if explicit_depth and _enc_depth_mm(config, mesh, enclosure, formula) <= 0.0:
            raise UserRefusal("ATH text", "The ATH enclosure has zero or negative Depth.",
                "Set “Depth” above zero in “Mesh.Enclosure”, or remove “Mesh.Enclosure” from the ATH text.",
                diagnostic="ATH enclosure depth <= 0 is unsupported: zero-thickness enclosure sheets are not implemented")
    mode = _normalise_mode(config, mesh, enclosure, formula)
    if adapter is not None and mode != "bare":
        raise ConfigError("Curved adapter refused: authored mode currently requires bare mode.")
    enc_depth = 0.0
    enclosure_obj = _enclosure_from_config(config, mesh, enclosure, formula)
    if enclosure_obj is not None:
        if enclosure_obj.dim_mm is not None:
            from .symmetry import PLANE_FOR_SNAP_AXIS, evaluate_enclosure_symmetry
            cut_planes = {PLANE_FOR_SNAP_AXIS[axis] for axis in _symmetry_planes_for_quadrants(
                _pick(mesh, config, names=("quadrants",), default="1234"))}
            dim_reasons = evaluate_enclosure_symmetry(dim_mm=enclosure_obj.dim_mm)
            if any(dim_reasons[plane] for plane in cut_planes):
                raise control_refusal("reduced domain requires symmetric enclosure Dim on every cut axis", 'Enclosure and placement', 'Use matching opposite enclosure margins, or choose Full model in Symmetry.', message='The enclosure margins do not match across a symmetry plane.')
        enc_depth = enclosure_obj.depth_mm
    elif mode == "enclosure":
        raise control_refusal("enclosure mode requires enclosure.depth_mm > 0", 'Enclosure depth', 'Increase Enclosure depth above zero.', message='The enclosure has zero or negative depth.')

    default_wall = (0.0 if mode in {"bare", "enclosure", "infinite-baffle"} else
                    5.0 if imported_geometry and (mesh.get("athRoundover") or mesh.get("athRearShape") == 3) else 6.0)
    wall_thickness = _float(
        mesh,
        config,
        names=("wall_thickness_mm", "wall_thickness", "wallThickness"),
        default=default_wall,
    )
    if mode in {"bare", "enclosure", "infinite-baffle"}:
        wall_thickness = 0.0
    ath_controls = {}
    if any(key in mesh for key in ("athRoundover", "athRearShape", "athRearFrontOffset", "athRearStep")):
        if not imported_geometry:
            raise ConfigError("Mesh.Roundover/RearShape import controls require ATH import geometry interpretation")
        from .ath_import_surfaces import normalized_controls
        try:
            if mesh.get("athRearShape") == 3 and mode != "freestanding":
                raise ConfigError("Mesh.RearShape = 3 requires a free-standing wall")
            input_wall = wall_thickness
            ath_controls, wall_thickness = normalized_controls(mesh, wall_thickness)
            if wall_thickness != input_wall:
                logger.warning("[hornlab-mesher] Mesh.RearShape = 3 clamps Mesh.WallThickness to %g mm", wall_thickness)
        except ValueError as exc:
            if isinstance(exc, UserRefusal):
                raise
            raise ConfigError(str(exc)) from exc
    z_map_points = _pick(
        mesh,
        config,
        names=("z_map_points", "zMapPoints", "zmapPoints", "ZMapPoints"),
        default=None,
    )
    z_map_kind = _pick(
        mesh,
        config,
        names=("z_map_kind", "zMapKind"),
        default=None,
    )
    length_segments = _int(
        mesh,
        config,
        names=("length_segments", "lengthSegments"),
        default=32,
    )
    if z_map_kind is None and z_map_points is not None:
        try:
            z_map_kind = _classify_zmap_kind(
                length_segments, z_map_points, prefer_endpoint_controls=imported_geometry
            )
        except ValueError as exc:
            if isinstance(exc, UserRefusal):
                raise
            raise ConfigError(str(exc)) from exc
    default_sampling_mode = "zmap" if z_map_points is not None else "ath-default-zmap" if imported_defaults else "uniform"
    angular_segments = _int(
        mesh, config, names=("angular_segments", "angularSegments"), default=64
    )
    if uses_current_ath_axial_sampling(config) and not (
        mesh.get("_athNacPresent") or config.get("_athNacPresent")
    ):
        angular_segments = ath_angular_segments(angular_segments)
    imported_morph = imported_defaults and _pick(
        morph, config, names=("morph_target", "morphTarget"), default=None
    ) is not None

    common: dict[str, Any] = {
        "type": formula,
        "lookupProfile": _pick(
            profile, config, names=("lookupProfile", "lookup_profile"), default=None
        ),
        "r0": _scalar_or_expr(profile, config, names=("r0_mm", "r0"), default=12.7),
        "a": _scalar_or_expr(profile, config, names=("a_deg", "a"), default=(40.0 if formula == "R-OSSE" else 45.0) if v2_defaults else 60.0),
        "a0": _scalar_or_expr(profile, config, names=("a0_deg", "a0"), default=0.0 if v2_defaults else 15.5),
        "k": _scalar_or_expr(profile, config, names=("k",), default=1.0),
        "q": _scalar_or_expr(
            profile, config, names=("q",), default=(3.5 if v2_defaults else 1.0) if formula == "R-OSSE" else 0.995
        ),
        "throatExtLength": _scalar_or_expr(
            profile,
            config,
            names=("throat_ext_length_mm", "throatExtLength"),
            default=0.0,
        ),
        "throatExtAngle": _scalar_or_expr(
            profile,
            config,
            names=("throat_ext_angle_deg", "throatExtAngle"),
            default=0.0,
        ),
        "slotLength": _scalar_or_expr(
            profile, config, names=("slot_length_mm", "slotLength"), default=0.0
        ),
        "angularSegments": angular_segments,
        "cornerSegments": _int(
            mesh,
            config,
            names=("corner_segments", "cornerSegments"),
            default=ATH_DEFAULT_CORNER_SEGMENTS if uses_current_ath_axial_sampling(config) else 0,
        ),
        "lengthSegments": length_segments,
        "samplingMode": _pick(
            mesh,
            config,
            names=("sampling_mode", "samplingMode"),
            default=default_sampling_mode,
        ),
        "athParitySampling": _bool(
            mesh,
            config,
            names=("ath_parity_sampling", "athParitySampling"),
            default=False,
        ),
        "zMapPoints": z_map_points,
        "zMapKind": z_map_kind,
        "wallThickness": wall_thickness,
        "encDepth": enc_depth,
        "morphTarget": _scalar_or_expr(
            morph, config, names=("morph_target", "morphTarget"), default=0
        ),
        "morphWidth": _scalar_or_expr(
            morph, config, names=("morph_width_mm", "morphWidth"), default=0
        ),
        "morphHeight": _scalar_or_expr(
            morph, config, names=("morph_height_mm", "morphHeight"), default=0
        ),
        "morphCorner": _scalar_or_expr(
            morph, config, names=("morph_corner_mm", "morphCorner"), default=35 if imported_morph else 0
        ),
        "morphExponent": _scalar_or_expr(
            morph, config, names=("morph_exponent", "morphExponent"), default=2.0
        ),
        "morphRate": _scalar_or_expr(
            morph, config, names=("morph_rate", "morphRate"), default=3.0
        ),
        "morphFixed": _scalar_or_expr(
            morph, config, names=("morph_fixed", "morphFixed"), default=.2 if imported_morph else 0
        ),
        "morphAllowShrinkage": _scalar_or_expr(
            morph,
            config,
            names=("morph_allow_shrinkage", "morphAllowShrinkage"),
            default=0,
        ),
        "gcurveType": _scalar_or_expr(
            gcurve, config, names=("gcurve_type", "gcurveType"), default=0
        ),
        "gcurveWidth": _scalar_or_expr(
            gcurve, config, names=("gcurve_width_mm", "gcurveWidth"), default=0
        ),
        "gcurveAspectRatio": _scalar_or_expr(
            gcurve,
            config,
            names=("gcurve_aspect_ratio", "gcurveAspectRatio"),
            default=1,
        ),
        "gcurveDist": _scalar_or_expr(
            gcurve, config, names=("gcurve_dist", "gcurveDist"), default=0
        ),
        "gcurveRot": _scalar_or_expr(
            gcurve, config, names=("gcurve_rot_deg", "gcurveRot"), default=0
        ),
        "gcurveSF": _pick(
            gcurve, config, names=("gcurve_sf", "gcurveSf", "gcurveSF"), default=""
        ),
        "gcurveSf": _pick(
            gcurve, config, names=("gcurve_sf", "gcurveSf", "gcurveSF"), default=""
        ),
        "gcurveSeN": _scalar_or_expr(
            gcurve, config, names=("gcurve_se_n", "gcurveSeN"), default=3
        ),
        "gcurveSfA": _scalar_or_expr(
            gcurve, config, names=("gcurve_sf_a", "gcurveSfA"), default=1
        ),
        "gcurveSfB": _scalar_or_expr(
            gcurve, config, names=("gcurve_sf_b", "gcurveSfB"), default=1
        ),
        "gcurveSfM1": _scalar_or_expr(
            gcurve, config, names=("gcurve_sf_m1", "gcurveSfM1"), default=4
        ),
        "gcurveSfM2": _scalar_or_expr(
            gcurve, config, names=("gcurve_sf_m2", "gcurveSfM2"), default=None
        ),
        "gcurveSfN1": _scalar_or_expr(
            gcurve, config, names=("gcurve_sf_n1", "gcurveSfN1"), default=2
        ),
        "gcurveSfN2": _scalar_or_expr(
            gcurve, config, names=("gcurve_sf_n2", "gcurveSfN2"), default=2
        ),
        "gcurveSfN3": _scalar_or_expr(
            gcurve, config, names=("gcurve_sf_n3", "gcurveSfN3"), default=2
        ),
        "quadrants": _normalised_quadrants(
            _pick(mesh, config, names=("quadrants",), default="1234")
        ),
        "scale": _float(config, profile, names=("scale", "Scale"), default=1.0),
        "verticalOffset": _float(
            mesh, config, names=("vertical_offset_mm", "verticalOffset"), default=0.0
        ),
        "throatResolution": _float(
            mesh, config, names=("throat_res_mm", "throatResolution"), default=4.0
        ),
        "mouthResolution": _float(
            mesh, config, names=("mouth_res_mm", "mouthResolution"), default=8.0 if imported_defaults else 26.0
        ),
        "rearResolution": _float(
            mesh, config, names=("rear_res_mm", "rearResolution"), default=15.0
        ),
        "subdomainSlices": _scalar_or_expr(
            mesh, config, names=("subdomain_slices", "subdomainSlices"), default=""
        ),
        # None (not 0.0) when omitted: an omitted offset with SubdomainSlices
        # set takes ATH's 5 mm default; explicit 0 places a planar interface
        # directly on the requested ring.
        "interfaceOffset": _scalar_or_expr(
            mesh, config, names=("interface_offset_mm", "interfaceOffset"), default=None
        ),
        "interfaceResolution": _optional_float(
            mesh,
            config,
            names=("interface_res_mm", "interfaceResolution"),
        ),
        "sourceShape": _scalar_or_expr(
            source, config, names=("source_shape", "sourceShape"), default=1
        ),
        "sourceRadius": _scalar_or_expr(
            source, config, names=("source_radius_mm", "sourceRadius"), default=-1
        ),
        "sourceCurv": _scalar_or_expr(
            source, config, names=("source_curv", "sourceCurv"), default=0
        ),
        "profileSystem": {
            "crossSection": {
                "exponent": _float(
                    cross,
                    profile,
                    config,
                    names=("exponent", "cross_section_exponent"),
                    default=2.0,
                ),
                "aspectRatio": _float(
                    cross,
                    profile,
                    config,
                    names=("aspect_ratio", "aspectRatio"),
                    default=1.0,
                ),
            },
        },
    }
    keeps_slot = _pick(morph, config, names=(MORPH_KEEPS_SLOT_KEY,), default=False if imported_morph else None)
    if keeps_slot is not None:
        common[MORPH_KEEPS_SLOT_KEY] = bool(keeps_slot)
    length_mode = _pick(
        profile,
        config,
        names=("_athLengthMode", "athLengthMode", "length_mode", "lengthMode"),
        default=None,
    )
    if length_mode is not None:
        common["_athLengthMode"] = length_mode
    if imported_geometry:
        common[TEXT_IMPORT_VERSION_KEY] = config[TEXT_IMPORT_VERSION_KEY]
        # Carry the sampling rule as plain transport data for dictionary consumers.
        if ATH_AXIAL_RULE_KEY in config:
            common[ATH_AXIAL_RULE_KEY] = config[ATH_AXIAL_RULE_KEY]
        # Ephemeral construction retained before a consumer changes density.
        for key in (ACOUSTIC_MORPH_DIMENSIONS_KEY, ACOUSTIC_MORPH_ANGLE_MAP_KEY,
                    ACOUSTIC_MORPH_START_KEY, ACOUSTIC_ROSSE_MORPH_STATION_KEY,
                    ACOUSTIC_AXIAL_STATIONS_KEY):
            if key in config:
                common[key] = config[key]
    common.update(ath_controls)
    if "athAxialScale" in config:
        if not v3_defaults:
            raise ath_refusal("Scale.Z requires ath-2026-09a-v3; explicitly reimport a copy with that stamp to change its geometry")
        axis = _numeric_param(config["athAxialScale"], name="Scale.Z")
        if not math.isfinite(axis) or axis <= 0:
            raise ath_refusal("Scale.Z must be a positive finite constant")
        common["athAxialScale"] = axis
    ext_segments = _pick(mesh, config, names=("athThroatExtSegments",), default=None)
    if ext_segments is not None:
        if not v3_defaults:
            raise ath_refusal("Mesh.ThroatExtSegments requires ath-2026-09a-v3; explicitly reimport a copy with that stamp to change its geometry")
        if formula == "OSSE" and not uses_current_ath_axial_sampling(config):
            raise ath_refusal("Mesh.ThroatExtSegments requires the current ATH OSSE sampling rule")
        from .text_import import ath_throat_extension_segments
        try:
            common["athThroatExtSegments"] = ath_throat_extension_segments({"athThroatExtSegments": ext_segments})
        except ValueError as exc:
            raise ath_refusal(str(exc)) from exc
    if mesh.get("_athNacPresent") or config.get("_athNacPresent"):
        common["_athNacPresent"] = True
    _apply_driver_adapter(common, profile, config)
    if formula in {"OSSE", "R-OSSE"}:
        for name in ("s1", "s2"):
            common[name] = _pick(profile, config, names=(name,), default=0.0)
        common = canonical_stretch_params(common)
    if formula == "ICW":
        _reject_icw_throat_extension(common)

    if formula == "OSSE":
        common.update(
            {
                "L": _scalar_or_expr(
                    profile, config, names=("L_mm", "L"), default=120.0
                ),
                "n": _scalar_or_expr(profile, config, names=("n",), default=4.0),
                "s": _scalar_or_expr(profile, config, names=("s",), default=0.5 if v2_defaults else 0.0),
                # The half-sine bulge. It was parsed (profile ``h`` / ATH-text
                # ``OS.h``) and applied by the sampler, but never copied here, so
                # every config-driven build -- preview, solve and export alike --
                # silently built it as 0.
                "h": _scalar_or_expr(profile, config, names=("h",), default=0.0),
                "rot": _scalar_or_expr(
                    profile, config, names=("rot_deg", "rot"), default=0.0
                ),
            }
        )
        if (uses_v5_text_import_geometry(config)
                and eval_param(_pick(profile, config, names=("throatProfile",), default=1), 0.0, 1.0) == 3):
            # Designs saved before V5 were built as OS-SE whatever they say here, and keep that shape.
            common["throatProfile"] = 3
            for name in ("circArcRadius", "circArcTermAngle"):
                if _has_any(profile, config, names=(name,)):
                    common[name] = _scalar_or_expr(profile, config, names=(name,), default=0.0)
    elif formula == "FREEFORM":
        if _has_any(profile, config, names=("overshootPolicy",)):
            # Dropped silently here while build_freeform_geometry refuses it,
            # so ``overshootPolicy = "allow"`` was accepted and ignored.
            raise ConfigError(
                "FREEFORM overshootPolicy was removed; tangent speed is now solved "
                "automatically"
            )
        for key in (
            "profileH",
            "profileV",
            "crossSections",
            "inflectionPolicy",
        ):
            value = _pick(profile, names=(key,), default=None)
            if value is not None:
                common[key] = value
    elif formula == "LOOKUP":
        # No analytic coefficients: the precomputed lookupProfile (threaded
        # into common above) fully defines the radial profile.
        pass
    elif formula == "ICW":
        # ICW reads its targets/seed straight off the params dict in
        # build_icw_curve. r0/a0 are already in ``common``; thread the rest
        # through. Only keys actually present are forwarded so the kernel keeps
        # applying its own defaults for the optional targets.
        common["termination"] = _pick(
            profile, config, names=("termination",), default="flat_baffle"
        )
        termination = str(common["termination"] or "flat_baffle").strip().lower()
        if termination == "flat_baffle":
            common["L"] = _scalar_or_expr(
                profile, config, names=("L_mm", "L"), default=120.0
            )
            common["R"] = _scalar_or_expr(
                profile, config, names=("R_mm", "R"), default=150.0
            )
        else:
            # Rollback reads R with r_aperture as a fallback; materialising the
            # flat-baffle defaults here would silently override an explicit
            # r_aperture with R=150. Thread L/R only when actually configured.
            for key, src_names in (("L", ("L_mm", "L")), ("R", ("R_mm", "R"))):
                if _pick(profile, config, names=src_names, default=None) is not None:
                    common[key] = _scalar_or_expr(
                        profile, config, names=src_names, default=None
                    )
        for key, src_names in (
            ("kappa0", ("kappa0",)),
            ("r_aperture", ("r_aperture",)),
            ("n_coeff", ("n_coeff",)),
            ("theta1", ("theta1_deg", "theta1")),
            ("x_aperture", ("x_aperture",)),
            ("depth", ("depth",)),
            ("x_setback", ("x_setback",)),
            ("coverage_angle", ("coverage_angle", "coverage_angle_deg")),
            ("hold_start", ("hold_start",)),
            ("hold_end", ("hold_end",)),
            ("kappa_abs_max", ("kappa_abs_max",)),
            ("dkappa_ds_abs_max", ("dkappa_ds_abs_max",)),
            ("theta_max_deg", ("theta_max_deg",)),
            ("icw_S", ("icw_S",)),
        ):
            value = _pick(profile, config, names=src_names, default=None)
            if value is not None:
                common[key] = _scalar_or_expr(
                    profile, config, names=src_names, default=None
                )
        pin_mouth_radius = _pick(
            profile, config, names=("pin_mouth_radius", "pinMouthRadius"), default=None
        )
        if pin_mouth_radius is not None:
            common["pin_mouth_radius"] = _bool(
                profile,
                config,
                names=("pin_mouth_radius", "pinMouthRadius"),
                default=False,
            )
        # Seed / direct-coefficient inputs are passed through verbatim (nested
        # dict / list), not coerced to scalars.
        seed = _pick(profile, config, names=("icw_seed",), default=None)
        if seed is not None:
            common["icw_seed"] = seed
        coeffs = _pick(profile, config, names=("icw_coeffs",), default=None)
        if coeffs is not None:
            common["icw_coeffs"] = coeffs
    else:
        common.update(
            {
                "R": _scalar_or_expr(
                    profile, config, names=("R_mm", "R"), default=200.0 if v2_defaults else 150.0
                ),
                "tmax": _scalar_or_expr(profile, config, names=("tmax",), default=1.0),
            }
        )
        if v3_defaults and _has_any(profile, config, names=("rot_deg", "rot")):
            common["rot"] = _scalar_or_expr(profile, config, names=("rot_deg", "rot"), default=0)
            if isinstance(common["rot"], (int, float)) and not math.isfinite(common["rot"]):
                raise ath_refusal("Rot must be finite")
        for key in ("m", "r", "b"):
            value = _pick(profile, config, names=(key,), default=None)
            if value is None and v2_defaults:
                value = {"m": .9, "r": .25, "b": .4}[key]
            if value is not None:
                common[key] = _scalar_or_expr(
                    profile, config, names=(key,), default=value
                )

    _validate_coverage_angles(common, formula)

    if 'athRosseTruncMm' in config:
        from .rosse_truncation import KEY, validate
        common[KEY] = config[KEY]
        validate(common, mode=mode)

    if formula == "FREEFORM":
        try:
            _validate_freeform_config(common)
        except ValueError as exc:
            if isinstance(exc, UserRefusal):
                raise
            raise ConfigError(str(exc)) from exc

    if formula in {"OSSE", "R-OSSE"}:
        if not stretch_is_inactive(common):
            # Omit absent optional guide inputs on the numeric-only path.
            # Explicit nonnumeric values were refused before normalization.
            for key, absent in (("gcurveSF", ""), ("gcurveSf", ""), ("gcurveSfM2", None)):
                if common[key] == absent:
                    common.pop(key)
        validate_stretch_composition(
            {**common, "rot": _pick(profile, config, names=("rot_deg", "rot"), default=0.0)},
            formula,
            length_supplied=_has_any(profile, config, names=("L_mm", "L", "Length")),
        )
    if adapter is not None:
        common["throat_adapter"] = adapter
        # Keep raw profile selection visible to the bounded adapter validator.
        common["throatProfile"] = _pick(profile, config, names=("throatProfile", "throat_profile"), default=1)
        try:
            construction = resolve_adapter(common)
        except ValueError as exc:
            if isinstance(exc, UserRefusal):
                raise
            raise ConfigError(str(exc)) from exc
        common["construction_fingerprint"] = construction.fingerprint
    if common.get("athRoundover") or common.get("athRearShape") == 3:
        from .ath_import_surfaces import validate_combinations
        try:
            validate_combinations(common)
        except ValueError as exc:
            if isinstance(exc, UserRefusal):
                raise
            raise ConfigError(str(exc)) from exc
    return common, formula, mode


def _normalised_quadrants(value: Any) -> str:
    """Normalise Mesh.Quadrants to Ath's canonical coverage ({1, 12, 14, 1234}).

    Delegates to the shared parser, which follows Ath's atoi rule: it reads a leading
    integer and maps 1234/12/14 to full/half-y/half-x and every other value —
    including junk, empties and permutations like "21" — to a quarter model. It never
    raises, matching Ath, which silently treats unrecognised values as the quarter
    default (a well-defined Q1 grid) rather than erroring or building the degenerate
    open full-circle grid this mesher's earlier set-based logic produced.
    """
    return _normalise_quadrants_common(value)


def _symmetry_planes_for_quadrants(quadrants: str) -> tuple[str, ...]:
    """Map grid quadrant coverage to open-grid snap axes.

    In the mesher's ``"x"``/``"y"`` snap-axis convention (``"x"`` is the
    x=0 / yz plane, ``"y"`` is the y=0 / xz plane): quadrant 1 is bounded by
    both planes, "12" by the xz plane (snap ``"y"``), "14" by the yz plane
    (snap ``"x"``). Full coverage ("1234") returns no planes. The metal
    solver's flag for the same coverage is
    :func:`hornlab_mesher.symmetry.native_symmetry_plane_for_quadrants`.
    """

    return _symmetry_planes_for_quadrants_common(quadrants)


def _native_check_open_edges_for_mode(mode: str) -> bool:
    """Whether the metal solver's cut-plane open-edge guard applies to ``mode``.

    ``bare`` horns radiate from an open mouth, so their free mouth rims are
    legitimate solve boundaries and the guard must be disabled. Coupled
    infinite-baffle, freestanding, and enclosure modes cap the mouth, so any
    reduced-domain open edges lie on cut planes and the strict check stays on.
    """

    return mode != "bare"


def _mesh_report(
    info_physical_groups: Mapping[int, str],
    edge_stats_mm: Mapping[int, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    for tag, stats in edge_stats_mm.items():
        name = info_physical_groups.get(int(tag), str(tag))
        entry = {key: float(value) for key, value in stats.items()}
        report[name] = entry
    return report


_REMOVED_MESH_KEYS: dict[str, str] = {
    "max_frequency_hz": "use throat_res_mm, mouth_res_mm, and rear_res_mm",
    "maxFrequencyHz": "use throat_res_mm, mouth_res_mm, and rear_res_mm",
    "maxFrequency": "use throat_res_mm, mouth_res_mm, and rear_res_mm",
    "f_max_hz": "use throat_res_mm, mouth_res_mm, and rear_res_mm",
    "fMaxHz": "use throat_res_mm, mouth_res_mm, and rear_res_mm",
    "elements_per_wavelength": "use the semantic *_res_mm values",
    "elementsPerWavelength": "use the semantic *_res_mm values",
    "throat_epw": "use throat_res_mm",
    "throatEpw": "use throat_res_mm",
    "mouth_epw": "use mouth_res_mm",
    "mouthEpw": "use mouth_res_mm",
    "rear_epw": "use rear_res_mm",
    "rearEpw": "use rear_res_mm",
    "interface_epw": "use interface_res_mm",
    "interfaceEpw": "use interface_res_mm",
    "aperture_epw": "use aperture_res_scale and mouth_res_mm",
    "apertureEpw": "use aperture_res_scale and mouth_res_mm",
    "speed_of_sound_m_s": "mesh sizing is millimetre-only",
    "speedOfSound": "mesh sizing is millimetre-only",
    "curvature_segments": "curvature sizing is disabled; use the local *_res_mm values",
    "curvatureSegments": "curvature sizing is disabled; use the local *_res_mm values",
}


def _reject_removed_mesh_keys(
    config: Mapping[str, Any], mesh: Mapping[str, Any]
) -> None:
    for mapping in (mesh, config):
        for key, migration in _REMOVED_MESH_KEYS.items():
            if key in mapping:
                raise ConfigError(
                    f"mesh key {key!r} was removed by the millimetre-only mesh contract; "
                    f"{migration}"
                )


def _mesh_topology_mode(mesh: Mapping[str, Any]) -> str:
    raw = _pick(
        mesh, names=("topology", "topology_mode", "topologyMode"), default="acoustic"
    )
    mode = str(raw or "acoustic").strip().lower()
    if mode not in {"acoustic", "legacy"}:
        raise ConfigError("mesh topology must be 'acoustic' or 'legacy'")
    preserve = _bool(mesh, names=("preserve_grid", "preserveGrid"), default=False)
    if preserve and mode != "legacy":
        raise ConfigError(
            "preserve_grid pins sampled CAD faces and is only available with mesh.topology='legacy'"
        )
    return mode


def _mesh_surface_fit(mesh: Mapping[str, Any]) -> str:
    """Read mesh.surface_fit, the acoustic B-spline patch fitting mode.

    Defaults to ``auto``, which ``PointGridHornGeometry`` resolves to
    ``interpolate`` on everything it can mesh and ``approximate`` on FREEFORM.
    ``interpolate`` removes the inward pole-fit bias at the same triangle count.
    """

    raw = _pick(mesh, names=("surface_fit", "surfaceFit"), default="auto")
    mode = str(raw or "auto").strip().lower()
    if mode not in {"auto", "approximate", "interpolate"}:
        raise ConfigError(
            "mesh surface_fit must be 'auto', 'approximate' or 'interpolate'"
        )
    return mode


def _mesh_density_from_config(
    config: Mapping[str, Any],
    *,
    allow_large_mesh: bool | None = None,
) -> MeshDensity:
    mesh = _section(config, "mesh")
    imported_defaults = _uses_import_geometry_defaults(config)
    enclosure = _section(config, "enclosure")
    _reject_removed_mesh_keys(config, mesh)
    configured_allow_large = _bool(
        mesh,
        names=("allow_large_mesh", "allowLargeMesh"),
        default=False,
    )
    deviation = mesh.get("surface_deviation_mm")
    if isinstance(deviation, bool):
        raise control_refusal("surface_deviation_mm must be a finite positive number or null", 'Max surface deviation', 'Enter a positive finite Max surface deviation, or turn it Off.', message='Max surface deviation must be positive when enabled.')
    density = MeshDensity(
        surface_deviation_mm=_optional_float(mesh, names=("surface_deviation_mm",)),
        throat_res_mm=_float(
            mesh,
            config,
            names=("throat_res_mm", "throat_res", "throatResolution"),
            default=4.0,
        ),
        mouth_res_mm=_float(
            mesh,
            config,
            names=("mouth_res_mm", "mouth_res", "mouthResolution"),
            default=8.0 if imported_defaults else 26.0,
        ),
        rear_res_mm=_float(
            mesh,
            config,
            names=("rear_res_mm", "rear_res", "rearResolution"),
            default=15.0,
        ),
        aperture_res_scale=_float(
            mesh,
            config,
            names=(
                "aperture_res_scale",
                "apertureResolutionScale",
                "aperture_cap_coarsening",
                "apertureCapCoarsening",
            ),
            default=1.0,
        ),
        enc_front_res_mm=_pick(
            mesh,
            enclosure,
            names=("enc_front_res_mm", "enc_front_resolution", "encFrontResolution"),
            default=None,
        ),
        enc_back_res_mm=_pick(
            mesh,
            enclosure,
            names=("enc_back_res_mm", "enc_back_resolution", "encBackResolution"),
            default=None,
        ),
        interface_res_mm=_optional_float(
            mesh,
            names=("interface_res_mm", "interface_res", "interfaceResolution"),
        ),
        max_triangles=_int(
            mesh,
            names=("max_triangles", "maxTriangles"),
            default=18_000,
        ),
        allow_large_mesh=(
            configured_allow_large
            if allow_large_mesh is None
            else bool(allow_large_mesh)
        ),
    )
    try:
        validate_mesh_density(density)
    except ValueError as exc:
        if isinstance(exc, UserRefusal):
            raise
        raise ConfigError(str(exc)) from exc
    return density


def enclosure_quadrant_resolutions(config: Mapping[str, Any]) -> dict[str, list[float]]:
    """The front and back enclosure mesh sizes per quadrant (q1..q4) a config asks for.

    Expanded exactly as the mesher applies them (a short list repeats its
    last value; an invalid entry takes the mouth resolution), so a caller can
    tell whether they mirror across a symmetry plane.
    """
    from .density import _parse_quadrant_resolutions

    density = _mesh_density_from_config(config)
    return {
        name: _parse_quadrant_resolutions(value, density.mouth_res_mm)
        for name, value in (
            ("front_resolution", density.enc_front_res_mm),
            ("back_resolution", density.enc_back_res_mm),
        )
    }

def _num_or_default(value: Any, default: float, *, control: str) -> float:
    """Numeric param with an explicit unset check.

    ``0`` is a meaningful value for several params (``sourceShape = 0`` is the
    flat disc), so only ``None``/blank counts as unset — never falsiness.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        label = control_label(control)
        raise control_refusal(str(exc), label, f"Enter a plain number in {label}.",
                              message=f"{label} needs a plain number.") from exc


def _interfaces_from_params(
    params: Mapping[str, Any],
    n_length: int,
    *,
    requested_slice_map: Any = None,
    fitted_slice_map: Any = None,
) -> tuple[HornInterface, ...]:
    slices = [
        int(round(value)) for value in _number_list(params.get("subdomainSlices"))
    ]
    try:
        offsets = _parse_number_list(
            params.get("interfaceOffset"), allow_scalar=True, evaluate=False
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError("Mesh.InterfaceOffset must contain finite non-negative offsets") from exc
    if any(not math.isfinite(offset) or offset < 0.0 for offset in offsets):
        raise ConfigError("Mesh.InterfaceOffset must contain finite non-negative offsets")
    if not slices:
        return ()

    if not offsets:
        # ATH defaults Mesh.InterfaceOffset to 5 mm when SubdomainSlices are
        # set; an omitted offset used to silently drop the interfaces entirely.
        offsets = [5.0]
    if len(offsets) == 1 and len(slices) > 1:
        offsets = offsets * len(slices)
    if len(offsets) != len(slices):
        raise ConfigError(
            f"Mesh.SubdomainSlices lists {len(slices)} slices but Mesh.InterfaceOffset "
            f"lists {len(offsets)} offsets; give one offset or one per slice"
        )

    interfaces: list[HornInterface] = []
    fitted_last_ring = int(n_length)
    # SubdomainSlices belong to the caller's requested control grid. The
    # acoustic fit is allowed to refine or trim that grid, so applying the raw
    # indices to the fitted grid silently moves every interface (for example,
    # requested slice 10 of 20 became slice 10 of 144). With both slice maps
    # at hand the requested ring's axial station is looked up in the fitted
    # grid, which the fit pins it into. Scaling the index instead preserves the
    # position only when both grids share an axial map, which the acoustic fit
    # does not: requested z = 25/50/75 mm landed at 14.0/51.9/88.5 mm.
    requested_map = (
        None
        if requested_slice_map is None
        else np.asarray(requested_slice_map, dtype=np.float64)
    )
    fitted_map = (
        None if fitted_slice_map is None else np.asarray(fitted_slice_map, dtype=np.float64)
    )
    if requested_map is not None:
        requested_last_ring = len(requested_map) - 1
    else:
        requested_last_ring = max(
            1, int(round(_num_or_default(params.get("lengthSegments"), fitted_last_ring, control="lengthSegments")))
        )
    for slice_index, offset in zip(slices, offsets):
        # Imported text configs address grid slices; keep valid indices and ignore
        # out-of-range declarations rather than guessing a different topology.
        if 0 <= int(slice_index) <= requested_last_ring:
            if requested_map is not None and fitted_map is not None:
                station = float(requested_map[int(slice_index)])
                fitted_slice_index = int(np.argmin(np.abs(fitted_map - station)))
                if abs(float(fitted_map[fitted_slice_index]) - station) > 1.0e-7:
                    raise ConfigError(
                        f"Mesh.SubdomainSlices ring {int(slice_index)} (normalised "
                        f"station {station:.6g}) is missing from the fitted acoustic grid"
                    )
            else:
                fitted_slice_index = int(
                    round(int(slice_index) * fitted_last_ring / requested_last_ring)
                )
            interfaces.append(
                HornInterface(
                    slice_index=fitted_slice_index,
                    offset_mm=float(offset),
                )
            )
        else:
            logger.warning(
                "[hornlab-mesher] ignoring out-of-range Mesh.SubdomainSlices index %d "
                "(requested grid has rings 0..%d)",
                int(slice_index),
                requested_last_ring,
            )
    return tuple(interfaces)


def _reshape_grid(raw: Any, n_phi: int, n_length: int, name: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    expected = n_phi * (n_length + 1) * 3
    if arr.size != expected:
        raise ConfigError(f"{name} has {arr.size} values; expected {expected}")
    return arr.reshape(n_phi, n_length + 1, 3)


def _validate_mode_contract(params: Mapping[str, Any], mode: str) -> None:
    if mode == "freestanding":
        thickness = float(params.get("wallThickness") or 0.0)
        if not math.isfinite(thickness) or thickness <= 0.0:
            raise ConfigError(
                "freestanding mode requires Mesh.WallThickness/wall_thickness_mm > 0; "
                "use mode='bare' for an inner-only open horn"
            )


def _freeform_source_auto_angle_deg(report: Mapping[str, Any]) -> float:
    """FREEFORM's stand-in for ATH's average throat opening angle.

    FREEFORM has no ATH counterpart to match, but its throat opens at a
    different angle in H and V, so taking H alone would aim the automatic cap at
    one axis. The mean of the two is the direct analogue of the azimuthal mean
    the formula families use.
    """

    throat = report["tangentAnglesDeg"]
    return 0.5 * (float(throat["H"]["throat"]) + float(throat["V"]["throat"]))


def _source_auto_angle_deg(params: Mapping[str, Any], formula: str) -> float:
    if "controlsAdapter" in params:
        from .adapter_controls import ControlsMeridian
        return ControlsMeridian.from_params(params).source_angle_deg
    """Throat opening angle used for automatic source cap construction."""
    if params.get("throat_adapter"):
        adapter = resolve_adapter(params)
        if adapter is not None:
            return adapter.payload["exit_half_angle_deg"]
    if formula == "FREEFORM":
        return _freeform_source_auto_angle_deg(build_freeform_geometry(params).report())
    if params.get("throatProfile") == 3 and uses_v5_text_import_geometry(params):
        from .profile_formulas import circular_arc_source_angle_deg
        return circular_arc_source_angle_deg(params)
    if (uses_v4_text_import_geometry(params) and formula in {"OSSE", "R-OSSE"}
            or uses_v3_text_import_geometry(params) and (
            "athAxialScale" in params or "athThroatExtSegments" in params
            or (formula == "R-OSSE" and params.get("rot", 0) != 0))):
        # ATH fits the automatic wavefront to the authored first wall chord,
        # after rotation/scaling. Acoustic refinement must not change it.
        # Saved V3 designs keep the rule for the three controls only.
        authored = build_point_grid_arrays({**params, "wallThickness": 0,
                                           "quadrants": "1234"})["inner_grid"]
        radius = np.linalg.norm(authored[:, :2, :2], axis=2)
        angles = np.arctan2(radius[:, 1] - radius[:, 0], authored[:, 1, 2] - authored[:, 0, 2])
        return float(np.degrees(np.mean(angles)))
    return azimuthal_mean(params.get("a0"), 15.5)


def _source_curv(params: Mapping[str, Any], auto_angle_deg: float | None) -> int:
    """Direction of the cap. ATH turns its automatic one inward in a narrowing throat."""
    curv = int(_num_or_default(params.get("sourceCurv"), 0, control="sourceCurv"))
    if (curv == 0 and auto_angle_deg is not None and auto_angle_deg < 0
            and uses_v4_text_import_geometry(params)
            and _num_or_default(params.get("sourceRadius"), -1, control="sourceRadius") <= 0):
        return -1
    return curv


# Bounds on the control grid the acoustic fit is actually allowed to produce.
MAX_EFFECTIVE_PHI_PROFILES = 4096
MAX_EFFECTIVE_AXIAL_RINGS = 4097
MAX_EFFECTIVE_CONTROL_POINTS = 1_000_000
# A converged direction with more slack than this is over-resolved and gets
# trimmed back toward its requirement.
TRIM_SLACK = 0.95


def _corner_arc_edge_mask(grid: Mapping[str, Any]) -> np.ndarray | None:
    """Flag the azimuth intervals that lie inside a fixed morph corner arc.

    The full-circle angle list is built by mirroring one quadrant, so folding an
    azimuth onto ``[0, pi/2]`` with ``atan2(|sin|, |cos|)`` recovers exactly the
    quadrant sample it came from -- no tolerance games, and it survives the
    symmetry-reduced angle subsets unchanged. An interval counts as a corner
    interval only when *both* endpoints sit on the arc, so the wall interval
    that ends at the tangency point still refines with the angular budget.
    """

    freeform_spans = grid.get("freeform_corner_arc_spans")
    if freeform_spans is not None:
        phi_grid = np.asarray(grid.get("phi_grid") or (), dtype=np.float64)
        if phi_grid.ndim != 2 or phi_grid.shape[0] < 2:
            return None
        spans = list(freeform_spans)
        if len(spans) != phi_grid.shape[1]:
            return None
        folded = np.arctan2(np.abs(np.sin(phi_grid)), np.abs(np.cos(phi_grid)))
        edges = np.zeros(
            (
                phi_grid.shape[0] if bool(grid.get("full_circle", True)) else phi_grid.shape[0] - 1,
                phi_grid.shape[1],
            ),
            dtype=bool,
        )
        for ring, span in enumerate(spans):
            if not span:
                continue
            theta1, theta2 = float(span[0]), float(span[1])
            on_arc = (folded[:, ring] >= theta1 - 1.0e-12) & (
                folded[:, ring] <= theta2 + 1.0e-12
            )
            ring_edges = on_arc[:-1] & on_arc[1:]
            if bool(grid.get("full_circle", True)):
                ring_edges = np.concatenate(
                    (ring_edges, [bool(on_arc[-1] and on_arc[0])])
                )
            edges[:, ring] = ring_edges
        return edges if np.any(edges) else None

    span = grid.get("morph_corner_arc_span")
    if not span:
        return None
    theta1, theta2 = float(span[0]), float(span[1])
    angles = np.asarray(grid.get("angle_list") or (), dtype=np.float64)
    if angles.size < 2:
        return None
    folded = np.arctan2(np.abs(np.sin(angles)), np.abs(np.cos(angles)))
    on_arc = (folded >= theta1 - 1.0e-12) & (folded <= theta2 + 1.0e-12)
    edges = on_arc[:-1] & on_arc[1:]
    if bool(grid.get("full_circle", True)):
        edges = np.concatenate((edges, [bool(on_arc[-1] and on_arc[0])]))
    return edges


def _sampling_metadata(
    working: Mapping[str, Any], grid: Mapping[str, Any]
) -> dict[str, Any]:
    """Report both the nominal segment counts and the grid they actually produced."""

    n_phi = int(grid["grid_n_phi"])
    n_length = int(grid["grid_n_length"])
    fold = grid.get("outer_offset_fold")
    return {
        **({"outerOffsetFold": str(fold)} if fold else {}),
        **({"outerEnvelope": True} if grid.get("outer_envelope") else {}),
        "geometrySampleAngularSegments": int(working["angularSegments"]),
        "geometrySampleLengthSegments": int(working["lengthSegments"]),
        "geometrySamplePhiProfiles": n_phi,
        "geometrySampleAxialRings": n_length + 1,
        "geometrySampleControlPoints": n_phi * (n_length + 1),
        "geometrySampleCornerArcSubdivision": int(
            working.get(ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY) or 1
        ),
        # The fit samples on its own axial map (ATH's throat-clustered default
        # unless a custom z-map was given); say so rather than leave it implicit.
        "geometrySampleAxialMap": str(grid.get("sampling_mode") or ""),
    }


def _saturated_reason(
    working: Mapping[str, Any],
    max_segments: int,
    max_arc_subdivision: int,
    ordinary_factor: float,
    corner_factor: float,
    axial_factor: float,
) -> str:
    """Which cap actually stopped refinement (they are not interchangeable)."""

    hit: list[str] = []
    if ordinary_factor > 1.0 and int(working["angularSegments"]) >= max_segments:
        hit.append(f"the {max_segments}-segment azimuth limit")
    if axial_factor > 1.0 and int(working["lengthSegments"]) >= max_segments:
        hit.append(f"the {max_segments}-segment axial limit")
    if corner_factor > 1.0 and (
        int(working.get(ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY) or 1) >= max_arc_subdivision
    ):
        hit.append(f"the {max_arc_subdivision}x corner-arc subdivision limit")
    return " and ".join(hit) if hit else "a refinement step that made no progress"


def _check_effective_grid_caps(grid: Mapping[str, Any], density: MeshDensity) -> None:
    """Bound the grid that was actually produced, not the inputs that seeded it.

    ``points_per_quadrant = ceil((angularSegments + cornerSegments)/4)`` is
    mirrored over four quadrants and then grows again with the corner arc, so
    capping the two inputs never bounded the real control net.
    """

    n_phi = int(grid["grid_n_phi"])
    rings = int(grid["grid_n_length"]) + 1
    for value, limit, what in (
        (n_phi, MAX_EFFECTIVE_PHI_PROFILES, f"{n_phi} azimuth profiles"),
        (rings, MAX_EFFECTIVE_AXIAL_RINGS, f"{rings} axial rings"),
        (
            n_phi * rings,
            MAX_EFFECTIVE_CONTROL_POINTS,
            f"{n_phi * rings:,} control points",
        ),
    ):
        if value > limit:
            raise control_refusal(
                "the acoustic control grid needed for the requested mm resolution "
                f"(throat {density.throat_res_mm:g} mm, mouth "
                f"{density.mouth_res_mm:g} mm) is too large: {what} exceeds the "
                f"limit of {limit:,}. Use a coarser throat/mouth resolution.",
                "Throat mesh resolution", "Increase Throat mesh resolution and Mouth mesh resolution to use a coarser mesh.",
                message="The requested mesh resolution needs too many surface samples.")


def _sampling_failure_message(
    *,
    angular_ratio: float,
    corner_angular_ratio: float,
    sagitta_ratio: float,
    axial_ratio: float,
    density: MeshDensity,
    n_phi: int,
    n_length: int,
    arc_subdivision: int,
    stop_reason: str,
    twist_note: str = "",
) -> str:
    """Name the feature that actually blocked the fit, not just the cap."""

    candidates = (
        (corner_angular_ratio, "corner-arc chord",
         "reduce Morph Corner Radius or raise the mouth resolution"),
        (angular_ratio, "azimuth chord",
         "raise the throat/mouth resolution, or simplify a discontinuous phi expression"),
        (sagitta_ratio, "azimuth curvature",
         "raise the throat/mouth resolution, or simplify a high-curvature phi expression"),
        (axial_ratio, "axial chord",
         "raise the throat/mouth resolution"),
    )
    worst_ratio, worst_name, remedy = max(candidates, key=lambda item: item[0])
    if twist_note:
        # The chord across a twisted ring pair does not shrink with the axial
        # spacing, so "raise the resolution" would be a false remedy.
        remedy = twist_note
    return (
        "cannot fit the acoustic geometry to the requested mm resolution "
        f"(throat {density.throat_res_mm:g} mm, mouth {density.mouth_res_mm:g} mm): "
        f"the {worst_name} is still {worst_ratio:.2f}x its limit; {remedy}. "
        f"Refinement stopped at {stop_reason} with a control grid of "
        f"{n_phi} x {n_length + 1} samples "
        f"(corner-arc subdivision {arc_subdivision}x)."
    )


def _requested_axial_layout(
    params: Mapping[str, Any], formula: str
) -> dict[str, Any] | None:
    """What the requested grid resolves by axial station, or ``None``.

    Only configs whose geometry depends on a station need the requested grid
    built: a morph whose start snaps to a station or sits behind a throat
    prefix, and subdomain interfaces, which name rings. Every other config
    skips the extra build and is sampled exactly as before.
    """

    slices = _number_list(params.get("subdomainSlices"))
    morph_param = params.get("morphTarget")
    if morph_param is None:
        morph_possible = False
    elif isinstance(morph_param, (int, float)):
        morph_possible = int(round(float(morph_param))) in {1, 2, 3}
    else:
        morph_possible = True
    morph_possible = morph_possible and formula != "FREEFORM"
    if not slices and not morph_possible:
        return None
    # The outer shell plays no part in stations; skip its offset work.
    grid = build_point_grid_arrays({**params, "wallThickness": 0.0})
    slice_map = [float(value) for value in grid["slice_map"]]
    t_max = float(slice_map[-1]) if slice_map and slice_map[-1] > 0.0 else 1.0
    stations: list[float] = []
    morph_start = None
    start_station = grid.get("morph_start_station")
    rosse_station = grid.get("rosse_morph_start_station")
    if morph_possible and rosse_station is not None:
        start_station = rosse_station
    if morph_possible and start_station is not None and float(start_station) > 0.0:
        morph_start = float(grid["morph_start"])
        stations.append(float(start_station))
    for value in slices:
        index = int(round(value))
        if 0 < index < len(slice_map) - 1:
            stations.append(slice_map[index] / t_max)
    return {
        "slice_map": slice_map,
        "morph_start": morph_start,
        "rosse_morph_station": rosse_station if morph_possible else None,
        "morph_half_dimensions": grid.get("morph_half_dimensions"),
        "morph_angle_map": grid.get("morph_angle_map"),
        "stations": stations,
    }


def _retain_requested_layout(params: Mapping[str, Any], requested: Mapping[str, Any]) -> dict[str, Any]:
    """Use one requested construction for adaptive solve and preview grids."""
    working = retain_ath_morph_construction(params, requested)
    if requested["morph_start"] is not None:
        working[ACOUSTIC_MORPH_START_KEY] = requested["morph_start"]
    if requested["rosse_morph_station"] is not None:
        working[ACOUSTIC_ROSSE_MORPH_STATION_KEY] = requested["rosse_morph_station"]
    if requested["stations"]:
        working[ACOUSTIC_AXIAL_STATIONS_KEY] = list(requested["stations"])
    return working


def retain_ath_import_construction(config: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze a sampling-dependent ATH no-shrink design before changing density.

    Consumers must call this on the authored config, before replacing angular,
    corner or axial budgets. The returned private data is transient, not a saved
    geometry stamp or a new evaluator.
    """
    from .profile_morph import _ath_no_shrink_active

    params, formula, _ = build_geometry_params(config)
    if not _ath_no_shrink_active(params):
        return dict(config)
    requested = _requested_axial_layout(params, formula)
    if requested["morph_angle_map"] is None:
        # No boundary expansion occurred: retain the established preview
        # construction for imports outside this correction. For V5, denser
        # azimuths must not find a deficit that the authored ones do not have.
        return retain_ath_morph_construction(config, requested) if uses_v5_text_import_geometry(params) else dict(config)
    return _retain_requested_layout(config, requested)


def _build_acoustic_sampling_grid(
    params: Mapping[str, Any],
    density: MeshDensity,
    *,
    topology_mode: str,
    requested_layout: Any = ...,
    interpolate_mouth: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit geometry from a control grid finer than the requested final mesh.

    ``requested_layout`` is ``_requested_axial_layout`` for these ``params``
    when the caller already has it (building it costs a full grid); left at its
    default it is computed here.

    OCC B-spline surfaces approximate their control points; they do not
    interpolate every sample. Keep angular chords within twice the local mesh
    target, angular sagitta within 5% of it, and axial chords within half the
    target. Coarse viewport/export sampling therefore cannot visibly shrink the
    acoustic geometry.
    """

    working = dict(params)
    if topology_mode != "acoustic":
        grid = build_point_grid_arrays(working)
        fold = grid.get("outer_offset_fold")
        return grid, {
            # A legacy-topology build detects an offset fold exactly as an
            # acoustic one does; dropping it here left the consumer's warning
            # unreachable for those builds.
            **({"outerOffsetFold": str(fold)} if fold else {}),
            **({"outerEnvelope": True} if grid.get("outer_envelope") else {}),
            "geometrySampleAngularSegments": int(working["angularSegments"]),
            "geometrySampleLengthSegments": int(working["lengthSegments"]),
        }

    formula = _normalise_formula(working.get("type"))
    requested = (
        _requested_axial_layout(params, formula)
        if requested_layout is ...
        else requested_layout
    )
    if requested is not None:
        # The fit resamples the surface on its own axial map, so everything the
        # requested grid resolves *by station* is carried over explicitly: the
        # morph start it snapped to (a different map would snap elsewhere) and
        # the rings that must exist -- that start and every subdomain
        # interface. Preview and solve then describe one surface.
        working = _retain_requested_layout(working, requested)
    if formula == "FREEFORM":
        working[FREEFORM_CONTINUOUS_COLLAPSE_KEY] = True
    if not working.get("zMapPoints") and formula != "FREEFORM" and not working.get("throat_adapter"):
        working["samplingMode"] = "ath-default-zmap"

    def finish_grid(grid, fitted_params):
        # Only the accepted acoustic control net becomes a surface. Oversized
        # seeds and refinement probes may be discarded, so do not calculate an
        # expensive exterior envelope for them. All inner-fit checks below and
        # the final offset validation stay unchanged.
        if formula == "OSSE" and grid.get("outer_offset_fold"):
            grid = build_point_grid_arrays(fitted_params)
        fit_metadata = {}
        if interpolate_mouth:
            from .mouth_fit import refine_mouth_grid

            grid, fit_metadata = refine_mouth_grid(fitted_params, grid)
            _check_effective_grid_caps(grid, density)
        return grid, {**_sampling_metadata(fitted_params, grid), **fit_metadata}

    # The sagitta limit is a smooth-curvature heuristic, so it is only applied
    # where the target is smooth. A morph target can carry a genuine vertex (a
    # sharp rectangle is the default WG corner setting) whose sagitta decays as
    # 1/n rather than 1/n^2; enforcing it there stalls against the segment cap
    # instead of converging. See docs/builder-invariants.md. A FREEFORM
    # rectangle morph accepted through non-convex outlines is the same
    # radial blend as an OSSE morph, sharp corner included, so it is fitted
    # the same way.
    enforce_angular_sagitta = (
        (
            formula == "FREEFORM"
            and not build_freeform_geometry(working)._nonconvex_rect_morph
        )
        or (
            _static_float_or_none(working.get("morphTarget", 0)) == 0.0
            and _static_float_or_none(working.get("gcurveType", 0)) == 0.0
        )
    )

    stretch_active = not stretch_is_inactive(working)
    # Sector fits preserve solve/CAD identity; curved morph corners also need
    # sufficient samples to represent the analytic preview between fit nodes.
    curved_morph = stretch_active and _static_float_or_none(working.get("morphTarget", 0)) == 1.0
    angular_floor = 64 if curved_morph else 4
    corner_floor = 4 if curved_morph else 1
    if curved_morph:
        working["angularSegments"] = max(angular_floor, int(working["angularSegments"]))
        working[ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY] = max(
            corner_floor, int(working.get(ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY) or 1))
    max_segments = 2048
    # 3*k intervals per corner quadrant; the cap only exists to keep a genuinely
    # non-convergent geometry from looping, not as a practical ceiling.
    max_arc_subdivision = 256
    attempts = 12
    stop_reason = f"the {attempts}-attempt refinement limit"
    best: tuple[dict[str, Any], dict[str, Any]] | None = None
    trims_left = 6
    for attempt in range(attempts):
        if formula in {"OSSE", "R-OSSE"} and uses_v2_text_import_geometry(working):
            # The requested intervals define the authored extension. The solve fit must
            # subdivide those same straight segments to meet its chord bound,
            # including the longer slot/extension joining segment.
            from .text_import import ath_throat_extension_segments
            authored_segments = ath_throat_extension_segments(working)
            working[ACOUSTIC_EXTENSION_SEGMENTS_KEY] = max(
                authored_segments, authored_segments * int(math.ceil(int(working["lengthSegments"]) / authored_segments)))
        grid = build_point_grid_arrays(working, defer_osse_offset_repair=formula == "OSSE")
        _check_effective_grid_caps(grid, density)
        n_phi = int(grid["grid_n_phi"])
        n_length = int(grid["grid_n_length"])
        # The outer freestanding grid is derived from the inner fit and can
        # contain intentional closure transitions. The inner acoustic boundary
        # is the fidelity authority; both surfaces receive the same sampling.
        surfaces = [grid["inner_grid"]]

        if formula == "FREEFORM":
            ring_t = np.asarray(grid.get("slice_map"), dtype=np.float64)
            if ring_t.shape != (n_length + 1,):
                raise ConfigError("FREEFORM acoustic grid has an invalid axial slice map")
        else:
            ring_t = np.linspace(0.0, 1.0, n_length + 1, dtype=np.float64)
        ring_h = (
            float(density.throat_res_mm)
            + (float(density.mouth_res_mm) - float(density.throat_res_mm)) * ring_t
        )
        # A rounded-rectangle morph samples its corner arc with a fixed number
        # of intervals (ATH parity), so those chords do not shrink when the
        # angular budget grows -- only subdividing the arc itself moves them.
        # Classify each azimuth interval so a corner violation refines the arc
        # and an ordinary violation refines the angular budget.
        corner_edge = _corner_arc_edge_mask(grid)
        full_circle = bool(grid.get("full_circle", True))
        angular_ratio = 0.0
        corner_angular_ratio = 0.0
        ordinary_sagitta_ratio = 0.0
        corner_sagitta_ratio = 0.0
        axial_ratio = 0.0
        for points in surfaces:
            angular_delta = np.diff(points, axis=0)
            if bool(grid.get("full_circle", True)):
                angular_delta = np.concatenate(
                    (angular_delta, points[:1, :, :] - points[-1:, :, :]), axis=0
                )
            if angular_delta.size:
                angular_lengths = np.linalg.norm(angular_delta, axis=2)
                angular_ratios = angular_lengths / (2.0 * ring_h[None, :])
                if corner_edge is not None and corner_edge.shape == angular_ratios.shape:
                    ordinary_ratios = angular_ratios[~corner_edge]
                    corner_ratios = angular_ratios[corner_edge]
                elif corner_edge is not None and corner_edge.shape[0] == angular_ratios.shape[0]:
                    ordinary_ratios = angular_ratios[~corner_edge, :]
                    corner_ratios = angular_ratios[corner_edge, :]
                else:
                    ordinary_ratios = angular_ratios
                    corner_ratios = angular_ratios[:0, :]
                if ordinary_ratios.size:
                    angular_ratio = max(angular_ratio, float(np.max(ordinary_ratios)))
                if corner_ratios.size:
                    corner_angular_ratio = max(
                        corner_angular_ratio, float(np.max(corner_ratios))
                    )
                angular_points = points
                if full_circle:
                    angular_points = np.concatenate(
                        (points[-1:, :, :], points, points[:1, :, :]), axis=0
                    )
                if enforce_angular_sagitta and angular_points.shape[0] >= 3:
                    previous = angular_points[:-2, :, :]
                    current = angular_points[1:-1, :, :]
                    following = angular_points[2:, :, :]
                    chord = following - previous
                    chord_sq = np.sum(chord * chord, axis=2)
                    alpha = np.divide(
                        np.sum((current - previous) * chord, axis=2),
                        chord_sq,
                        out=np.zeros_like(chord_sq),
                        where=chord_sq > 1.0e-18,
                    )
                    projection = previous + alpha[:, :, None] * chord
                    sagitta = np.linalg.norm(current - projection, axis=2)
                    sagitta_ratios = sagitta / (0.05 * ring_h[None, :])
                    corner_triplet: np.ndarray | None = None
                    if corner_edge is not None and corner_edge.ndim == 2:
                        if full_circle:
                            corner_triplet = np.roll(corner_edge, 1, axis=0) & corner_edge
                        else:
                            corner_triplet = corner_edge[:-1, :] & corner_edge[1:, :]
                    if corner_triplet is not None and corner_triplet.shape == sagitta_ratios.shape:
                        ordinary_sagitta = sagitta_ratios[~corner_triplet]
                        corner_sagitta = sagitta_ratios[corner_triplet]
                    else:
                        ordinary_sagitta = sagitta_ratios
                        corner_sagitta = sagitta_ratios[:0]
                    if ordinary_sagitta.size:
                        ordinary_sagitta_ratio = max(
                            ordinary_sagitta_ratio, float(np.max(ordinary_sagitta))
                        )
                    if corner_sagitta.size:
                        corner_sagitta_ratio = max(
                            corner_sagitta_ratio, float(np.max(corner_sagitta))
                        )

            axial_delta = np.diff(points, axis=1)
            if axial_delta.size:
                axial_lengths = np.linalg.norm(axial_delta, axis=2)
                axial_h = 0.5 * (ring_h[:-1] + ring_h[1:])
                axial_ratio = max(
                    axial_ratio,
                    float(np.max(axial_lengths / (0.5 * axial_h[None, :]))),
                )

        # Chord error falls as 1/n; sagitta error falls as 1/n^2. Extrapolating a
        # sagitta violation linearly (as this loop used to) overshoots by sqrt of
        # the ratio, which is why the fitted grid used to depend so strongly on
        # the caller's starting segment counts.
        sagitta_ratio = max(ordinary_sagitta_ratio, corner_sagitta_ratio)
        ordinary_factor = max(angular_ratio, math.sqrt(ordinary_sagitta_ratio))
        corner_factor = max(
            corner_angular_ratio, math.sqrt(corner_sagitta_ratio)
        )
        axial_factor = axial_ratio

        converged = (
            ordinary_factor <= 1.0 and corner_factor <= 1.0 and axial_factor <= 1.0
        )
        # Each direction is trimmed on its own slack. Sharing one gate let an
        # axial term sitting at its limit pin a wildly over-resolved azimuth.
        has_corner = corner_edge is not None
        slack = {
            "angular": ordinary_factor < TRIM_SLACK,
            "axial": axial_factor < TRIM_SLACK,
            "corner": has_corner and corner_factor < TRIM_SLACK,
        }
        if converged:
            best = (grid, dict(working))
            # A grid that clears every limit with room to spare is oversized --
            # usually because the caller asked for far more segments than the mm
            # targets need. Trim toward the requirement, keeping this fit as the
            # fallback if the smaller grid turns out to violate something.
            if trims_left > 0 and any(slack.values()):
                trims_left -= 1
            else:
                return finish_grid(grid, working)
        elif best is not None:
            # The trim overshot; the last fit that met every limit stands.
            good_grid, good_working = best
            return finish_grid(good_grid, good_working)

        current_angular = int(working["angularSegments"])
        current_length = int(working["lengthSegments"])
        current_arc = int(working.get(ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY) or 1)
        # The caller's own segment counts are the probe density for the first
        # measurement, so a feature they resolved is visible to the guards. From
        # that measurement the requirement is extrapolated in either direction.
        # Outside the first probe and the trim passes refinement only increases,
        # so it cannot oscillate.
        def _retarget(
            current: int, factor: float, cap: int, *, floor: int, may_shrink: bool
        ) -> int:
            if factor > 1.0:
                return min(cap, max(current + 1, int(math.ceil(current * factor * 1.05))))
            if not may_shrink:
                return current
            return max(floor, min(cap, int(math.ceil(current * factor * 1.05))))

        first_probe = attempt == 0
        working["angularSegments"] = _retarget(
            current_angular, ordinary_factor, max_segments,
            floor=angular_floor, may_shrink=first_probe or slack["angular"],
        )
        working["lengthSegments"] = _retarget(
            current_length, axial_factor, max_segments,
            floor=4, may_shrink=first_probe or slack["axial"],
        )
        if has_corner:
            working[ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY] = _retarget(
                current_arc, corner_factor, max_arc_subdivision,
                floor=corner_floor, may_shrink=first_probe or slack["corner"],
            )

        if (
            int(working["angularSegments"]) == current_angular
            and int(working["lengthSegments"]) == current_length
            and int(working.get(ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY) or 1) == current_arc
        ):
            if best is not None:
                good_grid, good_working = best
                return finish_grid(good_grid, good_working)
            stop_reason = _saturated_reason(
                working, max_segments, max_arc_subdivision, ordinary_factor,
                corner_factor, axial_factor,
            )
            break

    raise ConfigError(
        _sampling_failure_message(
            angular_ratio=angular_ratio,
            corner_angular_ratio=corner_angular_ratio,
            sagitta_ratio=sagitta_ratio,
            axial_ratio=axial_ratio,
            density=density,
            n_phi=n_phi,
            n_length=n_length,
            arc_subdivision=int(working.get(ACOUSTIC_CORNER_ARC_SUBDIVISION_KEY) or 1),
            stop_reason=stop_reason,
            twist_note=(
                freeform_azimuth_twist_note(grid.get("phi_grid"), grid.get("slice_map"))
                if formula == "FREEFORM" and grid.get("phi_grid") is not None
                else ""
            ),
        )
    )


@dataclass(frozen=True)
class ResolvedGeometry:
    """What a config resolves to before anything is meshed or exported.

    Meshing and CAD export share every step up to this point, so they share the
    code that produces it -- a STEP file and a solve therefore describe the same
    waveguide by construction rather than by two implementations agreeing.
    """

    geometry: HornGeometry
    density: MeshDensity
    formula: str
    mode: str
    quadrants: str
    native_symmetry_plane: str | None
    scale_to_metres: bool
    sampling_metadata: dict[str, Any] = field(default_factory=dict)
    freeform_report: dict[str, Any] | None = None


@dataclass(frozen=True)
class _FlushResolvedGeometry(ResolvedGeometry):
    """Carry production sampling stations to the flush preview only."""

    flush_slice_map: tuple[float, ...] = field(default=(), repr=False, compare=False)


def _certify_imported_rear_route_agreement(
    params, density, mesh, topology_mode, inner_points, restored_outer, rear,
):
    """Refuse newly supported rings when two supported routes disagree.

    Previously accepted planar rings keep their existing resolution path.
    An opposite route that uses a warped fan supplies no competing planar
    authority.
    """
    wall = float(params["wallThickness"] or 0.0)
    if float(np.ptp(restored_outer[:, 0, 2] - wall)) <= 1e-7:
        return
    other_mode = "legacy" if topology_mode == "acoustic" else "acoustic"
    other_grid, _ = _build_acoustic_sampling_grid(
        params, density, topology_mode=other_mode,
        interpolate_mouth=_mesh_surface_fit(mesh) != "approximate",
    )
    other_inner = other_grid["inner_grid"]
    if other_grid.get("outer_grid") is None:
        raise ValueError("ATH text import competing sampling route has no outer shell")
    other_outer = other_grid["outer_grid"]
    other_outer = _restored_outer_throat_points(
        other_inner, other_outer, wall_thickness_mm=wall,
    )
    try:
        other_rear = freestanding_rear_ring(
            other_inner, other_outer, wall, text_import=True,
            allow_warped=uses_v2_text_import_geometry(params),
        )
    except ValueError as exc:
        if "nonplanar rear ring" in str(exc):
            return  # The v1 competing route remains unsupported.
        raise
    if np.ptp(other_rear[:, 2]) > 0:
        return  # A warped fan supplies no competing planar authority.
    # This is a consistency check, not extra geometric projection allowance.
    # 1e-9 mm is 100,000 times below the absolute boundary-displacement budget;
    # it permits independently sampled floating calculations of the same plane.
    consistency_budget = min(1e-9, 1e-4, 1e-4 * wall)
    if abs(float(rear[0, 2]) - float(other_rear[0, 2])) > consistency_budget:
        raise ValueError(
            "ATH text import rear plane disagrees across supported sampling routes; "
            "a common bounded rear representation is unsupported"
        )


@stretch_config_errors
def resolve_geometry(
    config: Mapping[str, Any],
    *,
    allow_large_mesh: bool | None = None,
) -> ResolvedGeometry:
    """Resolve the buildable geometry a config describes, without meshing it."""

    from .native_boundary import validate_native_boundary
    validate_native_boundary(config, allow_large_mesh=allow_large_mesh)
    params, formula, mode = build_geometry_params(config)
    if "nativeExpressionConfig" in params:
        from .native_expressions import resolve
        return resolve(config, params, allow_large_mesh)
    requested_woofers = _section(config, "enclosure").get("woofers")
    hf_diaphragm = config.get("hf_diaphragm")
    if hf_diaphragm is not None and (any(key in params for key in
            ("controlsAdapter", "terminatingArc", "sourceBody", "hornParts", "adapterAxialScale",
             "mouthRoundoverRadiusMm", "absoluteAxialScale"))
            or params.get("athRoundover") or params.get("athRearShape") == 3):
        raise control_refusal("this native terminal cannot attach a sketched HF diaphragm", "Diaphragm",
                              "Change the HF Diaphragm back to Classic for this horn terminal.",
                              message="This horn cannot attach the HF sketch.")
    if requested_woofers and mode != "enclosure":
        raise control_refusal("enclosure.woofers requires enclosure mode", 'Mounting', 'Change Mounting to Waveguide in enclosure, or disable the woofers.', message='Woofers need an enclosure front baffle.')
    if "hornParts" in params:
        from .ath_horn_parts import resolve
        return resolve(config, params, allow_large_mesh)
    if "controlsAdapter" in params:
        from .adapter_controls import resolve
        return resolve(config, params, allow_large_mesh)
    if "terminatingArc" in params:
        from .terminating_arc import resolve
        return resolve(config, params, allow_large_mesh)
    if "sourceBody" in params:
        from .source_body import resolve
        return resolve(config, params, allow_large_mesh)
    if "adapterAxialScale" in params:
        from .adapter_axial import resolve
        return resolve(config, params, allow_large_mesh)
    if "mouthRoundoverRadiusMm" in params:
        from .mouth_roundover import resolve
        return resolve(config, params, allow_large_mesh)
    if "absoluteAxialScale" in params:
        from .axial_scale import resolve
        return resolve(config, params, allow_large_mesh)
    if params.get("athRoundover") or params.get("athRearShape") == 3:
        from .ath_import_surfaces import resolve
        return resolve(config, params, formula, mode, allow_large_mesh)
    _validate_mode_contract(params, mode)
    mesh = _section(config, "mesh")
    enclosure = _section(config, "enclosure")
    topology_mode = _mesh_topology_mode(mesh)
    density = _mesh_density_from_config(config, allow_large_mesh=allow_large_mesh)
    enclosure_obj = _enclosure_from_config(config, mesh, enclosure, formula)

    wall_thickness_mm = float(params.get("wallThickness") or 0.0)
    acoustic_wall_floor_mm = 0.025 * min(
        float(density.throat_res_mm),
        float(density.mouth_res_mm),
        float(density.rear_res_mm),
    )
    if (
        topology_mode == "acoustic"
        and mode == "freestanding"
        and 0.0 < wall_thickness_mm < acoustic_wall_floor_mm
    ):
        raise ConfigError(
            f"wall_thickness_mm={wall_thickness_mm:g} is below the stable acoustic "
            f"feature floor {acoustic_wall_floor_mm:g} mm for the requested mesh; "
            "set wall thickness to 0 for bare mode or use a resolvable thickness"
        )

    requested_layout = (
        _requested_axial_layout(params, formula)
        if topology_mode == "acoustic"
        else None
    )
    grid, geometry_sampling_metadata = _build_acoustic_sampling_grid(
        params,
        density,
        topology_mode=topology_mode,
        requested_layout=requested_layout,
        interpolate_mouth=_mesh_surface_fit(mesh) != "approximate",
    )

    n_length = int(grid["grid_n_length"])
    inner_points = grid["inner_grid"]
    outer_points = None
    if grid.get("outer_grid") is not None and enclosure_obj is None:
        outer_points = grid["outer_grid"]
    for name, points in (("inner", inner_points), ("outer", outer_points)):
        if points is not None and not np.all(np.isfinite(points)):
            bad = int(np.count_nonzero(~np.isfinite(points).all(axis=2)))
            raise ConfigError(
                f"the resolved {formula} geometry has {bad} non-finite {name} "
                "control points; the profile parameters leave the formula's domain"
            )

    interface_offsets = _number_list(params.get("interfaceOffset"))
    if topology_mode == "acoustic" and _number_list(params.get("subdomainSlices")):
        interfaces = _interfaces_from_params(
            params,
            n_length,
            requested_slice_map=requested_layout["slice_map"],
            fitted_slice_map=grid.get("slice_map"),
        )
    else:
        interfaces = _interfaces_from_params(params, n_length)
    # ATH builds free-standing subdomain models (mouth interface I1-2 plus an
    # SD2 exterior); this mesher only builds interfaces for enclosure models, so
    # an explicit request on other modes must fail loudly instead of silently
    # dropping the subdomain topology.
    if mode != "enclosure" and (
        _number_list(params.get("subdomainSlices")) or interface_offsets
    ):
        raise control_refusal(
            "Mesh.SubdomainSlices/Mesh.InterfaceOffset request subdomain interfaces, which are only supported for enclosure builds",
            "Mounting", "Remove “Mesh.SubdomainSlices” and “Mesh.InterfaceOffset” from the imported configuration, or choose Waveguide in enclosure in Mounting.",
            message="Free-standing models cannot include subdomain interfaces.")
    quadrants = _normalised_quadrants(params.get("quadrants"))
    native_plane = native_symmetry_plane_for_quadrants(quadrants)
    source_auto_angle_deg = _source_auto_angle_deg(params, formula)
    adapter = resolve_adapter(params)
    freeform_axis_samples_mm: np.ndarray | None = None
    freeform_report: dict[str, Any] | None = None
    if formula == "FREEFORM":
        freeform_geometry = build_freeform_geometry(params)
        freeform_report = freeform_geometry.report()
        slice_map = np.asarray(grid.get("slice_map"), dtype=np.float64)
        z0 = float(freeform_geometry._profile_h.anchors[0, 0])
        analytic_z = z0 + slice_map * freeform_geometry.length_mm
        analytic_h, analytic_v = freeform_geometry.evaluate_radii(analytic_z)
        if mode == "infinite-baffle":
            analytic_z = analytic_z - analytic_z[-1]
        scale = float(eval_param(params.get("scale"), 0.0, 1.0))
        h_samples = np.column_stack(
            (analytic_h, np.zeros_like(analytic_h), analytic_z)
        )
        v_samples = np.column_stack(
            (np.zeros_like(analytic_v), analytic_v, analytic_z)
        )
        freeform_axis_samples_mm = scale * np.vstack((h_samples, v_samples))
    geometry_cls = PointGridHornGeometry if stretch_is_inactive(params) else _StretchedPointGridHornGeometry
    probe_kwargs = {}
    if adapter is not None:
        from .geometry import _AdapterPointGridHornGeometry

        if topology_mode != "acoustic":
            raise ConfigError("Curved adapter refused: authored mode requires acoustic topology.")
        if _mesh_surface_fit(mesh) == "approximate":
            raise ConfigError("Curved adapter refused: approximate surface fitting is not supported.")
        geometry_cls = _AdapterPointGridHornGeometry
        probe_kwargs["adapter_meridian"] = adapter
        probe_kwargs["adapter_scale"] = float(params["scale"])
    if outer_points is not None and "outer_clearance_points" in grid:
        from .geometry import (
            _MouthFittedPointGridHornGeometry, _MouthFittedStretchedPointGridHornGeometry,
        )

        geometry_cls = (_MouthFittedPointGridHornGeometry if stretch_is_inactive(params)
                        else _MouthFittedStretchedPointGridHornGeometry)
        probe_kwargs["outer_clearance_points_mm"] = np.asarray(
            grid["outer_clearance_points"], dtype=np.float64)
    if mode == "freestanding" and outer_points is not None and uses_text_import_geometry(config):
        geometry_cls = text_import_geometry_class(geometry_cls)
        restored_outer = _restored_outer_throat_points(
            inner_points, outer_points, wall_thickness_mm=float(params["wallThickness"] or 0.0)
        )
        try:
            rear = freestanding_rear_ring(
                inner_points, restored_outer,
                float(params["wallThickness"] or 0.0), text_import=True,
                allow_warped=uses_v2_text_import_geometry(params),
            )
            if np.ptp(rear[:, 2]) > 0:
                from .ath_import_surfaces import meridional_normals
                authored = build_point_grid_arrays(params)["inner_grid"]
                authored_rear = authored[:, 0] + float(params["wallThickness"]) * meridional_normals(authored)[:, 0]
                authored_rear[:, 2] -= 5
                from .rear_compatibility import resample_rear_ring
                rear = resample_rear_ring(authored_rear, inner_points[:, 0], closed=bool(grid.get("full_circle", True)))
                geometry_cls = text_import_geometry_class(geometry_cls, warped=True)
                probe_kwargs["ath_warped_rear_points"] = rear
                probe_kwargs["ath_warped_rear_apex"] = np.array([0., 0., authored_rear[0, 2] if grid.get("full_circle", True) else .5*(authored_rear[0,2]+authored_rear[-1,2])])
            else:
                _certify_imported_rear_route_agreement(
                    params, density, mesh, topology_mode, inner_points, restored_outer, rear,
                )
        except ValueError as exc:
            if isinstance(exc, UserRefusal):
                raise
            raise ConfigError(str(exc)) from exc
    if formula == "FREEFORM":
        from .corner_wall import CornerWall, corner_geometry_class
        # Smooth and corner profiles share the authored-wall fitter.
        geometry_cls = corner_geometry_class(geometry_cls, CornerWall(
            freeform_geometry, scale=float(eval_param(params.get("scale"), 0.0, 1.0))))
    geometry = geometry_cls(
        inner_points=inner_points,
        outer_points=outer_points,
        topology_mode=topology_mode,
        surface_fit=_mesh_surface_fit(mesh),
        # ATH does not scale Mesh.WallThickness by global Scale; the rear-cap
        # depth follows the unscaled wall offset.
        wall_thickness_mm=float(params["wallThickness"] or 0.0),
        preserve_grid=(
            topology_mode == "legacy"
            and _bool(mesh, names=("preserve_grid", "preserveGrid"), default=False)
        ),
        closed=bool(grid.get("full_circle", True)),
        symmetry_planes=_symmetry_planes_for_quadrants(quadrants),
        vertical_offset_mm=float(grid.get("vertical_offset_mm", 0.0) or 0.0),
        freeform_axis_samples_mm=freeform_axis_samples_mm,
        freeform_report=freeform_report,
        source_shape=int(_num_or_default(params.get("sourceShape"), 1, control="sourceShape")),
        source_radius_mm=_num_or_default(params.get("sourceRadius"), -1, control="sourceRadius"),
        source_curv=_source_curv(params, source_auto_angle_deg),
        source_auto_angle_deg=source_auto_angle_deg,
        interface_offset_mm=float(interface_offsets[0] if interface_offsets else 0.0),
        interfaces=interfaces,
        enclosure=enclosure_obj,
        infinite_baffle=(mode == "infinite-baffle"),
        **probe_kwargs,
    )
    scale_to_metres = _bool(
        mesh, names=("scale_to_metres", "scaleToMetres"), default=True
    )
    resolved_type = ResolvedGeometry
    resolved_extra: dict[str, Any] = {}
    if geometry.enclosure is not None:
        from .builders.enclosure import enclosure_box_bounds

        bounds = enclosure_box_bounds(
            geometry.inner_points, geometry.enclosure, closed=geometry.closed,
            symmetry_planes=tuple(geometry.symmetry_planes), warn_prefix=None,
            surface_fit=geometry.surface_fit, preserve_grid=geometry.preserve_grid,
            boundary_recipe=getattr(geometry, "freeform_wall", None),
        )
        if bounds.get("flush_mount"):
            resolved_type = _FlushResolvedGeometry
            resolved_extra["flush_slice_map"] = tuple(float(value) for value in grid["slice_map"])
    if hf_diaphragm is not None:
        from .enclosure_woofers import SketchedShape
        SketchedShape.from_document(hf_diaphragm["diaphragm"])
        geometry = replace(geometry, hf_diaphragm=dict(hf_diaphragm))
    if requested_woofers:
        from .enclosure_woofers import validate_woofer_domain
        validate_woofer_domain(params, enclosure_obj)
    if geometry_sampling_metadata.get("outerEnvelope"):
        # Builds and exports certify this envelope's fitted faces; the mark is
        # not a field, so the geometry's identity does not depend on it.
        from .offset_envelope import mark_outer_envelope
        mark_outer_envelope(geometry)
    return resolved_type(
        geometry=geometry,
        density=density,
        formula=formula,
        mode=mode,
        quadrants=quadrants,
        native_symmetry_plane=native_plane,
        scale_to_metres=scale_to_metres,
        sampling_metadata={**geometry_sampling_metadata,
                           **({"construction_fingerprint": adapter.fingerprint,
                               "throat_adapter": dict(adapter.payload)} if adapter is not None else {})},
        freeform_report=freeform_report,
        **resolved_extra,
    )


def resolve_enclosure_bounds(
    config: Mapping[str, Any], *, warn_prefix: str | None = "",
    resolved: ResolvedGeometry | None = None,
) -> dict[str, float] | None:
    """Validate and size an enclosure from the mesh's resolved control grid.

    Preview sampling must not change the design's acceptance or mesh box bounds.
    Keep the clearance predicate in ``enclosure_box_bounds`` and supply it the
    same geometry as ``build_from_config``, before applying any display LOD.
    Callers that already resolved this config can share that physical geometry.
    """
    from .builders.enclosure import enclosure_box_bounds

    geometry = (resolve_geometry(config) if resolved is None else resolved).geometry
    if geometry.enclosure is None:
        return None
    return enclosure_box_bounds(
        geometry.inner_points, geometry.enclosure, closed=geometry.closed,
        symmetry_planes=tuple(geometry.symmetry_planes),
        warn_prefix=warn_prefix,
        surface_fit=geometry.surface_fit, preserve_grid=geometry.preserve_grid,
        boundary_recipe=getattr(geometry, "freeform_wall", None),
    )


@stretch_config_errors
def build_from_config(
    config: Mapping[str, Any],
    output_path: str | Path,
    *,
    allow_large_mesh: bool | None = None,
    measure_profile_deviation: bool = False,
    surface_deviation_triangle_budget: int = 256,
    after_density=None,
) -> BuildResult:
    """Build a mesh, optionally measuring the fitted FREEFORM wall deviation.

    ``measure_profile_deviation`` is a per-build diagnostic option; it defaults
    to off and does not participate in geometry resolution or STEP export.
    An outer envelope whose fitted faces measure thinner than Wall thickness
    is rebuilt with more clearance (``wall_distance.with_envelope_retries``);
    only the mesh build repeats, and the resolved geometry is unchanged.
    """
    resolved = resolve_geometry(config, allow_large_mesh=allow_large_mesh)
    geometry = resolved.geometry
    chose_automatically = (
        config.get("hf_diaphragm") is None
        and
        getattr(geometry, "controls_meridian", None) is None
        and
        getattr(geometry, "horn_parts", None) is None
        and
        getattr(geometry, "arc_meridian", None) is None
        and
        getattr(geometry, "roundover", None) is None
        and getattr(geometry, "axial_model", None) is None
        and _mesh_surface_fit(_section(config, "mesh")) == "auto"
        and getattr(geometry, "surface_fit", None) == "interpolate"
        and getattr(geometry, "adapter_meridian", None) is None
    )
    density_callback = after_density
    if resolved.sampling_metadata.get("outerEnvelope"):
        def density_callback(built):
            # A builder that refits the wall decides for its own net.
            built.metadata.setdefault("outerEnvelope", True)
            if after_density is not None:
                after_density(built)
    from .offset_envelope import envelope_variant
    from .wall_distance import with_envelope_retries

    def mesh(candidate):
        return with_envelope_retries(lambda: build_mesh_with_info(
            envelope_variant(candidate),
            resolved.density,
            output_path,
            scale_to_metres=resolved.scale_to_metres,
            measure_profile_deviation=measure_profile_deviation,
            surface_deviation_triangle_budget=surface_deviation_triangle_budget,
            after_density=density_callback,
        ))

    def explained(exc):
        from .wall_crossing import explain_wall_crossing
        return explain_wall_crossing(exc, resolved, lambda wall_mm: resolve_geometry(
            {**config, "mesh": {**_section(config, "mesh"), "wall_thickness_mm": wall_mm}},
            allow_large_mesh=allow_large_mesh)) or exc

    try:
        mesh_path, info = mesh(geometry)
    except TriangleBudgetExceeded:
        # A budget refusal is not a fit failure: the other fit meshes about the
        # same triangle count, so retrying only repeats a full mesh generation
        # and can ship the inward-biased surface just because it landed under
        # the limit.
        raise
    except MesherError as exc:
        # Only a construction/meshing failure can request another fit. Output
        # and callback failures must propagate without changing the geometry.
        #
        # Only the automatic choice falls back. An explicit
        # ``surface_fit = "interpolate"`` still fails loudly, because someone
        # who named it wants to know.
        if not exc._surface_fit_failure or not chose_automatically:
            raise explained(exc)
        flush = False
        if geometry.enclosure is not None and not geometry.preserve_grid:
            from .builders.enclosure import enclosure_box_bounds
            flush = bool(enclosure_box_bounds(
                geometry.inner_points, geometry.enclosure, closed=geometry.closed,
                symmetry_planes=tuple(geometry.symmetry_planes), warn_prefix=None,
            ).get("flush_mount"))
        if flush:
            logger.warning(
                "[hornlab-mesher] the interpolating surface fit could not mesh this "
                "geometry; retrying the same interpolated wall with MeshAdapt."
            )
        else:
            logger.warning(
                "[hornlab-mesher] the interpolating surface fit could not mesh this "
                "geometry; falling back to the approximating fit, whose acoustic "
                "wall sits slightly inside the design. Set mesh.surface_fit "
                "explicitly to choose either one and see the failure."
            )
        geometry = replace(geometry, surface_fit=_RetryInterpolatingFit() if flush else "approximate")
        if resolved.sampling_metadata.get("outerEnvelope"):
            from .offset_envelope import mark_outer_envelope
            mark_outer_envelope(geometry)
        try:
            mesh_path, info = mesh(geometry)
        except MesherError as retried:
            raise explained(retried)
    mesh_report = _mesh_report(info.physical_groups, info.edge_stats_mm)
    freeform_report = resolved.freeform_report
    if getattr(geometry, "freeform_wall", None) is not None:
        freeform_report = info.metadata.get("freeformReport", freeform_report)
    fit_used = getattr(geometry, "surface_fit", None)
    return BuildResult(
        mesh_path=mesh_path,
        formula=resolved.formula,
        mode=resolved.mode,
        n_vertices=info.n_vertices,
        n_triangles=info.n_triangles,
        units=info.units,
        physical_groups=info.physical_groups,
        quadrants=resolved.quadrants,
        native_symmetry_plane=resolved.native_symmetry_plane,
        native_check_open_edges=_native_check_open_edges_for_mode(resolved.mode),
        mesh_report=mesh_report,
        solve_cost=cost.estimate_solve_cost(info.n_triangles).to_dict(),
        metadata={
            **info.metadata,
            **resolved.sampling_metadata,
            **({"freeformReport": freeform_report} if freeform_report is not None else {}),
            **({"surfaceFit": fit_used} if fit_used is not None else {}),
        },
    )


def estimate_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Observe the ordinary density pass without generating or writing a mesh."""
    from .mesher import _DensityEstimateReady

    def observe(built):
        raise _DensityEstimateReady(built.metadata)

    try:
        with tempfile.TemporaryDirectory() as directory:
            build_from_config(config, Path(directory) / "estimate.msh",
                              allow_large_mesh=True, after_density=observe)
    except _DensityEstimateReady as ready:
        return ready.metadata
    raise RuntimeError("mesh build did not provide a density estimate")


__all__ = [
    "BuildResult",
    "ResolvedGeometry",
    "build_from_config",
    "resolve_geometry",
    "resolve_enclosure_bounds",
    "build_geometry_params",
    "_bool",
    "_enclosure_from_config",
    "_first_number",
    "_float",
    "_int",
    "_interfaces_from_params",
    "_normalise_formula",
    "_normalise_mode",
    "_number_list",
    "_pick",
    "_reshape_grid",
    "_scalar_or_expr",
    "_section",
]
