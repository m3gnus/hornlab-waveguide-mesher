from __future__ import annotations

from .errors import control_refusal

import math
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .throat_stretch import stretch_is_inactive
from .enclosure_woofers import EnclosureWoofer


class _StretchIdentity:
    """Keep the legacy dataclass schema and tuple identity when inactive.

    dataclasses.asdict/astuple/replace inspect the instance's field mapping.
    A frozen inactive instance exposes the legacy fields and instance state;
    the class retains both constructor arguments, so replace can enable
    stretch later. Do not store Field objects in the instance: their metadata
    is a mappingproxy, which would break deepcopy and pickle.
    """

    def __post_init__(self) -> None:
        if stretch_is_inactive({"s1": self.s1, "s2": self.s2}):
            # Attribute reads fall back to the class's zero defaults, while
            # vars/pickle retain exactly the legacy instance state.
            object.__delattr__(self, "s1")
            object.__delattr__(self, "s2")

    def __getattribute__(self, name: str) -> Any:
        value = object.__getattribute__(self, name)
        if name == "__dataclass_fields__" and (
            object.__getattribute__(self, "s1") == 0.0 or
            object.__getattribute__(self, "s2") == 0.0
        ):
            return {k: v for k, v in value.items() if k not in {"s1", "s2"}}
        return value

    def _identity(self) -> tuple[Any, ...]:
        return tuple(getattr(self, f.name) for f in fields(self))

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())

    def __repr__(self) -> str:
        values = ", ".join(f"{f.name}={getattr(self, f.name)!r}" for f in fields(self))
        return f"{type(self).__qualname__}({values})"


@dataclass(frozen=True)
class CrossSection:
    """Superellipse cross-section sampled around each axial station."""

    exponent: float = 2.0
    aspect_ratio: float = 1.0


@dataclass(frozen=True)
class Enclosure:
    """Optional waveguide rear-enclosure metadata."""

    depth_mm: float = 0.0
    wall_thickness_mm: float = 0.0


@dataclass(frozen=True, eq=False, repr=False)
class RosseHornGeometry(_StretchIdentity):
    """R-OSSE waveguide profile parameters.

    ROSSE derives its axial length internally from ``R``, ``r0``, ``k``, ``a``,
    and ``a0`` (see ``calculateROSSE``), so unlike OSSE there is no separate
    ``L`` knob. This dataclass is intentionally limited to the 2D profile
    helper inputs; use config-driven point-grid builds for full R-OSSE meshes.
    Defaults for ``m`` / ``r`` / ``b`` use WG canonical values when left at
    ``None``.
    """

    R_mm: float = 150.0
    r0_mm: float = 12.7
    a_deg: float = 60.0
    a0_deg: float = 15.5
    k: float = 1.0
    q: float = 1.0
    m: float | None = None
    r: float | None = None
    b: float | None = None
    throat_ext_length_mm: float = 0.0
    throat_ext_angle_deg: float = 0.0
    slot_length_mm: float = 0.0
    n_axial: int = 32
    s1: float = 0.0
    s2: float = 0.0


@dataclass(frozen=True, eq=False, repr=False)
class OsseHornGeometry(_StretchIdentity):
    """OSSE waveguide profile parameters.

    The mesh build is handed to an internal axial loft helper.
    """

    L_mm: float = 120.0
    r0_mm: float = 12.7
    a_deg: float = 60.0
    a0_deg: float = 15.5
    k: float = 1.0
    n: float = 4.0
    q: float = 0.995
    s: float = 0.0
    throat_ext_length_mm: float = 0.0
    throat_ext_angle_deg: float = 0.0
    slot_length_mm: float = 0.0
    rot_deg: float = 0.0
    cross_section: CrossSection = field(default_factory=CrossSection)
    enclosure: Enclosure = field(default_factory=Enclosure)
    n_phi: int = 64
    n_axial: int = 32
    s1: float = 0.0
    s2: float = 0.0


@dataclass(frozen=True)
class HornEnclosure:
    """Rear enclosure around a point-grid waveguide (WG ``enc_*`` payload family).

    Defaults mirror ``WaveguideParamsRequest`` so a caller can construct one
    with only ``depth_mm`` set and get the WG-default enclosure shape.

    ``plan_type``: 1=rounded rectangle, 2=ellipse, 3=superellipse.
    ``edge_type``: 1=rounded fillet, 2=chamfer.
    """

    depth_mm: float
    space_l_mm: float = 25.0
    space_t_mm: float = 25.0
    space_r_mm: float = 25.0
    space_b_mm: float = 25.0
    edge_mm: float = 18.0
    edge_type: Literal[1, 2] = 1
    plan_type: Literal[1, 2, 3] = 1
    plan_n: float = 2.0
    depth_margin_mm: float = 1.0
    front_mesh_size_mm: float | None = None
    back_mesh_size_mm: float | None = None
    # Axis-to-side distances in ATH order: +X, +Y, -X, -Y; overrides margins.
    dim_mm: tuple[float, float, float, float] | None = None
    ath_lf_envelope: bool = False
    # Where the flat front stands on a horn whose mouth edge is uneven. False:
    # at its most forward point. True: at the end of the first profile (p = 0),
    # where ATH puts it; the mouth may then reach past the front.
    front_at_first_profile: bool = False
    # Resolved geometry only; placement relations belong to the caller.
    woofers: tuple[EnclosureWoofer, ...] = ()
    # Set by the mesher when the usual division of a half box fails: divide
    # the baffle where the wall's own mouth curves meet. The shape is the same.
    divide_at_origin: bool = False

    def __post_init__(self):
        if self.dim_mm is not None:
            values = tuple(self.dim_mm)
            if len(values) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("enclosure dim_mm must contain four positive finite distances (+X, +Y, -X, -Y)")
            object.__setattr__(self, "dim_mm", values)
        object.__setattr__(self, "woofers", tuple(self.woofers))
        if any(not isinstance(w, EnclosureWoofer) for w in self.woofers):
            raise ValueError("enclosure woofers must be EnclosureWoofer values")
        ids = [w.radiator_id for w in self.woofers]
        if len(set(ids)) != len(ids):
            raise ValueError("woofer radiator_id must be unique")


@dataclass(frozen=True)
class HornInterface:
    """Offset interface surface tied to a point-grid axial slice.

    ``slice_index`` is the zero-based point-grid ring index. The legacy
    single ``interface_offset_mm`` path maps to the final mouth slice.
    """

    slice_index: int
    offset_mm: float


#: Gmsh ``Mesh.Algorithm`` values for 2D surface meshing.
#:
#: MeshAdapt is gmsh's default and the mesher's historical fallback. It is also
#: by far the slowest on the trimmed B-spline patches this mesher builds,
#: because its cost per triangle grows with the surface count rather than
#: staying flat. Measured on ``examples/`` at four mesh densities:
#:
#: ==============  =========  =========  ==========  ================
#: config          triangles  MeshAdapt  chosen alg  speedup
#: ==============  =========  =========  ==========  ================
#: osse (frstnd)      42,300      8.23 s      2.80 s  2.94x (alg 6)
#: rosse (encl)       36,766      5.07 s      3.48 s  1.46x (alg 5)
#: freeform (bare)    18,503      9.88 s      9.88 s  1.00x (unchanged)
#: ==============  =========  =========  ==========  ================
#:
#: The choice is per build mode because mesh quality does not follow speed.
#: Frontal-Delaunay keeps the freestanding shell's worst-case triangle angle
#: level with MeshAdapt (15.9 deg vs 17.8 deg at 42k triangles) and improves the
#: 1st-percentile angle (38.6 deg vs 36.3 deg). On the bare shell both fronts do
#: the opposite. Measured on ``examples/freeform-bare.toml`` with the three mesh
#: resolutions scaled to a quarter, the worst-case triangle angle is:
#:
#: ======================  =========  ================
#: algorithm               triangles  worst-case angle
#: ======================  =========  ================
#: MeshAdapt (1)              18,503          22.5 deg
#: Delaunay (5)               19,221           5.8 deg
#: Frontal-Delaunay (6)       17,199           4.7 deg
#: ======================  =========  ================
#:
#: BARE therefore stays on MeshAdapt: its wall patches come from a fitted spline
#: surface whose parameterisation neither Delaunay front respects.
MESH_ALGORITHM_MESHADAPT = 1
MESH_ALGORITHM_AUTOMATIC = 2
MESH_ALGORITHM_DELAUNAY = 5
MESH_ALGORITHM_FRONTAL_DELAUNAY = 6


class _RetryInterpolatingFit(str):
    """Keep the same interpolated wall while retrying with MeshAdapt."""

    def __new__(cls):
        return super().__new__(cls, "interpolate")


class PointGridBuildMode(str, Enum):
    """Topology mode implied by point-grid geometry options."""

    BARE = "bare"
    FREESTANDING = "freestanding"
    ENCLOSURE = "enclosure"
    INFINITE_BAFFLE = "infinite-baffle"


@dataclass(frozen=True)
class PointGridHornGeometry:
    """WG-compatible horn surface from an already-evaluated point grid.

    ``inner_points`` has shape ``(n_phi, n_length + 1, 3)`` in millimetres.
    Python owns both profile evaluation and Gmsh authoring.

    Three top-level cases, gated by ``enclosure`` and ``outer_points``:

    * ``enclosure is None`` and ``outer_points is None`` - inner-only horn
      (case A).
    * ``enclosure is None`` and ``outer_points is not None`` - freestanding
      wall-shell horn (case B). ``wall_thickness_mm`` is used by the legacy
      rear-disc fallback; the active path reuses outer wall boundary curves.
    * ``enclosure is not None`` - waveguide inside a rear enclosure (case C).
    """

    inner_points: NDArray[np.float64]
    # ``acoustic`` keeps profile sampling separate from mesh topology.  The
    # legacy mode exists only for ATH parity/export workflows whose reference
    # meshes intentionally pin every sampled ring or grid cell.
    topology_mode: Literal["acoustic", "legacy"] = "acoustic"
    # ``approximate`` hands the sampled grid to OCC as B-spline control points,
    # which biases the meshed surface inward (see builders/_occ.py).
    # ``interpolate`` solves for poles whose surface passes through the grid at
    # the same control-point count, and so at the same triangle count.
    #
    # ``auto`` -- the default -- is ``interpolate`` everywhere it is meshable,
    # and ``approximate`` on FREEFORM, whose creases it cannot mesh (see
    # ``__post_init__``). Measured against the analytic surface over twelve ATH
    # reference configs, the flip moves the median ``rms x triangles`` from
    # 0.93x of ATH to 1.24x, improving eleven of twelve at a triangle count that
    # moves by at most 4%. Naming either mode explicitly still pins it, and an
    # explicit ``interpolate`` on FREEFORM is still refused rather than
    # downgraded.
    surface_fit: Literal["auto", "approximate", "interpolate"] = "auto"
    preserve_grid: bool = False
    closed: bool = True
    outer_points: NDArray[np.float64] | None = None
    wall_thickness_mm: float = 6.0
    hf_diaphragm: dict | None = None
    source_shape: int = 1
    source_radius_mm: float = -1.0
    source_curv: int = 0
    source_auto_angle_deg: float | None = None
    interface_offset_mm: float = 0.0
    interfaces: tuple[HornInterface, ...] = ()
    wg_topology: bool = True
    enclosure: HornEnclosure | None = None
    infinite_baffle: bool = False
    # Symmetry planes bounding an open (``closed=False``) grid, as snap axes:
    # ``"x"`` is the x=0 (yz) plane, ``"y"`` is the y=0 (xz) plane. The default
    # ``("x", "y")`` is the quarter model (mirrored about both planes). Half
    # models set a single plane: ``("y",)`` for quadrants 12 (xz mirror),
    # ``("x",)`` for quadrants 14 (yz mirror). Unused when ``closed`` is True.
    symmetry_planes: tuple[str, ...] = ("x", "y")
    # Mesh.VerticalOffset, in millimetres. The point grid is built at the origin
    # (cut planes on the coordinate axes); this offset is applied as a single
    # rigid +y translation of the finished mesh, after all reduced-domain
    # cut-plane logic has run at y=0. The declared symmetry plane stays at y=0,
    # so a y-cut (quadrants 1/12) reconstructs about y=0 -- matching ATH.
    vertical_offset_mm: float = 0.0
    # FREEFORM-only analytic axis samples/report. Builders and mesher keep
    # these optional so every existing point-grid caller remains unchanged.
    freeform_axis_samples_mm: NDArray[np.float64] | None = None
    freeform_report: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.topology_mode not in {"acoustic", "legacy"}:
            raise ValueError("topology_mode must be 'acoustic' or 'legacy'")
        if self.surface_fit not in {"auto", "approximate", "interpolate"}:
            raise ValueError(
                "surface_fit must be 'auto', 'approximate' or 'interpolate'"
            )
        if self.surface_fit == "auto":
            # Resolved here, once, so nothing downstream ever sees the sentinel:
            # every builder takes ``surface_fit`` as a plain string.
            object.__setattr__(
                self,
                "surface_fit",
                "approximate" if self.freeform_report is not None else "interpolate",
            )
        if self.surface_fit == "interpolate" and self.freeform_report is not None:
            # FREEFORM profiles carry deliberate creases, and an interpolating
            # spline does not merely round them badly: on examples/freeform-bare
            # it drives gmsh's 2D mesher into a grind that ran past ten minutes
            # with the stack parked in mesh.generate. Refuse loudly rather than
            # degrade quietly or hang. Attempts at a geometric crease detector
            # were dropped because the measured pole-displacement ratio does not
            # separate the two families -- the smooth OSSE scores higher than
            # the FREEFORM grid that hangs.
            raise ValueError(
                "surface_fit='interpolate' is not supported for FREEFORM profiles; "
                "their creases make the interpolating patch fit unmeshable"
            )
        if self.infinite_baffle and self.enclosure is not None:
            raise ValueError(
                "infinite_baffle and enclosure are mutually exclusive point-grid topologies"
            )
        if self.infinite_baffle and self.outer_points is not None:
            raise ValueError(
                "infinite_baffle cannot be combined with outer_points; "
                "the coupled aperture topology has no outer wall shell"
            )
        if self.enclosure is not None and self.outer_points is not None:
            raise ValueError(
                "enclosure cannot be combined with outer_points; choose either "
                "the enclosure topology or the freestanding wall shell"
            )

    @property
    def build_mode(self) -> PointGridBuildMode:
        if self.enclosure is not None:
            return PointGridBuildMode.ENCLOSURE
        if self.infinite_baffle:
            return PointGridBuildMode.INFINITE_BAFFLE
        if self.outer_points is not None:
            return PointGridBuildMode.FREESTANDING
        return PointGridBuildMode.BARE


from .source_body import StandaloneSourceGeometry

HornGeometry = OsseHornGeometry | PointGridHornGeometry | StandaloneSourceGeometry
# Note: RosseHornGeometry is intentionally NOT in the buildable union - the
# ROSSE curve is non-monotonic in z for typical parameter ranges, so
# the internal axial loft helper cannot consume it. Use compute_rosse_profile_points
# (in builders.rosse_waveguide) for the curve, or hand the result to a
# free-form sweep builder once one exists.


@dataclass(frozen=True)
class _AdapterPointGridHornGeometry(PointGridHornGeometry):
    """Circular native construction shared by sampled and exact CAD terminals."""

    adapter_meridian: Any = None
    adapter_scale: float = 1.0


@dataclass(frozen=True)
class _ControlsPointGridHornGeometry(PointGridHornGeometry):
    """A diagnostic sample accompanies the sole exact controls authority."""

    controls_meridian: object | None = None

    def __post_init__(self):
        from .adapter_controls import validate_geometry
        validate_geometry(self)
        super().__post_init__()


@dataclass(frozen=True)
class _ArcPointGridHornGeometry(PointGridHornGeometry):
    """An exact retained conic and its curvature-matched circular suffix."""

    arc_meridian: object | None = None

    def __post_init__(self):
        super().__post_init__()
        from .composite_meridian import CompositeMeridian
        if type(self.arc_meridian) is not CompositeMeridian:
            raise ValueError("terminating arc geometry requires its immutable exact meridian")


@dataclass(frozen=True)
class _AxialPointGridHornGeometry(PointGridHornGeometry):
    """An immutable canonical model accompanies its compatibility sample grid."""

    axial_model: object | None = None


@dataclass(frozen=True)
class _StretchedPointGridHornGeometry(PointGridHornGeometry):
    """Active stretch fits identical quadrant patches in reduced/full builds."""

    quadrant_patch_fit: bool = True


@dataclass(frozen=True)
class _RoundoverPointGridHornGeometry(PointGridHornGeometry):
    """Active circular lip keeps its analytic meridian through every export."""

    roundover: object | None = None


def _validate_outer_clearance_probe(geometry):
    probe = np.asarray(geometry.outer_clearance_points_mm, dtype=np.float64)
    if (geometry.outer_points is None or probe.ndim != 3
            or probe.shape[0] < 2 or probe.shape[1:] != geometry.inner_points.shape[1:]
            or not np.all(np.isfinite(probe))):
        raise ValueError("outer clearance probe must be finite and share the axial grid")


@dataclass(frozen=True)
class _MouthFittedPointGridHornGeometry(PointGridHornGeometry):
    """Derived sizing probe only for an actively refined freestanding mouth.

    Leave the base dataclass fields, state and serialization unchanged. This
    probe is sizing input; solve, STEP and CAD payload still use outer_points.
    """

    outer_clearance_points_mm: NDArray[np.float64] | None = None

    def __post_init__(self):
        super().__post_init__()
        _validate_outer_clearance_probe(self)


@dataclass(frozen=True)
class _MouthFittedStretchedPointGridHornGeometry(_StretchedPointGridHornGeometry):
    """Retain the stretched sector-fit contract with a derived sizing probe."""

    outer_clearance_points_mm: NDArray[np.float64] | None = None

    def __post_init__(self):
        super().__post_init__()
        _validate_outer_clearance_probe(self)


@dataclass(frozen=True)
class MeshDensity:
    """Mesh sizing parameters in millimetres."""

    throat_res_mm: float = 4.0
    mouth_res_mm: float = 26.0
    rear_res_mm: float = 15.0
    aperture_res_scale: float = 1.0
    enc_front_res_mm: float | str | None = None
    enc_back_res_mm: float | str | None = None
    interface_res_mm: float | None = None
    min_size_mm: float | None = None
    max_size_mm: float | None = None
    # Absent in saved designs and ATH imports: preserve their sizing exactly.
    surface_deviation_mm: float | None = None
    # Full-domain-equivalent triangle budget.  Reduced symmetry models divide
    # this ceiling by their mirror multiplier.  The mesher never changes the
    # mm targets to meet it: a clearly excessive estimate fails before Gmsh,
    # and the realized count is checked again after generation.
    max_triangles: int | None = 18_000
    allow_large_mesh: bool = False


def validate_aperture_res_scale(value: float) -> float:
    """Return a valid aperture-to-mouth size ratio."""

    scale = float(value)
    if not math.isfinite(scale) or scale < 1.0:
        raise control_refusal("aperture_res_scale must be finite and >= 1", "Aperture mesh scale", "Enter Aperture mesh scale of at least 1.", message="Aperture mesh scale must be a finite number of at least 1.")
    return scale


def validate_mesh_density(density: MeshDensity) -> None:
    """Reject invalid mesh controls before any sizing or allocation work."""

    required_positive = {
        "throat_res_mm": density.throat_res_mm,
        "mouth_res_mm": density.mouth_res_mm,
        "rear_res_mm": density.rear_res_mm,
    }
    optional_positive = {
        "surface_deviation_mm": density.surface_deviation_mm,
        "interface_res_mm": density.interface_res_mm,
        "min_size_mm": density.min_size_mm,
        "max_size_mm": density.max_size_mm,
    }
    invalid = [
        name
        for name, value in required_positive.items()
        if not math.isfinite(float(value)) or float(value) <= 0.0
    ]
    invalid.extend(
        name
        for name, value in optional_positive.items()
        if value is not None
        and (not math.isfinite(float(value)) or float(value) <= 0.0)
    )
    if isinstance(density.surface_deviation_mm, bool):
        invalid.append("surface_deviation_mm")
    if invalid:
        raise control_refusal("mesh resolution values must be finite and > 0: " + ", ".join(invalid), 'Throat mesh resolution', "Enter positive finite values for Throat mesh resolution, Mouth mesh resolution, Rear mesh resolution and enabled Max surface deviation.", message="One or more mesh resolutions are zero, negative or not finite.")
    validate_aperture_res_scale(density.aperture_res_scale)
    if (
        density.min_size_mm is not None
        and density.max_size_mm is not None
        and float(density.min_size_mm) > float(density.max_size_mm)
    ):
        raise control_refusal("min_size_mm cannot exceed max_size_mm", "Mesh", "Restore the mesh defaults, or correct the minimum and maximum sizes in the imported configuration.", message="The minimum mesh size exceeds the maximum mesh size.")
    if density.max_triangles is not None and int(density.max_triangles) <= 0:
        raise control_refusal("max_triangles must be > 0 or None", "Triangle warning threshold", "Enter a positive Triangle warning threshold, or clear it.", message="Triangle warning threshold is zero or negative.")


@dataclass
class BuiltGeometry:
    """OCC surface groups returned by geometry builders."""

    surface_groups: dict[int, list[int]]
    axial_bounds_mm: tuple[float, float]
    source_axis: Literal["x", "y", "z", "-x", "-y", "-z"] = "z"
    mesh_surface_groups: dict[str, list[int]] = field(default_factory=dict)
    enclosure_bounds: dict[str, float] | None = None
    symmetry_snap_axes: tuple[Literal["x", "y", "z"], ...] = ()
    symmetry_snap_tol_mm: float = 1.0e-6
    mesh_algorithm: int | None = None
    # Bare open shells cannot use signed volume to select a winding. Builders
    # instead provide sparse point/normal samples from the inner wall's own
    # parameterisation. Postprocess uses them to orient every disconnected wall
    # component toward the acoustic bore while the source cap anchors +axis.
    open_shell_wall_points_mm: NDArray[np.float64] | None = None
    open_shell_wall_normals: NDArray[np.float64] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Optional exact face ancestry limits a native source collar to its
    # retained prefix when a returning suffix re-enters the same axial band.
    open_shell_bore_surface_tags: tuple[int,...] | None = None

    # Dedicated exact controls builds retain their immutable analytic authority.
    controls_meridian: object | None = None

    # Builder-specific meshing controls, scoped to this build by the mesher.
    mesh_options: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class MeshInfo:
    path: Path
    n_vertices: int
    n_triangles: int
    physical_groups: dict[int, str]
    bounding_box: tuple[NDArray[np.float64], NDArray[np.float64]]
    units: Literal["m", "mm"]
    # Per physical tag edge-length statistics in millimetres:
    # {tag: {"min_edge_mm": ..., "p05_edge_mm": ..., "median_edge_mm": ...,
    #        "p95_edge_mm": ..., "max_edge_mm": ...}}.
    edge_stats_mm: dict[int, dict[str, float]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
