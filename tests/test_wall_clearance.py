"""The free-standing outer wall must not chord through the acoustic surface.

A flat facet on a curved shell sits inside the surface it approximates. On a
free-standing waveguide the whole outer wall is meshed at one rear resolution,
so near the throat -- where the shell is only tens of millimetres from the axis
-- a coarse facet departs from the shell by more than a thin wall is thick, and
the rear shell comes out the other side of the bore. The mesh is watertight and
manifold throughout; only the geometry is impossible.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hornlab_mesher.density import (
    _WALL_CLEARANCE_FRACTION,
    _WALL_CLEARANCE_SIZE_OVERSHOOT,
    _wall_clearance_axial_ramp,
    _wall_clearance_chord_mm,
    _wall_clearance_size_formula,
)


def _flaring_shell() -> tuple[np.ndarray, np.ndarray]:
    """Radii and axial positions shaped like an R-OSSE outer shell.

    A nearly cylindrical throat extension, then a flare, then a mouth roundover
    that turns back on itself in z.
    """

    axial = np.asarray(
        [-0.5, 2.4, 5.2, 10.7, 25.0, 50.0, 100.0, 200.0, 283.0, 340.0, 374.0, 330.0]
    )
    radius = np.asarray(
        [23.4, 23.6, 23.9, 24.4, 30.0, 45.0, 90.0, 200.0, 330.0, 430.0, 480.0, 595.0]
    )
    return radius, axial


def _ramp_values(radius, axial, wall_mm):
    base, slope, intercept = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=wall_mm, rear_res_fallback=40.0
    )
    return np.maximum(base, intercept + slope * np.asarray(axial, dtype=float))


def test_chord_bound_is_the_exact_sagitta_relation() -> None:
    """``h = 2 sqrt(2 R d - d^2)``, not the small-angle approximation."""

    wall, radius = 5.0, 23.4
    sagitta = _WALL_CLEARANCE_FRACTION * wall
    expected = (
        2.0
        * math.sqrt(2.0 * radius * sagitta - sagitta * sagitta)
        / _WALL_CLEARANCE_SIZE_OVERSHOOT
    )
    assert float(_wall_clearance_chord_mm(radius, wall)) == pytest.approx(expected)
    # The small-angle form sqrt(8 R d) is close but always larger, so using it
    # would let a slightly-too-coarse facet through.
    assert expected < math.sqrt(8.0 * radius * sagitta)


def test_chord_bound_grows_with_radius_and_wall() -> None:
    radii = np.asarray([10.0, 25.0, 100.0, 600.0])
    bound = _wall_clearance_chord_mm(radii, 5.0)
    assert np.all(np.diff(bound) > 0.0)
    assert np.all(_wall_clearance_chord_mm(radii, 10.0) > bound)
    # A degenerate radius must not produce a negative or complex chord.
    assert float(_wall_clearance_chord_mm(0.0, 5.0)) == 0.0


@pytest.mark.parametrize("wall_mm", [1.0, 5.0, 10.0, 25.0])
def test_ramp_never_exceeds_the_bound_it_approximates(wall_mm) -> None:
    radius, axial = _flaring_shell()
    values = _ramp_values(radius, axial, wall_mm)
    assert np.all(values <= _wall_clearance_chord_mm(radius, wall_mm) + 1.0e-9)


@pytest.mark.parametrize(
    "radius, axial",
    [
        (np.asarray([20.0]), np.asarray([0.0])),
        (np.asarray([20.0, 20.0]), np.asarray([0.0, 50.0])),
        (np.asarray([20.0, 20.0]), np.asarray([0.0, 0.0])),
        (np.asarray([30.0, 20.0]), np.asarray([0.0, 50.0])),
    ],
    ids=["single ring", "cylindrical", "zero axial span", "narrowing"],
)
def test_degenerate_shells_fall_back_to_a_flat_bound(radius, axial) -> None:
    base, slope, intercept = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=5.0, rear_res_fallback=40.0
    )
    values = np.maximum(base, intercept + slope * axial)
    assert np.all(np.isfinite(values))
    assert np.all(values <= _wall_clearance_chord_mm(radius, 5.0) + 1.0e-9)


def test_ramp_beats_a_flat_bound_on_a_flaring_shell() -> None:
    """The whole point of a ramp: do not hold the mouth to the throat's size.

    A shell that flares from 23 mm to 595 mm may carry far coarser facets at its
    mouth than at its throat, and pinning the lot at the throat's bound is what
    makes a safe mesh unaffordable.

    An R-OSSE mouth roundover reaches its maximum z and then curls back, so the
    largest-z ring is not the largest-radius ring. The fit takes the cheapest
    admissible line and not simply the last edge of the lower hull, which can be
    near-vertical there and would hold the whole shell at the throat's bound.
    """

    radius, axial = _flaring_shell()
    base, slope, intercept = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=5.0, rear_res_fallback=40.0
    )
    assert base == float(np.min(_wall_clearance_chord_mm(radius, 5.0)))
    assert slope > 0.0
    at_mouth = intercept + slope * 283.0
    assert at_mouth > 3.0 * base


def test_formula_is_parseable_by_gmsh() -> None:
    gmsh = pytest.importorskip("gmsh")
    radius, axial = _flaring_shell()
    base, slope, intercept = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=5.0, rear_res_fallback=40.0
    )
    formula = _wall_clearance_size_formula(
        "z",
        cap_size_mm=40.0,
        base_mm=base,
        slope_per_mm=slope,
        intercept_mm=intercept,
    )
    # A negative intercept must not be emitted as "z - -1081", which the
    # MathEval parser rejects outright.
    assert "- -" not in formula
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("wall-clearance-formula")
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        gmsh.model.occ.synchronize()
        field = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(field, "F", formula)
        gmsh.model.mesh.field.setAsBackgroundMesh(field)
        gmsh.model.mesh.generate(2)
    finally:
        gmsh.finalize()


def test_formula_evaluates_to_the_capped_ramp() -> None:
    """The text gmsh is given has the fit's value at every height.

    With no wall the ramp is flat at the requested size, so every other builder
    keeps the sizing it has always had.
    """

    radius, axial = _flaring_shell()
    fit = _wall_clearance_axial_ramp(radius, axial, wall_mm=5.0, rear_res_fallback=40.0)
    assert fit[0] != fit[2]
    for base, slope, intercept in ((40.0, 0.0, 40.0), fit):
        formula = _wall_clearance_size_formula(
            "z", cap_size_mm=40.0, base_mm=base, slope_per_mm=slope, intercept_mm=intercept
        )
        for z in (-0.5, 50.0, 283.0, 374.0, 1000.0):
            value = eval(formula, {"__builtins__": {}, "min": min, "max": max, "z": z})
            assert value == pytest.approx(
                min(40.0, max(base, intercept + slope * z)), rel=1.0e-9
            )


def test_cap_is_inactive_on_a_shell_that_never_needed_it() -> None:
    """A wide throat with a thick wall must mesh exactly as before."""

    radius = np.asarray([200.0, 300.0, 600.0])
    axial = np.asarray([0.0, 50.0, 200.0])
    base, slope, intercept = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=20.0, rear_res_fallback=40.0
    )
    values = np.maximum(base, intercept + slope * axial)
    # Every bound is already coarser than a 40 mm rear resolution, so the
    # min() in the formula leaves the requested size untouched.
    assert float(np.min(values)) > 40.0


def _thin_walled_freestanding_config(wall_mm: float) -> dict:
    return {
        "formula": "OSSE",
        "profile": {"L_mm": 120.0, "r0_mm": 12.0, "a_deg": 45.0, "a0_deg": 4.0},
        "mesh": {
            "angular_segments": 32,
            "length_segments": 12,
            "throat_res_mm": 6.0,
            "mouth_res_mm": 20.0,
            # Coarse enough, against a thin wall, to chord through the bore.
            "rear_res_mm": 40.0,
            "wall_thickness_mm": wall_mm,
            "quadrants": 1234,
        },
    }


@pytest.fixture(scope="module")
def thin_wall_build(tmp_path_factory):
    pytest.importorskip("gmsh")
    from hornlab_mesher.config_builder import build_from_config

    return build_from_config(
        _thin_walled_freestanding_config(3.0),
        tmp_path_factory.mktemp("thin-wall") / "thin.msh",
    )


def test_thin_wall_shell_facets_stay_inside_the_wall(thin_wall_build) -> None:
    """The build-level regression: a thin wall must not license coarse facets.

    Measured on the mesh rather than on the formula, because Gmsh treats a size
    field as a target and not as a maximum edge length -- the whole reason the
    bound carries an overshoot allowance.
    """

    meshio = pytest.importorskip("meshio")
    result = thin_wall_build
    clearance = (result.metadata or {}).get("outerWallClearance")
    assert clearance is not None
    assert clearance["capActive"] is True
    assert clearance["cappedSizeAtMinRadiusMm"] < clearance[
        "requestedRearResolutionMm"
    ]

    mesh = meshio.read(str(result.mesh_path))
    points = np.vstack([block.data for block in mesh.cells if block.type == "triangle"])
    corners = np.asarray(mesh.points, dtype=float)[points] * 1000.0
    edges = np.max(
        [
            np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1),
            np.linalg.norm(corners[:, 2] - corners[:, 1], axis=1),
            np.linalg.norm(corners[:, 0] - corners[:, 2], axis=1),
        ],
        axis=0,
    )
    centroid = corners.mean(axis=1)
    radius = np.hypot(centroid[:, 0], centroid[:, 1])
    # Near the throat the shell is tightest and the cap bites hardest. Without
    # it every one of these facets is free to reach the 40 mm rear resolution.
    throat = radius < 2.0 * clearance["minOuterCurvatureRadiusMm"]
    assert np.any(throat)
    assert float(np.max(edges[throat])) < clearance["requestedRearResolutionMm"]


def test_a_thicker_wall_costs_fewer_triangles(thin_wall_build, tmp_path) -> None:
    from hornlab_mesher.config_builder import build_from_config

    # Well inside the throat's curvature radius: a wall thicker than that
    # folds the offset shell, which is a different defect and would make this
    # comparison rest on degenerate geometry.
    thick = build_from_config(
        _thin_walled_freestanding_config(10.0), tmp_path / "thick.msh"
    )
    # A thicker wall can afford coarser facets, so it must not cost more.
    assert thick.n_triangles < thin_wall_build.n_triangles


# --- regressions from the pre-push diff review -------------------------------


def _rounded_rectangle(half_x: float, half_y: float, fillet: float, count: int = 2000):
    angle = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    core_x = np.clip(np.cos(angle) * 1.0e6, -(half_x - fillet), half_x - fillet)
    core_y = np.clip(np.sin(angle) * 1.0e6, -(half_y - fillet), half_y - fillet)
    return np.stack((core_x, core_y), axis=1) + fillet * np.stack(
        (np.cos(angle), np.sin(angle)), axis=1
    )


def test_curvature_radius_is_curvature_not_distance_from_the_axis() -> None:
    """The bound has to be fed the radius the section actually turns at.

    Using each ring's smallest distance from the axis is right only for a
    circle. A rounded rectangle's nearest point is the middle of a flat side,
    which does not curve at all, while its corner fillet can be twenty times
    tighter -- and the chord it can carry is what the wall has to survive.
    """

    from hornlab_mesher.builders.point_grid_freestanding import (
        _ring_curvature_radius_mm,
    )

    ring = _rounded_rectangle(100.0, 100.0, 5.0)
    curvature = _ring_curvature_radius_mm(ring[:, None, :], closed=True)
    assert float(np.min(curvature)) == pytest.approx(5.0, rel=1e-3)
    # Distance from the axis would have said 100 mm, licensing a chord ~4.9x
    # coarser than the corner can carry.
    assert float(np.min(np.hypot(ring[:, 0], ring[:, 1]))) == pytest.approx(100.0)
    assert _wall_clearance_chord_mm(100.0, 5.0) > 4.0 * _wall_clearance_chord_mm(
        5.0, 5.0
    )

    circle_angle = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)
    circle = np.stack(
        (50.0 * np.cos(circle_angle), 50.0 * np.sin(circle_angle)), axis=1
    )
    assert float(
        np.min(_ring_curvature_radius_mm(circle[:, None, :], closed=True))
    ) == pytest.approx(50.0, rel=1e-4)


def test_a_straight_run_constrains_nothing() -> None:
    """Collinear samples have infinite curvature, and must stay out of the fit."""

    from hornlab_mesher.builders.point_grid_freestanding import (
        _ring_curvature_radius_mm,
    )

    line = np.stack((np.linspace(0.0, 10.0, 9), np.zeros(9)), axis=1)
    curvature = _ring_curvature_radius_mm(line[:, None, :], closed=False)
    assert np.all(np.isinf(curvature))
    # A shell of nothing but straight runs falls back to rear resolution rather
    # than to a NaN or a zero-size field.
    base, slope, intercept = _wall_clearance_axial_ramp(
        [np.inf, np.inf], [0.0, 50.0], wall_mm=5.0, rear_res_fallback=40.0
    )
    assert base == pytest.approx(40.0)
    assert slope == 0.0


def test_an_open_ring_does_not_wrap_across_the_cut_plane() -> None:
    from hornlab_mesher.builders.point_grid_freestanding import (
        _ring_curvature_radius_mm,
    )

    angle = np.linspace(0.0, math.pi / 2.0, 64)
    quarter = np.stack((30.0 * np.cos(angle), 30.0 * np.sin(angle)), axis=1)
    curvature = _ring_curvature_radius_mm(quarter[:, None, :], closed=False)
    assert math.isinf(float(curvature[0, 0])) and math.isinf(float(curvature[-1, 0]))
    assert float(np.min(curvature[1:-1])) == pytest.approx(30.0, rel=1e-3)


def _pinched_shell() -> tuple[np.ndarray, np.ndarray]:
    """A flaring shell whose offset has collapsed over a few throat rings.

    Shaped after the ATH reference config ``260330solana``, whose OSSE outer
    offset folds near the throat -- ``profile_sampling`` reports the normal flip
    on its own -- leaving ring curvature radii of hundredths of a millimetre
    among otherwise healthy ones.
    """

    radius, axial = _flaring_shell()
    radius = radius.copy()
    radius[2:8] = np.array([0.0079, 0.05, 0.2, 0.44, 0.9, 1.8])
    return radius, axial


def test_a_collapsed_ring_does_not_pin_the_whole_shell() -> None:
    """The guard may refine inside the requested mesh, not replace it.

    Its bound falls as ``sqrt(R)``, so a ring that has folded drives it toward
    zero, and the fitted ramp's intercept then carries that size along the
    entire shell. Measured on ``260330solana``: rings down to 0.44 mm of bound
    held a horn whose coarsest requested resolution is 15 mm at 1.2 mm.
    """

    radius, axial = _pinched_shell()
    finest_requested = 5.0

    unfloored = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=5.0, rear_res_fallback=15.0
    )
    floored = _wall_clearance_axial_ramp(
        radius,
        axial,
        wall_mm=5.0,
        rear_res_fallback=15.0,
        floor_mm=finest_requested,
    )

    # The unfloored fit is the defect: a base far below anything requested.
    assert unfloored[0] < 1.0
    assert floored[0] == pytest.approx(finest_requested)
    # And the ramp it carries stays at or above the floor everywhere on the
    # shell, which is what stops the bore being re-meshed at the fold's size.
    size = np.maximum(floored[2] + floored[1] * axial, floored[0])
    assert float(size.min()) >= finest_requested - 1.0e-9


def test_the_floor_leaves_a_healthy_shell_untouched() -> None:
    """It is a backstop, not a policy: a shell that never pinches is inert."""

    radius, axial = _flaring_shell()
    without = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=3.0, rear_res_fallback=15.0
    )
    with_floor = _wall_clearance_axial_ramp(
        radius, axial, wall_mm=3.0, rear_res_fallback=15.0, floor_mm=0.5
    )
    assert with_floor == without


def test_the_floor_warns_when_it_binds(caplog) -> None:
    """Silently coarsening a wall the guard cannot protect would hide it."""

    radius, axial = _pinched_shell()
    with caplog.at_level("WARNING", logger="hornlab_mesher.density"):
        _wall_clearance_axial_ramp(
            radius, axial, wall_mm=5.0, rear_res_fallback=15.0, floor_mm=5.0
        )
    assert any(
        "outer wall clearance wants" in record.message for record in caplog.records
    )
