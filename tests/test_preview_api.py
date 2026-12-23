"""Contract tests for the additive ``hornlab.preview/1`` API."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from hornlab_mesher.config_builder import resolve_geometry
from hornlab_mesher.preview import PreviewOptionsV1, build_preview_geometry
from hornlab_mesher.preview import api as preview_api


OSSE_FREESTANDING = {
    "formula": "OSSE",
    "mode": "freestanding",
    "profile": {
        "L_mm": 120.0,
        "r0_mm": 12.7,
        "a0_deg": 15.5,
        "a_deg": 55.0,
        "k": 1.0,
        "q": 0.995,
    },
    "mesh": {"wall_thickness_mm": 6.0},
}

ROSSE_ENCLOSURE = {
    "formula": "R-OSSE",
    "mode": "enclosure",
    "profile": {
        "R_mm": 150.0,
        "r0_mm": 12.7,
        "a0_deg": 15.5,
        "a_deg": 55.0,
        "k": 1.0,
        "q": 1.0,
        "m": 0.85,
        "r": 0.35,
        "b": 0.4,
        "tmax": 1.0,
    },
    "enclosure": {
        "depth_mm": 150.0,
        "edge_mm": 18.0,
        "edge_type": 1,
    },
}

ICW_FLAT_BAFFLE = {
    "formula": "ICW",
    "mode": "freestanding",
    "profile": {
        "r0_mm": 12.7,
        "a0_deg": 18.0,
        "termination": "flat_baffle",
        "L_mm": 120.0,
        "R_mm": 110.0,
    },
    "mesh": {"wall_thickness_mm": 6.0},
    # Exercise the other source-cap contract as well as ICW termination.
    "source": {"source_shape": 0},
}

FREEFORM_FREESTANDING = {
    "formula": "FREEFORM",
    "mode": "freestanding",
    "profile": {
        "profileH": {
            "points": [[0.0, 12.7], [60.0, 80.0], [120.0, 160.0]],
            "throatAngleDeg": 15.5,
            "mouthAngleDeg": 70.0,
        },
        "profileV": {
            "points": [[0.0, 12.7], [60.0, 60.0], [120.0, 110.0]],
            "throatAngleDeg": 15.5,
            "mouthAngleDeg": 60.0,
        },
        "crossSections": [
            {"t": 0.0, "shape": "circle"},
            {
                "t": 0.4,
                "shape": "rounded_rectangle",
                "cornerRadiusMm": 5.9,
            },
            {
                "t": 1.0,
                "shape": "rounded_rectangle",
                "cornerRadiusMm": 5.9,
            },
        ],
    },
    "mesh": {"wall_thickness_mm": 6.0},
}


FAMILIES = [
    pytest.param(
        OSSE_FREESTANDING,
        {"horn.inner", "horn.outer", "mouth_rim", "source_cap", "wall.rear_cap",
         "wall.rear_return"},
        id="osse-freestanding",
    ),
    pytest.param(
        ROSSE_ENCLOSURE,
        {
            # No mouth_rim: an enclosure horn has no wall end face, so the baffle
            # is one unbroken annulus from the mouth to the edge treatment.
            "horn.inner",
            "source_cap",
            "enclosure.front",
            "enclosure.roundover",
            "enclosure.side",
            "enclosure.rear",
        },
        id="rosse-enclosure-roundovers",
    ),
    pytest.param(
        ICW_FLAT_BAFFLE,
        {"horn.inner", "horn.outer", "mouth_rim", "source_cap", "wall.rear_cap",
         "wall.rear_return"},
        id="icw-flat-baffle",
    ),
    pytest.param(
        FREEFORM_FREESTANDING,
        {"horn.inner", "horn.outer", "mouth_rim", "source_cap", "wall.rear_cap",
         "wall.rear_return"},
        id="freeform",
    ),
]


@pytest.fixture(scope="module")
def fine_preview():
    """The default (fine) preview of a config above, built once and only read."""

    built = {}

    def preview(config):
        if id(config) not in built:
            built[id(config)] = build_preview_geometry(config)
        return built[id(config)]

    return preview


@pytest.mark.parametrize("config,expected_roles", FAMILIES)
def test_fine_preview_contract_for_all_required_families(
    fine_preview, config, expected_roles
):
    preview = fine_preview(config)
    by_role = {surface.role: surface for surface in preview.surfaces}

    # ``wall.throat_band`` carries the wall's squared-off throat when -- and
    # only when -- the emitted mesh actually breaks tangency there, so it is
    # the one optional role, and only of a horn that has an outer wall;
    # everything else is required of every family.
    optional = {"wall.throat_band"} if "horn.outer" in expected_roles else set()
    assert expected_roles <= set(by_role)
    assert set(by_role) <= expected_roles | optional
    assert preview.metadata["api_version"] == "hornlab.preview/1"
    assert preview.metadata["metadata_version"] == "hornlab.preview/1.4"
    assert preview.metadata["units"] == "mm"
    assert preview.metadata["actual_segment_counts"]["horn_phi"] >= 96
    assert preview.metadata["actual_segment_counts"]["horn_axial"] >= 48
    assert set(preview.metadata["timings_ms"]) == {
        "canonical_sampling",
        "surface_assembly_and_fidelity",
        "total",
    }

    for surface in preview.surfaces:
        expected_orientation = (
            "air-side" if surface.role in {"horn.inner", "source_cap"} else "exterior"
        )
        assert surface.metadata["orientation"] == expected_orientation
        assert surface.metadata["windingChecked"] is True
        assert surface.metadata["degenerateTriangles"] >= 0
        assert surface.metadata["orientationAbstainingTriangles"] >= surface.metadata[
            "degenerateTriangles"
        ]
        assert surface.metadata["disagreeingTriangles"] == 0
        assert surface.metadata["curvature"] in {"analytic", "planar"}
        assert preview.metadata["surface_metadata"][surface.role] == surface.metadata
        assert surface.positions.dtype == np.float64
        assert surface.normals.dtype == np.float64
        assert surface.indices.dtype == np.uint32
        assert surface.positions.shape == surface.normals.shape
        assert surface.curvature_mean is not None
        assert surface.curvature_principal is not None
        assert surface.curvature_mean.shape == (len(surface.positions),)
        assert surface.curvature_principal.shape == (len(surface.positions),)
        assert surface.positions.ndim == 2 and surface.positions.shape[1] == 3
        assert np.all(np.isfinite(surface.positions))
        assert np.all(np.isfinite(surface.normals))
        assert np.all(np.isfinite(surface.curvature_mean))
        assert np.all(np.isfinite(surface.curvature_principal))
        assert np.allclose(np.linalg.norm(surface.normals, axis=1), 1.0, atol=1.0e-3)
        assert surface.indices.ndim == 1 and surface.indices.size % 3 == 0
        assert int(surface.indices.max()) < len(surface.positions)

        # Closed-phi surfaces use modulo indices. There is no duplicated wrap row
        # (hard-boundary duplication happens between separate role arrays only).
        if surface.closed_phi:
            assert len(np.unique(surface.positions, axis=0)) == len(surface.positions)

        if surface.shading == "flat":
            assert surface.normal_method == "exact-planar"
            normal = surface.normals[0]
            assert np.array_equal(surface.normals, np.broadcast_to(normal, surface.normals.shape))
            distances = (surface.positions - surface.positions[0]) @ normal
            assert np.max(np.abs(distances)) < 1.0e-10
            assert np.array_equal(surface.curvature_mean, np.zeros(len(surface.positions)))
            assert np.array_equal(
                surface.curvature_principal, np.zeros(len(surface.positions))
            )
        else:
            assert surface.normal_method == "analytic-parametric"

    for role, achieved in preview.metadata["fidelity"].items():
        assert role in by_role
        assert 0.0 <= achieved["max_normal_step_deg"] <= 180.0
        assert achieved["reference_density_multiplier"] == 4
        if achieved["measurement_complete"]:
            assert 0.0 < achieved["max_chord_error_mm"] < 5.0
            assert achieved["max_chord_error_mm_achieved"] <= achieved[
                "max_chord_error_mm_requested"
            ]
            assert achieved["unmeasured_intervals"] == 0
        else:
            assert achieved["max_chord_error_mm"] is None
            assert achieved["max_chord_error_mm_achieved"] is None
            assert achieved["unmeasured_intervals"] > 0
            assert achieved["vertex_cap_limited"] is True
        assert achieved["max_normal_step_deg_achieved"] <= achieved[
            "max_normal_step_deg_requested"
        ]


def test_rounded_source_cap_is_an_analytic_sphere_not_a_cone_fan(fine_preview):
    preview = fine_preview(OSSE_FREESTANDING)
    cap = next(surface for surface in preview.surfaces if surface.role == "source_cap")
    radius = preview.metadata["source_cap_radius_mm"]
    sphere_center = cap.positions[0] - cap.normals[0] * radius
    radial_deviation = np.abs(np.linalg.norm(cap.positions - sphere_center, axis=1) - radius)

    assert cap.shading == "smooth"
    assert len(cap.positions) > preview.metadata["actual_segment_counts"]["horn_phi"] + 1
    assert float(radial_deviation.max()) < preview.metadata["fidelity"]["source_cap"][
        "max_chord_error_mm"
    ]
    expected_radial = (cap.positions - sphere_center) / radius
    assert np.allclose(cap.normals, expected_radial, atol=1.0e-12)


def test_enclosure_roundover_meets_existing_and_fine_interval_floors(fine_preview):
    preview = fine_preview(ROSSE_ENCLOSURE)
    roundover = next(
        surface for surface in preview.surfaces if surface.role == "enclosure.roundover"
    )

    # Canonical viewport currently has two intervals per quarter. Fine preview
    # deliberately raises that stage-1 floor to twelve per the review contract.
    assert preview.metadata["actual_segment_counts"]["enclosure_roundover_quarter"] >= 12
    assert len(roundover.indices) // 3 >= 2 * 12 * 32 * 2


def test_flat_icw_source_cap_has_exact_plane_and_normal(fine_preview):
    preview = fine_preview(ICW_FLAT_BAFFLE)
    cap = next(surface for surface in preview.surfaces if surface.role == "source_cap")

    assert cap.shading == "flat"
    assert cap.normal_method == "exact-planar"
    assert np.array_equal(cap.normals, np.tile([0.0, 0.0, 1.0], (len(cap.positions), 1)))
    assert np.ptp(cap.positions[:, 2]) < 1.0e-12


def test_identical_calls_have_byte_identical_arrays():
    first = build_preview_geometry(OSSE_FREESTANDING)
    second = build_preview_geometry(OSSE_FREESTANDING)

    assert [surface.role for surface in first.surfaces] == [
        surface.role for surface in second.surfaces
    ]
    for left, right in zip(first.surfaces, second.surfaces, strict=True):
        assert left.positions.tobytes() == right.positions.tobytes()
        assert left.normals.tobytes() == right.normals.tobytes()
        assert left.indices.tobytes() == right.indices.tobytes()
        assert left.curvature_mean.tobytes() == right.curvature_mean.tobytes()
        assert left.curvature_principal.tobytes() == right.curvature_principal.tobytes()


def test_stage_two_tolerance_options_are_honored_and_reported(monkeypatch):
    # Neither value is a preset, so a request that is ignored shows.
    refinements = []
    refine = preview_api.adaptive_grid_indices

    def recorded(*args, **kwargs):
        refinements.append((kwargs["max_chord_error_mm"], kwargs["max_normal_step_deg"]))
        return refine(*args, **kwargs)

    monkeypatch.setattr(preview_api, "adaptive_grid_indices", recorded)
    preview = build_preview_geometry(
        OSSE_FREESTANDING,
        PreviewOptionsV1(max_chord_error_mm=0.08, max_normal_step_deg=4.0),
    )
    assert refinements and set(refinements) == {(0.08, 4.0)}

    assert preview.metadata["warnings"] == []
    requested = preview.metadata["requested_fidelity"]
    assert requested["max_chord_error_mm"] == 0.08
    assert requested["max_normal_step_deg"] == 4.0
    for achieved in preview.metadata["fidelity"].values():
        assert achieved["max_chord_error_mm_requested"] == 0.08
        assert achieved["max_normal_step_deg_requested"] == 4.0
        assert achieved["max_chord_error_mm_achieved"] <= 0.08
        assert achieved["max_normal_step_deg_achieved"] <= 4.0


def test_surface_include_options_do_not_recompute_or_leak_omitted_roles(monkeypatch):
    def omitted(*_args, **_kwargs):
        raise AssertionError("work was done for a surface the caller left out")

    for name in ("_source_cap", "_adaptive_plan_intervals", "_enclosure_surfaces"):
        monkeypatch.setattr(preview_api, name, omitted)
    preview = build_preview_geometry(
        ROSSE_ENCLOSURE,
        PreviewOptionsV1(
            lod="coarse",
            include_enclosure=False,
            include_source_cap=False,
            include_rear_cap=False,
        ),
    )

    (inner,) = preview.surfaces
    assert inner.role == "horn.inner"
    assert set(preview.metadata["fidelity"]) == {"horn.inner"}
    counts = preview.metadata["actual_segment_counts"]
    assert counts["source_cap_radial"] == 0
    assert counts["enclosure_roundover_quarter"] == 0
    assert len(inner.positions) == counts["horn_phi"] * (counts["horn_axial"] + 1)
    assert int(inner.indices.max()) < len(inner.positions)


def test_coarse_floor_roundover_floor_and_target_fidelity():
    preview = build_preview_geometry(
        ROSSE_ENCLOSURE, PreviewOptionsV1(lod="coarse")
    )

    assert preview.metadata["actual_segment_counts"]["horn_phi"] >= 64
    assert preview.metadata["actual_segment_counts"]["horn_axial"] >= 12
    assert (
        preview.metadata["actual_segment_counts"]["enclosure_roundover_quarter"]
        >= 6
    )
    for achieved in preview.metadata["fidelity"].values():
        if achieved["measurement_complete"]:
            assert not achieved["vertex_cap_limited"]
            assert achieved["max_chord_error_mm_achieved"] <= achieved[
                "max_chord_error_mm_requested"
            ]
        else:
            assert achieved["max_chord_error_mm_achieved"] is None
            assert achieved["vertex_cap_limited"]
        assert achieved["max_normal_step_deg_achieved"] <= achieved[
            "max_normal_step_deg_requested"
        ]


def test_freeform_corner_arcs_are_dense_and_flat_rows_remain_sparser(fine_preview):
    preview = fine_preview(FREEFORM_FREESTANDING)
    sampling = preview.metadata["angular_sampling"]

    assert sampling["strategy"] == "stable-union-corner-grid"
    assert sampling["corner_arc_rows"] >= 4 * 12
    assert 0 < sampling["flat_side_rows"] < sampling["corner_arc_rows"]
    assert preview.metadata["fidelity"]["horn.inner"][
        "max_normal_step_deg_achieved"
    ] <= 3.0


def test_default_osse_coarse_vertices_are_an_exact_subset_of_fine():
    coarse = build_preview_geometry(
        OSSE_FREESTANDING, PreviewOptionsV1(lod="coarse")
    )
    fine = build_preview_geometry(OSSE_FREESTANDING, PreviewOptionsV1(lod="fine"))
    coarse_inner = next(s for s in coarse.surfaces if s.role == "horn.inner")
    fine_inner = next(s for s in fine.surfaces if s.role == "horn.inner")

    fine_vertices = {tuple(position) for position in fine_inner.positions}
    assert all(tuple(position) in fine_vertices for position in coarse_inner.positions)


def test_tiny_per_body_cap_degrades_to_valid_cap_limited_surfaces():
    cap = 200
    preview = build_preview_geometry(
        ROSSE_ENCLOSURE,
        PreviewOptionsV1(lod="fine", max_vertices=cap),
    )

    assert preview.surfaces
    for surface in preview.surfaces:
        assert len(surface.positions) <= cap
        assert surface.indices.size % 3 == 0
        assert int(surface.indices.max()) < len(surface.positions)
        accounting = preview.metadata["vertex_accounting"][surface.role]
        assert accounting["vertices"] == len(surface.positions)
        assert accounting["vertex_cap_limited"] is True


def test_freeform_semantic_station_availability_is_explicit(monkeypatch):
    # Different anchors in the two planes, neither of them a row the regular
    # axial seed would pick anyway.
    config = copy.deepcopy(FREEFORM_FREESTANDING)
    config["profile"]["profileH"]["points"][1][0] = 57.0
    config["profile"]["profileV"]["points"][1][0] = 67.0
    levels = _captured_master_levels(monkeypatch)
    preview = build_preview_geometry(config)

    (level,) = levels
    seeds = set(preview_api._even_indices(len(level.t), _FINE_AXIAL + 1, closed=False))
    for z_mm in (57.0, 67.0):
        nearest = int(np.argmin(np.abs(level.t - z_mm / 120.0)))
        assert nearest not in seeds
        assert nearest in level.t_indices, f"no preview row at the {z_mm:g} mm anchor"
    inner = next(s for s in preview.surfaces if s.role == "horn.inner")
    row_gap = np.max(np.diff(level.t)) * 120.0
    assert np.min(np.abs(inner.positions[:, 2] - 0.4 * 120.0)) <= row_gap / 2.0

    semantic = preview.metadata["semantic_stations"]

    assert "FREEFORM cross-section stations" in semantic["inserted_first"]
    assert "FREEFORM H/V anchors" in semantic["inserted_first"]
    assert "corner tangencies/cardinals" in semantic["inserted_first"]
    assert isinstance(semantic["unavailable_additively"], list)


def test_fine_osse_grid_stays_within_its_density_budget(fine_preview):
    """A guard against density explosions, counted rather than timed."""

    preview = fine_preview(OSSE_FREESTANDING)
    counts = preview.metadata["actual_segment_counts"]
    reference = preview.metadata["canonical_reference"]

    assert (reference["axial_rows"], reference["azimuth_rows"]) == (193, 512)
    assert counts["horn_axial"] <= 64
    assert counts["horn_phi"] <= 256
    assert sum(len(surface.positions) for surface in preview.surfaces) <= 40_000


ROSSE_FREESTANDING = {
    "formula": "R-OSSE",
    "mode": "freestanding",
    "profile": copy.deepcopy(ROSSE_ENCLOSURE["profile"]),
    "mesh": {"wall_thickness_mm": 5.0},
}

#: The fine preset's axial seed. The canonical reference is four times it.
_FINE_AXIAL = 48


def test_a_smooth_rosse_fine_preview_does_not_build_the_doubled_reference():
    """The doubled axial reference is paid for where it changes the answer.

    R-OSSE/ROSSE/FREEFORM doubled the canonical axial reference for every
    configuration. On a smooth R-OSSE at fine, refinement selects the same grid
    from the undoubled reference as from the doubled one, so the second half of
    that reference is sampled, normal-differenced and measured for nothing --
    a measured 139 -> 101 ms on the freestanding seed.
    """

    fine = build_preview_geometry(ROSSE_FREESTANDING, PreviewOptionsV1(lod="fine"))
    reference = fine.metadata["canonical_reference"]

    # 193, not the 385 the doubling used to ask for.
    assert reference["axial_rows"] == 4 * int(_FINE_AXIAL) + 1
    assert reference["escalated"] is False

    # Coarse refinement consumes very nearly every row its reference offers, so
    # the thin one always starves there. Trying it costs two builds on the lane
    # a drag runs in, so coarse asks for the dense reference outright.
    coarse = build_preview_geometry(ROSSE_FREESTANDING, PreviewOptionsV1(lod="coarse"))

    assert coarse.metadata["canonical_reference"]["axial_rows"] == 97
    assert coarse.metadata["canonical_reference"]["escalated"] is False


@pytest.mark.parametrize(
    "config,axial_rows",
    [(OSSE_FREESTANDING, 193), (FREEFORM_FREESTANDING, 386)],
    ids=["osse", "freeform"],
)
def test_families_outside_the_thin_reference_keep_their_density(
    fine_preview, config, axial_rows
):
    """Only smooth R-OSSE was measured to select the same grid either way.

    FREEFORM's rear cap moved 0.86 mm -- seventeen times the fine chord budget
    -- when it was given the thin reference, and OSSE never doubled to begin
    with. Widening the thin path to either of them fails here.
    """

    reference = fine_preview(config).metadata["canonical_reference"]

    assert reference["axial_rows"] == axial_rows
    assert reference["escalated"] is False


def _captured_master_levels(monkeypatch):
    """Record every canonical reference a preview samples, unchanged."""

    levels = []
    sample = preview_api._sample_master_level

    def recorded(*args, **kwargs):
        levels.append(sample(*args, **kwargs))
        return levels[-1]

    monkeypatch.setattr(preview_api, "_sample_master_level", recorded)
    return levels


def test_a_starved_thin_reference_escalates_instead_of_shipping_a_coarser_grid(
    monkeypatch,
):
    """The thin reference is an attempt, not an assumption.

    A tolerance tight enough that refinement exhausts the thin reference must
    produce the grid the dense one would have chosen, not whatever the thin one
    could reach.
    """

    # A sub-degree request runs against a time budget, and an expired one skips
    # the escalation on purpose. A busy machine must not decide this test.
    monkeypatch.setattr(preview_api, "_TIGHT_NORMAL_REFINEMENT_SECONDS", 600.0)
    levels = _captured_master_levels(monkeypatch)
    demanding = PreviewOptionsV1(
        lod="fine", max_chord_error_mm=0.05, max_normal_step_deg=0.35
    )
    preview = build_preview_geometry(ROSSE_FREESTANDING, demanding)
    reference = preview.metadata["canonical_reference"]

    assert reference["escalated"] is True
    thin, dense = levels
    assert len(thin.t) == 4 * _FINE_AXIAL + 1
    assert reference["axial_rows"] == len(dense.t) == 2 * (len(thin.t) - 1) + 1

    # And the grid that ships is the one chosen from the dense reference.
    counts = preview.metadata["actual_segment_counts"]
    assert counts["horn_axial"] == len(dense.t_indices) - 1
    assert counts["horn_phi"] == len(dense.phi_indices)
    inner = next(s for s in preview.surfaces if s.role == "horn.inner")
    np.testing.assert_array_equal(
        inner.positions,
        dense.inner[np.ix_(dense.t_indices, dense.phi_indices)].reshape(-1, 3),
    )


def _orientation_config(base, mode):
    """Symmetric analytic cases with front/rear enclosure regions split by z=0."""

    config = copy.deepcopy(base)
    config["mode"] = mode
    if mode == "enclosure":
        # Every family is shorter than 200 mm. A 500 mm enclosure therefore
        # puts the analytically known front roundover above z=0 and rear below.
        config["enclosure"] = {
            "depth_mm": 500.0,
            "edge_mm": 18.0,
            "edge_type": 1,
        }
    else:
        config.pop("enclosure", None)
        config.setdefault("mesh", {})["wall_thickness_mm"] = 6.0
    return config


ORIENTATION_CASES = [
    pytest.param(
        _orientation_config(base, mode),
        lod,
        id=f"{family}-{mode}-{lod}",
    )
    for family, base in (
        ("osse", OSSE_FREESTANDING),
        ("rosse", ROSSE_ENCLOSURE),
        ("icw", ICW_FLAT_BAFFLE),
        ("freeform", FREEFORM_FREESTANDING),
    )
    for mode in ("freestanding", "enclosure")
    for lod in ("coarse", "fine", "inspection")
]


def _mouth_exit_oracle(preview):
    """Where the inner profile heads as it leaves the mouth, per rim vertex.

    Built from positions only — never from the normals under test — because the
    rim is the end face of the wall and must face the way the profile exits.
    That is +z for a mouth that still opens forward and -z once the termination
    rolls back, so a fixed +z oracle would ratify an inverted rim.
    """

    surfaces = {surface.role: surface for surface in preview.surfaces}
    rim, inner = surfaces.get("mouth_rim"), surfaces.get("horn.inner")
    if rim is None or inner is None:
        return None
    if rim.normal_method != "analytic-parametric":
        # The enclosure rim is a planar annulus in the baffle, not the end face
        # of a free-standing wall, so it faces +z regardless of the profile.
        return None
    n_phi = len(rim.positions) // 2
    grid = inner.positions.reshape(-1, n_phi, 3)
    assert np.allclose(grid[-1], rim.positions[:n_phi]), "rim is not the inner mouth ring"
    direction = grid[-1] - grid[-2]
    return grid[-1], direction / np.linalg.norm(direction, axis=1, keepdims=True)


def _analytic_side_point(role, centroid, mouth_exit=None):
    """Known-side point for the centered analytic configs above, never a volume oracle."""

    outside = 1.0e6
    point = centroid.copy()
    radial = centroid[:2]
    radial_length = float(np.linalg.norm(radial))

    if role == "horn.inner":
        point[:2] = (0.0, 0.0)  # the horn axis is acoustic air near the throat
    elif role in {
        "horn.outer",
        "wall.throat_band",
        "wall.rear_return",
        "enclosure.side",
    }:
        # The rear return is a side wall like any other: outward is radial.
        point[:2] = outside * radial / radial_length
    elif role == "mouth_rim" and mouth_exit is not None:
        ring, directions = mouth_exit
        nearest = int(np.argmin(np.linalg.norm(ring - centroid, axis=1)))
        point = centroid + outside * directions[nearest]
    elif role in {"mouth_rim", "source_cap", "enclosure.front"}:
        point[2] = outside
    elif role in {"wall.rear_cap", "enclosure.rear"}:
        point[2] = -outside
    elif role == "enclosure.roundover":
        point[:2] = outside * radial / radial_length
        point[2] = outside if centroid[2] > 0.0 else -outside
    else:  # pragma: no cover - adding a role requires an explicit orientation oracle
        raise AssertionError(f"missing analytic side point for {role}")
    return point


@pytest.mark.parametrize("config,lod", ORIENTATION_CASES)
def test_orientation_and_winding_contract_across_families_modes_and_lods(config, lod):
    preview = build_preview_geometry(config, PreviewOptionsV1(lod=lod))
    horn_phi = preview.metadata["actual_segment_counts"]["horn_phi"]
    mouth_exit = _mouth_exit_oracle(preview)
    if config["mode"] == "enclosure":
        assert "wall.throat_band" not in {surface.role for surface in preview.surfaces}

    for surface in preview.surfaces:
        triangles = surface.indices.reshape(-1, 3)
        triangle_points = surface.positions[triangles]
        average_normals = np.mean(surface.normals[triangles], axis=1)
        face_vectors = np.cross(
            triangle_points[:, 1] - triangle_points[:, 0],
            triangle_points[:, 2] - triangle_points[:, 0],
        )

        # This is the renderer contract and is checked for every triangle, not
        # inferred from a signed volume (these roles are open shells).
        winding_agreement = np.einsum("ij,ij->i", face_vectors, average_normals)
        assert np.all(winding_agreement > 0.0), surface.role

        # The axis/far-exterior reference is unambiguous for the first horn
        # interval near the throat. Other roles are sampled over their full span.
        if surface.role in {"horn.inner", "horn.outer"}:
            sample = np.arange(min(2 * horn_phi, len(triangles)))
        else:
            sample = np.linspace(
                0, len(triangles) - 1, min(64, len(triangles)), dtype=np.int64
            )
        centroids = np.mean(triangle_points[sample], axis=1)
        sampled_normals = average_normals[sample]
        side_agreement = np.asarray(
            [
                np.dot(
                    normal,
                    _analytic_side_point(surface.role, centroid, mouth_exit) - centroid,
                )
                for normal, centroid in zip(sampled_normals, centroids, strict=True)
            ]
        )
        assert np.all(side_agreement > 0.0), surface.role


_ROLLBACK_ROSSE = {
    "formula": "R-OSSE",
    "mode": "freestanding",
    "profile": {
        "R_mm": 140.0,
        "r0_mm": 12.7,
        "a0_deg": 15.5,
        "a_deg": 40.0,
        "k": 2.0,
        "q": 3.4,
        "m": 0.85,
        "r": 0.4,
        "b": 0.2,
        "tmax": 1.0,
    },
}


@pytest.mark.parametrize("wall_mm", [5.0, 5.1, 5.5, 6.0, 6.5, 7.0, 7.5])
def test_rollback_mouth_rim_offset_does_not_hook_backwards(wall_mm):
    """The rim ring of an R-OSSE rollback used to reverse against its own profile.

    A rollback compresses the offset's arc length by (R_curvature - wall) /
    R_curvature, so the outermost interval of the outer shell is short enough
    that a micron of normal error walks it backwards. That reverses dP/dt for
    the whole ring: the orientation guard rejected the surface outright over
    roughly 5.1-6.0 mm of wall, and above that the ring rendered inside out
    quietly, because the chord normal had flipped to match.
    """

    config = copy.deepcopy(_ROLLBACK_ROSSE)
    config["mesh"] = {"wall_thickness_mm": wall_mm}

    preview = build_preview_geometry(config, PreviewOptionsV1(lod="coarse"))

    outer = next(surface for surface in preview.surfaces if surface.role == "horn.outer")
    assert outer.metadata["disagreeingTriangles"] == 0

    # The rim ring's normals must still point the same way as the ring before
    # it; a reversed dP/dt shows up as an inverted radial component there.
    positions = np.asarray(outer.positions, dtype=np.float64).reshape(-1, 3)
    normals = np.asarray(outer.normals, dtype=np.float64).reshape(-1, 3)
    n_phi = int(outer.metadata["gridPhi"]) if "gridPhi" in outer.metadata else None
    if n_phi is None:
        n_phi = int(np.sum(np.isclose(positions[:, 2], positions[0, 2])))
    radial = positions[:, :2] / np.linalg.norm(positions[:, :2], axis=1, keepdims=True)
    radial_component = np.einsum("ij,ij->i", normals[:, :2], radial)
    rim = radial_component[-n_phi:]
    previous = radial_component[-2 * n_phi : -n_phi]
    assert np.all(np.sign(rim) == np.sign(previous)), (
        f"mouth rim normals reversed against the ring before them at "
        f"wall={wall_mm} mm"
    )


def _vertex_versus_face_deg(surface):
    """Worst angle between a shipped vertex normal and a face that uses it."""

    points = np.asarray(surface.positions, dtype=np.float64)
    normals = np.asarray(surface.normals, dtype=np.float64)
    triangles = np.asarray(surface.indices, dtype=np.int64).reshape(-1, 3)
    corners = points[triangles]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(faces, axis=1)
    keep = lengths > 1.0e-12
    faces = faces[keep] / lengths[keep, None]
    shipped = normals[triangles[keep]]
    shipped = shipped / np.maximum(
        np.linalg.norm(shipped, axis=2), 1.0e-15
    )[:, :, None]
    cosine = np.abs(np.einsum("fcj,fj->fc", shipped, faces))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max())


@pytest.mark.parametrize("lod", ["coarse", "fine", "inspection"])
@pytest.mark.parametrize(
    "config", [OSSE_FREESTANDING, FREEFORM_FREESTANDING], ids=["osse", "freeform"]
)
def test_outer_wall_has_no_throat_crease(config, lod):
    """The outer shell runs smoothly onto the throat -- no crease, no band.

    Inverted 2026-08-09. This test used to assert the OPPOSITE: that a separate
    ``wall.throat_band`` role existed to shade a real crease, because
    ``_outer_offset_shell`` squared the throat off to a flat rear face instead
    of putting that ring on the offset surface. The crease reached 83 degrees
    and the band was a workaround for it.

    The cause is gone -- every row now offsets along the true surface normal --
    so the band has nothing to shade and must not be invented. Guarding the fix
    rather than the workaround is the point of the inversion.
    """

    preview = build_preview_geometry(config, PreviewOptionsV1(lod=lod))
    by_role = {surface.role: surface for surface in preview.surfaces}

    assert "wall.throat_band" not in by_role
    assert _vertex_versus_face_deg(by_role["horn.outer"]) < 8.0


def test_an_enclosure_horn_gets_no_throat_band_at_inspection():
    """It has no outer shell at all. The family contract checks fine, and the
    orientation matrix every enclosure at every level of detail."""

    preview = build_preview_geometry(ROSSE_ENCLOSURE, PreviewOptionsV1(lod="inspection"))
    assert "wall.throat_band" not in {
        surface.role for surface in preview.surfaces
    }


@pytest.mark.parametrize("lod", ["coarse", "fine"])
def test_preview_rear_plate_sits_on_the_mesh_rear_plane(lod):
    """The previewed rear face must be where the built part's rear face is.

    Regression for a bug shipped and caught in review on 2026-08-09. The rear
    cap used to be derived from the outer throat ring, which only landed on the
    rear plane because row 0 was clamped there. Once row 0 moved onto the offset
    surface the previewed rear face jumped ~4.4 mm forward and the whole rear
    return vanished -- and no test noticed, because none asserted the plane.

    The mesh rule is ``mean(inner throat z) - wall`` (see
    ``builders/point_grid_freestanding.py``), and it is the only rule.
    """

    config = OSSE_FREESTANDING
    geometry = resolve_geometry(config).geometry
    expected = float(
        np.mean(geometry.inner_points[:, 0, 2]) - geometry.wall_thickness_mm
    )

    preview = build_preview_geometry(config, PreviewOptionsV1(lod=lod))
    by_role = {surface.role: surface for surface in preview.surfaces}

    cap = np.asarray(by_role["wall.rear_cap"].positions, dtype=np.float64)
    assert np.allclose(cap[:, 2], expected, atol=1.0e-9)

    # And the shell reaches it: the rear return spans from the plate up to the
    # outer throat ring, leaving no gap for the eye to fall through.
    band = np.asarray(by_role["wall.rear_return"].positions, dtype=np.float64)
    assert np.isclose(band[:, 2].min(), expected, atol=1.0e-9)
    outer_throat_z = float(band[:, 2].max())
    assert outer_throat_z > expected + 1.0


# a0 and the ATH-built cap height of ATH's own 250906asro* references. Those
# configs carry no Source.* items, so the caps are ATH's automatic ones, and the
# cap heights are read off the SD1D1001 driving group of the meshes ATH wrote.
ATH_AUTO_CAP_CASES = [
    ("15.5", 1.7280),
    ("15.5 - 7*cos(2*p)^5 - 16*sin(p)^12", 1.3230),
    ("15.5*(abs(cos(p)/1)^10 + abs(sin(p)/0.8)^4)^(-1/3)", 1.7840),
    ("15.5*(abs(cos(p)/2)^3 + abs(sin(p)/0.7)^4)^(-1/7)", 1.8120),
]


@pytest.mark.parametrize(("a0", "ath_cap_height_mm"), ATH_AUTO_CAP_CASES)
def test_auto_source_cap_matches_aths_average_throat_opening_angle(
    a0: str, ath_cap_height_mm: float
):
    """ATH's automatic cap radius follows the MEAN of a0 over the azimuth.

    Taking a0 at p=0 instead leaves the cap 0.38 mm too flat on the second case
    and 0.53 mm too domed on the fourth -- 25-30% of the cap height on the very
    designs that vary a0 around the throat. ATH's 4-decimal mesh export is the
    precision floor here, not the agreement.
    """

    config = copy.deepcopy(OSSE_FREESTANDING)
    config["profile"]["r0_mm"] = 12.7
    config["profile"]["a0_deg"] = a0
    metadata = build_preview_geometry(config).metadata

    assert metadata["source_cap_height_mm"] == pytest.approx(
        ath_cap_height_mm, abs=5.0e-4
    )


def test_freeform_auto_source_cap_averages_the_two_throat_angles():
    """FREEFORM has no ATH counterpart, so it averages its own H and V angles.

    Reading H alone aimed the automatic cap at one axis of a throat that opens
    at two different angles.
    """

    config = copy.deepcopy(FREEFORM_FREESTANDING)
    # Kept inside the 5-degree H/V spread the builder already warns about, so
    # the test exercises the averaging and not the warning path.
    config["profile"]["profileH"]["throatAngleDeg"] = 13.0
    config["profile"]["profileV"]["throatAngleDeg"] = 17.0
    averaged = build_preview_geometry(config).metadata["source_cap_radius_mm"]

    both_at_15 = copy.deepcopy(config)
    both_at_15["profile"]["profileH"]["throatAngleDeg"] = 15.0
    both_at_15["profile"]["profileV"]["throatAngleDeg"] = 15.0
    expected = build_preview_geometry(both_at_15).metadata["source_cap_radius_mm"]

    assert averaged == pytest.approx(expected, rel=1.0e-9)
    # The sphere through a 12.7 mm throat that leaves it at 15 degrees.
    assert averaged == pytest.approx(12.7 / math.sin(math.radians(15.0)), rel=1.0e-9)
