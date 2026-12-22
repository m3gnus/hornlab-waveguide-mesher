from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hornlab_mesher import MesherError
from hornlab_mesher.cad import write_step
from hornlab_mesher.geometry import HornEnclosure, PointGridHornGeometry


def _inner_grid(
    *,
    n_phi: int = 40,
    n_length: int = 14,
    length: float = 140.0,
    r0: float = 12.7,
    r1: float = 100.0,
) -> np.ndarray:
    points = np.empty((n_phi, n_length + 1, 3), dtype=np.float64)
    for i in range(n_phi):
        phi = math.tau * i / n_phi
        for j in range(n_length + 1):
            t = j / n_length
            radius = r0 + (r1 - r0) * t
            points[i, j] = (
                radius * math.cos(phi),
                radius * math.sin(phi),
                length * t,
            )
    return points


def _outer_grid(inner_points: np.ndarray, *, wall_thickness: float = 6.0) -> np.ndarray:
    outer = np.array(inner_points, dtype=np.float64, copy=True)
    radial = np.linalg.norm(outer[:, :, :2], axis=2)
    scale = (radial + float(wall_thickness)) / np.maximum(radial, 1.0e-12)
    outer[:, :, 0] *= scale
    outer[:, :, 1] *= scale
    return outer


def _freestanding(**overrides) -> PointGridHornGeometry:
    inner = _inner_grid()
    return PointGridHornGeometry(
        inner_points=inner,
        outer_points=_outer_grid(inner),
        wall_thickness_mm=6.0,
        **overrides,
    )


@pytest.fixture(scope="module")
def freestanding_step(tmp_path_factory):
    """One default open export, shared by the tests that only read it."""

    return write_step(
        _freestanding(), tmp_path_factory.mktemp("freestanding") / "horn.step"
    )


def _reimported_solids(path: Path) -> list[tuple[int, float]]:
    """Re-read a written STEP and return its (tag, volume) solids."""

    import gmsh

    initialized_here = False
    try:
        if not gmsh.isInitialized():
            gmsh.initialize(interruptible=False)
            initialized_here = True
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.clear()
        gmsh.model.add("reimport")
        gmsh.model.occ.importShapes(str(path), highestDimOnly=False)
        gmsh.model.occ.synchronize()
        return [
            (int(tag), float(gmsh.model.occ.getMass(3, int(tag))))
            for dim, tag in gmsh.model.getEntities(3)
        ]
    finally:
        if initialized_here and gmsh.isInitialized():
            gmsh.finalize()


def _points_inside(path: Path, probes: list[tuple[float, float, float]]) -> list[bool]:
    """Which probe points fall inside the STEP's solid?"""

    import gmsh

    initialized_here = False
    try:
        if not gmsh.isInitialized():
            gmsh.initialize(interruptible=False)
            initialized_here = True
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.clear()
        gmsh.model.add("probe")
        gmsh.model.occ.importShapes(str(path), highestDimOnly=False)
        gmsh.model.occ.synchronize()
        volumes = [int(tag) for _, tag in gmsh.model.getEntities(3)]
        assert volumes, "STEP contains no solid to probe"
        return [
            any(
                bool(gmsh.model.isInside(3, tag, list(probe)))
                for tag in volumes
            )
            for probe in probes
        ]
    finally:
        if initialized_here and gmsh.isInitialized():
            gmsh.finalize()


def test_freestanding_exports_a_closed_solid_in_millimetres(freestanding_step):
    path, info = freestanding_step

    assert info.body == "solid"
    assert info.units == "mm"
    assert info.volume_mm3 is not None and info.volume_mm3 > 0.0
    text = path.read_text(encoding="utf-8", errors="replace")
    assert "MANIFOLD_SOLID_BREP" in text
    assert "SI_UNIT(.MILLI.,.METRE.)" in text
    # Smooth patches, not a tessellation and not degree-1 ruled strips.
    assert "B_SPLINE_SURFACE" in text


def test_step_reimports_as_exactly_one_solid(freestanding_step):
    path, info = freestanding_step

    solids = _reimported_solids(path)
    assert len(solids) == 1
    _, volume = solids[0]
    assert volume == pytest.approx(info.volume_mm3, rel=1.0e-9)


def test_step_carries_no_loose_surfaces_beside_the_solid(freestanding_step):
    """Sewing leaves the source faces behind; they must not reach the file.

    A Fusion import of an unpruned model shows the solid with every face that
    built it stacked on top as separate surface bodies.
    """

    path, _ = freestanding_step

    text = path.read_text(encoding="utf-8", errors="replace")
    assert "SHELL_BASED_SURFACE_MODEL" not in text
    assert text.count("MANIFOLD_SOLID_BREP") == 1


def test_throat_is_an_open_bore_not_a_plug(tmp_path, freestanding_step):
    """The driver membrane is not material; the exported bore runs through.

    The sewn acoustic boundary encloses the wall *and* a plug of material
    between the rear face and the source cap. Exporting that as-is hands CAD a
    horn with a blocked throat.
    """

    inner = _inner_grid()
    rear_z = float(np.mean(inner[:, 0, 2])) - 6.0
    on_axis_behind_throat = (0.0, 0.0, 0.5 * rear_z)

    opened, _ = freestanding_step
    plugged, _ = write_step(
        _freestanding(), tmp_path / "plugged.step", open_throat=False
    )

    assert _points_inside(opened, [on_axis_behind_throat]) == [False]
    assert _points_inside(plugged, [on_axis_behind_throat]) == [True]


def test_open_bore_keeps_the_surrounding_wall(freestanding_step):
    """Opening the throat must remove the plug and nothing else."""

    path, _ = freestanding_step

    inside = _points_inside(
        path,
        [
            (0.0, 0.0, -3.0),  # bore axis behind the throat: open
            (15.7, 0.0, -3.0),  # wall material beside it: solid
            (0.0, 0.0, 70.0),  # bore at mid-horn: open
            (58.0, 0.0, 70.0),  # wall at mid-horn: solid
        ],
    )
    assert inside == [False, True, False, True]


def test_solid_is_independent_of_the_acoustic_source_cap_shape(tmp_path):
    """A flat disc and a domed cap model the same driver and the same part.

    The cut follows the cap's own face, so whichever membrane the solve used
    leaves the same material behind.
    """

    flat, flat_info = write_step(
        _freestanding(source_shape=0), tmp_path / "flat.step"
    )
    domed, domed_info = write_step(
        _freestanding(source_shape=1, source_curv=1), tmp_path / "domed.step"
    )

    assert flat_info.volume_mm3 == pytest.approx(domed_info.volume_mm3, rel=1.0e-9)
    assert flat_info.n_faces == domed_info.n_faces


def test_enclosure_exports_a_solid_with_the_horn_bored_into_it(tmp_path):
    geometry = PointGridHornGeometry(
        inner_points=_inner_grid(),
        enclosure=HornEnclosure(depth_mm=200.0, edge_mm=18.0),
    )

    path, info = write_step(geometry, tmp_path / "enclosure.step")

    assert info.body == "solid"
    assert info.volume_mm3 is not None and info.volume_mm3 > 0.0
    assert len(_reimported_solids(path)) == 1
    # The bore is open through the front; the box body around it is material.
    assert _points_inside(path, [(0.0, 0.0, 70.0), (120.0, 0.0, 70.0)]) == [
        False,
        True,
    ]


def test_bare_horn_exports_a_surface_without_the_driver_membrane(tmp_path):
    """No wall thickness means no material, so there is no solid to make."""

    path, info = write_step(
        PointGridHornGeometry(inner_points=_inner_grid()), tmp_path / "bare.step"
    )

    assert info.body == "surface"
    assert info.volume_mm3 is None
    assert info.n_faces == 1
    text = path.read_text(encoding="utf-8", errors="replace")
    assert "MANIFOLD_SOLID_BREP" not in text
    assert "ADVANCED_FACE" in text
    # A rounded membrane domes millimetres past the throat plane; the exported
    # bore stops there, give or take the wall patch's own spline overshoot.
    assert info.bounding_box_mm[0][2] == pytest.approx(0.0, abs=0.1)


def test_symmetry_reduced_geometry_is_refused_with_the_fix(tmp_path):
    inner = _inner_grid(n_phi=11)
    geometry = PointGridHornGeometry(
        inner_points=inner,
        outer_points=_outer_grid(inner),
        wall_thickness_mm=6.0,
        closed=False,
        symmetry_planes=("x", "y"),
    )

    with pytest.raises(MesherError, match="quadrants=1234"):
        write_step(geometry, tmp_path / "quarter.step")


def test_vertical_offset_places_the_exported_part(tmp_path):
    """Mesh.VerticalOffset positions the mesh; CAD has to agree with it."""

    _, centred = write_step(_freestanding(), tmp_path / "centred.step")
    _, offset = write_step(
        _freestanding(vertical_offset_mm=30.0), tmp_path / "offset.step"
    )

    assert offset.bounding_box_mm[0][1] == pytest.approx(
        centred.bounding_box_mm[0][1] + 30.0, abs=1.0e-6
    )
    assert offset.bounding_box_mm[0][0] == pytest.approx(
        centred.bounding_box_mm[0][0], abs=1.0e-6
    )
    assert offset.volume_mm3 == pytest.approx(centred.volume_mm3, rel=1.0e-9)


def test_the_link_frame_puts_the_throat_at_the_origin(tmp_path):
    """``link_frame=True`` writes the WGLink bundle's frame.

    ``write_wglink`` moves a throat that is not at z = 0 (an ATH slot puts it
    at z = Slot length) to the link origin and drops Mesh.VerticalOffset; the
    STEP of the same geometry has to land on the same spot, or a part exported
    with File -> STEP and the body Fusion lofts would differ. The default
    keeps the mesh's own placement (ATH parity).
    """

    centred = _freestanding()
    lift = np.asarray([0.0, 0.0, 7.0])
    raised = PointGridHornGeometry(
        inner_points=centred.inner_points + lift,
        outer_points=centred.outer_points + lift,
        wall_thickness_mm=6.0,
        vertical_offset_mm=30.0,
    )
    _, reference = write_step(centred, tmp_path / "centred.step")
    _, moved = write_step(raised, tmp_path / "raised.step", link_frame=True)
    _, placed = write_step(raised, tmp_path / "placed.step")

    assert np.asarray(moved.bounding_box_mm) == pytest.approx(
        np.asarray(reference.bounding_box_mm), abs=1.0e-6
    )
    assert moved.volume_mm3 == pytest.approx(reference.volume_mm3, rel=1.0e-9)
    shift = np.asarray([0.0, 30.0, 7.0])
    assert np.asarray(placed.bounding_box_mm) == pytest.approx(
        np.asarray(reference.bounding_box_mm) + shift, abs=1.0e-6
    )


def test_export_keeps_an_enclosure_fillet_the_mesh_would_suppress(tmp_path):
    """CAD gets the geometry as designed, not the acoustic level of detail.

    ``mesher._acoustic_geometry`` squares off a fillet smaller than the mesh can
    resolve. That is right for a solve and wrong for a part, so the CAD path
    never runs it -- a 2 mm fillet still rounds the box here.
    """

    inner = _inner_grid()
    _, filleted = write_step(
        PointGridHornGeometry(
            inner_points=inner,
            enclosure=HornEnclosure(depth_mm=200.0, edge_mm=2.0, edge_type=1),
        ),
        tmp_path / "filleted.step",
    )
    _, sharp = write_step(
        PointGridHornGeometry(
            inner_points=inner,
            enclosure=HornEnclosure(depth_mm=200.0, edge_mm=0.0, edge_type=1),
        ),
        tmp_path / "sharp.step",
    )

    # Rounding the box edges takes material off the corners.
    assert filleted.volume_mm3 is not None and sharp.volume_mm3 is not None
    assert filleted.volume_mm3 < sharp.volume_mm3


def _osse_config(**mesh_overrides) -> dict:
    return {
        "formula": "OSSE",
        "mode": "freestanding",
        "profile": {
            "L_mm": 120.0,
            "r0_mm": 12.7,
            "a_deg": 60.0,
            "a0_deg": 15.5,
            "k": 1.0,
            "n": 4.0,
            "q": 0.995,
            "s": 0.0,
        },
        "mesh": {
            "angular_segments": 32,
            "length_segments": 16,
            "wall_thickness_mm": 6.0,
            "throat_res_mm": 8.0,
            "mouth_res_mm": 26.0,
            "rear_res_mm": 25.0,
            **mesh_overrides,
        },
    }


def test_config_export_builds_the_geometry_a_solve_would_use(tmp_path):
    """Going through the config must not re-derive the shape differently."""

    from hornlab_mesher.cad import write_step_from_config
    from hornlab_mesher.config_builder import resolve_geometry

    config = _osse_config()
    _, from_config = write_step_from_config(config, tmp_path / "config.step")
    _, direct = write_step(
        resolve_geometry(config).geometry, tmp_path / "direct.step"
    )

    assert from_config.body == "solid"
    assert from_config.volume_mm3 == pytest.approx(direct.volume_mm3, rel=1.0e-12)


def test_config_export_closes_a_symmetry_reduced_design(tmp_path):
    """A quarter-model solve still exports a whole part."""

    from hornlab_mesher.cad import write_step_from_config

    quarter = _osse_config(quadrants="1")
    full = _osse_config(quadrants="1234")

    _, from_quarter = write_step_from_config(quarter, tmp_path / "quarter.step")
    _, from_full = write_step_from_config(full, tmp_path / "full.step")

    assert from_quarter.body == "solid"
    assert from_quarter.volume_mm3 == pytest.approx(
        from_full.volume_mm3, rel=1.0e-9
    )


def test_output_path_must_name_a_step_file(tmp_path):
    with pytest.raises(MesherError, match=r"\.step or \.stp"):
        write_step(_freestanding(), tmp_path / "horn.iges")


def test_a_rejected_export_does_not_overwrite_the_target(tmp_path):
    """Staging means a failure leaves the previous good file in place."""

    target = tmp_path / "horn.step"
    write_step(_freestanding(), target)
    good = target.read_bytes()

    monkey = _freestanding()
    object.__setattr__(monkey, "inner_points", monkey.inner_points[:, :1, :])
    with pytest.raises(MesherError):
        write_step(monkey, target)

    assert target.read_bytes() == good
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".horn.step")]


def test_failed_export_leaves_no_temporary_file_behind(tmp_path, monkeypatch):
    """A write that fails half way removes its staging file and its own target."""

    import tempfile

    import gmsh

    during = []

    def failing_write(path):
        Path(path).write_text("ISO-10303-21;\n")
        during.extend(sorted(p.name for p in tmp_path.iterdir()))
        raise OSError("disk full")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(gmsh, "write", failing_write)
    with pytest.raises(MesherError, match="STEP export failed: disk full"):
        write_step(_freestanding())
    # Both files existed when the write failed: the automatic target and the
    # partly written staging file beside it.
    assert len(during) == 2
    assert all("hornlab-cad-" in name for name in during)
    assert list(tmp_path.iterdir()) == []


def test_enclosure_throat_does_not_bore_through_the_back(tmp_path):
    """The membrane must not become a tunnel out of the cabinet.

    Regression for the defect found 2026-08-08 opening a Tritonia-V export in
    Fusion: the source cap was swept backwards by the whole model extent and
    cut, drilling a 25.4 mm hole from the throat plane through the back face.
    An enclosure is a solid block with a blind horn pocket, so the material
    behind the throat has to survive.
    """

    geometry = PointGridHornGeometry(
        inner_points=_inner_grid(),
        enclosure=HornEnclosure(depth_mm=200.0, edge_mm=18.0),
    )

    path, info = write_step(geometry, tmp_path / "enclosure.step")

    assert info.body == "solid"
    # Nothing was cut away, so the export reports the membrane as still closed.
    assert info.throat_opened is False
    # Probe on the axis, behind the throat plane, comfortably inside the box.
    # The fixture's mouth is at z = 140 and the enclosure is 200 mm deep, so
    # the back face is at z = -60: probe to -50, not -60, because a point
    # exactly on a face is classified by tolerance rather than by geometry.
    lo, hi = info.bounding_box_mm
    assert lo[2] < -55.0, f"fixture moved; back face at {lo[2]}"
    assert _points_inside(path, [(0.0, 0.0, -20.0), (0.0, 0.0, -50.0)]) == [
        True,
        True,
    ]
    # And just beyond the back face there is nothing, which is what makes the
    # probes above meaningful rather than vacuous.
    assert _points_inside(path, [(0.0, 0.0, lo[2] - 5.0)]) == [False]


def test_freestanding_throat_still_opens(freestanding_step):
    """The enclosure fix must not close the bore where it genuinely opens."""

    path, info = freestanding_step

    assert info.throat_opened is True
    assert _points_inside(path, [(0.0, 0.0, -5.0)]) == [False]


def test_header_follows_the_iso_10303_21_order(freestanding_step):
    """file_description, then file_name, then file_schema.

    OpenCASCADE 7.7 started writing file_name first, so every gmsh from 4.12 on
    emits a header that strict readers reject -- CATIA takes the product
    structure and drops the shapes. Pin bumps must not reintroduce it.
    """

    path, _ = freestanding_step
    header = path.read_text().partition("HEADER;")[2].partition("ENDSEC;")[0]

    positions = [
        header.find(keyword)
        for keyword in ("FILE_DESCRIPTION", "FILE_NAME", "FILE_SCHEMA")
    ]
    assert all(position >= 0 for position in positions), header
    assert positions == sorted(positions), header


def test_header_normalisation_leaves_quoted_semicolons_alone():
    """A ``;`` inside a STEP string must not be read as a statement end."""

    from hornlab_mesher.cad import normalise_step_header

    text = (
        "ISO-10303-21;\nHEADER;\n"
        "FILE_NAME('a;b','2026-01-01T00:00:00',('it''s me;'),(''),'p','o','');\n"
        "FILE_DESCRIPTION(('d;d'),'2;1');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
        "ENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
    )

    out = normalise_step_header(text)

    header = out.partition("HEADER;")[2].partition("ENDSEC;")[0]
    assert header.index("FILE_DESCRIPTION") < header.index("FILE_NAME")
    assert header.index("FILE_NAME") < header.index("FILE_SCHEMA")
    # Both statements survived intact, semicolons and doubled quotes and all.
    assert "FILE_NAME('a;b'" in header
    assert "('it''s me;')" in header
    assert "FILE_DESCRIPTION(('d;d'),'2;1');" in header
    assert out.endswith("DATA;\nENDSEC;\nEND-ISO-10303-21;\n")


def test_header_normalisation_is_idempotent():
    from hornlab_mesher.cad import normalise_step_header

    text = (
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('d'),'2;1');\n"
        "FILE_NAME('n','2026-01-01T00:00:00',(''),(''),'p','o','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
        "ENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
    )

    once = normalise_step_header(text)
    assert normalise_step_header(once) == once


def test_export_inside_a_caller_session_gives_its_options_back(tmp_path):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 4)
        gmsh.option.setNumber("Geometry.Tolerance", 1e-6)
        write_step(_freestanding(), tmp_path / "horn.step")
        assert gmsh.option.getNumber("General.Verbosity") == 4
        assert gmsh.option.getNumber("Geometry.Tolerance") == 1e-6
    finally:
        gmsh.finalize()


def test_export_drops_pole_vertices_as_each_patch_is_built(tmp_path, monkeypatch):
    """Pole vertices do not pile up for the final prune.

    gmsh removes a vertex in time proportional to the vertices still bound, so
    leaving every patch's poles for the prune made fine-grid exports quadratic
    (47 s of a 96 s export at a 2 mm grid).
    """

    import contextlib

    import gmsh

    from hornlab_mesher import cad
    from hornlab_mesher.builders import _occ

    free_vertices = []
    build = cad._dispatch_builder

    def counting(geometry):
        built = build(geometry)
        gmsh.model.occ.synchronize()
        bound = {(int(d), int(t)) for d, t in gmsh.model.getBoundary(
            gmsh.model.getEntities(2), combined=False, oriented=False, recursive=True)}
        free_vertices.append(sum((0, int(t)) not in bound for _, t in gmsh.model.getEntities(0)))
        return built

    monkeypatch.setattr(cad, "_dispatch_builder", counting)
    write_step(_freestanding(), tmp_path / "dropped.step")
    assert _occ._DROP_POLES.get() is False
    monkeypatch.setattr(_occ, "drop_bspline_poles", contextlib.nullcontext)
    write_step(_freestanding(), tmp_path / "kept.step")
    dropped, kept = free_vertices
    # The poles (40 x 15 per wall here) go; a few construction vertices of
    # other helpers remain and are left to the prune.
    assert kept > 1000
    assert dropped < kept / 20
