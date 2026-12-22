"""Measure the shape in a written mesh or STEP file, and compare two measurements.

Compatibility tests freeze exact bytes on one platform. Gmsh and OpenCASCADE
do not write the same bytes on every platform or in every version, so elsewhere
those tests compare these measurements with a tolerance instead. This module
describes files that were already written; no build depends on it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from hornlab_mesher.gmsh_session import operation_model
from hornlab_mesher.mesh_validation import _triangle_area2

#: Largest accepted difference, as a fraction of the model's size (lengths) or
#: of its whole surface (areas). A mesh samples curved walls, so a different
#: triangulation moves its measurements; a STEP file holds the surfaces.
MESH_TOLERANCE = 2e-4
STEP_TOLERANCE = 1e-6


def _patch(area: float, centre: Any, spread: Any) -> dict[str, Any]:
    return {
        "area": float(area),
        "centre": [float(value) for value in centre],
        "spread": [float(value) for value in spread],
    }


def mesh_shape(path: str | Path) -> dict[str, Any]:
    """Bounds, and per physical tag the area, its centre and its spread."""
    import meshio

    mesh = meshio.read(path, file_format="gmsh")
    points = np.asarray(mesh.points, dtype=float)
    triangles = mesh.cells_dict["triangle"]
    tags = mesh.get_cell_data("gmsh:physical", "triangle")
    areas = _triangle_area2(points, triangles) / 2
    centres = points[triangles].mean(axis=1)
    patches = {}
    for tag in np.unique(tags):
        area, at = areas[tags == tag], centres[tags == tag]
        centre = np.average(at, axis=0, weights=area)
        spread = np.sqrt(np.average((at - centre) ** 2, axis=0, weights=area))
        patches[str(int(tag))] = _patch(area.sum(), centre, spread)
    used = points[np.unique(triangles)]
    return {"bounds": [used.min(axis=0).tolist(), used.max(axis=0).tolist()], "patches": patches}


def step_shape(path: str | Path) -> dict[str, Any]:
    """Bounds, and for each face the area, its centre and its spread."""
    import gmsh

    initialized_here = not gmsh.isInitialized()
    if initialized_here:
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
    try:
        with operation_model(gmsh, initialized_here=initialized_here, name="shape-summary"):
            occ = gmsh.model.occ
            occ.importShapes(str(path))
            occ.synchronize()
            patches = []
            for dim, tag in occ.getEntities(2):
                area = occ.getMass(dim, tag)
                inertia = np.asarray(occ.getMatrixOfInertia(dim, tag)).reshape(3, 3)
                # The moments about each axis give the mean square distance
                # from the centre along x, y and z.
                moment = np.diag(inertia)
                square = (moment.sum() / 2 - moment) / area
                patches.append(_patch(
                    area, occ.getCenterOfMass(dim, tag), np.sqrt(np.maximum(square, 0.0))
                ))
            corners = np.asarray([
                gmsh.model.getValue(0, tag, []) for _, tag in occ.getEntities(0)
            ])
            return {
                "bounds": [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()],
                "patches": patches,
            }
    finally:
        if initialized_here:
            gmsh.finalize()


def _match_faces(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> list[tuple]:
    """Pair faces by size and position: writers do not agree on their order."""
    from scipy.optimize import linear_sum_assignment

    def rows(patches):
        return np.asarray([
            [math.sqrt(patch["area"]), *patch["centre"], *patch["spread"]] for patch in patches
        ])

    cost = np.linalg.norm(rows(expected)[:, None] - rows(actual)[None], axis=2)
    return [(f"face {i}", expected[i], actual[j]) for i, j in zip(*linear_sum_assignment(cost))]


def shape_differences(expected: dict[str, Any], actual: dict[str, Any], tolerance: float) -> list[str]:
    """Say where two measurements differ by more than the tolerance."""
    before, after = expected["patches"], actual["patches"]
    if isinstance(before, list):
        if len(before) != len(after):
            return [f"{len(before)} faces became {len(after)}"]
        pairs = _match_faces(before, after)
    else:
        if before.keys() != after.keys():
            return [f"tags {sorted(before)} became {sorted(after)}"]
        pairs = [(f"tag {tag}", before[tag], after[tag]) for tag in before]
    low, high = np.asarray(expected["bounds"])
    size = float(np.linalg.norm(high - low))
    surface = sum(old["area"] for _, old, _ in pairs)
    found = []

    def check(label: str, old: Any, new: Any, scale: float) -> None:
        difference = float(np.abs(np.asarray(old) - np.asarray(new)).max()) / scale
        if not difference <= tolerance:
            found.append(f"{label} differs by {difference:.2e} (allowed {tolerance:.0e})")

    check("bounds", expected["bounds"], actual["bounds"], size)
    for name, old, new in pairs:
        check(f"{name} area", old["area"], new["area"], surface)
        check(f"{name} centre", old["centre"], new["centre"], size)
        check(f"{name} spread", old["spread"], new["spread"], size)
    return found
