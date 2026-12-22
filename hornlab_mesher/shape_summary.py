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
from hornlab_mesher.mesh_validation import _edge_direction_stats, _signed_volume

# Limits are fractions of the model's size, or of that size squared or cubed for
# areas and volumes.
#: Outlines and the edges of patches do not depend on how a wall is divided:
#: Gmsh 4.15.2 and 5.0.0, and macOS arm64 and Linux x86-64, agree within 5e-12.
EDGE_TOLERANCE = 1e-8
#: Inside a curved patch another triangulation cuts the wall differently. The
#: same comparisons reach 3.2e-4. So a few wall nodes up to some millimetres
#: off, or all of them by 0.1 mm, can pass here; the frozen bytes catch that on
#: their own platform, and the STEP file catches a change to the design.
MESH_TOLERANCE = 1e-3
#: A STEP file holds the surfaces: 1.5e-6 on small blend corners, else 1e-7.
STEP_TOLERANCE = 1e-5

#: Import settings a caller's open Gmsh session may have changed.
_IMPORT_OPTIONS = {
    "Geometry.OCCTargetUnit": "MM",
    "Geometry.OCCScaling": 1.0,
    "Geometry.OCCFixDegenerated": 0.0,
    "Geometry.OCCFixSmallEdges": 0.0,
    "Geometry.OCCFixSmallFaces": 0.0,
    "Geometry.OCCSewFaces": 0.0,
    "Geometry.OCCMakeSolids": 0.0,
}

_UPPER = np.triu_indices(3)


def _patch(area: float, centre: Any, covariance: np.ndarray, **extra: Any) -> dict[str, Any]:
    """``spread`` is the covariance of the surface about its centre: xx, xy, xz, yy, yz, zz."""
    return {
        "area": float(area),
        "centre": np.asarray(centre, dtype=float).tolist(),
        "spread": covariance[_UPPER].tolist(),
        **extra,
    }


def mesh_shape(path: str | Path) -> dict[str, Any]:
    """Measure a surface mesh as a whole and for each physical tag.

    ``facing`` is the sum of area times normal, so it changes with a
    triangle's winding. ``joins`` counts edges no valid surface has.
    """
    import meshio

    mesh = meshio.read(path, file_format="gmsh")
    points = np.asarray(mesh.points, dtype=float)
    triangles = mesh.cells_dict["triangle"]
    tags = mesh.get_cell_data("gmsh:physical", "triangle")
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2
    areas = np.linalg.norm(normals, axis=1)
    patches = {}
    for tag in np.unique(tags):
        chosen = tags == tag
        area = areas[chosen]
        centre = np.average(corners[chosen].mean(axis=1), axis=0, weights=area)
        # Exact over each flat triangle, so dividing one changes nothing.
        offset = corners[chosen] - centre
        total = offset.sum(axis=1)
        covariance = (
            np.einsum("t,tci,tcj->ij", area, offset, offset)
            + np.einsum("t,ti,tj->ij", area, total, total)
        ) / (12 * area.sum())
        patches[str(int(tag))] = _patch(
            area.sum(), centre, covariance, facing=normals[chosen].sum(axis=0).tolist()
        )
    edges, uses = np.unique(
        np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
        axis=0, return_counts=True,
    )
    rim = points[edges[uses == 1]]
    stats = _edge_direction_stats(triangles)
    used = points[np.unique(triangles)]
    return {
        "bounds": [used.min(axis=0).tolist(), used.max(axis=0).tolist()],
        "volume": _signed_volume(points, triangles),
        "rim": float(np.linalg.norm(rim[:, 1] - rim[:, 0], axis=1).sum()),
        "joins": [stats["nonmanifold_edges"], stats["inconsistent_edges"]],
        "patches": patches,
    }


def step_shape(path: str | Path) -> dict[str, Any]:
    """Measure a STEP file as a whole and for each face, in millimetres.

    ``bounds`` are those of the vertices. ``entities`` counts the points,
    curves, faces and solids, including any the file leaves loose. Which way a
    face points is not measured; ``facing`` covers that for the mesh.
    """
    import gmsh

    initialized_here = not gmsh.isInitialized()
    if initialized_here:
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
    option = gmsh.option
    access = {
        name: (option.getString, option.setString) if isinstance(value, str)
        else (option.getNumber, option.setNumber)
        for name, value in _IMPORT_OPTIONS.items()
    }
    previous = {name: read(name) for name, (read, _) in access.items()}
    try:
        for name, value in _IMPORT_OPTIONS.items():
            access[name][1](name, value)
        with operation_model(gmsh, initialized_here=initialized_here, name="shape-summary"):
            occ = gmsh.model.occ
            occ.importShapes(str(path), highestDimOnly=False)
            occ.synchronize()
            patches = []
            for dim, tag in occ.getEntities(2):
                area = occ.getMass(dim, tag)
                inertia = np.asarray(occ.getMatrixOfInertia(dim, tag)).reshape(3, 3)
                covariance = (np.eye(3) * np.trace(inertia) / 2 - inertia) / area
                patches.append(_patch(area, occ.getCenterOfMass(dim, tag), covariance))
            corners = np.asarray([
                gmsh.model.getValue(0, tag, []) for _, tag in occ.getEntities(0)
            ])
            return {
                "bounds": [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()],
                "volume": sum(occ.getMass(3, tag) for _, tag in occ.getEntities(3)),
                "entities": [len(occ.getEntities(dim)) for dim in range(4)],
                "patches": patches,
            }
    finally:
        for name, value in previous.items():
            access[name][1](name, value)
        if initialized_here:
            gmsh.finalize()


def _match_faces(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> list[tuple]:
    """Pair faces by size and position: writers do not agree on their order."""
    from scipy.optimize import linear_sum_assignment

    def rows(patches):
        return np.asarray([
            [math.sqrt(patch["area"]), *patch["centre"]] for patch in patches
        ])

    cost = np.linalg.norm(rows(expected)[:, None] - rows(actual)[None], axis=2)
    return [(f"face {i}", expected[i], actual[j]) for i, j in zip(*linear_sum_assignment(cost))]


def shape_differences(expected: dict[str, Any], actual: dict[str, Any], tolerance: float) -> list[str]:
    """Say where two measurements differ by more than ``tolerance``.

    That limit is for what lies inside a patch. ``bounds``, ``rim`` and
    ``facing`` depend only on edges and use :data:`EDGE_TOLERANCE`.
    """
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
    found = []

    def check(label: str, old: Any, new: Any, power: int, allowed: float = tolerance) -> None:
        difference = float(np.abs(np.asarray(old) - np.asarray(new)).max()) / size**power
        if not difference <= allowed:
            found.append(f"{label} differs by {difference:.2e} (allowed {allowed:.0e})")

    for name in ("joins", "entities"):
        if expected.get(name) != actual.get(name):
            found.append(f"{name} {expected.get(name)} became {actual.get(name)}")
    check("bounds", expected["bounds"], actual["bounds"], 1, EDGE_TOLERANCE)
    check("volume", expected["volume"], actual["volume"], 3)
    if "rim" in expected:
        check("rim", expected["rim"], actual["rim"], 1, EDGE_TOLERANCE)
    for name, old, new in pairs:
        check(f"{name} area", old["area"], new["area"], 2)
        check(f"{name} centre", old["centre"], new["centre"], 1)
        check(f"{name} spread", old["spread"], new["spread"], 2)
        if "facing" in old:
            check(f"{name} facing", old["facing"], new["facing"], 2, EDGE_TOLERANCE)
    return found
