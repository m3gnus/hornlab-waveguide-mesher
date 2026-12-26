"""The preview of a two-profile horn: its flat faces, as the mesh builds them."""

from __future__ import annotations

import numpy as np

from ..ath_horn_parts import FORMULA, HornParts, dimensions, display_grid
from .contract import PreviewGeometryV1, PreviewSurfaceV1, _orient_indices_to_normals


def build(params, options):
    horn = HornParts.from_payload(params["hornParts"])
    grid, deviation = display_grid(horn)
    offset = params["verticalOffset"]
    grid[..., 1] += offset
    if params["hornPartsMode"] == "infinite-baffle":
        grid[..., 2] -= grid[0, -1, 2]
    surfaces = []

    def add(role, positions, normals, shading):
        indices = np.arange(len(positions), dtype=np.uint32)
        indices = _orient_indices_to_normals(role, positions, indices, normals).indices
        flat = np.zeros(len(positions)) if options.include_curvature else None
        surfaces.append(PreviewSurfaceV1(role, positions, indices, normals, shading, "exact-planar", True, flat, flat))

    if options.include_inner:
        after = np.roll(grid, -1, axis=0)
        corners = [side.reshape(-1, 3) for side in (grid[:, :-1], after[:, :-1], after[:, 1:], grid[:, 1:])]
        triangles = np.concatenate([np.stack([corners[i] for i in half], axis=1) for half in ((0, 1, 2), (0, 2, 3))])
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        size = np.linalg.norm(normals, axis=1)
        triangles, normals = triangles[size > 1e-12], normals[size > 1e-12] / size[size > 1e-12, None]
        inward = np.sum(normals[:, :2] * (triangles.mean(axis=1)[:, :2] - (0.0, offset)), axis=1) > 0
        normals[inward] *= -1.0
        add("horn.inner", triangles.reshape(-1, 3), np.repeat(normals, 3, axis=0), "flat")
    if options.include_source_cap:
        ring = grid[:, 0]
        centre = np.broadcast_to([0.0, offset, ring[0, 2]], ring.shape)
        disc = np.stack([centre, ring, np.roll(ring, -1, axis=0)], axis=1).reshape(-1, 3)
        add("source_cap", disc, np.tile([0.0, 0.0, 1.0], (len(disc), 1)), "flat")
    fidelity = {
        "max_chord_error_mm_requested": options.max_chord_error_mm, "max_chord_error_mm_achieved": deviation,
        "max_chord_error_mm": deviation, "measurement_complete": True, "vertex_cap_limited": False,
        "method": "flat faces; the throat adapter is drawn through extra points",
    }
    return PreviewGeometryV1(surfaces, {
        "api_version": "hornlab.preview/1", "metadata_version": "hornlab.preview/1.4", "formula": FORMULA,
        "mode": params["hornPartsMode"], "units": "mm", "lod": options.lod, "coordinate_frame": "mesher-xyz",
        "construction_fingerprint": horn.fingerprint, "dimensions_status": "current",
        "dimensions_sampling": {"method": "exact-corner-points", "lod_independent": True},
        "dimensions_mm": dimensions(horn), "warnings": [],
        "fidelity": {surface.role: dict(fidelity) for surface in surfaces},
        "surface_metadata": {surface.role: dict(surface.metadata) for surface in surfaces}})
