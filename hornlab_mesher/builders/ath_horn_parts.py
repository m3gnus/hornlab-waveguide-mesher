"""The faces ATH gives a two-profile horn.

Every ring has eight sides, from an axis to a corner. Between two rings of a
part a side is one flat face. The adapter turns the round throat into the
rectangle, so its rings are curves through their points.
"""

from __future__ import annotations

import numpy as np

from ..ath_horn_parts import HornParts, sector_columns
from .point_grid_surfaces import _SharedSurfaceBuilder


def build_surfaces(
    points: np.ndarray, horn: HornParts, *, aperture: bool = False,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """The wall, the flat source at the throat and, when asked, the mouth. They share their edges."""

    builder = _SharedSurfaceBuilder()
    builder.add_grid("inner", points)
    sides = sector_columns(horn)
    last = points.shape[1] - 1

    def ring(row: int) -> list[int]:
        curves = []
        for side in sides:
            if row >= horn.adapter.segments or len(side) == 2:  # the rectangle
                curves.append(builder.line(("inner", side[0], row), ("inner", side[-1], row)))
                continue
            tags = [builder.point("inner", column, row) for column in side]
            curve = int(builder.gmsh.model.occ.addSpline(tags))
            builder.curve_ends[curve] = (tags[0], tags[-1])
            curves.append(curve)
        return curves

    rings = [ring(row) for row in range(last + 1)]
    wall = []
    for row in range(last):
        for number, side in enumerate(sides):
            first = builder.line(("inner", side[0], row), ("inner", side[0], row + 1))
            second = builder.line(("inner", side[-1], row), ("inner", side[-1], row + 1))
            wall.append(builder.surface([rings[row][number], second, -rings[row + 1][number], -first]))
    source = [builder.surface(rings[0])]
    mouth = [builder.surface(rings[-1])] if aperture else []
    builder.gmsh.model.occ.synchronize()
    return wall, source, mouth
