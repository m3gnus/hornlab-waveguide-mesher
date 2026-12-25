"""Say why a free-standing wall runs into its own horn, once the mesh shows it does.

Runs only after a build was refused, on the sampled wall, so it changes no mesh.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from .errors import UserRefusal

logger = logging.getLogger(__name__)


def _facets(grid: np.ndarray, closed: bool) -> np.ndarray:
    profiles, stations = grid.shape[:2]
    index = np.arange(profiles * stations).reshape(profiles, stations)
    if closed:
        index = np.concatenate([index, index[:1]])
    a, b, c, d = index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]
    corners = np.concatenate([np.stack([a, b, c], axis=-1), np.stack([a, c, d], axis=-1)])
    return grid.reshape(-1, 3)[corners.reshape(-1, 3)]


def _wall_crosses(geometry: Any, stations: int | None = None) -> bool:
    """Whether the sampled outer wall passes through the bore, up to a station."""
    from .shell_facets import CrossingIndex

    inner = np.asarray(geometry.inner_points, dtype=float)[:, :stations]
    outer = np.asarray(geometry.outer_points, dtype=float)[:, :stations]
    return bool(CrossingIndex(_facets(outer, geometry.closed)).hits(_facets(inner, geometry.closed)))


def explain_wall_crossing(
    exc: Exception, resolved: Any, resolve_with_wall: Callable[[float], Any],
) -> Exception | None:
    """A better error for a CAD wall crossing, or None to keep the present one."""
    from .mesher import MesherError, WallCrossingError

    crossing = exc if isinstance(exc, WallCrossingError) else exc.__cause__
    if not isinstance(crossing, WallCrossingError):
        return None
    geometry = resolved.geometry
    try:
        if not _wall_crosses(geometry):
            return None  # too slight for the sampled wall to show
        depth = np.asarray(geometry.inner_points, dtype=float)[:, :, 2]
        front = int(depth.argmax(axis=1).min())
        if resolved.formula == "R-OSSE" and 0 < front < depth.shape[1] - 1 and not _wall_crosses(geometry, front + 1):
            return UserRefusal(
                "Mounting",
                "The outer wall runs into the horn near the mouth, where the horn folds back on itself.",
                "Choose Bare shell in Mounting to solve it without a wall. "
                "Lowering Truncation limit removes the fold, but changes the horn and its sound.",
                diagnostic=str(exc),
            )
        if _wall_crosses(resolve_with_wall(0.5 * geometry.wall_thickness_mm).geometry):
            return MesherError(str(exc).replace(crossing.thinner_wall_advice, ""))
    except Exception as failure:  # noqa: BLE001 - the original refusal stands
        logger.warning("[hornlab-mesher] the wall crossing could not be explained: %s: %s",
                       type(failure).__name__, failure)
    return None
