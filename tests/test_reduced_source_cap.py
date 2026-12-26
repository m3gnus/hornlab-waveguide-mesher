"""The domed source cap of a half or quarter model lies on the source sphere."""

import meshio
import numpy as np
import pytest

from hornlab_mesher.config_builder import build_from_config
from hornlab_mesher.tags import PhysicalGroup

R0 = 12.7
SPHERE_RADIUS = 3.75 * R0


def _cap_distance_to_sphere(path, sign):
    mesh = meshio.read(path)
    triangles = mesh.cells_dict["triangle"]
    tags = mesh.cell_data_dict["gmsh:physical"]["triangle"]
    points = mesh.points[np.unique(triangles[tags == int(PhysicalGroup.PRIMARY_SOURCE)])]
    if np.ptp(mesh.points, axis=0).max() < 1.0:
        points = points * 1000.0
    radii = np.hypot(points[:, 0], points[:, 1])
    rim_z = points[radii > R0 - 0.01, 2].mean()
    centre_z = rim_z - sign * np.sqrt(SPHERE_RADIUS**2 - R0**2)
    assert (radii < 0.9 * R0).any()
    return np.abs(np.linalg.norm(points - [0, 0, centre_z], axis=1) - SPHERE_RADIUS).max()


@pytest.mark.parametrize("quadrants", ["1234", "12", "14", "1"])
@pytest.mark.parametrize("mode,curv", [("bare", 1), ("bare", -1), ("freestanding", 1)])
def test_a_reduced_cap_follows_the_sphere_like_the_full_one(mode, curv, quadrants, tmp_path):
    config = {
        "formula": "OSSE", "mode": mode,
        "profile": {"L": 60, "r0": R0, "a0": 15.5, "a": 45, "k": 1, "s": 0},
        "source": {"source_shape": 1, "source_radius_mm": SPHERE_RADIUS, "source_curv": curv},
        "mesh": {"quadrants": quadrants, "angular_segments": 32, "length_segments": 8,
                 "throat_res_mm": 3, "mouth_res_mm": 15, "wall_thickness_mm": 5,
                 "allow_large_mesh": True},
    }
    path = tmp_path / "horn.msh"
    build_from_config(config, path)
    # The full model's cap is within 0.05 mm; without points inside it a half
    # model's cap sagged by 0.58 mm and a quarter model's by 0.28 mm.
    assert _cap_distance_to_sphere(path, curv) < 0.1
