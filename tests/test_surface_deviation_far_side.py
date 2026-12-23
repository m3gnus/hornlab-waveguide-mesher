"""The achieved deviation is measured to the near side of a ball or a rolled lip.

gmsh looks for the closest point inside a face's own parameter range only. At
the rim of a face that covers more than half a ball it returned the far side,
and a mesh 0.6 mm off its surface was reported as 200 mm off.
"""

import math

import numpy as np
import pytest

from hornlab_mesher import tessellation

gmsh = pytest.importorskip("gmsh")


@pytest.fixture
def model():
    gmsh.initialize(["mesher", "-nopopup"], False)
    gmsh.option.setNumber("General.Terminal", 0)
    yield gmsh.model
    gmsh.finalize()


def cut_ball(turn):
    """A ball of 100 mm radius with a flat above its equator."""

    occ = gmsh.model.occ
    cut, _ = occ.cut([(3, occ.addSphere(0, 0, 0, 100))], [(3, occ.addBox(-200, -200, 40, 400, 400, 200))])
    occ.rotate(cut, 0, 0, 0, 1, 0.3, 0, turn)
    return "Sphere", lambda points: np.abs(100 - np.linalg.norm(points, axis=1))


def rolled_lip(turn):
    """Three quarters of a tube of 12 mm radius, bent round a mouth of 100 mm."""

    occ = gmsh.model.occ
    arc = occ.addCircle(100, 0, 0, 12, angle1=0, angle2=1.5 * math.pi, zAxis=[0, -1, 0])
    occ.revolve([(1, arc)], 0, 0, 0, 0, 0, 1, 2 * math.pi)
    occ.rotate([(2, tag) for _dim, tag in occ.getEntities(2)], 0, 0, 0, 0, 0, 1, turn)

    def off(points):
        ring = np.hypot(points[:, 0], points[:, 1]) - 100
        return np.abs(12 - np.hypot(ring, points[:, 2]))

    return "Torus", off


def quarter_lips(turn):
    """The rolled lip in four unconnected quarters, whose touching nodes the mesher welds."""

    occ = gmsh.model.occ
    for quarter in range(4):
        arc = occ.addCircle(100, 0, 0, 12, angle1=0, angle2=1.5 * math.pi, zAxis=[0, -1, 0])
        occ.rotate([(1, arc)], 0, 0, 0, 0, 0, 1, turn + quarter * math.pi / 2)
        occ.revolve([(1, arc)], 0, 0, 0, 0, 0, 1, math.pi / 2)
    return "Torus", lambda points: np.abs(12 - np.hypot(np.hypot(points[:, 0], points[:, 1]) - 100, points[:, 2]))


@pytest.mark.parametrize("turn", [0.0, 0.7])
@pytest.mark.parametrize("shape,size", [(cut_ball, 12), (rolled_lip, 6), (quarter_lips, 8)])
def test_every_sample_is_measured_to_the_near_side(model, shape, size, turn, monkeypatch):
    kind, off = shape(turn)
    model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    model.mesh.generate(2)
    model.mesh.removeDuplicateNodes()
    replaced = []
    search = tessellation._gaps_from_corners

    def record(*args):
        gaps = search(*args)
        replaced.append((args[2], gaps))
        return gaps

    monkeypatch.setattr(tessellation, "_gaps_from_corners", record)
    measured = tessellation.measure_surface_deviation(gmsh)

    assert replaced, "gmsh now finds the near side itself: this shape no longer shows the fault"
    for points, gaps in replaced:
        np.testing.assert_allclose(gaps, off(points), atol=1e-6)
    samples = []
    for _dim, surface in model.getEntities(2):
        if model.getType(2, surface) == kind:
            nodes = model.mesh.getElements(2, surface)[2][0]
            corners = np.array([model.mesh.getNode(node)[0] for node in nodes]).reshape(-1, 3, 3)
            samples += [np.einsum("c,ncx->nx", weights, corners) for weights in tessellation._DEVIATION_BARYCENTRIC]
    exact = off(np.concatenate(samples))
    assert measured["peak_mm"] == pytest.approx(exact.max(), abs=1e-6)
    assert measured["peak_mm"] < 0.3 * measured["peak_facet_longest_edge_mm"]
    flat = measured["sample_count"] - exact.size
    assert measured["mean_mm"] == pytest.approx(exact.sum() / (exact.size + flat), abs=1e-6)
