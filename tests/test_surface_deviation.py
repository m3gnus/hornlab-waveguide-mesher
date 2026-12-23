"""Opt-in sizing refines curved walls without changing saved configurations."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import gmsh
import numpy as np
import pytest

from hornlab_mesher.config_builder import (
    build_from_config,
    estimate_from_config,
    resolve_geometry,
)

READS_DEVIATION_REPORT = True
FIXTURES = Path(__file__).parent / 'fixtures/tessellation_report'


def config():
    return json.loads((FIXTURES / 'RO01-default.json').read_text())


# Edge midpoints, the centroid and three points around it, where a flat facet
# lies furthest from the surface it was meshed from.
FACET_SAMPLES = np.array([
    [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1/3, 1/3, 1/3],
    [2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3],
])


def _peak_deviation_of_every_facet():
    """The largest distance from any facet sample to its CAD face, exactly.

    Projecting a point with OCC takes about a millisecond, and these meshes
    have up to 100,000 samples. The distance to any point of the face is an
    upper limit for the distance to the nearest one, and evaluating the face
    near the facet's own nodes is cheap. So only samples whose limit exceeds
    the largest projected distance so far can hold the peak; project those.
    """
    mesh = gmsh.model.mesh
    tags, xyz, _ = mesh.getNodes()
    xyz = np.asarray(xyz).reshape(-1, 3)
    position = np.zeros(int(tags.max()) + 1, int)
    position[tags.astype(int)] = np.arange(len(tags))
    samples, limits, faces, facets = [], [], [], 0
    for _, face in gmsh.model.getEntities(2):
        kinds, _, nodes = mesh.getElements(2, face)
        assert list(kinds) == [2], "every face must be meshed with plain triangles"
        triangles = position[nodes[0].astype(int)].reshape(-1, 3)
        facets += len(triangles)
        points = np.einsum("sk,tkj->tsj", FACET_SAMPLES, xyz[triangles]).reshape(-1, 3)
        low, high = map(np.asarray, gmsh.model.getParametrizationBounds(2, face))
        own, _, parameters = mesh.getNodes(2, face, includeBoundary=True, returnParametricCoord=True)
        uv = np.tile((low + high)/2, (len(xyz), 1))  # a poor start only costs a projection
        uv[position[own.astype(int)]] = np.asarray(parameters).reshape(-1, 2)
        uv = np.einsum("sk,tkj->tsj", FACET_SAMPLES, uv[triangles]).reshape(-1, 2)
        limit = np.full(len(points), np.inf)
        for _ in range(3):
            uv = np.clip(uv, low, high)
            flat = uv.ravel().tolist()
            gap = points - np.asarray(gmsh.model.getValue(2, face, flat)).reshape(-1, 3)
            limit = np.minimum(limit, np.linalg.norm(gap, axis=1))
            tangents = np.asarray(gmsh.model.getDerivative(2, face, flat)).reshape(-1, 2, 3)
            normal_matrix = tangents @ tangents.transpose(0, 2, 1) + 1e-12*np.eye(2)
            uv = uv + np.linalg.solve(normal_matrix, tangents @ gap[..., None])[..., 0]
        samples.append(points)
        limits.append(limit)
        faces.append(np.full(len(points), face))
    samples, limits, faces = map(np.concatenate, (samples, limits, faces))
    peak = 0.0
    for index in np.argsort(-limits):
        if limits[index] <= peak:
            break
        nearest, _ = gmsh.model.getClosestPoint(2, int(faces[index]), samples[index].tolist())
        peak = max(peak, float(np.linalg.norm(samples[index] - nearest)))
    return facets, peak


@pytest.fixture
def build(inspect_built_mesh, tmp_path):
    """Build a design and also return its peak deviation over all facets."""
    def run(current, **options):
        measured = []
        with inspect_built_mesh(lambda: measured.append(_peak_deviation_of_every_facet())):
            result = build_from_config(current, tmp_path / 'built.msh', allow_large_mesh=True, **options)
        (facets, peak), = measured
        report = result.metadata['surface_deviation']
        assert facets == report['triangle_count'] > 0
        assert 0 < report['peak_mm'] <= peak + 1e-9, "the report samples some of these facets"
        return result, peak
    return run


def test_absent_budget_stays_off_and_explicit_budget_reaches_density():
    old = config()
    assert resolve_geometry(old).density.surface_deviation_mm is None
    enabled = copy.deepcopy(old)
    enabled['mesh']['surface_deviation_mm'] = 0.3
    assert resolve_geometry(enabled).density.surface_deviation_mm == 0.3


@pytest.mark.parametrize('value', [True, 0, -0.3, float('inf'), float('nan')])
def test_invalid_deviation_is_rejected(value):
    current = config()
    current['mesh']['surface_deviation_mm'] = value
    with pytest.raises(ValueError, match='surface_deviation_mm'):
        resolve_geometry(current)


def test_zero_facet_budget_reports_the_peak_of_every_facet(build):
    current = config()
    current['mesh'].update(wallThickness=0, throat_res_mm=30, mouth_res_mm=30)
    current['mode'] = 'bare'
    result, peak = build(current, surface_deviation_triangle_budget=0)
    report = result.metadata['surface_deviation']
    assert report['sampled_triangle_count'] == report['triangle_count'] > 0
    assert report['sample_count'] == 7 * report['sampled_triangle_count']
    assert report['peak_mm'] == pytest.approx(peak, abs=1e-9)


def test_budget_refines_rollback_and_estimate_observes_it(build):
    current = config()
    current['mesh']['wallThickness'] = 0
    current['mode'] = 'bare'
    before, peak_before = build(current)
    current['mesh']['surface_deviation_mm'] = 0.3
    after, peak_after = build(current)
    assert after.n_triangles > before.n_triangles
    assert after.metadata['meshTriangleEstimate'] > before.metadata['meshTriangleEstimate']
    assert peak_after <= 0.45
    assert after.metadata['surface_deviation_mm'] == 0.3
    assert before.metadata['surface_deviation_mm'] is None
    assert peak_before > 0.45


def test_live_estimate_uses_the_density_pass_without_generating_facets(monkeypatch):
    def generate(*_args):
        raise AssertionError('an estimate must stop before mesh generation')

    monkeypatch.setattr(gmsh.model.mesh, 'generate', generate)
    current = config()
    before = estimate_from_config(current)
    current['mesh']['surface_deviation_mm'] = 0.3
    after = estimate_from_config(current)
    assert after['meshTriangleEstimate'] > before['meshTriangleEstimate'] > 0
    assert after['surface_deviation_mm'] == 0.3


@pytest.mark.parametrize('name', ['LOOKUP-default', 'RO01-default', 'OS02-morph-enclosure', 'FF02-hv-stations-angles', 'AT07-sc-0p7'])
def test_budget_covers_curved_morph_enclosure_trim_boundaries(build, name):
    current = json.loads((FIXTURES / f'{name}.json').read_text())
    current['mesh']['surface_deviation_mm'] = 0.3
    result, peak = build(current)
    assert peak <= 0.45, result.metadata['surface_deviation']
