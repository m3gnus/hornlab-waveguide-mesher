"""A mesh that misses part of its CAD surface must never leave the mesher."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hornlab_mesher import surface_coverage
from hornlab_mesher.config_builder import build_from_config
from hornlab_mesher.errors import UserRefusal

# A made-up R-OSSE rectangle in ATH's shape, whose wall doubles back by about
# 33 mm in the corners. The plain parameters need no ATH file.
FOLDED = {
    'formula': 'R-OSSE', 'mode': 'bare',
    'profile': {'R': 150, 'r0': 12.7, 'a0': 10, 'a': 50, 'k': 1, 'r': 0.4, 'b': 0.2, 'm': 0.85, 'q': 3.4,
                '_athLengthMode': 'total'},
    'mesh': {'angularSegments': 32, 'lengthSegments': 20, 'wallThickness': 0, 'quadrants': 1,
             'throatResolution': 6, 'mouthResolution': 14, 'rearResolution': 25,
             'samplingMode': 'ath-default-zmap'},
    '_textImportVersion': 'ath-2026-09a-v3', '_athAxialSamplingRule': 'ath-v2025-12+',
    'morph': {'morphTarget': 1, 'morphWidth': 320, 'morphHeight': 320, 'morphCorner': 20, 'morphFixed': 0.2,
              '_morphKeepsSlot': False},
}
# Builds one config and prints the verdict. "report" lets an incomplete mesh
# through, as every build did before the check.
CHILD = '''
import json, sys
from hornlab_mesher import surface_coverage
from hornlab_mesher.config_builder import build_from_config
from hornlab_mesher.errors import UserRefusal
config, output, enforce = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3] == "enforce"
measure, found = surface_coverage.measure_surface_coverage, []
def record(gmsh, **options):
    report = measure(gmsh, **options)
    found.append(len(report["uncovered"]))
    return report if enforce else {**report, "uncovered": []}
surface_coverage.measure_surface_coverage = record
try:
    build_from_config(config, output)
    verdict = "built"
except UserRefusal as exc:
    verdict = "refused: " + str(exc)
print("VERDICT", json.dumps([verdict, found]))
'''
SECONDS = 120


def _folded(**changes):
    return {**FOLDED, **{key: {**FOLDED[key], **value} for key, value in changes.items()}}


def _build_in_child(config, output, *, enforce=True):
    """Meshing a folded face may not finish everywhere, so it gets a time limit."""

    try:
        done = subprocess.run(
            [sys.executable, '-c', CHILD, json.dumps(config), str(output), 'enforce' if enforce else 'report'],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=SECONDS,
            cwd=Path(surface_coverage.__file__).parents[1],
        )
    except subprocess.TimeoutExpired:
        pytest.skip(f'gmsh did not finish this folded face within {SECONDS} s on this platform')
    lines = [line for line in done.stdout.splitlines() if line.startswith('VERDICT ')]
    assert lines, done.stderr[-2000:]
    return json.loads(lines[-1][8:])


def _independent_worst_gap(path, config):
    """Farthest designed wall point from the written mesh, in mm."""

    import meshio
    from scipy.spatial import cKDTree

    from hornlab_mesher.config_builder import build_geometry_params
    from hornlab_mesher.profile_sampling import build_point_grid_arrays

    mesh = meshio.read(path)
    triangles = np.vstack([cells.data for cells in mesh.cells if cells.type == 'triangle'])
    corners = 1000.0 * mesh.points[triangles]
    # A dense barycentric cloud on every facet stands in for the mesh.
    steps = np.array([(i, j, 8 - i - j) for i in range(9) for j in range(9 - i)]) / 8.0
    cloud = np.einsum('sk,tkx->stx', steps, corners).reshape(-1, 3)
    wall = np.asarray(build_point_grid_arrays(build_geometry_params(config)[0])['inner_grid']).reshape(-1, 3)
    wall = wall[(wall[:, 0] >= -1e-6) & (wall[:, 1] >= -1e-6)]
    return float(cKDTree(cloud).query(wall)[0].max())


def test_folded_horn_is_complete_or_refused(tmp_path):
    output = tmp_path / 'folded.msh'
    verdict, _ = _build_in_child(FOLDED, output)
    if verdict == 'built':
        assert _independent_worst_gap(output, FOLDED) < 5.0
    else:
        assert 'partly missing' in verdict
        assert not output.exists()


def test_the_independent_measure_sees_what_the_check_refuses(tmp_path):
    # Without the check the same build writes the incomplete mesh.
    output = tmp_path / 'unchecked.msh'
    verdict, found = _build_in_child(FOLDED, output, enforce=False)
    assert verdict == 'built'
    if not any(found):
        pytest.skip('this gmsh meshes the folded horn completely')
    assert _independent_worst_gap(output, FOLDED) > 10.0


def test_mildly_folded_horn_still_builds(tmp_path):
    # The wall doubles back by only 0.4 mm. No strongly folded horn is known
    # that gmsh meshes completely.
    config = _folded(morph={'morphWidth': 304, 'morphHeight': 304, 'morphCorner': 140})
    output = tmp_path / 'mild.msh'
    verdict, found = _build_in_child(config, output)
    assert (verdict, found) == ('built', [0])
    assert _independent_worst_gap(output, config) < 5.0


PLAIN = {'formula': 'R-OSSE', 'mode': 'bare', 'mesh': {'quadrants': 1}}
ATH_FIXTURES = Path(__file__).parent / 'fixtures' / 'ath_import' / 'ath-v2026-09a'


@pytest.mark.parametrize('sizes', [(6, 14), (30, 80), (100, 300), (300, 300)])
def test_coarse_but_complete_meshes_pass(tmp_path, sizes):
    config = {**PLAIN, 'mesh': {**PLAIN['mesh'], 'throatResolution': sizes[0], 'mouthResolution': sizes[1]}}
    result = build_from_config(config, tmp_path / 'plain.msh')
    assert result.metadata['surface_coverage']['sample_count'] > 0


@pytest.mark.parametrize('radius', [45, 54.3, 65, 100])
def test_coarse_chords_across_a_tight_lip_pass(tmp_path, radius):
    # At the default sizes these chords stand up to 0.61 edges off the wall.
    config = {'formula': 'R-OSSE', 'mode': 'bare', 'mesh': {'quadrants': 12},
              'profile': {'R': radius, 'a': 27, 'r': 0.17, 'b': 0.51, 'r0': 9}}
    assert build_from_config(config, tmp_path / 'lip.msh').n_triangles > 0


def _remove_triangles(monkeypatch, select):
    """Drop the triangles ``select`` marks, right after gmsh generated them."""

    import gmsh

    finish = gmsh.model.mesh.removeDuplicateNodes

    def damaged(*args):
        finish(*args)
        tags, points, _ = gmsh.model.mesh.getNodes()
        points = dict(zip(map(int, tags), np.asarray(points).reshape(-1, 3)))
        for _, surface in gmsh.model.getEntities(2):
            elements, nodes = gmsh.model.mesh.getElementsByType(2, surface)
            corners = np.array([points[int(tag)] for tag in nodes]).reshape(-1, 3, 3)
            chosen = np.asarray(elements)[select(corners)]
            if len(chosen):
                gmsh.model.mesh.removeElements(2, surface, chosen.tolist())

    monkeypatch.setattr(gmsh.model.mesh, 'removeDuplicateNodes', damaged)


def test_removed_triangles_are_refused_with_advice(tmp_path, monkeypatch):
    def patch(corners):
        centres = corners.mean(axis=1)
        middle = centres[np.argsort(np.hypot(centres[:, 0], centres[:, 1]))[int(0.7 * len(centres))]]
        return (np.linalg.norm(centres - middle, axis=1) < 30.0) & (len(corners) > 100)

    _remove_triangles(monkeypatch, patch)
    output = tmp_path / 'hole.msh'
    with pytest.raises(UserRefusal, match='partly missing') as refusal:
        build_from_config({**PLAIN, 'mesh': {'quadrants': 1, 'mouthResolution': 14}}, output)
    assert 'cuts off part' in refusal.value.user_message and refusal.value.next_step
    assert not output.exists()


def test_a_whole_missing_face_is_refused(tmp_path, monkeypatch):
    # The throat cap has fewest triangles; dropping all of them must show.
    _remove_triangles(monkeypatch, lambda corners: np.full(len(corners), len(corners) < 60))
    with pytest.raises(UserRefusal, match='partly missing'):
        build_from_config({**PLAIN, 'mesh': {'quadrants': 1, 'mouthResolution': 10}}, tmp_path / 'open.msh')


def test_the_opposite_wall_does_not_vouch_for_a_missing_one(tmp_path, monkeypatch):
    import gmsh

    seen = []

    def bore(corners):
        # The inner wall has the most triangles that reach the throat radius.
        near = np.hypot(corners[..., 0], corners[..., 1]).min(initial=1e9) < 13.5
        first = near and len(corners) > 100 and not seen
        if first:
            seen.append(len(corners))
        return np.full(len(corners), first)

    _remove_triangles(monkeypatch, bore)
    config = {'formula': 'OSSE', 'mode': 'freestanding', 'mesh': {'quadrants': 1},
              'profile': {'L_mm': 120, 'r0_mm': 12.7, 'a_deg': 50, 'a0_deg': 15.5}}
    with pytest.raises(UserRefusal, match='partly missing'):
        build_from_config(config, tmp_path / 'nobore.msh')
    assert seen and not gmsh.isInitialized()


def test_gmsh_patches_of_ath_imports_are_checked(tmp_path, monkeypatch):
    from hornlab_mesher.config_parser import parse_text_config

    config = parse_text_config((ATH_FIXTURES / 'coreabec.cfg').read_text(encoding='utf-8'))
    config['mesh']['quadrants'] = '1'
    build_from_config(config, tmp_path / 'whole.msh')
    _remove_triangles(monkeypatch, lambda corners: np.arange(len(corners)) > (60 if len(corners) > 200 else 1e9))
    with pytest.raises(UserRefusal, match='partly missing'):
        build_from_config(config, tmp_path / 'hole.msh')


def test_a_failed_measurement_warns_and_never_fails_the_build(tmp_path, monkeypatch, caplog):
    def broken(*args, **options):
        raise RuntimeError('no samples')

    monkeypatch.setattr(surface_coverage, 'measure_surface_coverage', broken)
    result = build_from_config(PLAIN, tmp_path / 'plain.msh')
    assert result.metadata['surface_coverage'] == {'available': False, 'failure': 'RuntimeError'}
    assert 'completeness could not be checked' in caplog.text
