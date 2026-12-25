"""A horn build must not write a mesh that misses part of its CAD surface."""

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
             # The approximating fit must not hide a failed repair.
             'surfaceFit': 'interpolate',
             'samplingMode': 'ath-default-zmap'},
    '_textImportVersion': 'ath-2026-09a-v3', '_athAxialSamplingRule': 'ath-v2025-12+',
    'morph': {'morphTarget': 1, 'morphWidth': 320, 'morphHeight': 320, 'morphCorner': 20, 'morphFixed': 0.2,
              '_morphKeepsSlot': False},
}
# A small ordinary R-OSSE whose tight lip the mesh cuts across at 24 mm: by
# 0.76 to 0.79 edges with a detour of 2.5 to 2.6, on Windows and macOS.
CUT_LIP = {'R': 75, 'r0': 12.7, 'a': 16, 'a0': 8, 'k': 1.32, 'r': .07, 'b': .42, 'm': .83, 'q': 2.4}
# Builds one config and prints the verdict with its number of guide points.
# "plain" leaves the guide points out and lets an incomplete mesh through, as
# every build did before.
CHILD = '''
import json, sys
from hornlab_mesher import surface_coverage
from hornlab_mesher.config_builder import build_from_config
from hornlab_mesher.errors import ConfigError
from hornlab_mesher.mesher import MesherError
config, output, plain = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3] == "plain"
if plain:
    surface_coverage.mesh_cut_folds = lambda gmsh, generate, sizes: 0
    surface_coverage.require_complete_surface_mesh = lambda gmsh: {}
try:
    result = build_from_config(config, output)
    verdict = ["built", result.metadata.get("surface_guide_points", 0), result.n_triangles]
except (ConfigError, MesherError) as exc:
    verdict = [str(exc), 0, 0]
print("VERDICT", json.dumps(verdict))
'''
SECONDS = 300


def _folded(**changes):
    return {**FOLDED, **{key: {**FOLDED[key], **value} for key, value in changes.items()}}


def _build_in_child(config, output, *, plain=False):
    """A folded face can keep gmsh busy for minutes, so the build gets a limit."""

    try:
        done = subprocess.run(
            [sys.executable, '-c', CHILD, json.dumps(config), str(output), 'plain' if plain else 'guided'],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=SECONDS,
            cwd=Path(surface_coverage.__file__).parents[1],
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f'gmsh did not finish this folded face within {SECONDS} s')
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


FOLDS = {
    'const': {},
    'coarse': {'mesh': {'throatResolution': 12, 'mouthResolution': 28, 'rearResolution': 40}},
    'corner60': {'morph': {'morphCorner': 60}},
    'wide': {'morph': {'morphWidth': 400}},
    'small': {'morph': {'morphWidth': 300, 'morphHeight': 240}},
    # gmsh puts its own node on a guide point here.
    'doubled-node': {'mesh': {'throatResolution': 10, 'mouthResolution': 18},
                     'morph': {'morphWidth': 339, 'morphHeight': 336, 'morphCorner': 24}},
}


@pytest.mark.parametrize('name', FOLDS)
def test_folded_horns_are_meshed_completely(tmp_path, name):
    config = _folded(**FOLDS[name])
    plain, guided = tmp_path / 'plain.msh', tmp_path / 'guided.msh'
    assert _build_in_child(config, plain, plain=True)[0] == 'built'
    verdict, points, _ = _build_in_child(config, guided)
    assert verdict == 'built' and points > 0
    before, after = _independent_worst_gap(plain, config), _independent_worst_gap(guided, config)
    # Measured on gmsh 4.15.2: 21 to 33 mm before, 2 to 6 mm after.
    assert before > 10.0 and after < 0.5 * before


CURLS = {
    # One long edge crosses more than half of the face.
    'long-edge': ({'tmax': 1.31, 'R': 124, 'a': 61, 'r': 0.46, 'b': 0.3}, 1, 6),
    # Closing the first slight cut opens a wider one beside it.
    'second-look': ({'tmax': 1.54}, 14, 3),
}


@pytest.mark.parametrize('name', CURLS)
def test_curled_mouths_do_not_stay_cut(tmp_path, monkeypatch, name):
    import gmsh

    profile, quadrants, wall = CURLS[name]
    gaps = []
    measure = surface_coverage.measure_surface_coverage

    def record(gmsh, **options):
        gaps.append(max((entry['gap_mm'] for entry in measure(gmsh, limit=0.4)['uncovered']), default=0.0))
        return measure(gmsh, **options)

    monkeypatch.setattr(surface_coverage, 'measure_surface_coverage', record)
    config = {'formula': 'R-OSSE', 'mode': 'freestanding', 'profile': profile,
              'mesh': {'quadrants': quadrants, 'wallThickness': wall, 'throatResolution': 5,
                       'mouthResolution': 12, 'rearResolution': 25}}
    result = build_from_config(config, tmp_path / 'curl.msh')
    assert result.metadata['surface_guide_points'] > 0
    assert gaps[0] > 10.0 and gaps[-1] == 0.0
    assert not gmsh.isInitialized()


def test_a_mesh_without_a_cut_fold_is_untouched(tmp_path):
    # The wall doubles back by only 0.4 mm here.
    config = _folded(morph={'morphWidth': 304, 'morphHeight': 304, 'morphCorner': 140})
    plain, guided = tmp_path / 'plain.msh', tmp_path / 'guided.msh'
    assert _build_in_child(config, plain, plain=True)[0] == 'built'
    assert _build_in_child(config, guided)[:2] == ['built', 0]
    assert plain.read_bytes() == guided.read_bytes()


def test_the_triangle_limit_holds_for_the_completed_mesh(tmp_path):
    output = tmp_path / 'limited.msh'
    # A quarter model gets a quarter of the limit. The cut mesh stays below it.
    verdict, _, _ = _build_in_child(_folded(mesh={'max_triangles': 3600}), output)
    assert 'exceeding the effective limit 900' in verdict and 'doubles back' in verdict
    assert not output.exists()


@pytest.mark.parametrize('profile, sizes, cut', [
    ({'R': 66, 'r0': 9, 'a': 21, 'a0': 0, 'k': 2.38, 'r': .11, 'b': .07, 'm': .83, 'q': 3.8}, (8, 100, 80), False),
    ({'R': 48, 'r0': 12.7, 'a': 16, 'a0': 15, 'k': 1.56, 'r': .11, 'b': .51, 'm': .91, 'q': 3.7}, (12, 40, 25), False),
    (CUT_LIP, (8, 24, 25), True),
])
def test_only_edges_longer_than_requested_count_as_cuts(tmp_path, profile, sizes, cut):
    # On the first two the longest edge spans no more wall than was asked for;
    # on the third one spans 41 mm where 24 mm was.
    config = {'formula': 'R-OSSE', 'mode': 'bare', 'profile': profile,
              'mesh': {'quadrants': 1, 'wallThickness': 0,
                       **dict(zip(('throatResolution', 'mouthResolution', 'rearResolution'), sizes))}}
    points = build_from_config(config, tmp_path / 'lip.msh').metadata.get('surface_guide_points', 0)
    assert (points > 0) is cut


def test_a_gap_that_would_be_refused_is_repaired_whatever_its_edges_span(tmp_path, monkeypatch):
    monkeypatch.setattr(surface_coverage, 'CUT_SPAN_IN_SIZES', 1e9)
    curl = {'formula': 'R-OSSE', 'mode': 'freestanding', 'profile': {'tmax': 1.3},
            'mesh': {'quadrants': 1, 'wallThickness': 6}}
    assert build_from_config(curl, tmp_path / 'curl.msh').metadata['surface_guide_points'] > 0


def test_guide_points_get_their_own_numbers_beside_gmsh_patches(tmp_path):
    # The rear shape is built with gmsh's kernel, which numbers points itself.
    config = _folded(morph={'morphCorner': 5},
                     mesh={'wallThickness': 8, 'max_triangles': 200000, 'athRearShape': 3, 'athRearFrontOffset': 40.0,
                           'athRearStep': 50.0, 'throatResolution': 9, 'mouthResolution': 22})
    verdict, points, _ = _build_in_child({**config, 'mode': 'freestanding'}, tmp_path / 'rear.msh')
    assert verdict == 'built' and points > 0


def test_a_failed_repair_keeps_the_first_mesh(tmp_path, monkeypatch, caplog):
    import gmsh

    # A full model: on macOS a quarter model already fails its symmetry check
    # without guide points, so there is no first mesh to go back to.
    config = {'formula': 'R-OSSE', 'mode': 'bare', 'profile': CUT_LIP,
              'mesh': {'quadrants': 1234, 'wallThickness': 0, 'throatResolution': 8, 'mouthResolution': 22,
                       'rearResolution': 25}}
    with monkeypatch.context() as patch:
        patch.setattr(surface_coverage, 'mesh_cut_folds', lambda gmsh, generate, sizes: 0)
        build_from_config(config, tmp_path / 'plain.msh')
    embed, generate, armed = gmsh.model.mesh.embed, gmsh.model.mesh.generate, []

    def arm(*args):
        armed.append(True)
        return embed(*args)

    def fail(*args):
        if armed:
            armed.clear()
            raise RuntimeError('no second mesh')
        return generate(*args)

    monkeypatch.setattr(gmsh.model.mesh, 'embed', arm)
    monkeypatch.setattr(gmsh.model.mesh, 'generate', fail)
    result = build_from_config(config, tmp_path / 'failed.msh')
    assert 'could not be meshed: RuntimeError' in caplog.text
    assert 'approximating' not in caplog.text and 'surface_guide_points' not in result.metadata
    assert (tmp_path / 'plain.msh').read_bytes() == (tmp_path / 'failed.msh').read_bytes()


def test_a_face_with_an_unusable_sample_gets_no_guide_points(tmp_path, monkeypatch, caplog):
    import gmsh

    config = {'formula': 'R-OSSE', 'mode': 'bare', 'profile': CUT_LIP,
              'mesh': {'quadrants': 1, 'wallThickness': 0, 'throatResolution': 8, 'mouthResolution': 24,
                       'rearResolution': 25}}
    look, evaluate, looks = surface_coverage._guide_points, gmsh.model.getValue, []

    def one_bad_sample(*args):
        values = np.array(evaluate(*args), dtype=float)
        values[0] = np.nan
        return values

    def look_with_a_bad_sample(*args):
        with monkeypatch.context() as patch:
            patch.setattr(gmsh.model, 'getValue', one_bad_sample)
            looks.append(look(*args))
        return looks[-1]

    monkeypatch.setattr(surface_coverage, '_guide_points', look_with_a_bad_sample)
    result = build_from_config(config, tmp_path / 'lip.msh')
    assert looks == [[]] and 'surface_guide_points' not in result.metadata
    # An error here would also stop the repair of every other face.
    assert 'could not be looked for' not in caplog.text


def test_a_fold_that_stays_cut_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(surface_coverage, 'mesh_cut_folds', lambda gmsh, generate, sizes: 0)
    output = tmp_path / 'cut.msh'
    curl = {'formula': 'R-OSSE', 'mode': 'freestanding', 'profile': {'tmax': 1.3},
            'mesh': {'quadrants': 1, 'wallThickness': 6}}
    with pytest.raises(UserRefusal, match='partly missing'):
        build_from_config(curl, output)
    assert not output.exists()


PLAIN = {'formula': 'R-OSSE', 'mode': 'bare', 'mesh': {'quadrants': 1}}
ATH_FIXTURES = Path(__file__).parent / 'fixtures' / 'ath_import' / 'ath-v2026-09a'


@pytest.mark.parametrize('sizes', [(6, 14), (30, 80), (100, 300), (300, 300)])
def test_coarse_but_complete_meshes_pass(tmp_path, sizes):
    config = {**PLAIN, 'mesh': {**PLAIN['mesh'], 'throatResolution': sizes[0], 'mouthResolution': sizes[1]}}
    result = build_from_config(config, tmp_path / 'plain.msh')
    # Only a check that could not run is reported.
    assert 'surface_coverage' not in result.metadata


@pytest.mark.parametrize('quadrants', [12, 1234])
@pytest.mark.parametrize('radius', [45, 54.3, 65, 100])
def test_coarse_chords_across_a_tight_lip_pass(tmp_path, radius, quadrants):
    # At the default sizes these chords stand up to 0.61 edges off the wall.
    config = {'formula': 'R-OSSE', 'mode': 'bare', 'mesh': {'quadrants': quadrants},
              'profile': {'R': radius, 'a': 27, 'r': 0.17, 'b': 0.51, 'r0': 9}}
    assert 'surface_guide_points' not in build_from_config(config, tmp_path / 'lip.msh').metadata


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
