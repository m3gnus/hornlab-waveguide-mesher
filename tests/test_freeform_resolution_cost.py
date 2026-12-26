"""Resolver bytes against commit 63b62c2 and the internal smooth-profile cost probe.

Each case compares the control polygon, polynomial coefficients and handle
factors, including recovery cases whose factors are below one. Both trees run
here, so the last bit of a platform's sine cannot fail the comparison.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pytest

from hornlab_mesher import freeform as ff
from identity_harness import archive_tree

BASE = '63b62c2246844a81092c1d293cbf43c71b58aa19'
CASES = json.loads((Path(__file__).parent / 'fixtures/freeform-resolution-identity.json').read_text())

def resolve_arrays(case):
    profile = case['profile']
    parsed = ff._parse_anchors(profile, 'H')
    angles = ff._parse_endpoint_values(profile, parsed, 'H', 15.5)
    plane = ff._resolve_plane('H', parsed, *angles, force_extended=case['extended'])
    return {'beziers': ff._plane_beziers(plane), 'spline': plane.spline.c, 'speeds': plane.speed_factors}


def save_base_arrays(tree, output):
    """Runs in a child whose PYTHONPATH puts the archived base before this tree."""
    assert Path(ff.__file__).resolve().is_relative_to(Path(tree).resolve())
    np.savez(output, **{f'{index}-{name}': array for index, case in enumerate(CASES)
                        for name, array in resolve_arrays(case).items()})


@pytest.fixture(scope='module')
def base_arrays(tmp_path_factory):
    tree = archive_tree(tmp_path_factory, BASE)
    output = tmp_path_factory.mktemp('resolver') / 'base.npz'
    script = 'import sys, test_freeform_resolution_cost as t; t.save_base_arrays(*sys.argv[1:])'
    subprocess.run([sys.executable, '-c', script, str(tree), str(output)], cwd=tree, check=True, timeout=60,
                   env={**os.environ, 'PYTHONPATH': os.pathsep.join([str(tree), str(Path(__file__).parent)])})
    with np.load(output) as arrays:
        return dict(arrays)


@pytest.mark.parametrize('index', range(len(CASES)))
def test_resolver_bytes(base_arrays, index):
    arrays = resolve_arrays(CASES[index])
    # Keep the original byte pins on their reference platform. A dependency
    # change could otherwise shift the archived and current results together.
    if sys.platform == 'darwin' and platform.machine() == 'arm64':
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays.values()] == CASES[index]['hashes']
    for name, array in arrays.items():
        base = base_arrays[f'{index}-{name}']
        assert (array.dtype, array.shape) == (base.dtype, base.shape), name
        assert array.tobytes() == base.tobytes(), name


@pytest.mark.parametrize('extended', [False, True])
def test_256_anchor_internal_smooth_resolution(extended):
    # Construct the internal parsed input directly. The public 64-anchor guard
    # remains in force; this stress probe does not replace or patch that guard.
    z = np.linspace(0, 600, 256)
    profile = {'points': np.c_[z, 12.7 + z * (150-12.7)/600].tolist()}
    with pytest.raises(ValueError, match='64'):
        ff._parse_anchors(profile, 'H')
    seed = ff._parse_anchors({'points': profile['points'][:2]}, 'H')
    from dataclasses import replace
    parsed = replace(seed, points=np.asarray(profile['points']), angles_deg=np.full(256, np.nan),
                     joins=('smooth',) * 256, handles_in=(None,) * 256,
                     handles_out=(None,) * 256, angles_out_deg=(None,) * 256)
    angle = float(np.degrees(np.arctan((150-12.7)/600)))
    start = time.perf_counter()
    plane = ff._resolve_plane('H', parsed, angle, angle, force_extended=extended)
    elapsed = time.perf_counter() - start
    assert len(plane.anchors) == 256
    assert elapsed < 10, elapsed
