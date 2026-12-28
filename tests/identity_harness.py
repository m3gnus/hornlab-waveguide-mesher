"""Shared Git archives, isolated artifact writer and STEP identity comparison."""
from __future__ import annotations

import io
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def archive_tree(tmp_path_factory, base):
    archive = subprocess.run(
        ['git', 'archive', base], cwd=ROOT, check=True, capture_output=True,
    ).stdout
    tree = tmp_path_factory.mktemp('wall-identity-base')
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tree, filter='data')
    return tree


def release_tree(tmp_path_factory, tag):
    """Archive a release tag's tree, skipping only when the tag is absent."""
    import pytest
    if not (ROOT / '.git').exists():
        pytest.skip(f'Native identity gate requires a Git checkout and tag {tag}')
    found = subprocess.run(
        ['git', 'rev-parse', '--verify', f'{tag}^{{commit}}'], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    if found.returncode != 0:
        # Distinguish an absent tag from a broken/unreadable existing ref.
        absent = subprocess.run(
            ['git', 'show-ref', '--verify', '--quiet', f'refs/tags/{tag}'], cwd=ROOT,
            check=False,
        )
        if absent.returncode == 1:
            pytest.skip(f'Native identity gate requires tag {tag}, which is absent')
        found.check_returncode()
    return archive_tree(tmp_path_factory, found.stdout.strip())


WORKER = '''
import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch
import gmsh
import numpy as np
from hornlab_mesher import build_from_config, write_step_from_config
root, source, destination = map(Path, sys.argv[1:4])
import hornlab_mesher
assert Path(hornlab_mesher.__file__).resolve().is_relative_to(root.resolve())
config = json.loads(source.read_text())

def preview_fields(value):
    if isinstance(value, np.ndarray):
        return {"sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
                "dtype": value.dtype.str, "shape": list(value.shape)}
    if dataclasses.is_dataclass(value):
        return {field.name: preview_fields(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {key: preview_fields(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [preview_fields(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value

def write_json(name, value):
    (destination / name).write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )

gmsh.initialize(interruptible=False)
gmsh.option.setString('Geometry.OCCSTEPTimeStamp', '2000-01-01T00:00:00')
try:
    if len(sys.argv) > 4 and sys.argv[4] == "native":
        from hornlab_mesher.config_builder import build_geometry_params, resolve_geometry
        from hornlab_mesher.preview.api import build_preview_geometry
        write_json("params.json", build_geometry_params(config))
        # ResolvedGeometry calls its metadata field sampling_metadata in v0.2.6.
        write_json("metadata.json", resolve_geometry(config).sampling_metadata)
        # Keep the timing fields too, but pin their input clock so they are
        # deterministic. Default preview options have no refinement deadline.
        with patch("time.perf_counter", return_value=0.0):
            write_json("preview.json", preview_fields(build_preview_geometry(config)))
    result = build_from_config(config, destination / 'out.msh')
    write_json("result.json", {"physical_groups": getattr(result, "physical_groups", None),
                               "tag_namespace": result.metadata.get("tag_namespace")})
    if len(sys.argv) > 4 and sys.argv[4] == "native":
        write_json("build.json", preview_fields(result.metadata))
    write_step_from_config(config, destination / 'out.step')
finally:
    gmsh.finalize()
'''


def run_worker(tree, source, target, *, native=False):
    """Write all artifacts from one fresh interpreter rooted in the given tree."""
    target.mkdir()
    command = [sys.executable, '-c', WORKER, str(tree), str(source), str(target)]
    if native:
        command.append('native')
    with (target / 'build.log').open('w') as log:
        subprocess.run(
            command, cwd=tree, env={**os.environ, 'PYTHONPATH': str(tree)},
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=50,
        )


# The shared circle certificate (composition slice 2) bounds lip triangles with
# their local reach instead of the full rim reach used in v0.2.6. This can
# tighten the bound, but its size-scaled guard on residual and local reach
# can make a rim triangle's bound slightly higher for the identical mesh.
BUILD_METADATA_ALLOWED_TIGHTER = ('mouthRoundoverMeshChordBoundMm',)


def normalize_step(value):
    """Ignore only OCC's documented per-process translator product counter."""
    return re.sub(
        rb'(Open CASCADE STEP translator \d+\.\d+) \d+', rb'\1 N', value,
    )


def mesh_and_step_hashes(directory):
    return {'mesh': hashlib.sha256((directory / 'out.msh').read_bytes()).hexdigest(),
            'step': hashlib.sha256(normalize_step((directory / 'out.step').read_bytes())).hexdigest()}


def measured_shapes(mesh, step):
    """What the frozen comparison checks where bytes are not evidence."""
    from hornlab_mesher.shape_summary import mesh_shape, step_shape
    return {'mesh': mesh_shape(mesh), 'step': step_shape(step)}


def assert_frozen_artifacts(frozen, hashes, mesh, step, label, *, platform_name, gmsh_version=None):
    """Exact bytes on the platform that froze them; the same shape elsewhere.

    Gmsh, OpenCASCADE and NumPy write different last bits on another operating
    system or CPU, so there a byte comparison would report the platform.
    """
    from hornlab_mesher import shape_summary
    if f'{platform.system()}-{platform.machine()}' == platform_name:
        import gmsh
        assert hashes == {kind: frozen[kind] for kind in ('mesh', 'step')}, (
            label, f'frozen on Gmsh {gmsh_version}, built on Gmsh {gmsh.__version__}')
        return
    actual = measured_shapes(mesh, step)
    for kind, tolerance in (('mesh', shape_summary.MESH_TOLERANCE), ('step', shape_summary.STEP_TOLERANCE)):
        differences = shape_summary.shape_differences(frozen['shape'][kind], actual[kind], tolerance)
        assert not differences, f"{label}: {kind} shape differs: {'; '.join(differences)}"


def assert_mesh_and_step_bytes(base_tree, tmp_path, name, config, *, native=False, frozen=None,
                               platform_name=None, gmsh_version=None):
    source = tmp_path / 'config.json'
    source.write_text(json.dumps(config))
    artifacts = []
    trees = [('current', ROOT)] if frozen is not None else [('base', base_tree), ('current', ROOT)]
    for label, tree in trees:
        target = tmp_path / label
        run_worker(tree, source, target, native=native)
        artifacts.append(target)
    if frozen is not None:
        built = artifacts[0]
        assert_frozen_artifacts(frozen, mesh_and_step_hashes(built), built / 'out.msh', built / 'out.step',
                                name, platform_name=platform_name, gmsh_version=gmsh_version)
        return
    base, current = artifacts
    assert (base / 'out.msh').read_bytes() == (current / 'out.msh').read_bytes(), name
    assert normalize_step((base / 'out.step').read_bytes()) == normalize_step(
        (current / 'out.step').read_bytes()
    ), name
    if native:
        for artifact in ('params.json', 'metadata.json'):
            assert (base / artifact).read_bytes() == (current / artifact).read_bytes(), (
                name, artifact,
            )
        base_preview = json.loads((base / 'preview.json').read_text())
        current_preview = json.loads((current / 'preview.json').read_text())
        if 'tessellation' not in base_preview['metadata']:
            # S5 adds read-only reports. Every array, normal, index and existing
            # metadata entry retains the same identity check.
            certificate = current_preview['metadata'].pop('tessellation')
            assert certificate
            assert all('element_shape' in entry and 'surface_deviation' in entry
                       for entry in certificate.values())
        assert base_preview == current_preview, (name, 'preview.json')
        base_build = json.loads((base / 'build.json').read_text())
        current_build = json.loads((current / 'build.json').read_text())
        if 'surface_deviation' not in base_build:
            report = current_build.pop('surface_deviation')
            assert (report['sampled_triangle_count'] > 0 or
                    report.get('peak_is_upper_bound') is True and
                    report['certified_triangle_count'] == report['triangle_count'])
            assert report['peak_mm'] >= 0
        if 'surface_deviation_mm' not in base_build:
            assert current_build.pop('surface_deviation_mm') is None
        for key in BUILD_METADATA_ALLOWED_TIGHTER:
            # This certificate is the only allowed build-metadata change.
            # Allow 1e-8 mm absolute increase to cover its numerical guard
            # versus v0.2.6; all other metadata remains exactly equal.
            if key in base_build:
                assert key in current_build and current_build[key] <= base_build[key] + 1e-8, (name, key)
                base_build.pop(key)
                current_build.pop(key)
        assert base_build == current_build, (name, 'build.json')
