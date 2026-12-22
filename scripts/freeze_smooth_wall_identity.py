"""Freeze the smooth FREEFORM references on this platform and Gmsh version.

Changing these references is a compatibility decision: compare the old and new
shapes first, and state the reason. The tests never write them.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
FIXTURE = ROOT / 'tests/fixtures/freeform-smooth-wall-identity.json'


def main():
    from identity_harness import measured_shapes, mesh_and_step_hashes, run_worker
    from scripts.capture_morph_identity import cases
    from test_freeform_wall_identity import identity_cases, rounded_enclosure_case
    import gmsh

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)

        def wall(item):
            name, config = item
            source, built = root / f'{name}.json', root / f'wall-{name}'
            source.write_text(json.dumps(config))
            run_worker(ROOT, source, built)
            return name, mesh_and_step_hashes(built), built / 'out.msh', built / 'out.step', {}

        def morph(case):
            built = root / f"morph-{case['id']}"
            subprocess.run([sys.executable, '-I', str(ROOT / 'tests/morph_identity_export.py'), str(ROOT),
                            json.dumps(case['config']), str(built)], cwd=ROOT, check=True, timeout=300)
            hashes = json.loads((built / 'hashes.json').read_text())
            return (case['id'], {'mesh': hashes['mesh_sha256'], 'step': hashes['step_sha256']},
                    built / 'mouth.msh', built / 'mouth.step',
                    {'sector_step_refusal': hashes['sector_step_refusal']})

        walls = [item for item in identity_cases() if item[0].startswith('FREEFORM-')]
        walls.append(('FREEFORM-rounded-enclosure', rounded_enclosure_case('FREEFORM')))
        morphs = [case for case in cases() if case['config']['formula'] == 'FREEFORM']
        with ThreadPoolExecutor(4) as pool:
            built = {'wall': list(pool.map(wall, walls)), 'morph': list(pool.map(morph, morphs))}
        frozen = {'reason': args.reason, 'platform': f'{platform.system()}-{platform.machine()}',
                  'gmsh': gmsh.__version__}
        for group, items in built.items():
            frozen[group] = {name: {**hashes, **extra, 'shape': measured_shapes(mesh, step)}
                             for name, hashes, mesh, step, extra in items}
    FIXTURE.write_text(json.dumps(frozen, indent=1) + '\n')


if __name__ == '__main__':
    main()
