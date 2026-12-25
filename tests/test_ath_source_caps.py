"""ATH's automatic source caps for ordinary horns, and those of saved designs."""
from pathlib import Path
import json

import numpy as np
import pytest

from hornlab_mesher.builders.point_grid_sources import _source_cap_height, _source_cap_radius
from hornlab_mesher.config_builder import resolve_geometry
from hornlab_mesher.config_parser import parse_text_config

ROOT = Path(__file__).parent / 'fixtures/ath_import/ath-v2026-09a/source-caps'
CAPS = json.loads((ROOT/'source-caps.json').read_text())
SAVED = json.loads((ROOT/'saved-caps.json').read_text())
STAMP = '; Waveguide Generator geometry-interpretation: {}\n'


def geometry(name, version=None):
    text = (ROOT/f'{name}.cfg').read_text()
    return resolve_geometry(parse_text_config((STAMP.format(version) if version else '') + text)).geometry


@pytest.mark.parametrize('version,name', [(v, n) for v, names in SAVED.items() for n in names])
def test_saved_designs_keep_their_cap(version, name):
    built = geometry(name, version)
    assert built.source_auto_angle_deg == pytest.approx(SAVED[version][name]['angle_deg'], abs=1e-9)
    assert built.source_curv == SAVED[version][name]['curv']
