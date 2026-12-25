"""The box ATH builds when a file leaves its size out, and the one of saved designs."""
from pathlib import Path
import json

import pytest

from hornlab_mesher.config_builder import resolve_enclosure_bounds
from hornlab_mesher.config_parser import parse_text_config

BOXES = json.loads((Path(__file__).parent / 'fixtures/ath_import/ath-v2026-09a/enclosure-defaults.json').read_text())
STAMP = '; Waveguide Generator geometry-interpretation: {}\n'


def box(text):
    bounds = resolve_enclosure_bounds(parse_text_config(text), warn_prefix=None)
    return bounds and [bounds[name] for name in ('bx0', 'bx1', 'by0', 'by1', 'z_back', 'z_front')]


@pytest.mark.parametrize('name', BOXES['cases'])
def test_new_imports_get_the_box_ath_makes(name):
    case = BOXES['cases'][name]
    assert box(case['text']) == pytest.approx(case['box'], abs=.002)


@pytest.mark.parametrize('version,name', [(v, n) for v, saved in BOXES['saved'].items() for n in saved])
def test_saved_designs_keep_their_box(version, name):
    text, saved = STAMP.format(version) + BOXES['cases'][name]['text'], BOXES['saved'][version][name]
    if isinstance(saved, str):
        with pytest.raises(ValueError):
            box(text)
    else:
        assert box(text) == (saved and pytest.approx(saved, abs=.001))


@pytest.mark.parametrize('text', [
    # ATH ignores these keys outside a block, and any block in an infinite baffle.
    BOXES['cases']['osse-empty']['text'].replace('Mesh.Enclosure = {\n}\n', 'Mesh.Enclosure.EdgeRadius = 5\n'),
    BOXES['cases']['osse-empty']['text'].replace('ABEC.SimType = 2\n', ''),
], ids=['no block', 'infinite baffle'])
def test_no_box_is_added_where_ath_builds_none(text):
    assert box(text) is None
