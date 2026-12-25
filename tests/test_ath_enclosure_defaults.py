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


@pytest.mark.parametrize('member', ['', ' EdgeRadius = 0\n', ' LFSource.B.Radius = 0\n'])
@pytest.mark.parametrize('extra', ['Rot = 90\n', 'Scale = 12\n'])
def test_a_horn_that_cannot_be_measured_is_read_without_a_box(extra, member):
    text = BOXES['cases']['osse-empty']['text'].replace('Mesh.Enclosure = {\n', 'Mesh.Enclosure = {\n' + member) + extra
    assert 'depth_mm' not in parse_text_config(text).get('enclosure', {})


def test_a_bare_truncated_horn_with_an_empty_block_is_still_built_bare():
    text = BOXES['cases']['rosse-empty']['text'].replace(' q = 3.4\n', ' q = 3.4\n trunc = 5\n')
    config = parse_text_config(text + 'Source.Shape = 2\nMesh.WallThickness = 0\n')
    assert config['mode'] == 'bare' and 'enclosure' not in config


def test_a_curved_adapter_with_an_empty_block_is_still_read_without_a_box():
    text = ('OSSE = {\n L = 120\n r0 = 18\n a = 40\n a0 = 8\n k = 1\n s = 0\n}\n'
            'Throat.Ext.Ctrl = -38,17.78,-27.4,18.6,-12.8,21.441923768883\nSource.Shape = 2\nABEC.SimType = 2\n'
            'Mesh.WallThickness = 0\nMesh.Quadrants = 1234\nMesh.AngularSegments = 16\nMesh.LengthSegments = 32\n')
    assert parse_text_config(text + 'Mesh.Enclosure = {\n}\n') == parse_text_config(text)
