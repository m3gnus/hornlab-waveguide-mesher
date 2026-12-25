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


@pytest.mark.parametrize('name', CAPS)
def test_new_imports_get_the_cap_ath_makes(name):
    ath, built = CAPS[name], geometry(name)
    ring = np.asarray(built.inner_points)[:, 0]
    throat = float(np.mean(np.linalg.norm(ring[:, :2], axis=1)))
    sign = -1 if built.source_curv == -1 else 1
    radius, height = _source_cap_radius(throat, built), _source_cap_height(throat, built)
    assert built.source_auto_angle_deg == pytest.approx(ath['angle_deg'], abs=.001)
    assert radius == pytest.approx(abs(ath['radius_mm']), abs=.002)
    centre, rim = ath['centre_z_mm'], float(np.mean(ring[:, 2]))
    if 'extension' in name:
        # ATH displaces this pole by the extension length; see the README.
        assert abs(abs(ath['pole_z_mm'] - centre) - radius) > 8.9
        assert sign == 1
        return
    assert rim + sign*height - ath['pole_z_mm'] == pytest.approx(rim - ath['rim_z_mm'], abs=.002)
    assert rim + sign*(height - radius) - centre == pytest.approx(rim - ath['rim_z_mm'], abs=.002)


@pytest.mark.parametrize('name', ['osse', 'osse-closing', 'osse-closing-convex', 'rosse-varying',
                                  'osse-rear-shape-3', 'osse-roundover'])
def test_the_preview_draws_the_meshed_cap(name):
    from hornlab_mesher.preview import PreviewOptionsV1, build_preview_geometry

    preview = build_preview_geometry(parse_text_config((ROOT/f'{name}.cfg').read_text()), PreviewOptionsV1(
        lod='coarse', include_outer=False, include_enclosure=False, include_rear_cap=False, include_curvature=False))
    points = next(surface for surface in preview.surfaces if surface.role == 'source_cap').positions
    pole = points[np.argmin(np.linalg.norm(points[:, :2], axis=1))]
    assert pole[2] == pytest.approx(CAPS[name]['pole_z_mm'], abs=.002)


def test_an_explicit_radius_points_outward_in_a_narrowing_throat():
    # As ATH: pole at .81 mm, centre at -99.19 mm.
    text = (ROOT/'osse-closing.cfg').read_text() + 'Source.Radius = 100\n'
    assert resolve_geometry(parse_text_config(text)).geometry.source_curv == 0


def test_a_straight_throat_keeps_a_flat_source():
    # ATH writes an invalid cap here.
    text = (ROOT/'osse.cfg').read_text() + 'Throat.Ext.Length = 10\nThroat.Ext.Angle = 0\n'
    built = resolve_geometry(parse_text_config(text)).geometry
    assert _source_cap_height(12.7, built) == 0


def test_the_preview_accepts_a_radius_written_as_a_sum():
    from hornlab_mesher.preview.source_cap import _source_geometry

    config = resolve_geometry(parse_text_config((ROOT/'osse-closing.cfg').read_text()))
    params = {'_textImportVersion': 'ath-2026-09a-v4', 'a0': -9, 'throatAngle': -9, 'sourceRadius': '15+15'}
    source = _source_geometry(params, 'OSSE-NATIVE', config.geometry.inner_points)
    assert source.source_radius_mm == 30
    assert source.source_curv == 0
