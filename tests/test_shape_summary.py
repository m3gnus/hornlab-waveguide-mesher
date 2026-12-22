"""The measurements that stand in for frozen bytes away from their platform."""
from __future__ import annotations

import copy

import meshio
import numpy as np
import pytest

from hornlab_mesher.shape_summary import (
    MESH_TOLERANCE, STEP_TOLERANCE, mesh_shape, shape_differences, step_shape,
)


def write_box(tmp_path, name, *size, triangle_mm=4.0):
    import gmsh
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        box = gmsh.model.occ.addBox(0, 0, 0, *size)
        gmsh.model.occ.synchronize()
        faces = [tag for _, tag in gmsh.model.getEntities(2)]
        gmsh.model.addPhysicalGroup(2, faces[:1], 2)
        gmsh.model.addPhysicalGroup(2, faces[1:], 1)
        gmsh.write(str(tmp_path / f'{name}.step'))
        gmsh.option.setNumber('Mesh.MeshSizeMax', triangle_mm)
        gmsh.option.setNumber('Mesh.MshFileVersion', 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(tmp_path / f'{name}.msh'))
    finally:
        gmsh.finalize()
    assert box
    return mesh_shape(tmp_path / f'{name}.msh'), step_shape(tmp_path / f'{name}.step')


def test_a_box_measures_as_calculated_and_ignores_triangulation_and_face_order(tmp_path):
    mesh, step = write_box(tmp_path, 'box', 10, 20, 30)
    finer, _ = write_box(tmp_path, 'finer', 10, 20, 30, triangle_mm=2.0)

    assert step['bounds'] == [pytest.approx([0, 0, 0], abs=1e-9), pytest.approx([10, 20, 30])]
    assert step['entities'] == [8, 12, 6, 1]
    assert step['volume'] == pytest.approx(6000) == mesh['volume']
    assert sorted(face['area'] for face in step['patches']) == pytest.approx([200, 200, 300, 300, 600, 600])
    top = next(face for face in step['patches'] if face['centre'][2] == pytest.approx(30))
    assert top['centre'] == pytest.approx([5, 10, 30])
    assert top['spread'] == pytest.approx([100 / 12, 0, 0, 400 / 12, 0, 0], abs=1e-9)
    side = mesh['patches']['2']
    assert (side['area'], side['centre']) == (pytest.approx(600), pytest.approx([0, 10, 15], abs=1e-9))
    assert side['spread'] == pytest.approx([0, 0, 0, 400 / 12, 0, 900 / 12], abs=1e-9)
    assert side['facing'] == pytest.approx([-600, 0, 0], abs=1e-9)
    assert mesh['patches']['1']['area'] == pytest.approx(1600)
    assert (mesh['rim'], mesh['joins']) == (0, [0, 0])

    turned = {**step, 'patches': step['patches'][::-1]}
    assert shape_differences(step, turned, STEP_TOLERANCE) == []
    assert shape_differences(mesh, finer, 1e-9) == []


def patches_of(shape):
    patches = shape['patches']
    return patches if isinstance(patches, list) else list(patches.values())


def nudge(values, index, amount):
    values[index] += amount


@pytest.mark.parametrize('word,change', [
    ('bounds', lambda s: nudge(s['bounds'][1], 2, 0.1)),
    ('volume', lambda s: s.__setitem__('volume', -s['volume'])),
    ('area', lambda s: patches_of(s)[0].__setitem__('area', patches_of(s)[0]['area'] * 1.05)),
    ('centre', lambda s: nudge(patches_of(s)[0]['centre'], 0, 0.1)),
    ('spread', lambda s: nudge(patches_of(s)[0]['spread'], 1, 2.0)),
    ('volume', lambda s: s.__setitem__('volume', float('nan'))),
])
def test_each_shared_measurement_is_compared(tmp_path, word, change):
    for shape, tolerance in zip(write_box(tmp_path, 'box', 10, 20, 30), (MESH_TOLERANCE, STEP_TOLERANCE)):
        changed = copy.deepcopy(shape)
        change(changed)
        assert any(word in line for line in shape_differences(shape, changed, tolerance))


def damaged(triangles, how):
    if how == 'lost':
        return triangles[1:]
    if how == 'doubled':
        return np.concatenate([triangles, triangles[:1]])
    if how == 'one turned':
        return np.concatenate([triangles[:1, ::-1], triangles[1:]])
    return triangles[:, ::-1]


@pytest.mark.parametrize('how,word', [
    ('lost', 'rim'), ('doubled', 'joins'), ('one turned', 'joins'), ('all turned', 'volume'),
    ('detached', 'rim'), ('retagged', 'tags'),
])
def test_damage_to_a_few_triangles_is_caught(tmp_path, how, word):
    whole, _ = write_box(tmp_path, 'box', 10, 20, 30, triangle_mm=1.0)
    source = meshio.read(tmp_path / 'box.msh')
    points, triangles = source.points, source.cells_dict['triangle']
    tags = source.get_cell_data('gmsh:physical', 'triangle')
    if how == 'detached':
        own = tags == 2
        triangles = triangles.copy()
        triangles[own] += len(points)
        points = np.concatenate([points, points])
    elif how == 'retagged':
        tags = np.ones_like(tags)
    else:
        triangles = damaged(triangles, how)
        tags = np.resize(tags, len(triangles)) if how != 'lost' else tags[1:]
    meshio.write(tmp_path / 'damaged.msh', meshio.Mesh(
        points, [('triangle', triangles)],
        cell_data={'gmsh:physical': [tags], 'gmsh:geometrical': [tags]},
    ), file_format='gmsh22', binary=False)
    lines = shape_differences(whole, mesh_shape(tmp_path / 'damaged.msh'), MESH_TOLERANCE)
    assert any(word in line for line in lines), lines


def test_a_loose_face_beside_a_solid_is_counted(tmp_path):
    import gmsh
    _, step = write_box(tmp_path, 'box', 10, 20, 30)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.occ.addBox(0, 0, 0, 10, 20, 30)
        gmsh.model.occ.addRectangle(400, 0, 0, 5, 5)
        gmsh.model.occ.synchronize()
        gmsh.write(str(tmp_path / 'loose.step'))
    finally:
        gmsh.finalize()
    assert shape_differences(step, step_shape(tmp_path / 'loose.step'), STEP_TOLERANCE) == ['6 faces became 7']


def test_an_open_session_neither_changes_the_measurement_nor_is_changed(tmp_path):
    import gmsh
    _, step = write_box(tmp_path, 'box', 10, 20, 30)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setString('Geometry.OCCTargetUnit', 'M')
        gmsh.option.setNumber('Geometry.OCCScaling', 0.5)
        gmsh.model.add('mine')
        assert shape_differences(step, step_shape(tmp_path / 'box.step'), STEP_TOLERANCE) == []
        assert gmsh.option.getString('Geometry.OCCTargetUnit') == 'M'
        assert gmsh.option.getNumber('Geometry.OCCScaling') == 0.5
        assert gmsh.model.getCurrent() == 'mine'
    finally:
        gmsh.option.setString('Geometry.OCCTargetUnit', '')
        gmsh.option.setNumber('Geometry.OCCScaling', 1)
        gmsh.finalize()


def test_a_thousandth_of_a_millimetre_on_the_outline_is_seen_in_both_files(tmp_path):
    before = write_box(tmp_path, 'box', 10, 20, 30)
    after = write_box(tmp_path, 'longer', 10, 20, 30.001)
    for old, new, tolerance in zip(before, after, (MESH_TOLERANCE, STEP_TOLERANCE)):
        assert any('bounds' in line for line in shape_differences(old, new, tolerance))
