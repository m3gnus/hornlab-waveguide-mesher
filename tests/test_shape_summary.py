"""The measurements that stand in for frozen bytes away from their platform."""
from __future__ import annotations

import copy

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
    assert sorted(face['area'] for face in step['patches']) == pytest.approx([200, 200, 300, 300, 600, 600])
    top = next(face for face in step['patches'] if face['centre'][2] == pytest.approx(30))
    assert top['centre'] == pytest.approx([5, 10, 30])
    assert top['spread'] == pytest.approx([10 / 12 ** .5, 20 / 12 ** .5, 0], abs=1e-9)
    assert mesh['patches']['2']['area'] == pytest.approx(600)
    assert mesh['patches']['1']['area'] == pytest.approx(1600)

    turned = {**step, 'patches': step['patches'][::-1]}
    assert shape_differences(step, turned, STEP_TOLERANCE) == []
    # A flat face has the same area and centre however it is divided. Its
    # spread is measured at triangle centres, so only that follows the size.
    assert all('spread' in line for line in shape_differences(mesh, finer, 1e-9))


@pytest.mark.parametrize('change', [
    lambda shape: shape['patches'].pop(next(iter(shape['patches'])) if isinstance(shape['patches'], dict) else 0),
    lambda shape: shape['bounds'][1].__setitem__(2, 30.1),
    lambda shape: list_of(shape)[0].__setitem__('area', list_of(shape)[0]['area'] * 1.01),
    lambda shape: list_of(shape)[0]['centre'].__setitem__(0, list_of(shape)[0]['centre'][0] + 0.1),
    lambda shape: list_of(shape)[0]['spread'].__setitem__(1, list_of(shape)[0]['spread'][1] + 0.1),
    lambda shape: list_of(shape)[0].__setitem__('area', float('nan')),
], ids=['missing-patch', 'bounds', 'area', 'centre', 'spread', 'not-a-number'])
def test_each_measurement_is_compared(tmp_path, change):
    for shape, tolerance in zip(write_box(tmp_path, 'box', 10, 20, 30), (MESH_TOLERANCE, STEP_TOLERANCE)):
        changed = copy.deepcopy(shape)
        change(changed)
        if changed['patches'] and any(p['area'] != p['area'] for p in list_of(changed)) and isinstance(shape['patches'], list):
            with pytest.raises(ValueError):
                shape_differences(shape, changed, tolerance)
        else:
            assert shape_differences(shape, changed, tolerance)
        assert shape_differences(shape, copy.deepcopy(shape), tolerance) == []


def list_of(shape):
    patches = shape['patches']
    return patches if isinstance(patches, list) else list(patches.values())


def test_a_hundredth_of_a_millimetre_is_seen_in_a_step_file(tmp_path):
    _, step = write_box(tmp_path, 'box', 10, 20, 30)
    _, longer = write_box(tmp_path, 'longer', 10, 20, 30.01)
    assert shape_differences(step, longer, STEP_TOLERANCE)
