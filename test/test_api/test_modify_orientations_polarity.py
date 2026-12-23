import numpy as np
import pytest

import gempy as gp
from gempy.modules.data_manipulation.manipulate_points import compute_adp_from_gradients, convert_orientation_to_pole_vector

# Azimuth, dip and polarity: an upright and an overturned bed, both dipping east, and an overturned one dipping north
READINGS = np.array([[90., 30., 1.], [90., 60., -1.], [0., 45., -1.]])


def _vectors(readings):
    return convert_orientation_to_pole_vector(*np.array(readings, dtype=float).T)


def _model(vectors):
    vectors = np.asarray(vectors, dtype=float)
    coords = np.arange(len(vectors)) * 10.
    names = ["rock"] * len(vectors)
    points = gp.data.SurfacePointsTable.from_arrays(coords, coords, coords, names=names)
    orientations = gp.data.OrientationsTable.from_arrays(
        coords, coords, coords, *vectors.T, names=names, name_id_map=points.name_id_map)
    return gp.create_geomodel(
        project_name="orientations", extent=[0, 100, 0, 100, 0, 100], resolution=[5, 5, 5],
        structural_frame=gp.data.StructuralFrame.from_data_tables(points, orientations))


def _modify(vectors, **fields):
    model = _model(vectors)
    gp.modify_orientations(model, **fields)
    return model.orientations_copy.grads


@pytest.mark.parametrize("fields", [("azimuth",), ("dip",), ("azimuth", "dip"), ("azimuth", "dip", "polarity")])
def test_writing_back_the_same_angles_changes_nothing(fields):
    columns = dict(zip(("azimuth", "dip", "polarity"), READINGS.T))
    modified = _modify(_vectors(READINGS), **{field: columns[field] for field in fields})
    np.testing.assert_allclose(modified, _vectors(READINGS), atol=1e-12)


def test_new_dip_or_azimuth_keeps_beds_overturned():
    np.testing.assert_allclose(_modify(_vectors(READINGS), dip=20.), _vectors([[90, 20, 1], [90, 20, -1], [0, 20, -1]]), atol=1e-12)
    np.testing.assert_allclose(_modify(_vectors(READINGS), azimuth=200.), _vectors([[200, 30, 1], [200, 60, -1], [200, 45, -1]]), atol=1e-12)


def test_dip_above_90_is_an_overturned_bed_with_polarity_1():
    vectors = _vectors([[90, 80, 1], [90, 110, 1]])
    np.testing.assert_allclose(_modify(vectors, dip=120.), _vectors([[90, 120, 1], [90, 120, 1]]), atol=1e-12)
    np.testing.assert_allclose(_modify(vectors, azimuth=45., dip=120.), _vectors([[45, 120, 1], [45, 120, 1]]), atol=1e-12)


def test_polarity_alone_flips_the_stored_vectors():
    np.testing.assert_allclose(_modify(_vectors(READINGS), polarity=-1), -_vectors(READINGS), atol=1e-12)
    np.testing.assert_allclose(_modify(_vectors(READINGS), polarity=1), _vectors(READINGS), atol=1e-12)


@pytest.mark.parametrize("rows", [1, slice(1, 3), np.array([False, True, False]), [0, 2]])
def test_slice_changes_only_the_chosen_rows(rows):
    expected = READINGS.copy()
    expected[rows, 1] = 10.
    np.testing.assert_allclose(_modify(_vectors(READINGS), slice=rows, dip=10.), _vectors(expected), atol=1e-12)


def test_all_three_angles_as_single_values():
    np.testing.assert_allclose(_modify(_vectors(READINGS), azimuth=90., dip=10., polarity=1), _vectors([[90, 10, 1]] * 3), atol=1e-12)


def test_wrong_number_of_values_raises():
    with pytest.raises(ValueError):
        _modify(_vectors(READINGS), dip=np.array([10., 20.]))


def test_angles_do_not_depend_on_the_vector_length():
    np.testing.assert_allclose(np.transpose(compute_adp_from_gradients(*(_vectors(READINGS) * 7.).T)), READINGS, atol=1e-9)
    np.testing.assert_allclose(np.transpose(compute_adp_from_gradients(*np.array([[1., 0., 0.], [0., 0., -1.]]).T)), [[90, 90, 1], [0, 0, -1]], atol=1e-9)
