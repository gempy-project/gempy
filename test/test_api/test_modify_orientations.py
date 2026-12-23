import numpy as np

import gempy as gp
from gempy.core.color_generator import ColorsGenerator
from gempy.core.data import (
    OrientationsTable,
    StructuralElement,
    StructuralFrame,
    StructuralGroup,
    SurfacePointsTable,
)
from gempy_engine.core.data.stack_relation_type import StackRelationType


def _make_model(n_orientations: int = 3) -> gp.data.GeoModel:
    coords = np.linspace(100.0, 900.0, n_orientations)
    surface_points = SurfacePointsTable.from_arrays(
        x=coords,
        y=coords,
        z=coords,
        names=["surf1"] * n_orientations,
    )
    orientations = OrientationsTable.from_arrays(
        x=coords,
        y=coords,
        z=coords,
        G_x=np.zeros(n_orientations),
        G_y=np.zeros(n_orientations),
        G_z=np.ones(n_orientations),
        names=["surf1"] * n_orientations,
    )
    element = StructuralElement(
        name="surf1",
        color="#015482",
        surface_points=surface_points,
        orientations=orientations,
    )
    group = StructuralGroup(
        name="series1",
        elements=[element],
        structural_relation=StackRelationType.ERODE,
    )
    frame = StructuralFrame(
        structural_groups=[group],
        color_gen=ColorsGenerator(),
    )
    return gp.create_geomodel(
        project_name="modify_orientations_test",
        extent=[0.0, 1000.0, 0.0, 1000.0, 0.0, 1000.0],
        resolution=[10, 10, 10],
        structural_frame=frame,
    )


def test_modify_orientations_all_polar_fields_three_rows():
    model = _make_model(n_orientations=3)
    gp.modify_orientations(
        model,
        azimuth=np.array([0.0, 90.0, 180.0]),
        dip=np.array([0.0, 90.0, 90.0]),
        polarity=np.array([1.0, 1.0, 1.0]),
    )
    expected = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    np.testing.assert_allclose(model.orientations_copy.grads, expected, atol=1e-12)


def test_modify_orientations_all_polar_fields_single_row_and_slice():
    model = _make_model(n_orientations=3)

    gp.modify_orientations(model, slice=0, azimuth=90.0, dip=90.0, polarity=1.0)
    np.testing.assert_allclose(
        model.orientations_copy.grads[0], [1.0, 0.0, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        model.orientations_copy.grads[1:], [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1e-12
    )

    gp.modify_orientations(
        model,
        slice=slice(1, 3),
        azimuth=np.array([180.0, 270.0]),
        dip=90.0,
        polarity=1.0,
    )
    expected = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_allclose(model.orientations_copy.grads, expected, atol=1e-12)


def test_modify_orientations_partial_polar_fields_with_slice():
    model = _make_model(n_orientations=3)
    gp.modify_orientations(
        model,
        azimuth=np.array([90.0, 180.0, 270.0]),
        dip=np.array([45.0, 45.0, 45.0]),
        polarity=np.array([1.0, 1.0, 1.0]),
    )

    # Update only dip on a single row
    gp.modify_orientations(model, slice=0, dip=90.0)
    np.testing.assert_allclose(
        model.orientations_copy.grads[0], [1.0, 0.0, 0.0], atol=1e-12
    )

    # Update only dip on a slice of two rows, keeping azimuth and polarity intact
    gp.modify_orientations(model, slice=slice(1, 3), dip=np.array([90.0, 0.0]))
    expected = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(model.orientations_copy.grads, expected, atol=1e-12)
