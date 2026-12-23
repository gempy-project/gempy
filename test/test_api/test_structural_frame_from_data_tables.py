import warnings

import numpy as np
import pytest

import gempy as gp


def _points(names, name_id_map=None):
    """Points whose x is their row number."""
    x = np.arange(len(names), dtype=float)
    return gp.data.SurfacePointsTable.from_arrays(x, x, x, names=names, name_id_map=name_id_map)


def _orientations(names, name_id_map=None):
    x = np.arange(len(names), dtype=float)
    return gp.data.OrientationsTable.from_arrays(x, x, x, x * 0, x * 0, x * 0 + 1, names=names, name_id_map=name_id_map)


def _content(frame):
    """Name of each element -> x of its points and of its orientations."""
    return {str(e.name): (e.surface_points.xyz[:, 0].tolist(), e.orientations.data['X'].tolist())
            for e in frame.structural_groups[0].elements}


@pytest.fixture(autouse=True)
def _warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


def test_tables_with_their_own_ids_are_matched_by_name():
    points, orientations = _points(["a", "b", "c"]), _orientations(["b"])
    assert points.name_id_map["b"] != orientations.name_id_map["b"]
    original_ids = orientations.ids.copy()

    frame = gp.data.StructuralFrame.from_data_tables(points, orientations)

    assert _content(frame) == {"a": ([0.], []), "b": ([1.], [0.]), "c": ([2.], [])}
    np.testing.assert_array_equal(orientations.ids, original_ids)  # the input table is not modified


def test_swapped_ids_are_matched_by_name():
    frame = gp.data.StructuralFrame.from_data_tables(
        _points(["a", "b"], {"a": 0, "b": 1}), _orientations(["a", "b"], {"b": 0, "a": 1}))
    assert _content(frame) == {"a": ([0.], [0.]), "b": ([1.], [1.])}


def test_orientations_added_later_go_to_the_matched_surface():
    model = gp.create_geomodel(
        project_name="tables", extent=[0, 10, 0, 10, 0, 10], resolution=[5, 5, 5],
        structural_frame=gp.data.StructuralFrame.from_data_tables(_points(["a", "b"]), _orientations(["b"])))
    gp.add_orientations(model, x=[5.], y=[5.], z=[5.], elements_names=["b"], pole_vector=[np.array([0, 0, 1])])
    gp.modify_orientations(model, nugget=0.02)  # sends the rows back to the elements by id
    assert _content(model.structural_frame)["b"] == ([1.], [0., 5.])


@pytest.mark.parametrize("name_id_map", [{"a": 0, "b": 1, "c": 2}, {"c": 1, "a": 2}])
def test_surfaces_keep_their_name_for_any_id_map(name_id_map):
    # "b" has no points in the first map, and the second map is not sorted by id
    frame = gp.data.StructuralFrame.from_data_tables(_points(["a", "c"], name_id_map), _orientations(["c"], name_id_map))
    assert _content(frame) == {"a": ([0.], []), "c": ([1.], [0.])}


def test_more_surfaces_than_fit_in_32_bit_hashed_ids():
    names = [f"s{i:02d}" for i in range(50)]
    frame = gp.data.StructuralFrame.from_data_tables(_points(names), _orientations(names[::-2]))
    content = _content(frame)
    assert sorted(content) == names
    for i, name in enumerate(names):
        assert content[name] == ([float(i)], [(49 - i) / 2] if i % 2 else [])


def test_orientations_without_a_surface_are_reported():
    with pytest.warns(UserWarning, match=r"Ignoring 2 orientation\(s\) of 'd'"):
        frame = gp.data.StructuralFrame.from_data_tables(_points(["a"]), _orientations(["a", "d", "d"]))
    assert _content(frame) == {"a": ([0.], [0.])}


def test_match_by_id_with_another_name_is_reported():
    with pytest.warns(UserWarning, match="no surface named 'x'.*used for 'a'"):
        frame = gp.data.StructuralFrame.from_data_tables(_points(["a"], {"a": 0}), _orientations(["x"], {"x": 0}))
    assert _content(frame) == {"a": ([0.], [0.])}
