import numpy as np

from gempy.core.data.grid_modules.regular_grid import RegularGrid
from gempy.core.data.grid_modules.topography import Topography


def _flat_dem(z):
    x, y = np.meshgrid([0., 1.], [0., 1.], indexing="ij")
    return np.dstack((x, y, np.full_like(x, z)))


def test_set_values_invalidates_topography_mask():
    grid = RegularGrid(np.array([0, 1, 0, 1, 0, 4]), np.array([2, 2, 4]))
    topo = Topography(grid, _flat_dem(0.))
    assert topo.topography_mask.all()

    topo.set_values(_flat_dem(4.))

    expected = Topography(grid, _flat_dem(4.)).topography_mask
    assert not expected.all()
    np.testing.assert_array_equal(topo.topography_mask, expected)


def test_load_invalidates_topography_mask(tmp_path):
    grid = RegularGrid(np.array([0, 1, 0, 1, 0, 4]), np.array([2, 2, 4]))
    topo = Topography(grid, _flat_dem(0.))
    assert topo.topography_mask.all()

    np.save(tmp_path / "dem.npy", _flat_dem(4.))
    topo.load(tmp_path / "dem.npy")

    expected = Topography(grid, _flat_dem(4.)).topography_mask
    np.testing.assert_array_equal(topo.topography_mask, expected)
