"""
Topography from a DEM File
==========================

Load real terrain from a GeoTIFF and get a geological map

A geological map shows which unit is at the surface. For that, GemPy needs to know where the
surface is, so you give it a topography: a grid of elevations covering the model extent. This
page loads a digital elevation model (DEM) from a GeoTIFF file, computes a model of the
Ales basin (southern France), with Liassic, Triassic and Carboniferous units cut by three faults, below it, and plots the geological map and a 3D view. It then shows
what goes wrong when the DEM and the model extent do not match, and how to build a topography
from plain x, y, z points instead of a file.

If a term is new, see the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 30 s`

   .. code-block:: bash

      pip install subsurface-terra rasterio

   **Beyond core GemPy:** ``subsurface`` and ``rasterio`` (read the GeoTIFF),
   ``gempy_viewer`` (plots; its top-down plot and topography mask use ``scikit-image``),
   ``scipy`` (``set_topography_from_arrays`` resamples with ``scipy.interpolate.griddata``)
"""

# %%
import os

import numpy as np
import rasterio

import gempy as gp
import gempy_viewer as gpv

# %%
# The DEM file
# ------------
# A DEM is a raster: a regular grid of cells, each holding an elevation. GemPy reads GeoTIFF
# files (``.tif`` or ``.tiff``) through the ``subsurface`` package. The file used here ships with
# the GemPy repository, in ``examples/data/input_data/AlesModel``. The path below works when the
# page is run from its own folder (as the documentation build does). To use your own DEM, replace
# ``path_dem`` with the path to your GeoTIFF.
#
# Before using any DEM, check its bounds with ``rasterio``. The model extent has to match
# them, and the bounds tell you which coordinates to use.

# %%
data_dir = os.path.abspath("../../data/input_data/AlesModel")
path_dem = os.path.join(data_dir, "_cropped_DEM_coarse.tif")

with rasterio.open(path_dem) as dem:
    elevation = dem.read(1)
    print(f"bounds (left, bottom, right, top): {tuple(dem.bounds)}",
          f"cells (rows, columns): {dem.shape}",
          f"cell size (x, y): {dem.res}",
          f"elevation range: {elevation.min()} to {elevation.max()}", sep="\n")

# %%
# The DEM covers about 22 km by 10 km in a projected coordinate system (metres), with elevations
# between 119 m and 796 m. This is a coarse DEM, with cells of 300 m.
#
# A model with topography
# -----------------------
# The input data for this model are surface points and orientations of three units (``LIAS``,
# ``TRIAS``, ``CARBO``) and three faults, in the same projected coordinates as the
# DEM. We set the horizontal extent a little wider than the DEM bounds, which keeps every DEM
# cell inside the model, and a vertical extent from -1800 m to 800 m. The highest DEM cell is
# 796 m, so the topography stays below the top of the model. GemPy adds a ``basement`` unit
# below the mapped groups; it shows up in the map where the older rocks outcrop. The model uses
# ``refinement=2`` to keep this page fast. The map below is evaluated at the topography points,
# so this setting affects the volume more than the map.
#
# GemPy calls the units' sets *structural groups* (older pages and API names say "series" or
# "stacks", for example ``map_stack_to_surfaces``). The first group in the mapping is the
# youngest. Faults are groups of their own and come first. This page is about topography, so we
# set the model up without comment; the :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`
# page explains these steps.

# %%
extent = [729500.0, 751500.0, 1913400.0, 1923700.0, -1800.0, 800.0]

geo_model = gp.create_geomodel(
    project_name="ales_topography",
    extent=extent,
    refinement=2,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=os.path.join(data_dir, "2018_orient_clust_n_init5_0.csv"),
        path_to_surface_points=os.path.join(data_dir, "2018_interf.csv"),
    ),
)

# %%
# The three faults are named in the mapping before the two series of units, and then
# declared as faults.

# %%
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "fault_left": "fault_left",
        "fault_right": "fault_right",
        "fault_lr": "fault_lr",
        "Trias_Series": ("TRIAS", "LIAS"),
        "Carbon_Series": "CARBO",
    },
    remove_unused_series=True,
)
_ = gp.set_is_fault(geo_model, [geo_model.structural_frame.get_group_by_name(name)
                                for name in ("fault_left", "fault_right", "fault_lr")])

# %%
# The unit colours below match the Ales example.

# %%
geo_model.structural_frame.get_element_by_name("LIAS").color = "#015482"
geo_model.structural_frame.get_element_by_name("TRIAS").color = "#9f0052"
geo_model.structural_frame.get_element_by_name("CARBO").color = "#ffbe00"

# %%
# Setting the topography
# ----------------------
# :func:`gempy.set_topography_from_file` reads the file and attaches the topography to the
# model's grid. It also activates the topography grid, so the next ``compute_model`` evaluates the
# geology at every topography point. That evaluation is the geological map.

# %%
topography = gp.set_topography_from_file(
    grid=geo_model.grid,
    filepath=path_dem,
)
print("topography points:", topography.values.shape[0])

# %%
# The topography keeps the DEM's own cells: the 73 by 34 DEM cells become 2482 points, whatever
# the model resolution is. ``topography.values_2d`` holds them as an array of shape
# (columns, rows, 3), with x, y and elevation in the last axis.

# %%
topography.values_2d.shape

# %%
# Computing the model and the geological map
# ------------------------------------------
# The model is computed as usual. The result now also holds the unit at each topography point.

# %%
gp.compute_model(geo_model)

# %%
# The geological map is a top-down plot of the section named ``'topography'``. Pass
# ``show_boundaries=False``: contact lines are not available on the map in the current
# ``gempy_viewer``. The plot has no legend here. The colours are ``LIAS`` dark blue, ``TRIAS``
# magenta, ``CARBO`` yellow and the ``basement`` green.

# %%
gpv.plot_2d(
    geo_model,
    section_names=["topography"],
    show_lith=True,
    show_boundaries=False,
    show_data=False,
)

# %%
# To see the terrain itself, plot the topography without the units. With ``show_topography=True``
# and ``show_lith=False``, the elevation is drawn as filled contours with a hillshade. The
# viewer titles this plot "Geological map" as well, but it shows elevation only.

# %%
gpv.plot_2d(
    geo_model,
    section_names=["topography"],
    show_topography=True,
    show_lith=False,
    show_boundaries=False,
    show_data=False,
)

# %%
# The 3D view
# -----------
# ``show_topography=True`` drapes the geological map over the terrain surface in 3D. The model
# block is hidden here; the fault and contact surfaces are drawn as meshes. The vertical
# scale is exaggerated 2 times (``ve=2``), and the z labels of the axes show the exaggerated
# values, not the real elevations.

# %%
gpv.plot_3d(
    geo_model,
    show_topography=True,
    show_lith=False,
    show_data=False,
    ve=2,
)

# %%
# Topography from arrays
# ----------------------
# If your elevations are not in a GeoTIFF (a CSV of survey points, a mesh, a DEM in another
# format), pass them as an array of shape (n, 3) with columns x, y and z to
# :func:`gempy.set_topography_from_arrays`. The points do not have to lie on a regular grid.
# GemPy builds a regular grid with the model's resolution in x and y over the model extent and
# takes, for each grid node, the elevation of the nearest point. The topography is therefore as
# coarse as the model grid, and if your points are sparser than that, it has steps.
#
# Here the points are the cell centres of the original DEM, as x, y, z rows.

# %%
with rasterio.open(path_dem) as dem:
    rows, columns = np.indices(dem.shape)
    xs, ys = dem.xy(rows, columns)
    dem_xyz = np.column_stack([np.ravel(xs), np.ravel(ys), dem.read(1).ravel()]).astype(
        float)

topography = gp.set_topography_from_arrays(geo_model.grid, dem_xyz)
print(f"topography grid (x, y, 3): {topography.values_2d.shape}",
      f"model regular grid resolution: {geo_model.grid.regular_grid.resolution}",
      sep="\n")

# %%
# The topography grid now has the model's resolution in x and y (32 by 16), where the file version
# kept the 73 by 34 DEM cells. Compute again to get the map for this topography.

# %%
gp.compute_model(geo_model)
gpv.plot_2d(
    geo_model,
    section_names=["topography"],
    show_lith=True,
    show_boundaries=False,
    show_data=False,
)

# %%
# The map is close to the one from the file, with coarser outlines. It uses the same colours:
# ``LIAS`` dark blue, ``TRIAS`` magenta, ``CARBO`` yellow and the ``basement`` green. In
# practice, use ``set_topography_from_file`` for GeoTIFFs, because it keeps the DEM's full
# resolution, and ``set_topography_from_arrays`` for everything else.
#
# Extent and DEM must match
# -------------------------
# The topography is a set of x, y, z points. The model extent is a box. GemPy does not check
# that the elevations belong to the region of the box, and it does not move or scale them. If the
# DEM and the extent describe different regions, you get no error, but no sensible map either.
#
# We can see this with the arrays function. Below, the DEM points are shifted 100 km east, so
# they lie entirely outside the model extent. ``set_topography_from_arrays`` still builds its
# grid over the model extent, and takes the elevation of the nearest shifted point for each node.

# %%
shifted_xyz = dem_xyz + np.array([100_000.0, 0.0, 0.0])
topography = gp.set_topography_from_arrays(geo_model.grid, shifted_xyz)

print(f"model x range:       {extent[:2]}",
      f"shifted DEM x range: {shifted_xyz[:, 0].min()} {shifted_xyz[:, 0].max()}",
      sep="\n")

# %%
# The map points stay inside the model, but their elevations are wrong. Every node takes the
# elevation of a cell at the western edge of the shifted DEM, so the terrain is a flat band in
# the west-east direction, and the units at the surface are not the ones of the real terrain.
# (The plot is titled "Geological map" by the viewer, but it shows elevation only.)

# %%
gpv.plot_2d(
    geo_model,
    section_names=["topography"],
    show_topography=True,
    show_lith=False,
    show_boundaries=False,
    show_data=False,
)

# %%
# The practical rule: compare ``dem.bounds`` with the extent before you set the topography. A
# DEM that is larger than the model is fine for the extent; with a file, ``crop_to_extent`` reads
# only part of the DEM. It takes ``[left, bottom, right, top]``, that is
# ``[xmin, ymin, xmax, ymax]``, which is *not* the order of the GemPy extent
# (``[xmin, xmax, ymin, ymax, zmin, zmax]``).
#
# Next steps
# ----------
# - 3D views in more detail: :ref:`sphx_glr_tutorials_b_fundamentals_e05_3d_visualization.py`
# - Grids, resolution and refinement: :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`
# - The full Ales model, with a finer model grid and a GPU-sized computation:
#   :ref:`sphx_glr_examples_real_Alesmodel.py`
# - Map contacts placed on a real DEM:
#   :ref:`sphx_glr_how_to_data_c03_map_contacts_on_a_dem.py`

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with.

# %%
from importlib.metadata import PackageNotFoundError, version

import pandas as pd


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "subsurface-terra", "rasterio")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
