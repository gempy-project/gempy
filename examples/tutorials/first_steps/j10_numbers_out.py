"""
Getting Numbers Out
===================

Which unit is at this point, how thick is it, how big is it, and where is the file

Plots are for looking. This page is for the numbers behind them. It builds a small model
from inline data and answers five questions with plain NumPy and pandas: which unit lies
at given points, what the lithology block looks like as a 3D array with real
coordinates, how large each unit is, how deep a surface lies below a point, and how to
write the results to disk. Terms such as *unit*, *surface* and *group* are in the
:doc:`/guides/glossary`.

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` explains the regular grid and
   the custom grid used below.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in a few seconds`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy pandas matplotlib pyvista

   **Beyond core GemPy:** ``pandas`` (tables and CSV), ``matplotlib`` (section and log
   plots), ``pyvista`` (mesh ray trace and VTK/OBJ files)
"""

# %%
# A small model to query
# ----------------------
# Three tilted units lie on a basement. Each surface rises 0.1 m per metre towards the
# east, so every number below can be checked by hand. Surface points mark the *bottom*
# of a unit. The units are in one group (called a "series" or "stack" in older pages and
# in API names such as ``map_stack_to_surfaces``). The first element of a group is the
# youngest. The data is built as in :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`:
# one table of surface points and one of orientations, each with all three unit names.

# %%
import copy
from pathlib import Path

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
EXTENT = [0, 1000, 0, 1000, 0, 500]
SLOPE = 0.1  # m of rise per m towards the east
BOTTOMS = {"sandstone": 350.0, "shale": 200.0, "limestone": 80.0}  # z at x = 500 m

# %%
# The input data are nine surface points per unit on a 3 x 3 grid in map view, raised
# towards the east by the slope, and one orientation per unit with the matching tilt.

# %%
x, y = (a.ravel() for a in np.meshgrid([100.0, 500.0, 900.0], [100.0, 500.0, 900.0]))
n_points = len(x)
surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=np.concatenate([x] * 3),
    y=np.concatenate([y] * 3),
    z=np.concatenate([z0 + SLOPE * (x - 500.0) for z0 in BOTTOMS.values()]),
    names=[n for n in BOTTOMS for _ in range(n_points)],
)
orientations = gp.data.OrientationsTable.from_arrays(
    x=np.full(3, 500.0), y=np.full(3, 500.0), z=np.array(list(BOTTOMS.values())),
    G_x=np.full(3, -SLOPE), G_y=np.zeros(3), G_z=np.ones(3), names=list(BOTTOMS),
)

# %%
# ``from_data_tables`` bundles the two tables into a structural frame. ``resolution``
# asks ``create_geomodel`` for a regular grid of 50 x 50 x 50 cells, which is what the
# lithology block below is stored on. ``refinement=4`` still sets the octree from which
# the surface meshes come. ``map_stack_to_surfaces`` puts the three units into one group,
# youngest first.

# %%
geo_model = gp.create_geomodel(
    project_name="numbers_out",
    extent=EXTENT,
    resolution=[50, 50, 50],
    refinement=4,
    structural_frame=gp.data.StructuralFrame.from_data_tables(
        surface_points, orientations),
)
gp.map_stack_to_surfaces(geo_model, {"strata": ("sandstone", "shale", "limestone")})
gp.compute_model(geo_model, CONFIG)

# %%
# GemPy adds a ``basement`` element below the last surface. The lithology block and the
# custom grid report units as integer ids. Id ``k`` is element ``k - 1`` of
# ``structural_elements_filtered``, so the ids start at 1 and the basement comes last. A
# small lookup turns an id into a name:

# %%
elements = geo_model.structural_frame.structural_elements_filtered
names = [e.name for e in elements]
id_to_name = {i + 1: n for i, n in enumerate(names)}
id_to_name

# %%
# Which unit is at these points?
# ------------------------------
# ``gp.compute_model_at`` evaluates the model at any ``(n, 3)`` array of x, y, z
# coordinates and returns one unit id per point. It replaces the model's grid with the
# points you give and prints a warning about it, so the calls below use a copy. The
# warning is harmless here because ``geo_model`` keeps its own grid.
#
# The function replaces two things, not one. After ``gp.compute_model_at(model, points)``
# the active grids are the custom grid only, and ``model.solutions`` is the result of that
# computation: ``lith_block`` is empty, and ``gempy_viewer.plot_2d`` on that model raises
# an ``AttributeError``. To plot it again, call ``gp.set_active_grid(model.grid,
# [gp.data.Grid.GridTypes.DENSE], reset=True)`` (``DENSE`` because this page uses a
# ``resolution``) and compute again. The returned ids are floats, hence the ``int()``
# below.

# %%
query = pd.DataFrame(
    {
        "x": [500.0, 500.0, 500.0, 500.0, 900.0, 900.0, 100.0],
        "y": [500.0, 500.0, 500.0, 500.0, 200.0, 200.0, 800.0],
        "z": [450.0, 300.0, 150.0, 20.0, 420.0, 330.0, 330.0],
    }
)
probe = copy.deepcopy(geo_model)
unit_ids = gp.compute_model_at(probe, query[["x", "y", "z"]].to_numpy(), CONFIG)

query["unit"] = [id_to_name[int(i)] for i in unit_ids]
query

# %%
# The first four rows go down one vertical line at ``x = 500 m``, where the bottoms of
# the units are at 350, 200 and 80 m. The last three rows show the tilt. At ``x = 900 m``
# the surfaces are 40 m higher, so the sandstone bottom is at 390 m: ``z = 420`` is
# sandstone and ``z = 330`` is shale. At ``x = 100 m`` the sandstone bottom is at 310 m,
# so ``z = 330`` is sandstone.

# %%
# To get the units at points and keep the regular grid, add the points as a custom grid
# without resetting the active grids. The dense grid stays active next to it, so one
# ``compute_model`` fills both ``lith_block`` and ``raw_arrays.custom``. This is done on a
# copy so that the model used in the rest of the page does not change:

# %%
both = copy.deepcopy(geo_model)
gp.set_custom_grid(both.grid, query[["x", "y", "z"]].to_numpy())
gp.compute_model(both, CONFIG)
both.solutions.raw_arrays.custom.astype(int), both.solutions.raw_arrays.lith_block.size

# %%
# The second number is the size of ``lith_block``: 125000 = 50 x 50 x 50 cells of the
# regular grid, so the block is filled. The ``Active grids`` line printed by
# ``gp.set_custom_grid`` is expected.

# %%
# Both routes above recompute the model. To read units, or the depth of contacts along a
# hole, from a model that is already computed, without a new solve, see
# :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`. The grid types and how they
# combine are in :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`, and a worked
# use of points along a deviated well is in
# :ref:`sphx_glr_how_to_questions_e05_plan_a_deviated_well.py`.

# %%
# The lithology block as a 3D array
# ---------------------------------
# On a regular grid, ``compute_model`` stores the lithology as a flat array in
# ``solutions.raw_arrays.lith_block``. Cells are ordered with z changing fastest, then y,
# then x, so ``reshape`` with the grid resolution gives an array indexed ``[ix, iy, iz]``.
# ``grid.regular_grid.values`` holds the matching cell-centre coordinates.

# %%
grid = geo_model.grid.regular_grid
block = geo_model.solutions.raw_arrays.lith_block.reshape(grid.resolution).astype(int)
cell_xyz = grid.values.reshape(*grid.resolution, 3)
block.shape, cell_xyz.shape

# %%
# Cell sizes and the coordinates of the first and last cell centre:

# %%
dx, dy, dz = grid.dx_dy_dz
dx, dy, dz, cell_xyz[0, 0, 0], cell_xyz[-1, -1, -1]

# %%
# To read the unit at a real coordinate, turn the coordinate into a cell index. This
# repeats the query above from the block instead of from a new computation, so it is
# limited to the cell size:

# %%
xmin, _, ymin, _, zmin, _ = EXTENT
ix = np.floor((query["x"] - xmin) / dx).astype(int)
iy = np.floor((query["y"] - ymin) / dy).astype(int)
iz = np.floor((query["z"] - zmin) / dz).astype(int)
from_block = [id_to_name[i] for i in block[ix, iy, iz]]
list(from_block) == list(query["unit"])

# %%
# A section through the block, drawn with real coordinates:

# %%
cmap = ListedColormap([e.color for e in elements])
y_index = int(np.floor((500.0 - ymin) / dy))
fig, ax = plt.subplots()
ax.imshow(
    block[:, y_index, :].T, origin="lower",
    extent=[EXTENT[0], EXTENT[1], EXTENT[4], EXTENT[5]],
    cmap=cmap, vmin=0.5, vmax=len(names) + 0.5, aspect="equal",
)
ax.scatter(query["x"], query["z"], c="black", s=20)
ax.set(xlabel="x (m)", ylabel="z (m)",
       title="Lithology block at y = 500 m; dots are the query points")
ax.legend(
    handles=[Patch(color=e.color, label=e.name) for e in elements],
    loc="upper left", bbox_to_anchor=(1.01, 1.0),
)

# %%
# Volume per unit
# ---------------
# Each cell has the volume ``dx * dy * dz``. Counting the cells of a unit and
# multiplying gives its volume. The result is approximate: the block is a staircase of
# cells, so a cell on a boundary belongs wholly to one unit. The error shrinks with the
# cell size. Here the surfaces are planes, so the exact values are known and the table
# shows the difference.

# %%
cell_volume = dx * dy * dz
counts = np.bincount(block.ravel(), minlength=len(names) + 1)[1:]
# thickness (m) times the 1000 x 1000 m footprint; the units do not leave the box
exact = {
    "sandstone": (EXTENT[5] - BOTTOMS["sandstone"]) * 1e6,
    "shale": (BOTTOMS["sandstone"] - BOTTOMS["shale"]) * 1e6,
    "limestone": (BOTTOMS["shale"] - BOTTOMS["limestone"]) * 1e6,
    "basement": BOTTOMS["limestone"] * 1e6,
}
volumes = pd.DataFrame(
    {"cells": counts, "volume_m3": counts * cell_volume,
     "exact_m3": [exact[n] for n in names]},
    index=names,
)
volumes["difference_percent"] = 100 * (volumes["volume_m3"] / volumes["exact_m3"] - 1)
volumes

# %%
# The four volumes add up to the volume of the model box, 5e8 cubic metres:

# %%
volumes["volume_m3"].sum()

# %%
# For sealed, mesh-based volumes
# and tonnage see :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py`.

# %%
# Depth of a surface below a point
# --------------------------------
# A pseudo-borehole is a vertical line of points read like a drill log. Put a custom
# grid on the line, compute, and look for the points where the unit changes. The depth
# resolution is the point spacing, 1 m here. Depth is measured from the top of the model
# box, ``z = 500 m``, because this model has no topography.

# %%
well_x, well_y = 700.0, 300.0
z_line = np.arange(EXTENT[5] - 0.5, EXTENT[4], -1.0)  # 499.5, 498.5, ... 0.5
line = np.column_stack([np.full_like(z_line, well_x), np.full_like(z_line, well_y),
                        z_line])
log = gp.compute_model_at(copy.deepcopy(geo_model), line, CONFIG).astype(int)

# %%
# The first point of each run of equal ids is the top of a unit; the last is its bottom.

# %%
change = np.flatnonzero(np.diff(log)) + 1
starts = np.r_[0, change]
stops = np.r_[change, len(log)]
borehole = pd.DataFrame(
    {
        "unit": [id_to_name[log[s]] for s in starts],
        "top_depth_m": EXTENT[5] - (z_line[starts] + 0.5),
        "bottom_depth_m": EXTENT[5] - (z_line[stops - 1] - 0.5),
    }
)
borehole["thickness_m"] = borehole["bottom_depth_m"] - borehole["top_depth_m"]
borehole

# %%
# By hand, at ``x = 700 m`` each surface is 20 m above its value at ``x = 500 m``. The
# bottoms are at 370, 220 and 100 m elevation, which is depth 130, 280 and 400 m. The
# table gives exactly these values. In general the 1 m point spacing is the limit. The
# first and last rows are cut by the box: sandstone starts at the top of the box and the
# basement ends at its bottom, so their thicknesses are only the parts inside the box.
#
# The log as a column, with the surfaces marked:

# %%
fig, ax = plt.subplots()
ax.imshow(
    log[::-1, None], origin="lower", extent=[0, 1, EXTENT[4], EXTENT[5]],
    cmap=cmap, vmin=0.5, vmax=len(names) + 0.5, aspect="auto",
)
ax.set_xticks([])
ax.set_ylabel("z (m)")
ax.set_title(f"Pseudo-borehole at x = {well_x:.0f} m, y = {well_y:.0f} m")
for row in borehole.itertuples():
    if row.Index > 0:
        ax.axhline(EXTENT[5] - row.top_depth_m, color="black", lw=0.8)
    ax.text(0.5, EXTENT[5] - 0.5 * (row.top_depth_m + row.bottom_depth_m), row.unit,
            ha="center", va="center")

# %%
# A second route reads the same depths from the surface meshes. Each element that has a
# surface keeps its mesh in real coordinates as ``vertices`` and ``edges`` (triangle
# corner indices); the basement has none. A ray from the top of the box down through the
# well meets each mesh at the surface, with no dependence on a point spacing. Because the
# mesh is a triangulation of the surface, it is as accurate as the mesh, not exact.

# %%
meshes = {
    e.name: pv.PolyData.from_regular_faces(e.vertices, e.edges)
    for e in elements if e.vertices is not None
}
rows = []
for name, mesh in meshes.items():
    hits, _ = mesh.ray_trace([well_x, well_y, EXTENT[5]], [well_x, well_y, EXTENT[4]])
    rows.append({"surface": f"bottom of {name}", "depth_m": EXTENT[5] - hits[0, 2]})
pd.DataFrame(rows)

# %%
# Saving the results
# ------------------
# A table of points and units goes to CSV with pandas. The block can be written as a
# table of cell centres and unit names.

# %%
points_csv = Path("numbers_out_points.csv")
query.to_csv(points_csv, index=False)
print(points_csv.read_text())

# %%
block_csv = Path("numbers_out_block.csv")
cells = pd.DataFrame(cell_xyz.reshape(-1, 3), columns=["x", "y", "z"])
cells["unit"] = [id_to_name[i] for i in block.ravel()]
cells.to_csv(block_csv, index=False)
cells.shape

# %%
# Each surface mesh is a ``pyvista.PolyData`` and is saved by file extension: ``.vtk``
# for ParaView and ``.obj`` for most 3D tools. The coordinates are the real model
# coordinates. Meshes, their options and watertight versions are the subject of
# :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`. Other formats and other
# software are the subject of
# :ref:`sphx_glr_how_to_outputs_e05_export_formats.py`.

# %%
mesh_files = []
for name, mesh in meshes.items():
    for suffix in (".vtk", ".obj"):
        path = Path(f"numbers_out_{name}{suffix}")
        mesh.save(path)
        mesh_files.append(path)
[p.name for p in mesh_files]

# %%
# Read one back to check that the coordinates survived:

# %%
pv.read(mesh_files[0]).bounds

# %%
# Remove the files this page created:

# %%
for path in [points_csv, block_csv, *mesh_files]:
    path.unlink(missing_ok=True)

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "pandas", "matplotlib", "pyvista")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
