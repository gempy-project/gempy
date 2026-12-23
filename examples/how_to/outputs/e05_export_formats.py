"""
Exporting to Other Software
===========================

Write the surfaces and the block model of a GemPy model to files that GIS, CAD, mine
planning software and simulators can open.

A computed model lives in memory. To use it elsewhere, you write files. This page
exports the surfaces as VTK, OBJ and STL, and the block model as a CSV table and a VTK
image data file. Every file is read back and compared with the model, because a file
that was written is not yet a file that is right. The model sits at map coordinates
(metres in a UTM-like frame), so the page also shows what that does to each format.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 1 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy pyvista pandas scipy

   **Beyond core GemPy:** ``pyvista`` (3D views and all file writers), ``pandas``
   (the CSV table), ``scipy`` (nearest-point checks)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the regular grid
   that the block model comes from, and :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`
   explains how the surface meshes are made. For exchange with the ``subsurface``
   library and OMF, see :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py`.
"""

# %%
# A model in map coordinates
# --------------------------
# Two gently dipping units sit above a basement. The extent is 600 m by 600 m at
# easting 500 000 m and northing 4 400 000 m, the way a survey delivers it. The model is
# built in the page, so it needs no downloads.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
from pathlib import Path

import gempy as gp
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree

X0, Y0 = 500_000.0, 4_400_000.0
EXTENT = [X0, X0 + 600, Y0, Y0 + 600, -300, 200]
RESOLUTION = [30, 30, 20]
CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
OUT = Path("e05_export_files")  # next to this page; not committed
OUT.mkdir(exist_ok=True)


# %%
# ``element`` makes one surface, and with it the unit named after it: four surface points and one orientation. The surface
# rises 0.1 m per metre towards the east.


# %%
def element(name, color, z0):
    gx, gy = np.meshgrid([X0 + 100, X0 + 500], [Y0 + 100, Y0 + 500])
    x, y = gx.ravel(), gy.ravel()
    points = gp.data.SurfacePointsTable.from_arrays(
        x=x, y=y, z=z0 + 0.1 * (x - X0 - 300), names=name
    )
    orientation = gp.data.OrientationsTable.from_arrays(
        np.array([X0 + 300.0]), np.array([Y0 + 300.0]), np.array([z0]),
        G_x=np.array([-0.1]), G_y=np.zeros(1), G_z=np.ones(1), names=name,
    )
    return gp.data.StructuralElement(
        name=name, color=color, surface_points=points, orientations=orientation
    )


# %%
# Two such elements in one group make the model. The group erodes what lies below, and
# the computed model is what the rest of the page exports.

# %%
group = gp.data.StructuralGroup(
    name="strata",
    elements=[element("upper", "#e5a03c", 0.0), element("lower", "#a1c349", -120.0)],
    structural_relation=gp.data.StackRelationType.ERODE,
)
frame = gp.data.StructuralFrame(
    structural_groups=[group], color_gen=gp.data.ColorsGenerator()
)
model = gp.create_geomodel(
    project_name="export",
    extent=EXTENT,
    resolution=RESOLUTION,
    structural_frame=frame,
)
gp.compute_model(model, CONFIG)

# %%
# Surfaces
# --------
# GemPy computes in a scaled internal frame, but each element of the model keeps its
# mesh in the coordinates of the input: ``element.vertices`` (n x 3) and
# ``element.edges``, the triangles, as rows of three vertex indices. Basement has no
# surface of its own, so it has no mesh. ``pyvista`` wants each triangle as a count
# followed by its indices, which ``np.insert`` adds.

# %%
surfaces = {}
for el in model.structural_frame.structural_elements:
    if el.vertices is None:
        continue
    faces = np.insert(el.edges, 0, 3, axis=1).ravel()
    surfaces[el.name] = pv.PolyData(el.vertices, faces)

# %%
# The size of each mesh and its extent in easting and elevation:

# %%
pd.DataFrame(
    {
        "triangles": [m.n_cells for m in surfaces.values()],
        "x min": [m.bounds[0] for m in surfaces.values()],
        "x max": [m.bounds[1] for m in surfaces.values()],
        "z min": [m.bounds[4] for m in surfaces.values()],
        "z max": [m.bounds[5] for m in surfaces.values()],
    },
    index=list(surfaces),
)

# %%
# The x range is in easting, not in the internal frame of the interpolation. These are
# the numbers a GIS or CAD program will see. The surfaces in 3D (E is easting, N
# northing). The thin sliver triangles in the meshes are normal for dual contouring.
# They are the triangles that STL's float32 snapping collapses, as shown below:

# %%
COLORS = {e.name: e.color for e in model.structural_frame.structural_elements}
plotter = pv.Plotter()
for name, mesh in surfaces.items():
    plotter.add_mesh(mesh, color=COLORS[name], show_edges=True, line_width=0.5)
plotter.add_axes(xlabel="E", ylabel="N", zlabel="z", line_width=3)
plotter.camera_position = "iso"
plotter.show()

# %%
# VTK, OBJ and STL
# ----------------
# ``PolyData.save`` picks the writer from the file extension. VTK PolyData (``.vtp``)
# keeps float64 and any point or cell arrays. OBJ and STL only hold geometry. STL also
# stores one solid per file. One file per surface keeps the three formats comparable
# and keeps the surface name in the file name, because OBJ and STL drop it.

# %%
written = {}
for name, mesh in surfaces.items():
    for ext in ("vtp", "obj", "stl"):
        path = OUT / f"{name}.{ext}"
        mesh.save(path)
        written[path.name] = path.stat().st_size
pd.Series(written, name="bytes").to_frame()

# %%
# Reading the files back
# ----------------------
# A file is checked by reading it with a different reader than the one that wrote
# it, and comparing numbers. Here each file is read, and every vertex of the model is
# matched to its nearest vertex in the file. The largest distance is the
# round-trip error in metres. The triangle count and the bounds are compared too.

# %%
rows = {}
for name, mesh in surfaces.items():
    for ext in ("vtp", "obj", "stl"):
        back = pv.read(OUT / f"{name}.{ext}")
        distance, _ = cKDTree(back.points).query(mesh.points)
        rows[f"{name}.{ext}"] = {
            "triangles": back.n_cells,
            "same count": back.n_cells == mesh.n_cells,
            "max vertex error (m)": distance.max(),
            "max bounds error (m)": np.abs(np.array(back.bounds) - mesh.bounds).max(),
        }
pd.DataFrame(rows).T

# %%
# ``.vtp`` and ``.obj`` reproduce the vertices exactly at this precision (the VTK OBJ
# writer prints coordinates at full double precision). STL is different. The format stores coordinates as
# 32-bit floats, which carry about seven significant digits. At a northing of 4 400 000 m
# the spacing between two representable numbers is 0.5 m, so the STL vertices move by
# up to 0.25 m. The shape is kept, but it is snapped to a coarse lattice, and the error
# grows with the distance from the origin. On the upper surface the snapping also
# merged some thin triangles: the file reads back with fewer triangles than the model.
#
# The remedy is to write a local frame. Subtract an origin that you keep with the
# project, write the shifted coordinates, and add the origin back in the importing
# software. The check below repeats the STL round trip on the shifted surfaces and
# adds the origin back before comparing.

# %%
ORIGIN = np.array([X0, Y0, 0.0])
rows = {}
for name, mesh in surfaces.items():
    local = mesh.copy()
    local.points = mesh.points - ORIGIN
    local.save(OUT / f"{name}_local.stl")
    back = pv.read(OUT / f"{name}_local.stl")
    distance, _ = cKDTree(back.points + ORIGIN).query(mesh.points)
    rows[f"{name}_local.stl"] = {"max vertex error (m)": distance.max()}
pd.DataFrame(rows).T

# %%
# What GemPy and ``subsurface`` write
# -----------------------------------
# The writers above are those of ``pyvista``, so the formats are the ones VTK writes.
# GemPy has no writers for these formats of its own; its own file format
# (``gp.save_model``) stores the model definition, not meshes for other software.
#
# GOCAD TSurf is not written here. The ``subsurface`` library has a *reader* for GOCAD
# TSurf files, but no writer, and GemPy has none either. If your software needs
# TSurf, import the OBJ or the VTK file there, or write the TSurf text yourself from
# the ``vertices`` and ``edges`` arrays above. The route through ``subsurface`` and OMF
# is in :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py`.

# %%
# The block model as a table
# --------------------------
# The block model is the lithology of every cell of the regular grid. ``lith_block``
# holds one integer per cell, in the same order as the cell centers in
# ``regular_grid.values``. The integers number the units in the order of the structural
# frame, and the basement comes last. ``structural_elements`` has the same order, which
# gives the names.

# %%
grid = model.grid.regular_grid
centers = grid.values
lith = model.solutions.raw_arrays.lith_block
names = {i + 1: e.name for i,
         e in enumerate(model.structural_frame.structural_elements)}

block = pd.DataFrame(
    {
        "x": centers[:, 0],
        "y": centers[:, 1],
        "z": centers[:, 2],
        "unit_id": lith.astype(int),
        "unit_name": pd.Series(lith.astype(int)).map(names),
    }
)
block.head()

# %%
# ``regular_grid.values`` are cell centers in the input coordinates. The extent runs
# from 500 000 to 500 600 m in x and the cells are 20 m wide, so the first center is at
# 500 010 m. The number of cells per unit:

# %%
block["unit_name"].value_counts().rename("cells").to_frame()

# %%
# ``to_csv`` writes the table. A fixed number of decimals keeps the file small and
# the coordinates exact to the millimetre.

# %%
block.to_csv(OUT / "block_model.csv", index=False, float_format="%.3f")
check = pd.read_csv(OUT / "block_model.csv")
pd.Series(
    {
        "rows": len(check),
        "same rows as the grid": len(check) == len(block),
        "same units": bool((check["unit_id"] == block["unit_id"]).all()),
        "max coordinate error (m)": float(
            np.abs(check[["x", "y", "z"]].to_numpy() - centers).max()
        ),
    },
    name="CSV round trip",
).to_frame()

# %%
# The block model as VTK image data
# ---------------------------------
# A regular grid also fits one VTK image data object (``.vti``): an origin, a cell size
# and one value per cell, with no coordinates stored per cell. It is the compact form
# for ParaView and for other software that reads VTK. ``ImageData`` takes the
# number of *points*, which is the number of cells plus one, and the corner of the
# model as its origin.
#
# One detail needs care. GemPy lists the cells with ``z`` changing fastest, while VTK
# expects ``x`` fastest. The array is reshaped to the grid and flattened in Fortran
# order to match.

# %%
cell_size = (grid.dx, grid.dy, grid.dz)
image = pv.ImageData(
    dimensions=np.array(RESOLUTION) + 1,
    spacing=cell_size,
    origin=(EXTENT[0], EXTENT[2], EXTENT[4]),
)
image.cell_data["unit_id"] = lith.reshape(RESOLUTION).ravel(order="F").astype(np.int32)
image.save(OUT / "block_model.vti")
image

# %%
# Reading the file back, the cell centers are rebuilt from the grid and compared with
# the centers GemPy gave, one cell at a time through the unit id:

# %%
back = pv.read(OUT / "block_model.vti")
back_centers = back.cell_centers().points
back_ids = back.cell_data["unit_id"]

# Look up each GemPy cell center in the file.
distance, index = cKDTree(back_centers).query(centers)
pd.Series(
    {
        "cells": back.n_cells,
        "same cell count": back.n_cells == len(lith),
        "max center error (m)": distance.max(),
        "units agree in every cell": bool((back_ids[index] == lith).all()),
        "bounds": tuple(round(b, 1) for b in back.bounds),
    },
    name="VTK image data round trip",
).to_frame()

# %%
# A picture of the file confirms that the units sit where the surfaces do. The block
# model is cut at northing 4 400 300 m (300 m into the model). Colours are upper
# (brown, top), lower (green, middle) and basement (dark blue, bottom). The black lines are the
# surfaces cut at the same place. The block follows them in steps one cell high, because each cell holds one
# unit.

# %%
plotter = pv.Plotter()
section = back.slice(normal="y", origin=(X0 + 300, Y0 + 300, -50))
cmap = [COLORS[n] for n in names.values()]
plotter.add_mesh(section, scalars="unit_id", cmap=cmap, show_scalar_bar=False)
for mesh in surfaces.values():
    line = mesh.slice(normal="y", origin=(X0 + 300, Y0 + 300, -50))
    plotter.add_mesh(line, color="k", line_width=4)
plotter.camera_position = [
    (X0 + 300, Y0 - 900, -50), (X0 + 300, Y0 + 300, -50), (0, 0, 1),
]
plotter.enable_parallel_projection()
plotter.add_axes(xlabel="E", ylabel="N", zlabel="z", line_width=3)
plotter.show()

# %%
# Which format for which software
# -------------------------------
# - **GIS and CAD:** OBJ or STL for the surfaces, with a local origin if you use STL.
#   A CSV of cell centers loads as a point layer.
# - **Mine planning and simulators:** the CSV block model is the most widely readable
#   form. Use the ``.vti`` file when the software reads VTK. A simulator with its own
#   cell numbering is better fed from the array ``lith_block`` and the grid sizes.
# - **ParaView and other VTK tools:** ``.vtp`` for the surfaces and ``.vti`` for the
#   block model. Both keep the coordinates in float64.
#
# The block-model sections assume a dense regular grid, as created here with
# ``resolution``. For an octree model, check what ``lith_block`` holds first.
#
# Check which axis order and unit the receiving program expects, and read one file
# back there before sending a large set.
#
# Exports with their own page: :ref:`sphx_glr_how_to_outputs_b02_structure_contour_maps.py`
# (GeoTIFF), :ref:`sphx_glr_how_to_outputs_f06_thermal_properties.py` (MOOSE) and
# :ref:`sphx_glr_tutorials_c_advanced_i09_meshes_to_modflow.py` (MODFLOW 6).

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with. The STL, OBJ and triangle-count
# findings above depend on the pyvista and VTK versions.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "numpy", "pandas", "scipy", "pyvista", "vtk")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
