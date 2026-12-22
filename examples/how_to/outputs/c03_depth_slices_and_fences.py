"""
Depth Slices and Fence Diagrams
===============================

Map views at fixed elevations and one connected section along a bent line, for a report

A geological map shows one surface, the topography. Two other views are standard in reports:
*depth slices* (a map of the units at a chosen elevation, which shows where faults offset a
unit at depth) and a *fence diagram* (vertical sections along a polyline that bends to
cross the structures). This page builds both for the Ales model (three faults, real DEM):
a figure with three slices, one continuous fence panel, a 3D fence, and the files other
people ask for (a GeoTIFF of a slice and a CSV of the fence). The grid mechanics behind
it, custom-grid segments and sections, are explained on
:ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.

If a term is new, see the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 30 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer rasterio scipy pyvista matplotlib

   **Beyond core GemPy:** ``rasterio`` (reads the DEM and writes the GeoTIFF),
   ``scipy`` (``RegularGridInterpolator`` samples the DEM), ``pyvista`` (3D fence),
   ``gempy_viewer`` (built-in 2D plots)
"""

# %%
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pyvista as pv
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import RegularGridInterpolator

import gempy as gp
import gempy_viewer as gpv

# %%
# The model
# ---------
# The model is the one of :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`:
# surface points and orientations of three units (``TRIAS``, ``LIAS``, ``CARBO``) and
# three faults, with the DEM that ships with the GemPy repository (no download). Faults
# form groups of their own and come first in the mapping. The unit colours are set once,
# so that every figure below uses them.
#
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.
#
# The regular grid here is deliberately small (``[44, 21, 13]``). A model needs a regular
# grid, but this page switches it off below and evaluates only the points it asks for.

# %%
data_dir = os.path.abspath("../../data/input_data/AlesModel")
extent = [729500, 751500, 1913400, 1923700, -1800, 800]

geo_model = gp.create_geomodel(
    project_name="Ales",
    extent=extent,
    resolution=[44, 21, 13],
    refinement=1,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=os.path.join(data_dir, "2018_orient_clust_n_init5_0.csv"),
        path_to_surface_points=os.path.join(data_dir, "2018_interf.csv"),
    ),
)

# %%
# The mapping creates the groups. The order matters: the three faults are listed first, so
# they cut the two series below them.

# %%
_ = gp.map_stack_to_surfaces(
    geo_model,
    {
        "fault_left": "fault_left",
        "fault_right": "fault_right",
        "fault_lr": "fault_lr",
        "Trias_Series": ("TRIAS", "LIAS"),
        "Carbon_Series": "CARBO",
    },
    remove_unused_series=True,
)

# %%
# The fault groups are then flagged as faults, and each unit gets its colour.

# %%
frame = geo_model.structural_frame
gp.set_is_fault(
    geo_model,
    [frame.get_group_by_name(n) for n in ("fault_left", "fault_right", "fault_lr")]
)
frame.get_element_by_name("LIAS").color = "#015482"
frame.get_element_by_name("TRIAS").color = "#9f0052"
frame.get_element_by_name("CARBO").color = "#ffbe00"

# %%
# The DEM and the line of section
# -------------------------------
# The DEM gives the ground surface. We only need it to draw the ground profile and to
# blank points above the ground, so we read it with ``rasterio`` and sample it with an
# interpolator, instead of adding a topography grid to the model (which would make the
# computation slower). The file has no coordinate reference system.
#
# The fence has four vertices A, B, C and D. They were chosen from the map of this
# model so that the line crosses all three faults. The bends make the line cross the
# faults at different angles, which one straight section cannot do.

# %%
with rasterio.open(os.path.join(data_dir, "_cropped_DEM_coarse.tif")) as dem:
    elevation = dem.read(1).astype(float)
    dem_transform = dem.transform
    print("DEM cells:", elevation.shape, "cell size:", dem.res, "CRS:", dem.crs)

# Cell centres, rows run from north to south in a GeoTIFF
dem_x = dem_transform.c + (np.arange(elevation.shape[1]) + 0.5) * dem_transform.a
dem_y = dem_transform.f + (np.arange(elevation.shape[0]) + 0.5) * dem_transform.e
dem_interp = RegularGridInterpolator(
    (dem_y[::-1], dem_x), elevation[::-1], bounds_error=False, fill_value=None
)


def ground(x, y):
    """DEM elevation at x, y (extrapolated linearly beyond the outer cell centres)."""
    return dem_interp(np.column_stack([np.asarray(y), np.asarray(x)]))


# %%
# The vertices of the fence, with the ground elevation under each of them.

# %%
vertices = {"A": (731000.0, 1915000.0), "B": (738000.0, 1921000.0),
            "C": (744000.0, 1915500.0), "D": (750000.0, 1921500.0)}
vertex_table = pd.DataFrame.from_dict(vertices, orient="index", columns=["x", "y"])
vertex_table["ground (m)"] = ground(vertex_table["x"], vertex_table["y"])
print(f"ground elevation: {elevation.min():.0f} to {elevation.max():.0f} m")
vertex_table.round().astype(int)

# %%
# Slices and fence in one grid
# ----------------------------
# Both views are sets of points where GemPy evaluates the model.
#
# * **Slices.** A *custom grid* holds any list of points. Giving it a dictionary, one entry
#   per slice, makes each slice a named segment, so the results can be split by name
#   afterwards. The three slices (z = 0, -500 and -1000 m) lie on a 200 m lattice, about
#   110 x 51 points each.
# * **Fence.** A *section grid* holds one section per entry, each with its two end
#   points and a resolution ``[points along the line, points in depth]``. One section per
#   leg of the line gives three sections that share their end points. The number of points
#   along each leg is proportional to its length (about 100 m apart).
#
# ``set_section_grid`` needs the regular grid to read the vertical extent, so it is called
# first. ``set_active_grid(..., reset=True)`` then switches every grid off except the two we
# want, so the regular grid is not evaluated.

# %%
dx = 200.0
xs = np.arange(extent[0] + dx / 2, extent[1], dx)
ys = np.arange(extent[2] + dx / 2, extent[3], dx)
X, Y = np.meshgrid(xs, ys, indexing="ij")  # shape (nx, ny)
slice_depths = {"z = 0 m": 0.0, "z = -500 m": -500.0, "z = -1000 m": -1000.0}
slice_points = {
    name: np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
    for name, z in slice_depths.items()
}

# %%
# One section per leg of the fence. The table shows the length of each leg and the number
# of points it gets.

# %%
legs = [("A-B", "A", "B"), ("B-C", "B", "C"), ("C-D", "C", "D")]
n_z = 80
section_dict, leg_length = {}, {}
for name, a, b in legs:
    length = float(np.hypot(*(np.subtract(vertices[b], vertices[a]))))
    leg_length[name] = length
    n_along = int(round(length / 100.0)) + 1
    section_dict[name] = (vertices[a], vertices[b], [n_along, n_z])
pd.DataFrame(
    [(round(leg_length[name]), *res) for name, (_, _, res) in section_dict.items()],
    index=list(section_dict), columns=["length (m)", "points along", "points in depth"],
)

# %%
# Both sets of points go to the grid of the model, and only those two grids stay active.

# %%
gp.set_section_grid(geo_model.grid, section_dict)
gp.set_custom_grid(geo_model.grid, slice_points)
# Keep only these two grids active: the regular grid is not evaluated
gp.set_active_grid(
    geo_model.grid, [gp.data.Grid.GridTypes.CUSTOM, gp.data.Grid.GridTypes.SECTIONS],
    reset=True
)

print("slice points:", geo_model.grid.custom_grid.length,
      "| section points:", len(geo_model.grid.sections.values))

# %%
# One computation
# ---------------
# The surfaces are not needed for slices or sections, so mesh extraction is switched off.
# The Ales model is sensitive to precision: ``dtype="float64"`` is set explicitly.

# %%
geo_model.interpolation_options.mesh_extraction = False
gp.compute_model(
    geo_model,
    engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.numpy, dtype="float64"
    ),
)

# %%
# Reading the results
# -------------------
# Results on the custom grid and on the sections are stored in ``raw_arrays``, in the order
# of the points. ``custom_grid.split`` cuts the custom-grid result into the named slices.
# For the sections, the array is one flat run of consecutive blocks, one per section, of
# ``n_along * n_z`` values; ``get_section_args`` gives the start and end of each block. The
# points of a section are ordered along the line first, so the block reshapes to
# ``(n_along, n_z)``.
#
# The values are unit ids as floats. After rounding, id *k* is the *k*-th element of
# ``structural_elements_filtered``: the three faults come first (ids 1 to 3), then the
# units. Read this list *after* computing: ``compute_model`` sorts the surfaces inside
# a group by their scalar values, so the order in the mapping, ``("TRIAS", "LIAS")``,
# becomes ``LIAS`` (id 4), ``TRIAS`` (id 5), ``CARBO`` and ``basement``.

# %%
elements = frame.structural_elements_filtered
print([(k + 1, e.name) for k, e in enumerate(elements)])

# %%
# The custom-grid result splits into the three slices by name. The set of ids in each
# slice already tells which units reach that elevation.

# %%
raw = geo_model.solutions.raw_arrays
slice_ids = {
    name: np.rint(v).astype(int).reshape(X.shape)
    for name, v in geo_model.grid.custom_grid.split(raw.custom).items()
}
print({name: np.unique(v).tolist() for name, v in slice_ids.items()})

# %%
# For the sections we keep the ids and also the coordinates of the points, both in the
# ``(n_along, n_z)`` shape of each leg.

# %%
sections_grid = geo_model.grid.sections
section_ids, section_xyz = {}, {}
for name, _, _ in legs:
    start, stop = sections_grid.get_section_args(name)
    n_along = sections_grid.resolution[list(sections_grid.names).index(name)][0]
    section_ids[name] = np.rint(raw.sections[start:stop]).astype(int).reshape(
        n_along, n_z)
    section_xyz[name] = sections_grid.values[start:stop].reshape(n_along, n_z, 3)

# %%
# Fault traces. Every evaluated point, on the custom grid and on the sections too, also
# has the scalar field of each fault. The trace of a fault is the contour of that field
# at the value of the fault surface (``scalar_field_at_interface``).

# %%
centers = geo_model.solutions.octrees_output[-1].outputs_centers
fault_names = [e.name for e in elements[:3]]
fault_levels = [e.scalar_field_at_interface for e in elements[:3]]
fault_slices, fault_sections = [], []
for k in range(3):
    field = np.asarray(centers[k].scalar_fields.exported_fields.scalar_field)
    by_name = geo_model.grid.custom_grid.split(field[centers[k].grid.custom_grid_slice])
    fault_slices.append({name: v.reshape(X.shape) for name, v in by_name.items()})
    sec_field = field[centers[k].grid.sections_slice]
    fault_sections.append({
        name: sec_field[slice(*sections_grid.get_section_args(name))].reshape(-1, n_z)
        for name, _, _ in legs
    })

# %%
# The colours and legend entries are shared by the 2D figures. The legend lists the units
# and the fault traces; faults are not units and do not appear as ids in the result.

# %%
colors = [e.color for e in elements]
cmap = ListedColormap(colors)  # id k -> colour index k - 1
norm_kw = dict(cmap=cmap, vmin=0.5, vmax=len(colors) + 0.5, interpolation="nearest")
legend_handles = [Patch(color=e.color, label=e.name) for e in elements[3:]]
legend_handles.append(Line2D([], [], color="k", lw=1.5, label="fault trace"))
fence_line = Line2D([], [], color="k", ls="--", lw=1, label="fence line")

# %%
# The quick way, for comparison
# -----------------------------
# ``gpv.plot_2d(geo_model, direction="z", position=...)`` draws a horizontal slice too, but
# it snaps ``position`` to the nearest layer of the *regular* grid, so it needs a dense
# regular grid, which is what we avoided here. The exact slices above can be at any elevation. See
# :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`. For the viewer's 2D plots in
# general see :ref:`sphx_glr_tutorials_b_fundamentals_d04_2d_visualization.py`.
#
# Figure 1: three depth slices
# ----------------------------
# Each slice is a map of the unit at that elevation, with the line of the fence drawn on it.
# Faults are not units, so they never appear as an id in a slice. They are drawn as black
# lines instead: each fault has its own scalar field, evaluated at the same points, and the
# line is the contour of that field at the value of the fault surface (see above). Where
# such a line crosses a unit, the unit is offset. A point
# is blanked if the ground is below the slice elevation there (the rock was eroded away,
# so it does not exist). The lowest ground in this DEM is above 100 m, so no point of
# these three slices is blanked; the mask stays in the code because a slice at, say, 300 m
# would need it.

# %%
ground_xy = ground(X.ravel(), Y.ravel()).reshape(X.shape)
pd.Series({name: int((ground_xy < z).sum()) for name, z in slice_depths.items()},
          name="points above ground")

# %%
# Every map gets the same annotations: the fence line with its vertices and the name of
# the slice.

# %%
def label_slice(ax, name):
    """Fence line, vertex letters, slice name and axis format of one map."""
    px, py = zip(*vertices.values())
    ax.plot(px, py, "k--", lw=1)
    for label, (x, y) in vertices.items():
        ax.text(x, y, label, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=1, alpha=0.8))
    ax.text(0.02, 0.97, name, transform=ax.transAxes, va="top",
            bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_ylabel("y (m)")


# %%
# One map is the blanked unit ids with the three fault contours on top.

# %%
def plot_slice(ax, name, z):
    """Units where the rock exists, fault traces, then the annotations."""
    ids = np.ma.masked_where(ground_xy < z, slice_ids[name])
    ax.imshow(ids.T, origin="lower", extent=extent[:4], **norm_kw)
    for k in range(3):
        ax.contour(X, Y, fault_slices[k][name], levels=[fault_levels[k]], colors="k",
                   linestyles="solid", linewidths=1.5)
    label_slice(ax, name)


# %%
# The three maps share the x axis and one legend.

# %%
fig, axes = plt.subplots(3, 1, sharex=True, layout="constrained")
for ax, (name, z) in zip(axes, slice_depths.items()):
    plot_slice(ax, name, z)
axes[-1].set_xlabel("x (m)")
fig.legend(handles=[*legend_handles, fence_line], loc="outside right center",
           frameon=False)
plt.show()

# %%
# The pattern changes strongly with depth. At z = 0 m ``LIAS``, ``TRIAS``, ``CARBO`` and
# ``basement`` all occur. At -500 m ``CARBO`` remains in two patches, a small ``TRIAS``
# patch is left in the north-east corner, and at -1000 m the whole map is ``basement``.
# The Ales model is unstable where data are sparse (see the note on the
# :ref:`Alesmodel gallery page <sphx_glr_examples_real_Alesmodel.py>`), so the large
# extent of ``basement`` at depth reflects the
# data and the interpolation and is not a geological interpretation. The slices here show
# how to get the maps, not what the geology of the basin is.
#
# Figure 2: the fence as one panel
# --------------------------------
# The three sections are separate arrays, but the line is one line. We plot them in one axis
# with the cumulative distance along A-B-C-D as x. Vertical dashed lines and letters mark
# the bends, and the ground profile from the DEM is drawn along the top and everything above
# it is blanked. The faults are drawn as black lines below the ground, from the fault fields on the section
# points, in the same way as on the slices.

# %%
def draw_faults(ax, along, z, above_ground, name):
    """Fault traces of one leg, only where a fault crosses it below the ground."""
    for k in range(3):
        field = np.ma.masked_where(above_ground, fault_sections[k][name])
        if field.min() < fault_levels[k] < field.max():
            ax.contour(along, z, field.T, levels=[fault_levels[k]], colors="k",
                       linewidths=1.5, linestyles="solid")


# %%
# Each leg is drawn at its place along the line: ``offset`` is the length of the legs
# before it.

# %%
def draw_leg(ax, name, offset):
    """Units, ground profile and fault traces of one leg."""
    xyz = section_xyz[name]
    along = offset + np.hypot(xyz[:, 0, 0] - xyz[0, 0, 0], xyz[:, 0, 1] - xyz[0, 0, 1])
    z = xyz[0, :, 2]
    gz = ground(xyz[:, 0, 0], xyz[:, 0, 1])
    above_ground = z[None, :] > gz[:, None]
    ids = np.ma.masked_where(above_ground, section_ids[name])
    ax.pcolormesh(along, z, ids.T, cmap=cmap, vmin=0.5, vmax=len(colors) + 0.5,
                  shading="nearest")
    ax.plot(along, gz, "k-", lw=1.2)
    draw_faults(ax, along, z, above_ground, name)


# %%
# The three legs go one after the other into the same axis, and the positions of the
# bends are kept for the dashed lines.

# %%
offset = 0.0
fig, ax = plt.subplots(layout="constrained")
bend_positions = [0.0]
for name, _, _ in legs:
    draw_leg(ax, name, offset)
    offset += leg_length[name]
    bend_positions.append(offset)
ymin, ymax = extent[4], 900
for pos, label in zip(bend_positions, "ABCD"):
    ax.axvline(pos, color="k", ls="--", lw=0.8)
    ax.text(pos, ymax, label, ha="center", va="bottom")
ax.set(ylim=(ymin, ymax), xlabel="distance along A-B-C-D (m)", ylabel="elevation (m)")
ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
          frameon=False)
plt.show()

# %%
# The panel is continuous in distance, but the direction of the line changes at B and C, so
# a dip that you read from the panel is an apparent dip, in the plane of each leg, and
# changes at a bend even if the rock does not. This is a property of any fence diagram.
# The units are drawn with 100 m horizontal and about 33 m vertical spacing, so the contacts
# and the fault lines are stair-stepped.
#
# The built-in route
# ------------------
# ``gpv.plot_2d`` with ``section_names`` draws the same sections as one panel per leg, and
# ``plot_section_traces`` shows the line on the map. ``show_data=False`` leaves out the input
# points: for named sections the viewer measures the distance of each point to a line
# through the coordinate origin, not to the section (the points are not shifted by the
# start of the section), so it would draw the wrong points on every leg.
# The ground is not drawn on these panels (the sections were computed without a
# topography grid), so the units continue above the ground there. That part is
# extrapolation and has no meaning: compare the colours above the ground with the panel
# above, where it is blanked. The title of the map ("Cell Number: -1 Direction: z") is the
# viewer's default text.

# %%
# The viewer reads the vertical extent from the regular grid, so that grid is switched on again
# for plotting only (nothing is recomputed; the section results are already stored)
gp.set_active_grid(geo_model.grid, [gp.data.Grid.GridTypes.DENSE])
gpv.plot_2d(geo_model, section_names=["A-B", "B-C", "C-D"], show_data=False)

# %%
gpv.plot_section_traces(geo_model)
plt.gca().ticklabel_format(useOffset=False, style="plain")

# %%
# Figure 3: the fence in 3D
# -------------------------
# Each section is a surface made of its points: a ``pyvista.StructuredGrid`` built from the
# ``(n_along, n_z)`` array of coordinates, with the unit id as point data. A slice is a
# structured grid at constant z. The vertical axis is stretched twice (``zscale`` 2) so the
# sections do not look flat; a text on the figure says so. Ids are drawn with the same
# colours as the
# 2D figures.

# %%
def structured(x, y, z, ids):
    grid = pv.StructuredGrid(x, y, z)
    grid.point_data["unit"] = ids.ravel(order="F").astype(float)
    return grid


def section_mesh(name):
    """The surface of one leg, without the part above the ground."""
    xyz = section_xyz[name]
    gz = ground(xyz[:, 0, 0], xyz[:, 0, 1])
    ids = np.where(xyz[:, :, 2] > gz[:, None], np.nan, section_ids[name])
    grid = structured(xyz[..., 0], xyz[..., 1], xyz[..., 2], ids)
    return grid.threshold(value=(0.5, 99))


# %%
# The scene holds the three sections and, half transparent, the slice at -500 m.

# %%
pl = pv.Plotter()
mesh_kw = dict(scalars="unit", cmap=colors, clim=[0.5, len(colors) + 0.5],
               show_scalar_bar=False, categories=False)
for name, _, _ in legs:
    pl.add_mesh(section_mesh(name), **mesh_kw)
z_show = -500.0
slice_mesh = structured(X, Y, np.full(X.shape, z_show), slice_ids["z = -500 m"])
pl.add_mesh(slice_mesh, opacity=0.35, **mesh_kw)
pl.set_scale(zscale=2)
pl.add_axes(xlabel="x (east)", ylabel="y (north)", zlabel="z (elevation)")
pl.add_text("Vertical exaggeration x2", position="upper_left", font_size=10)
pl.camera_position = "xz"
pl.camera.elevation = 25
pl.show()

# %%
# The 3D view shows the three sections standing on the line and the slice at -500 m
# below them. Use it to check that the panels and slices agree: the ``CARBO`` patch of
# the slice meets the sections where the slice map showed it crossing the line.
#
# Export: a slice as GeoTIFF and the fence as CSV
# -----------------------------------------------
# A slice is a raster of unit ids. A GeoTIFF stores rows from north to south, and the slice
# array is indexed ``[x, y]`` with y increasing northwards, so we transpose it and flip
# the rows. The cell size is the 200 m lattice and the origin is the north-west corner of
# the lattice, half a cell outside the first point. Ids are written as ``int16`` and
# ``-1`` marks no data. The Ales DEM has no coordinate reference system, so the GeoTIFF has
# none either (``crs=None``): a GIS will place it on a plane that you have to assign.
#
# The fence goes to a table with one row per point: the distance along A-B-C-D, the
# elevation and the unit id. The shared vertices appear twice, once from each leg.
#
# The files go into a temporary folder and are deleted at the end of the page. The same
# raster rule, with a worked example, is on
# :ref:`sphx_glr_how_to_outputs_b02_structure_contour_maps.py`.
#
# See also: :ref:`sphx_glr_tutorials_first_steps_i09_looking_at_results.py` for quick sections and maps, and
# :ref:`sphx_glr_how_to_questions_h08_tunnel_alignment.py` for a section along
# a route.

# %%
out_dir = Path(tempfile.mkdtemp(prefix="gempy_slices_")).resolve()

array = slice_ids["z = -500 m"].T[::-1].astype("int16")  # rows north to south
north = extent[2] + dx * len(ys)
transform = from_origin(extent[0], north, dx, dx)
tif_path = out_dir / "slice_z-500.tif"
with rasterio.open(tif_path, "w", driver="GTiff", height=array.shape[0],
                   width=array.shape[1],
                   count=1, dtype="int16", crs=None, transform=transform,
                   nodata=-1) as dst:
    dst.write(array, 1)

# %%
# Read the file back before you send it: the header, the id at one known point, and the
# whole raster mapped back to the ``[x, y]`` order of the slice.

# %%
with rasterio.open(tif_path) as src:
    back = src.read(1)
    # The cell that contains a point of the lattice holds the id computed at that point
    row, col = src.index(xs[50], ys[20])
    header = (f"GeoTIFF: {src.shape} cells of {src.res} "
              f"CRS: {src.crs} nodata: {src.nodata}")
expected = slice_ids["z = -500 m"]
print(header,
      f"id at lattice point (50, 20): {back[row, col]} == {expected[50, 20]}",
      f"raster equals the slice: {np.array_equal(back[::-1].T, expected)}",
      sep="\n")

# %%
# The fence table: one block of rows per leg, with the distance continuing from the leg
# before. The first rows are shown.

# %%
rows, offset = [], 0.0
for name, _, _ in legs:
    xyz = section_xyz[name]
    along = offset + np.hypot(xyz[:, 0, 0] - xyz[0, 0, 0], xyz[:, 0, 1] - xyz[0, 0, 1])
    rows.append(pd.DataFrame({"distance": np.repeat(along, n_z),
                              "z": xyz[:, :, 2].ravel(),
                              "unit": section_ids[name].ravel()}))
    offset += leg_length[name]
fence = pd.concat(rows, ignore_index=True)
fence["unit_name"] = fence["unit"].map({k + 1: e.name for k, e in enumerate(elements)})
csv_path = out_dir / "fence.csv"
fence.to_csv(csv_path, index=False)
print(f"{csv_path.name}: {len(fence)} rows")
fence.head()

# %%
for path in (tif_path, csv_path):
    path.unlink()
out_dir.rmdir()
print("temporary files removed:", not out_dir.exists())

# %%
# Built with
# ----------
# The package versions this page was generated with.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "rasterio", "scipy", "pyvista",
            "matplotlib")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
