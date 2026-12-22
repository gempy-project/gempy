"""
Real-World Coordinates and the Model Extent
===========================================

Using UTM coordinates directly, choosing an extent, and what a flat model costs

Field data usually comes in a projected coordinate system such as UTM, with eastings in the
hundreds of thousands and northings in the millions. This page shows that GemPy takes those
numbers as they are, how to choose the model extent around them, why a very flat extent is more
expensive than a cubic one, how resolution and refinement differ, and how to read a flat model
in a plot with vertical exaggeration. The data is inline: two surfaces in a 10 km x 10 km area.
Terms such as *surface*, *unit* and *orientation* are defined in the :doc:`/guides/glossary`.
"""

# %%
import numpy as np
import pandas as pd

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))
# sphinx_gallery_end_ignore


CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)

# %%
# Data in UTM coordinates
# -----------------------
# The data below is in UTM-like coordinates: x is the easting (500 000 to 510 000 m), y the
# northing (5 600 000 to 5 610 000 m) and z the elevation above sea level. Nothing is shifted
# or scaled by hand. GemPy rescales the input internally to a small, unit-sized box before it
# interpolates, and maps the results back, so large coordinate values need no preparation; the
# grid, the data and the results stay in your coordinates.
#
# Two surfaces, ``upper`` and ``lower``, rise gently to the east (1 m per 100 m). Each has eight
# surface points and one orientation, which is a dip measurement given as the pole (the normal
# vector) of the surface. The points sit between 900 m and 9 100 m from the south-west corner,
# in both x and y, so the outer kilometre on each side has no data. ``from_data_tables``
# bundles the two tables into the structural frame, and ``map_stack_to_surfaces`` below puts the
# two surfaces in one group in geological order.

# %%
X0, Y0 = 500_000.0, 5_600_000.0  # south-west corner of the area
SLOPE = 0.01  # the surfaces rise 1 m per 100 m towards the east


def make_surface_points():
    """Eight points on each of the two surfaces, ``upper`` and ``lower``."""
    grid = np.meshgrid([900.0, 3500.0, 6500.0, 9100.0], [900.0, 9100.0])
    x, y = (a.ravel() + offset for a, offset in zip(grid, (X0, Y0)))
    xs, ys, zs, names = [], [], [], []
    for name, z0 in (("upper", 220.0), ("lower", 120.0)):
        xs.append(x)
        ys.append(y)
        zs.append(z0 + SLOPE * (x - (X0 + 5000.0)))
        names += [name] * x.size
    return gp.data.SurfacePointsTable.from_arrays(
        x=np.concatenate(xs), y=np.concatenate(ys), z=np.concatenate(zs), names=names
    )


# %%
# The frame adds one orientation per surface, in the middle of the area. Its pole leans
# towards the west because the surfaces rise towards the east.

# %%
def make_frame():
    """Two surfaces, ``upper`` and ``lower``, in one group (youngest first)."""
    surface_points = make_surface_points()
    orientations = gp.data.OrientationsTable.from_arrays(
        x=np.array([X0 + 5000.0] * 2), y=np.array([Y0 + 5000.0] * 2),
        z=np.array([220.0, 120.0]),
        G_x=np.array([-SLOPE] * 2), G_y=np.array([0.0] * 2), G_z=np.array([1.0] * 2),
        names=["upper", "lower"], name_id_map=surface_points.name_id_map,
    )
    return gp.data.StructuralFrame.from_data_tables(surface_points, orientations)


frame = make_frame()
points = frame.surface_points_copy.xyz
pd.DataFrame(
    {"min": points.min(axis=0), "max": points.max(axis=0)}, index=["x", "y", "z"]
).round(1)

# %%
# Choosing an extent
# ------------------
# The extent is the box GemPy computes the model in, given as
# ``[x_min, x_max, y_min, y_max, z_min, z_max]`` in the same coordinates as the data. GemPy
# builds units and meshes only inside it. A practical rule is to enclose all the data and add
# some padding, so that the contacts at the edge of the data are not also the edge of the model.
# The helper below pads x and y by 10 % of the data range and rounds outwards to 500 m. The
# vertical range is set by hand: it is the part of the rock column you want to see, here from
# sea level (0 m) to 300 m. The unit below the lowest surface is the basement; it has no
# surface points of its own (it is the bottom, yellow unit in the sections).

# %%
def extent_from_data(xyz, z_range, padding=0.10, round_to=500.0):
    """x and y: the data range plus padding, rounded outwards. z: given."""
    low, high = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    pad = padding * (high - low)
    low = np.floor((low - pad) / round_to) * round_to
    high = np.ceil((high + pad) / round_to) * round_to
    return [low[0], high[0], low[1], high[1], *z_range]


extent = extent_from_data(points, z_range=(0.0, 300.0))
extent

# %%
# The extent is 10 000 m wide in x and y and 300 m high. The next sections deal with what
# that proportion means for the computation. First, the model, with ``refinement=2`` (two
# octree levels). Why that value and not a higher one is explained in "Very flat models" below.

# %%
model = gp.create_geomodel(
    project_name="utm_flat",
    extent=extent,
    refinement=2,
    structural_frame=frame,
)
# The call is named after the older "stack" term; it puts both surfaces in one group.
_ = gp.map_stack_to_surfaces(model, {"strata": ("upper", "lower")})
gp.compute_model(model, CONFIG)

# %%
# Vertical exaggeration
# ---------------------
# A section through this model is 10 000 m long and 300 m high, so with equal axes it is a thin
# strip. ``ve`` is the vertical exaggeration of a 2D plot: ``ve=1`` draws both axes to the same
# scale, ``ve=10`` stretches the vertical axis ten times. It changes only how the plot looks,
# not the model. The first section is drawn to scale, without the data glyphs (the orientation
# arrows would be drawn much larger than the strip).

# %%
gpv.plot_2d(model, direction="y", cell_number="mid", ve=1, show_boundaries=False,
            show_data=False)

# %%
# Ten times exaggerated, the same section shows the units and the gentle dip. The contacts
# climb in blocky steps, because the cells are 75 m high at this refinement and the
# surfaces rise only 100 m over 10 km. "Very flat models" below explains this, and the dense
# grid at the end of the page removes the steps.

# %%
gpv.plot_2d(model, direction="y", cell_number="mid", ve=10, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Padding and the edges
# ---------------------
# In the section above, the contacts reach the left and right edges although the data stops
# about a kilometre short of them. Inside the extent GemPy evaluates the model everywhere, so
# the surfaces continue past the last data point. There, the shape of each surface comes only
# from the interpolation: it follows the trend set by the points and the orientation, and nothing
# measured pins it down. The further a contact is from the data, the less you should trust it.
# This is the reason for padding: a model whose extent ends at the outermost data point has no
# room for the units to continue, and its edges are not worth interpreting.
#
# Outside the extent there is no model. Choose the extent to cover the area you will use, and
# treat the outer band without data as extrapolation.

# %%
# Resolution and refinement
# -------------------------
# ``resolution`` and ``refinement`` are two ways of choosing the grid on which GemPy
# evaluates the model. With ``resolution=[nx, ny, nz]`` GemPy builds a regular (dense) grid of
# that many cells and evaluates all of them. Without it, GemPy builds an octree grid.
# ``refinement`` is the number of octree levels. The first level is coarse, and each further
# level halves the cell size, but only in the cells that touch a surface or are needed to
# reach the minimum level; the other cells stay large. A dense grid costs roughly as much as
# its number of cells, which grows with the volume. By default (``octree_min_level`` is 2), the
# octree splits every cell of levels 0 and 1, so levels 0, 1 and 2 are complete grids. From
# level 2 on it splits only the cells that touch a surface, so level 3 and finer hold only the
# cells near the surfaces. An octree with ``refinement`` 3 or lower therefore fills the whole
# box with cells, and it can cost more than a dense grid of a similar resolution. The octree
# pays off at higher refinement, where most of the volume stays coarse. The finest level of the octree gives
# the lithology block and the resolution of the meshes.
# :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py` follows the levels in detail.

# %%
# Very flat models
# ----------------
# The octree starts from a coarse level whose cells are about as deep as they are wide.
# For an extent that is much wider than it is high, that means many cells across and few
# in depth. Here the first level has
# round(10 000 / 300) x 2 = 66 cells in x and y, and 2 in z, which is 8 712 cells.
# Each level that follows halves the cell size. With the default settings, levels 0, 1 and 2
# are complete grids, because every cell of levels 0 and 1 is split; from level 2 on only the
# cells that touch a surface are split, so level 3 and finer are partial. So for
# ``refinement`` 3 or lower, the model fills the whole box with cells, and the extent alone
# decides its size: that is why a flat extent is expensive even at low refinement. A surface
# of fixed area touches about four times as many cells each time the cell size halves, so
# beyond that the work grows by that factor per level.
#
# The table below does not compute anything. It only creates the model for two to four
# levels, which takes less than 0.2 s, and reads the grid that GemPy sets up. The finest
# resolution comes from the grid; the first level is the finest one divided by 2 for each
# further level. The third column is the number of cells at the finest level if every cell is
# split. At the default settings, that is the case for refinement 2 and 3. For refinement 4,
# only the level-2 cells that touch a surface are split, so its last column is an upper limit.

# %%
def grid_summary(levels):
    """Read the grid GemPy sets up for ``refinement=levels``, without computing."""
    flat = gp.create_geomodel(project_name=f"flat_{levels}", extent=extent,
                              refinement=levels, structural_frame=make_frame())
    finest = np.array(flat.grid.octree_grid.resolution)
    first = finest // 2 ** (levels - 1)
    return {
        "cells at the first level": int(first.prod()),
        "finest resolution": " x ".join(str(n) for n in finest),
        "cells at the finest level, if all are split": int(finest.prod()),
        "finest cell, horizontal (m)": round(10_000 / finest[0]),
        "finest cell, vertical (m)": round(300 / finest[2]),
    }


rows = {levels: grid_summary(levels) for levels in (2, 3, 4)}
pd.DataFrame(rows).T.rename_axis("refinement")

# %%
# The model computed above, with ``refinement=2``, splits every cell: its two levels have as
# many cells as the table gives for the first and the finest level.

# %%
[level.grid.octree_grid.values.shape[0] for level in model.solutions.octrees_output]

# %%
# That is 8 712 and 69 696 cells. Refinement 3 would evaluate 557 568 cells at its finest level on this extent. It
# is not computed on this page, because it takes about 100 s on a CPU, and refinement 4
# splits the level-2 cells that touch a surface again, up to eight times as many cells
# (4 460 544 if every cell were split).

# %%
# What to watch out for:
#
# - The number of cells at the first level is set by the extent, not by ``refinement``. It
#   follows the ratio of the sides: widening x and y tenfold at the same height gives about a
#   hundred times as many first-level cells. By the rule above, 100 km x 100 km x 300 m would
#   start from 666 x 666 x 2 = 887 112 cells (not run here). GemPy does not cap this number,
#   so check the extent before you raise ``refinement``.
# - Run time and memory grow with the horizontal area and the number of levels. Start with
#   ``refinement`` 2, check the model, and raise it only for the final result, after you have
#   checked the table above. :doc:`/guides/performance` has more on run time.
# - The cells are about cubic, so the vertical resolution is tied to the horizontal one.
#   Here the cells at refinement 2 are about 76 m on each side (10 000 m / 132 cells). The
#   surfaces rise 100 m over 10 km, so each contact climbs one 75 m cell every 7.5 km and the
#   lithology block shows long steps, as in the section above. If the relief of your surfaces is small compared
#   with the cell size, the steps are an artefact of the resolution and not a feature of the
#   data.
# - If you only need a part of a large flat area, cut the extent to that part.
# - For a flat extent, a dense grid with non-cubic cells is often the better choice. Give a
#   ``resolution`` with few cells horizontally and more vertically. Its cost is the product of
#   the three numbers.

# %%
dense = gp.create_geomodel(
    project_name="dense",
    extent=extent,
    resolution=[60, 60, 30],
    structural_frame=make_frame(),
)
_ = gp.map_stack_to_surfaces(dense, {"strata": ("upper", "lower")})
gp.compute_model(dense, CONFIG)

# %%
# The cells of the dense grid are 167 m wide and 10 m high. They are not cubic, which the dense
# grid allows: it takes the numbers you give it. The vertical steps are now 10 m instead of
# 75 m, with 108 000 cells. That is about a fifth of the 557 568 cells that refinement 3 would
# evaluate on this extent, and the dense model computes in about 2 s.

# %%
gpv.plot_2d(dense, direction="y", cell_number="mid", ve=10, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Summary
# -------
# - Give GemPy the coordinates as they are; it rescales internally.
# - Choose an extent that encloses the data with padding. Treat the padded band as
#   extrapolation.
# - ``resolution`` picks a dense grid. ``refinement`` picks the number of octree levels.
# - A flat extent has many cells at the first octree level; keep ``refinement`` low while you
#   work.
# - ``ve`` in the plot changes the picture, not the model.
#
# Older pages and API names may call a structural group a *series* or a *stack*; that is why
# the function that puts surfaces into groups, ``map_stack_to_surfaces``, has "stack" in its name.

# sphinx_gallery_thumbnail_number = 2
