"""
Looking at Results: Sections, Maps and 3D
=========================================

The handful of plots a beginner needs, and what each option does

Once a model is computed, you look at it through ``gempy_viewer``. This page builds
a small model of three layers over a basement from a few inline points and then goes through the plots
you will use most: a cross-section with ``plot_2d``, a custom section drawn between
two points on the map, a geological map over a topography, a 3D view with
``plot_3d``, and saving a figure to a PNG file.

The fundamentals pages
:ref:`sphx_glr_tutorials_b_fundamentals_d04_2d_visualization.py` and
:ref:`sphx_glr_tutorials_b_fundamentals_e05_3d_visualization.py` go deeper into every
option shown here. Terms such as *surface*, *unit* and *group* are defined in the
:doc:`/guides/glossary`.
"""

# %%
from pathlib import Path

import numpy as np

import gempy as gp
import gempy_viewer as gpv

np.random.seed(1234)

# %%
# A small model to look at
# ------------------------
# The model is built from inline points with the data classes; the model-building
# pages in the fundamentals section explain that step, so read the next cell as setup
# and move on to the plots. It has three units stacked in one structural group (a *group* is a set of
# units that share one interpolated scalar field; older pages and API names such as
# ``map_stack_to_surfaces`` call it a "series" or a "stack"). In a group, the first
# entry is the youngest unit. Each surface is the *bottom* of a unit, so three
# surfaces give three units plus the basement underneath the last one.
#
# The surface points are placed on gently tilted planes, so that the map and the
# sections later on show something other than flat stripes.

# %%
extent = [0, 1000, 0, 1000, 0, 1000]
xy = np.array([[100, 100], [900, 100], [100, 900], [900, 900], [500, 500]])


def plane_z(z_mid, dip_x=0.12, dip_y=0.06):
    """Elevation of a tilted plane through (500, 500, z_mid) at the points in ``xy``."""
    return z_mid + dip_x * (xy[:, 0] - 500) + dip_y * (xy[:, 1] - 500)


normal = np.array([-0.12, -0.06, 1.0])
normal /= np.linalg.norm(normal)

names, xs, ys, zs = [], [], [], []
for name, z_mid in [("Sandstone", 700), ("Siltstone", 450), ("Limestone", 200)]:
    names += [name] * len(xy)
    xs += list(xy[:, 0].astype(float))
    ys += list(xy[:, 1].astype(float))
    zs += list(plane_z(z_mid))

# %%
# The lists become the two input tables, one with all the surface points and one with
# the orientations, and together they form the structural frame.

# %%
surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=np.array(xs), y=np.array(ys), z=np.array(zs), names=names,
)
# One orientation (the pole of the tilted plane) is enough for the whole group
orientations = gp.data.OrientationsTable.from_arrays(
    x=np.array([500.]), y=np.array([500.]), z=np.array([700.]),
    G_x=normal[:1], G_y=normal[1:2], G_z=normal[2:], names=["Sandstone"],
    name_id_map=surface_points.name_id_map,
)

frame = gp.data.StructuralFrame.from_data_tables(surface_points, orientations)

# %%
# ``resolution`` is the number of cells of the regular grid that the axis-aligned
# sections and the 3D lithology volume are drawn from; ``refinement`` sets the octree levels used
# to extract the smooth surfaces. Both are kept small here so the page runs quickly.

# %%
geo_model = gp.create_geomodel(
    project_name="looking_at_results",
    extent=extent,
    resolution=[50, 50, 50],
    refinement=4,
    structural_frame=frame,
)

# %%
# Custom sections and topography are extra grids. GemPy only evaluates the grids that
# are active when ``compute_model`` runs, so both are added *before* computing. Their
# options are explained further below; here is the model setup:

# %%
gp.set_topography_from_random(
    grid=geo_model.grid,
    fractal_dimension=1.2,
    d_z=np.array([600, 900]),
    topography_resolution=np.array([60, 60]),
)

gp.set_section_grid(
    grid=geo_model.grid,
    section_dict={"diagonal": ([100, 100], [900, 900], [100, 60])},
)

# %%
gp.compute_model(geo_model)

# %%
# Cross-sections with ``plot_2d``
# -------------------------------
# ``plot_2d`` with no arguments cuts the model at the middle of the Y axis
# (``direction='y'``), so you see the X-Z plane. It draws the lithology, the surface contacts
# (boundaries) and the input data (surface points and orientations).

# %%
gpv.plot_2d(geo_model)

# %%
# Choosing the cut
# ~~~~~~~~~~~~~~~~
# ``direction`` is the axis the section is perpendicular to: ``'x'``, ``'y'`` or
# ``'z'`` (``'z'`` is a horizontal slice). ``cell_number`` is the index of the cell
# along that axis, from 0 to ``resolution - 1`` for that axis, or ``'mid'`` for the
# middle. Several values give several panels in one figure:

# %%
gpv.plot_2d(
    geo_model,
    direction=["x", "y", "z"],
    cell_number=[10, 25, 35],
    show_boundaries=[True, True, False],
    show_data=[True, True, False],
)

# %%
# What is drawn
# ~~~~~~~~~~~~~
# Three flags switch the layers of a plot on and off:
#
# - ``show_lith`` fills each unit with its colour.
# - ``show_boundaries`` draws the surface contacts as lines.
# - ``show_data`` draws the surface points and orientations, projected onto the plane
#   of the section.
#
# Each flag also accepts a list with one entry per panel. Here the same section is
# drawn with everything, with the contact lines only, and with the fill only:

# %%
gpv.plot_2d(
    geo_model,
    direction=["y", "y", "y"],
    cell_number=["mid", "mid", "mid"],
    show_lith=[True, False, True],
    show_boundaries=[True, True, False],
    show_data=[True, False, False],
)

# %%
# A section between two points
# ----------------------------
# A cut along ``x``, ``y`` or ``z`` is always parallel to a model axis. A *custom
# section* runs at any angle: you give a name, a start and an end point in map (X, Y)
# coordinates and the number of cells along and down the section. In the model above
# we called ``gp.set_section_grid`` with
# ``section_dict={"diagonal": ([100, 100], [900, 900], [100, 60])}``, which is a vertical section from (100, 100) to (900, 900) with 100 cells along it
# and 60 over the model height. ``plot_section_traces`` shows where each custom
# section lies on the map, which is a good check before you read the section itself:

# %%
gpv.plot_section_traces(geo_model)
# The title of this figure ("Cell Number: -1 ...") is a leftover of the call it
# wraps and can be ignored.

# %%
# The section is plotted by name. The ticks on its horizontal axis give the map
# (X, Y) coordinates along the trace. Data markers are left off here: in the current
# ``gempy_viewer`` they are drawn at their raw X coordinate instead of their distance
# along the section, so they would sit in the wrong place:

# %%
gpv.plot_2d(geo_model, section_names=["diagonal"], show_data=False)

# %%
# A geological map with topography
# --------------------------------
# A geological map shows which unit crops out where the surface of the ground cuts
# the model. It needs a topography grid, which we added with
# ``gp.set_topography_from_random`` before computing. The random topography is a
# synthetic fractal surface that stands in for real elevation data; ``d_z`` is its
# lowest and highest elevation. The special section name ``'topography'`` plots the
# map. Data markers are left off here, because every point is drawn at its X, Y
# position whatever its depth:

# %%
# Boundaries do not work on the map in the current version, so they are switched off.
gpv.plot_2d(geo_model, section_names=["topography"], show_boundaries=False,
            show_data=False)

# %%
# ``show_topography=True`` on an ordinary cross-section blacks out everything above the
# ground surface, so the section stops at the topography instead of showing units that
# have been eroded away:

# %%
gpv.plot_2d(geo_model, direction=["y"], cell_number=["mid"], show_topography=True)

# %%
# 3D views with ``plot_3d``
# -------------------------
# ``plot_3d`` opens an interactive PyVista window in a normal Python session; in this
# documentation the figures are rendered images (with an interactive tab). The two
# options that change the look the most are ``show_lith`` and ``show_boundaries``:
#
# - ``show_lith=True`` draws the lithology volume, the coloured blocks of the regular
#   grid.
# - ``show_boundaries=True`` draws the surfaces as smooth meshes.
#
# First the volume, without the surfaces. The topography is switched off so that the
# blocks are visible:

# %%
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=False, show_topography=False)

# %%
# Then the surfaces only. They are meshes extracted with dual contouring, which places
# the vertices on the surface itself, so they are not made of blocks like the volume:

# %%
gpv.plot_3d(geo_model, show_lith=False, show_boundaries=True, show_topography=False)

# %%
# ``show_data`` draws the surface points as spheres and the orientations as arrows.
# It is on by default; the two views above show it. Here it is turned off, and the
# topography is left on (it is on by default in ``plot_3d``): the geological map is
# draped over the ground surface, with contour lines, and the surfaces below it are
# drawn as before:

# %%
gpv.plot_3d(geo_model, show_lith=False, show_boundaries=True, show_data=False)

# %%
# Saving a figure to PNG
# ----------------------
# ``plot_2d`` returns a ``Plot2D`` object that holds a regular matplotlib figure in
# ``.fig``. Pass ``show=False`` to stop it from opening a window, then call ``savefig``:

# %%
png_2d = Path("looking_at_results_section.png")

plot = gpv.plot_2d(geo_model, section_names=["topography"], show_boundaries=False,
                   show_data=False, show=False)
plot.fig.savefig(png_2d, dpi=150, bbox_inches="tight")
print(f"Saved {png_2d} ({png_2d.stat().st_size / 1024:.0f} KiB)")

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
plt.close(plot.fig)
# sphinx_gallery_end_ignore

# %%
# ``plot_3d`` returns a ``GemPyToVista`` object whose ``.p`` attribute is the PyVista
# plotter. Its ``screenshot`` method renders the current view to a file. Because
# ``show=False`` never opens a window, the plotter must be created off screen with
# ``kwargs_plotter={'off_screen': True}``; otherwise PyVista raises an error, since
# nothing has been rendered yet:

# %%

# PyVista puts relative paths under pyvista.FIGURE_PATH if set
png_3d = Path("looking_at_results_3d.png").resolve()

vista = gpv.plot_3d(geo_model, show=False, kwargs_plotter={'off_screen': True})
vista.p.screenshot(png_3d)
print(f"Saved {png_3d} ({png_3d.stat().st_size / 1024:.0f} KiB)")

# sphinx_gallery_start_ignore
png_2d.unlink()
png_3d.unlink()
# sphinx_gallery_end_ignore

# %%
# Where to go next
# ----------------
# :ref:`sphx_glr_tutorials_b_fundamentals_d04_2d_visualization.py` covers scalar-field
# plots, vertical exaggeration and drawing your own data on a section.
# :ref:`sphx_glr_tutorials_b_fundamentals_e05_3d_visualization.py` covers scalar fields
# in 3D, cameras and custom 3D overlays.

# sphinx_gallery_thumbnail_number = 6
