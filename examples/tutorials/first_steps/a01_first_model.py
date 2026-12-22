"""
Your First Model
================

A complete two-layer model, from a few points to a 2D section and a 3D view

This page builds the smallest useful GemPy model: two surfaces that bound three
layers of rock, computed on a small block. Each step comes with a short explanation. Nothing
is downloaded and no file is needed.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in a few seconds`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer pyvista

   **Beyond core GemPy:** ``gempy_viewer`` (plots), ``pyvista`` (3D view)

.. admonition:: Terms on this page
   :class: tip

   *Surface points*, *orientations* and *structural groups* are defined in the
   :doc:`/guides/glossary`.
"""

# %%
import numpy as np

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

# %%
# Step 1: the input data
# ----------------------
# GemPy builds a model from two kinds of measurement. *Surface points* are
# (x, y, z) positions that lie on a surface, for example where a borehole crosses the
# top of a layer. An *orientation* gives the dip of a surface at one position, as a
# vector perpendicular to it (the "pole"). Here both surfaces are flat, so the
# pole points straight up, ``(0, 0, 1)``.
#
# Here each surface gets four points, one near each corner of the block. Our two
# surfaces sit at z = 300 and z = 600. GemPy names each unit after the surface at its base, so
# ``upper`` is the rock above z = 600 and ``lower`` the rock between z = 300 and
# z = 600. The rock below the lowest surface becomes a ``basement`` unit that GemPy adds
# itself, so these two surfaces give three units.
#
# The two tables hold the data. ``from_data_tables`` bundles them into the structural
# frame that ``create_geomodel`` takes. One orientation is enough for both surfaces,
# because they will share one structural group, and a group shares one scalar field.
# The orientation table reuses the surface table's ``name_id_map`` so that its
# ``lower`` is the same surface as the ``lower`` in the surface points.

# %%
x = np.array([100, 900, 100, 900, 100, 900, 100, 900])
y = np.array([100, 100, 900, 900, 100, 100, 900, 900])
z = np.array([300, 300, 300, 300, 600, 600, 600, 600])
names = ["lower"] * 4 + ["upper"] * 4
surface_points = gp.data.SurfacePointsTable.from_arrays(x, y, z, names=names)
orientations = gp.data.OrientationsTable.from_arrays(
    x=np.array([500.]), y=np.array([500.]), z=np.array([300.]),
    G_x=np.array([0.]), G_y=np.array([0.]), G_z=np.array([1.]), names=["lower"],
    name_id_map=surface_points.name_id_map,
)

# %%
# Step 2: the model
# -----------------
# ``create_geomodel`` makes the model object. The ``extent`` is the box to model,
# ``[x_min, x_max, y_min, y_max, z_min, z_max]``, here 1000 units on each side.
# GemPy evaluates the model on an octree: coarse cells fill the box, and cells near a
# surface are split again and again. ``refinement=5`` allows five such levels, which is
# enough for a quick look. A higher number gives a sharper model and a slower run.

# %%
geo_model = gp.create_geomodel(
    project_name="first_model",
    extent=[0, 1000, 0, 1000, 0, 1000],
    refinement=5,
    structural_frame=gp.data.StructuralFrame.from_data_tables(
        surface_points, orientations),
)

# %%
# Step 3: order the layers
# ------------------------
# GemPy puts layers that formed together into one *structural group*. The function
# is called ``map_stack_to_surfaces`` because older pages and API names call a group a
# "stack" or a "series". ``from_data_tables`` puts all surfaces in one group in
# alphabetical order, which is not the geological one (here it happens to give
# ``lower`` first). This call sets the order from youngest to oldest, with ``upper`` on top.
# (A group can also be a fault or an unconformity; later pages cover that.)

# %%
_ = gp.map_stack_to_surfaces(geo_model, {"Strat": ("upper", "lower")})

# %%
# Step 4: compute
# ---------------
# ``compute_model`` interpolates a 3D scalar field from the data and cuts it into
# units at the surfaces.

# %%
_ = gp.compute_model(geo_model)

# %%
# Step 5: look at it
# ------------------
# ``plot_2d`` shows a vertical section through the middle of the block, with the
# input data on top. The colours are drawn cell by cell, so their edges can sit up to
# one cell away from the computed surface lines. Only the lower line stands out: the
# upper one is drawn in the colour of the unit it bounds, and the upper points
# look hollow for the same reason. A higher ``refinement`` makes them
# match more closely.

# %%
_ = gpv.plot_2d(geo_model, show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# ``plot_3d`` shows the whole block. Drag to rotate it.

# %%
_ = gpv.plot_3d(geo_model)

# %%
# What you just did
# -----------------
# - Gave GemPy surface points on two surfaces and one orientation.
# - Created a model with an extent and an octree refinement.
# - Put both surfaces in one structural group, youngest first.
# - Computed the model and looked at it in 2D and 3D.
#
# Next, :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` explains the data
# classes behind these steps, and :ref:`sphx_glr_tutorials_b_fundamentals_d04_2d_visualization.py`
# and :ref:`sphx_glr_tutorials_b_fundamentals_e05_3d_visualization.py` cover the plots.

# sphinx_gallery_thumbnail_number = 2
