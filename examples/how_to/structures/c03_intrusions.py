"""
Intrusions and Top Surfaces
===========================

How to model a body that is known by its top, such as an intrusion that cuts the layers around it

In GemPy the surface points of a unit lie on its bottom. Data that map the *top* of a
body, such as a granite roof picked from a seismic section or a drill-hole intersection,
need one change to the input: the orientation must point down. This page builds a small
layered model, adds a dome-shaped intrusion known only by its roof, and shows what
happens to the model before and after the polarity is set correctly.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 10 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib

   **Beyond core GemPy:** ``gempy_viewer`` (2D sections), ``matplotlib`` (figures)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` introduces surface points,
   orientations and structural groups.
"""

# %%
# Why a surface bounds the unit above it
# --------------------------------------
# A *surface* is a boundary and a *unit* (or layer) is the rock between surfaces. Units
# are collected in *structural groups*; older pages and API names such as
# ``map_stack_to_surfaces`` call groups "series" or "stacks". In a group, the first entry
# is the youngest. A group with the relation ``ERODE`` cuts away everything older that
# it overlaps.
#
# Each structural element has *surface points*, which lie on one surface, and
# *orientations*, which give the gradient of that surface. GemPy interpolates a scalar
# field whose value at the surface points is constant and which increases in the
# direction of the orientations. The unit of an element is the region where the field is
# above that value (and below the surface of the next younger element in the same group,
# if there is one), so the unit lies on the side the orientations point to. For an
# ordinary layer with an upward orientation, that is the rock *above* the surface, and
# the surface is the bottom of the unit.
#
# A body known by its top is the opposite case: the points are on its roof and the body
# lies below. Giving the roof points an upward orientation would fill the space above the
# roof instead. The fix is to make the orientation point down, which reverses the
# polarity of the field.
#
# %%
# The host rock
# -------------
# The model is 1000 x 1000 x 500 m. The helper ``element`` builds one structural element
# from surface points and a single orientation. All data are written in the page.

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))


# sphinx_gallery_end_ignore
import gempy as gp
import gempy_viewer as gpv
import numpy as np

EXTENT = [0, 1000, 0, 1000, 0, 500]
CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
RELATION = gp.data.StackRelationType


# %%
def element(name, color, x, y, z, at, pole):
    """An element from surface points and one orientation (``pole`` is the gradient)."""
    at, pole = np.array([at]).T, np.array([pole]).T
    orientations = gp.data.OrientationsTable.from_arrays(
        *at, G_x=pole[0], G_y=pole[1], G_z=pole[2], names=name
    )
    points = gp.data.SurfacePointsTable.from_arrays(x=x, y=y, z=z, names=name)
    return gp.data.StructuralElement(
        name=name, color=color, orientations=orientations, surface_points=points
    )


# %%
# Two flat layers, ``upper`` with its bottom at z = 300 m and ``lower`` with its bottom
# at z = 150 m. Both orientations point up (``(0, 0, 1)``). GemPy adds a *basement*
# unit below the last surface of the last group, so there are three units here.

# %%
grid_x, grid_y = (a.ravel() for a in np.meshgrid([100.0, 500.0, 900.0], [200.0, 800.0]))
flat = np.zeros_like(grid_x)


def strata_group():
    return gp.data.StructuralGroup(
        name="strata",
        structural_relation=RELATION.ERODE,
        elements=[
            element("upper", "#e5a03c", grid_x, grid_y, flat + 300.0, (500, 500, 300),
                    (0, 0, 1)),
            element("lower", "#a1c349", grid_x, grid_y, flat + 150.0, (500, 500, 150),
                    (0, 0, 1)),
        ],
    )


# %%
# Every model of the page is built from a list of groups, youngest first, and computed
# straight away.

# %%
def build(groups, name):
    frame = gp.data.StructuralFrame(
        structural_groups=groups, color_gen=gp.data.ColorsGenerator()
    )
    model = gp.create_geomodel(
        project_name=name, extent=EXTENT, refinement=5, structural_frame=frame
    )
    gp.compute_model(model, CONFIG)
    return model


# %%
# Before: the host rock alone
# ---------------------------

# %%
host = build([strata_group()], "host")
gpv.plot_2d(host, direction="y", position=500.0, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The roof of the intrusion
# -------------------------
# The intrusion is a dome. Eight points on its roof are known; the roof is highest, at
# 380 m, in the middle of the model and falls away to the sides. The single orientation
# sits at the top of the dome, where the roof is horizontal.

# %%
roof_x = np.array([500.0, 350.0, 650.0, 500.0, 500.0, 400.0, 600.0, 420.0])
roof_y = np.array([500.0, 500.0, 500.0, 350.0, 650.0, 420.0, 580.0, 580.0])
roof_z = 380.0 - 0.0015 * ((roof_x - 500.0) ** 2 + (roof_y - 500.0) ** 2)
print(f"roof between {roof_z.min():.0f} and {roof_z.max():.0f} m")


def intrusion_group(pole):
    """The intrusion as its own group; ``pole`` is the orientation at the dome top."""
    return gp.data.StructuralGroup(
        name="intrusion",
        structural_relation=RELATION.ERODE,
        elements=[element("granite", "#c0392b", roof_x, roof_y, roof_z, (500, 500, 380),
                          pole)],
    )


# %%
# The first attempt: an upward orientation
# ----------------------------------------
# With an upward orientation, GemPy treats the roof points as the bottom of the granite.
# The granite is placed above the roof, and it fills the top of the model, down to the
# dome. Only a small cap of ``upper`` is left on the dome. The intrusion goes first in
# the list of groups, because the first group is the youngest. The section runs through
# the middle of the dome (y = 500 m; the panel title gives the grid cell number of the
# section instead). Coloured areas show the units and the dots are the surface points. The red
# region starts at the eight roof points. Boundary lines are switched off in these
# sections, see the note at the end of the page. The stepped edges of the colours are
# cells of the octree grid (see :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`).

# %%
naive = build([intrusion_group((0, 0, 1)), strata_group()], "naive")
gpv.plot_2d(naive, direction="y", position=500.0, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The second attempt: a downward orientation
# ------------------------------------------
# The roof points are the same. Only the orientation changes, to ``(0, 0, -1)``, so the
# scalar field increases downward and the granite is the region below the roof. The
# arrow of the granite orientation in the plot now points down, and the granite fills the
# model from the roof to the bottom. The roof passes through the eight points. The
# interpolated roof flattens away from the data and is still about 220 m high at the edge
# of the model, so the granite fills the whole width of this section below that depth.

# %%
granite = build([intrusion_group((0, 0, -1)), strata_group()], "granite")
gpv.plot_2d(granite, direction="y", position=500.0, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Polarity from dip and azimuth
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Field data usually come as dip and azimuth, not as a gradient vector. In GemPy 3 the
# third number of ``orientation=[azimuth, dip, polarity]`` in ``gp.add_orientations`` is
# the polarity, and ``-1`` flips the gradient. The vector ``(0, 0, -1)`` is a horizontal
# surface (dip 0) with polarity -1. The cell below builds the granite element from its
# roof points only (an empty orientations table), adds the orientation with
# ``orientation=[[0, 0, -1]]`` (azimuth 0, dip 0, polarity -1), and checks that the
# result is identical to the model above. ``gp.modify_orientations(model, polarity=-1)``
# currently flips all orientations of the model, strata included. Flipping only some of
# them with ``slice=`` fails in this version.

# %%
no_orientations = gp.data.OrientationsTable.initialize_empty()
roof_points = gp.data.SurfacePointsTable.from_arrays(x=roof_x, y=roof_y, z=roof_z,
                                                     names="granite")
granite_element = gp.data.StructuralElement(
    name="granite", color="#c0392b", orientations=no_orientations,
    surface_points=roof_points
)
intrusion = gp.data.StructuralGroup(
    name="intrusion", structural_relation=RELATION.ERODE, elements=[granite_element]
)

# %%
# The model gets the same strata as before. The orientation is added with polarity -1,
# and the two lithology blocks are compared cell by cell.

# %%
frame = gp.data.StructuralFrame(
    structural_groups=[intrusion, strata_group()], color_gen=gp.data.ColorsGenerator()
)
polarity_model = gp.create_geomodel(
    project_name="polarity", extent=EXTENT, refinement=5, structural_frame=frame
)
gp.add_orientations(
    polarity_model, x=[500.0], y=[500.0], z=[380.0],
    elements_names=["granite"], orientation=[[0, 0, -1]],
)
gp.compute_model(polarity_model, CONFIG)
same = np.array_equal(polarity_model.solutions.raw_arrays.lith_block,
                      granite.solutions.raw_arrays.lith_block)
print("polarity -1 gives the same model as (0, 0, -1):", same)

# %%
# The intrusion as a younger group
# --------------------------------
# The intrusion cuts the layers because it is in its own group, listed before the
# strata and with the relation ``ERODE``. Wherever the granite exists, the older strata
# are removed. Compare the first section with the last: the layers ran through the whole
# model before, and now they stop at the granite. At the sides the roof is below the base
# of ``upper`` (300 m), so ``lower`` is cut there; in the middle the roof is above it, so
# the granite also cuts through ``upper``, and ``upper`` remains only above the roof.
#
# The intrusion has its own group, so it has its own scalar field, separate from the
# layers. A plan view at z = 250 m shows the granite as a rounded body inside the
# unit ``lower``. Deeper, the roof flattens and the granite widens to fill the model, as in
# the section above.

# %%
gpv.plot_2d(granite, direction="z", position=250.0, show_data=False,
            show_boundaries=False)

# %%
# What this approach does and does not do
# ---------------------------------------
#
# - Boundary lines are switched off (``show_boundaries=False``) because, for this model,
#   the contact lines drawn by ``gempy_viewer`` do not match the coloured units: the 300 m
#   line is not shown, and lines inside the granite are offset. Read the units from the
#   colours and the points.
# - The body extends from its roof to the bottom of the model. The data of this page
#   give no floor, so none is modelled.
# - A body with a known floor, or a thin body such as a dyke or sill, is modelled as one
#   closed surface with orientations pointing into the body: see
#   :ref:`sphx_glr_how_to_structures_d04_dykes_sills_veins.py`, and
#   :ref:`sphx_glr_how_to_structures_e05_salt_diapirs.py` for salt.
# - The roof points can be a few or many. With few points, the shape between them
#   follows the interpolation, as it does for any surface.
# - The same orientation rule applies to any unit known by its top, not only
#   intrusions. If the unit should be above the points, orient up; if below, orient down.

# sphinx_gallery_thumbnail_number = 3
