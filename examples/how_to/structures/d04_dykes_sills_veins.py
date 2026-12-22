"""
Dykes, Sills and Veins: Thin Bodies
===================================

How to model tabular intrusions as closed bodies, and how thin a body can be before GemPy loses it

A dyke or a sill is a tabular body with two walls. GemPy models it as one closed surface
in its own younger group, with points on both walls and orientations that point into the
body. This page builds a vertical dyke, a transgressive sill and two cross-cutting dykes
from synthetic data, and measures how the thickness of a body and the spacing of its points
decide whether the body stays continuous.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 35 s on a CPU, faster on a GPU`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib

   **Beyond core GemPy:** ``gempy_viewer`` (2D maps and sections), ``matplotlib``
   (figures), optionally ``torch`` (only to find a GPU)

   **Why this page is slower than most:** it computes five models, and the
   cross-cutting dykes alone take about 9 s.

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_how_to_structures_c03_intrusions.py` explains why a body known only by
   its top needs a downward orientation, and how to give polarity with
   ``gp.add_orientations(orientation=[[azimuth, dip, polarity]])``. This page uses bodies
   with two walls, so the orientations point into the body from both sides.
"""

# %%
# The idea
# --------
# A *surface* is a boundary and a *unit* is the rock between surfaces. For a thick
# layer, one surface (its bottom) is enough, because the unit extends up to the next
# surface. A dyke is different: the rock of the dyke has a surface on both sides, and the
# host rock continues beyond both.
#
# GemPy handles this with a closed field. The dyke gets one structural element with
# surface points on **both** walls and orientations that point **into** the body: east
# on the west wall and west on the east wall. The interpolated scalar field then has a
# ridge along the middle of the dyke, and the unit is the region where the field is above
# the value measured at the surface points, that is, the region between the two walls.
# The dyke is a younger group with the relation ``ERODE``, so it cuts everything older
# that it overlaps (the first group in the list is the youngest).
#
# All data on this page are **synthetic** and written out in the code. The model is
# 1000 x 1000 x 500 m. The host rock is the same two flat layers as in
# :ref:`sphx_glr_how_to_structures_c03_intrusions.py`, ``upper`` with its bottom at
# z = 300 m and ``lower`` with its bottom at z = 150 m, and a basement below.

# %%

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore
import time

import gempy as gp
import gempy_viewer as gpv
import numpy as np

EXTENT = [0, 1000, 0, 1000, 0, 500]
RELATION = gp.data.StackRelationType

# %%
# Where the computation runs
# --------------------------
# Each compute here takes 4 to 9 s on the CPU used to write this page (about 35 s for
# the whole page). It is faster on a GPU, so the page uses one when ``torch`` can see
# it and otherwise falls back to the CPU.

# %%
try:
    import torch  # optional: only used to find a GPU

    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False

engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.PYTORCH if use_gpu
    else gp.data.AvailableBackends.numpy,
    use_gpu=use_gpu,
    dtype="float64",
)
print("Engine:", "PyTorch on the GPU" if use_gpu else "NumPy on the CPU")


# %%
# Helpers
# -------
# ``element`` builds one structural element from surface points and orientations.
# Everything on this page, host layers, dykes and sill, is made with it.

# %%
def element(name, color, x, y, z, at, poles):
    """A structural element. ``poles`` are the gradients of the orientations."""
    at, poles = np.asarray(at, float), np.asarray(poles, float)
    orientations = gp.data.OrientationsTable.from_arrays(
        x=at[:, 0], y=at[:, 1], z=at[:, 2],
        G_x=poles[:, 0], G_y=poles[:, 1], G_z=poles[:, 2], names=name,
    )
    points = gp.data.SurfacePointsTable.from_arrays(
        x=np.asarray(x, float), y=np.asarray(y, float), z=np.asarray(z, float),
        names=name
    )
    return gp.data.StructuralElement(
        name=name, color=color, orientations=orientations, surface_points=points
    )


# %%
# The data of a vertical dyke along any strike come from two functions. ``along`` and
# ``across`` are unit vectors in map view. ``wall_points`` puts points on both walls
# at three depths.

# %%
def wall_points(centre, along, across, half_width, spacing, half_length):
    """x, y and z of the surface points on both walls."""
    t = np.arange(-half_length, half_length + 1, spacing)
    T, Z = (a.ravel() for a in np.meshgrid(t, [50.0, 250.0, 450.0]))
    xy = np.concatenate([
        np.asarray(centre) + np.outer(T, along) + side * half_width * across
        for side in (-1, 1)])
    return xy[:, 0], xy[:, 1], np.tile(Z, 2)


# %%
# ``wall_orientations`` places orientations at three positions along the strike, on
# each wall, pointing into the body.

# %%
def wall_orientations(centre, along, across, half_width, half_length):
    """Locations and poles of the orientations; the poles point into the body."""
    at, poles = [], []
    for side in (-1, 1):
        for t in (-0.8 * half_length, 0.0, 0.8 * half_length):
            xy = np.asarray(centre) + t * along + side * half_width * across
            at.append([*xy, 250.0])
            poles.append([*(-side * across), 0.0])
    return at, poles


# %%
# ``dyke_group`` wraps one dyke in its own ``ERODE`` group.

# %%
def dyke_group(name, color, centre, azimuth, half_width, spacing, half_length=500.0):
    """A vertical dyke as its own ERODE group.

    ``azimuth`` is the strike in degrees from north and ``spacing`` the distance
    between surface points along the strike, in metres.
    """
    a = np.radians(azimuth)
    along = np.array([np.sin(a), np.cos(a)])  # unit vector along the strike (x, y)
    across = np.array([np.cos(a), -np.sin(a)])  # unit vector across the strike
    points = wall_points(centre, along, across, half_width, spacing, half_length)
    at, poles = wall_orientations(centre, along, across, half_width, half_length)
    body = element(name, color, *points, at, poles)
    return gp.data.StructuralGroup(
        name=name + "_group", structural_relation=RELATION.ERODE, elements=[body]
    )


# %%
# The host rock is the oldest group, two flat layers with nine points each.

# %%
GX, GY = (a.ravel() for a in np.meshgrid([100.0, 500.0, 900.0], [100.0, 500.0, 900.0]))


def strata_group():
    return gp.data.StructuralGroup(
        name="strata",
        structural_relation=RELATION.ERODE,
        elements=[
            element("upper", "#e5a03c", GX, GY, GX * 0 + 300.0, [(500, 500, 300)],
                    [(0, 0, 1)]),
            element("lower", "#a1c349", GX, GY, GX * 0 + 150.0, [(500, 500, 150)],
                    [(0, 0, 1)]),
        ],
    )


# %%
# ``build`` stacks the groups (youngest first), creates the model and computes it.

# %%
def build(groups, name, refinement=5):
    frame = gp.data.StructuralFrame(structural_groups=groups,
                                    color_gen=gp.data.ColorsGenerator())
    model = gp.create_geomodel(
        project_name=name, extent=EXTENT, refinement=refinement, structural_frame=frame
    )
    start = time.time()
    gp.compute_model(model, engine_config=engine_config)
    print(f"{name}: refinement {refinement}, computed in {time.time() - start:.1f} s")
    return model


# %%
# ``strike_fraction`` is the measure of continuity used below: the share of the
# strike length along which a unit appears on the map.

# %%
def strike_fraction(model, unit_id=1):
    """Share of the strike length (y) where the unit is present at z = 250 m."""
    res = model.grid.regular_grid.resolution
    block = model.solutions.raw_arrays.lith_block.reshape(res)
    plan = block[:, :, res[2] // 2]  # the z = 250 m layer of cells; axes are x, y
    return (plan == unit_id).any(axis=0).mean()


# %%
# A dyke 100 m thick
# ------------------
# The first dyke strikes north-south through x = 500 m, is 100 m thick (half-width
# 50 m) and has points every 250 m along the strike. Each wall has 5 x 3 = 15 points
# and three orientations. The map at z = 250 m shows the dyke as a continuous strip
# across the model. The section along y = 500 m cuts it across the strike.

# %%
dyke_100 = build(
    [dyke_group("dolerite", "#c0392b", (500, 500), 0, 50.0, 250.0), strata_group()],
    "dyke_100m",
)
print(f"dyke present along {strike_fraction(dyke_100):.0%} of the strike length")
gpv.plot_2d(dyke_100, direction="z", position=250.0, show_boundaries=False)

# %%
gpv.plot_2d(dyke_100, direction="y", position=500.0, show_boundaries=False)

# %%
# The dyke is cut out of both layers. The strike length is measured on the layer of
# cells just above z = 250 m. For this 1000 x 1000 x 500 m extent the grid at
# refinement 5 is 64 x 64 x 32 cells, each 15.6 m on a side, so the width of the strip
# is only known to within a cell. (The base resolution of the octree follows the
# proportions of the extent, so the cell size depends on your extent as well as on the
# refinement.)
#
# How thin can a dyke be?
# -----------------------
# Thinner bodies fail in a specific way. The field of a closed body has a single
# ridge; if the walls are close together and the points are far apart along the strike,
# the field in between does not reach the value of the walls, and the body breaks into
# separate beads, or disappears. The next case keeps the point spacing at 250 m and
# thins the dyke to 40 m (half-width 20 m), about 2.6 cells.

# %%
dyke_40_sparse = build(
    [dyke_group("dolerite", "#c0392b", (500, 500), 0, 20.0, 250.0), strata_group()],
    "dyke_40m_sparse",
)
print(f"dyke present along {strike_fraction(dyke_40_sparse):.0%} of the strike length")
gpv.plot_2d(dyke_40_sparse, direction="z", position=250.0, show_boundaries=False)

# %%
# The map shows isolated beads instead of one strip, and the fraction of the strike
# length where the dyke is present is much lower than for the 100 m dyke. Nothing in
# the data changed except the distance between the walls. The beads are not short
# pieces of a correct dyke: each is a blob around an orientation, and the beads at the
# ends are wider than the true 40 m.
#
# The spacing of the points along the strike, compared with the thickness, is what
# matters here. The next compute keeps the 40 m dyke and the same grid, and puts points
# every 100 m instead of every 250 m.

# %%
dyke_40_dense = build(
    [dyke_group("dolerite", "#c0392b", (500, 500), 0, 20.0, 100.0), strata_group()],
    "dyke_40m_dense",
)
print(f"dyke present along {strike_fraction(dyke_40_dense):.0%} of the strike length")
gpv.plot_2d(dyke_40_dense, direction="z", position=250.0, show_boundaries=False)

# %%
# The dyke is now continuous along the whole strike (100 %), with a nearly uniform width
# of two cells. Denser points along the strike were enough; the grid did not change.
#
# The numbers belong to this model
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The three computes above are the evidence computed on this page, and they are not a
# law. Further runs with the same builder, measured while preparing the page and not
# repeated here, give the same picture: a spacing of up to about 2.5 times the
# thickness stayed continuous (100 m dyke with points every 250 m, 40 m with 100 m;
# 20 m with 50 m was nearly continuous, 97 % with one-cell gaps near the ends), and a
# spacing of 5 to 6 times the thickness broke into beads
# (40 m with 250 m, 20 m with 100 m). A finer grid did not rescue the 20 m dyke with
# points every 100 m: at refinement 5 the body was present along 50 % of the strike and
# at refinement 6 (7.8 m cells, about 28 s) along 61 %, still beads. So in this model the
# point spacing relative to the thickness decides, and a finer grid does not
# compensate for points that are too far apart.
#
# Where the limit lies also depends on the range of the interpolator, which follows the
# extent of the model, so treat 'about 2 cells thick and spacing up to about
# 2.5 times the thickness' as a starting point and check the map.
#
# Control the thickness on the map before you trust a thin body. The resolution and
# its cost are described in :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`, and the
# units of the extent in
# :ref:`sphx_glr_tutorials_first_steps_h08_coordinates_and_extent.py`.
#
# A transgressive sill
# --------------------
# A sill is the same construction rotated: points on its top and its base, with
# orientations pointing into the body. The orientation on the top points down and the
# one on the base points up. This sill is 80 m thick and steps up from 150 m at x = 0 to
# 250 m at x = 1000 m, so it follows the lower contact in the west and cuts across
# ``lower`` toward the east. Because the sill plane tilts by about 5.7 degrees, the
# orientations are the unit normals of that plane rather than exact verticals. The
# data are nine by five points on each surface and four orientations on each. A first
# attempt with a 50 m thick sill and five by five points broke into separate pieces
# along its length, worst near both ends, the same failure as the thin dyke above, so this version is thicker and denser.

# %%
slope = 0.1  # metres of rise per metre of x
HALF = 40.0  # half-thickness of the sill in metres
sx, sy = (a.ravel() for a in np.meshgrid(
    np.linspace(0, 1000, 9), np.linspace(0, 1000, 5)))
mid = 150.0 + slope * sx
normal = np.array([-slope, 0.0, 1.0]) / np.hypot(slope, 1.0)  # unit normal, pointing up
ox, oy = (a.ravel() for a in np.meshgrid([250.0, 750.0], [250.0, 750.0]))
omid = 150.0 + slope * ox
sill_body = element(
    "sill",
    "#8e44ad",
    np.r_[sx, sx], np.r_[sy, sy], np.r_[mid + HALF, mid - HALF],
    np.r_[np.c_[ox, oy, omid + HALF], np.c_[ox, oy, omid - HALF]],
    np.r_[np.tile(-normal, (4, 1)), np.tile(normal, (4, 1))],  # down on top, up on base
)

# %%
# The sill is the only body in its group. Like a dyke, it goes before the host rock in
# the list, so that it cuts ``upper`` and ``lower``.

# %%
sill = build(
    [
        gp.data.StructuralGroup(
            name="sill_group", structural_relation=RELATION.ERODE, elements=[sill_body]
        ),
        strata_group(),
    ],
    "sill",
)
gpv.plot_2d(sill, direction="y", position=500.0, show_boundaries=False)

# %%
# The sill is a continuous tabular body, about 80 m thick, that rises to the east. It
# is centred on the contact between ``lower`` and the basement in the west (its base
# cuts about 40 m into the basement there), and in the east
# it lies inside ``lower`` and reaches the base of ``upper`` at the right edge. The
# layers around it are flat, so the sill cuts them at an angle: that is the
# transgression. The stepped edges are cells of the grid.
#
# Two cross-cutting dykes
# -----------------------
# Each dyke needs its own group and its own element. One element with points on four
# walls would give a single field with two ridges, and the ridges can merge. The group
# listed first is the younger and cuts the other where they cross. Here the north-south
# dyke is the younger one and the second dyke, striking 060 degrees, is cut by it.

# %%
young = dyke_group("young_dyke", "#c0392b", (500, 500), 0, 50.0, 250.0)
old = dyke_group("old_dyke", "#2980b9", (500, 500), 60, 50.0, 275.0, half_length=550.0)
crossing = build([young, old, strata_group()], "two_dykes")
gpv.plot_2d(crossing, direction="z", position=250.0, show_boundaries=False)

# %%
# The north-south dyke runs through the whole model. The 060 dyke is interrupted by
# it: the older field is removed wherever the younger body exists. Listing the
# 060 dyke first would make it the younger one and let it cut the north-south dyke
# instead (this was not computed here).
#
# Veins and swarms that are too thin
# ----------------------------------
# A body thinner than about two cells, or thinner than about 0.4 times the point
# spacing, cannot be represented as a volume at practical resolution. For a quartz vein of
# 10 cm or a dyke swarm of centimetre-scale veinlets, the model grid would need cells
# smaller than the vein. What you can do instead:
#
# - Model the **envelope** of the swarm as one closed body, and treat it as a unit with
#   a different property (for example, a vein density) rather than as veins.
# - Keep the veins as **data**: points or lines (for example, drawn with PyVista on
#   top of the model), not as units.
# - Model a **smaller extent** around the veins, so that the cell size falls below the
#   vein thickness. Cost grows quickly as cells get smaller.
#
# GemPy has no vein-specific element. The page above covers what is available.
#
# Summary
# -------
# - One surface per body, in its own younger ``ERODE`` group, listed before the host.
# - Points on both walls, orientations pointing into the body.
# - Two bodies, two groups.
# - Check the map: thin bodies break into beads before they disappear.
# - Thinner than about two cells, or about 0.4 times the point spacing: change the data,
#   the grid or the question.
#
# See also: :ref:`sphx_glr_how_to_structures_b02_units_that_stop.py` for units
# that end inside the model, :ref:`sphx_glr_how_to_structures_e05_salt_diapirs.py` for
# thick bodies with an overhang, and :doc:`/guides/performance` for the cost of a finer grid.

# sphinx_gallery_thumbnail_number = 6
