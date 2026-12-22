"""
Units That Stop: Pinch-Outs, Channels, Lenses and Empty Space
=============================================================

How to model a unit that does not cover the whole model, and what the null-space flag is for

A single surface in GemPy runs through the whole model, so a unit cannot end by itself.
A unit stops only where *another group* cuts it, or where its own surface closes on
itself. This page builds the three ways a unit can end (a pinch-out, a channel fill and
a lens), and then shows the null-space flag, which makes part of the model void. The
flag is the tool for air above a land surface, not a way to end a unit. All data are
synthetic and written in the page.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 45 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas

   **Beyond core GemPy:** ``gempy_viewer`` (2D sections), ``matplotlib`` (figures),
   ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py` explains the relations
   between groups (``ERODE`` and ``ONLAP``) used here.
"""

# %%
# Why a surface does not end inside the model
# -------------------------------------------
# A *surface* is a boundary and a *unit* is the rock between surfaces. Each group has
# one scalar field and every surface of the group is an isosurface of it, so a surface
# crosses the whole model. A unit that has a lateral end therefore needs one of these:
#
# - another group that cuts it (a pinch-out against an older surface, or a channel
#   cut into the rock below),
# - a closed surface, which has a lateral end by construction (a lens).
#
# The first group in the list is the youngest. See
# :ref:`sphx_glr_examples_geometries_d04_pinchout.py` for a pinch-out made with
# ``map_stack_to_surfaces`` and csv files. This page writes its data in the code, with a
# small helper, ``element``, which builds one structural element from surface points
# and orientations. The model is 1000 x 1000 x 500 m. The host rock is two flat strata,
# ``upper`` (bottom at 300 m) and ``lower`` (bottom at 150 m).

# %%

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gempy as gp
import gempy_viewer as gpv

EXTENT = [0, 1000, 0, 1000, 0, 500]
RESOLUTION = (50, 50, 50)  # 20 x 20 x 10 m cells
CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
RELATION = gp.data.StackRelationType


# %%
# The helper takes plain lists or arrays, so that each model below is only its
# coordinates and gradient vectors.

# %%
def element(name, color, x, y, z, at, poles):
    """Surface points plus orientations: gradient vectors ``poles`` at ``at``."""
    at, poles = np.atleast_2d(at).astype(float), np.atleast_2d(poles).astype(float)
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
# Every model on this page shares the extent and resolution, so only its groups change.
# The function also prints how long the computation took.

# %%
def build(groups, name):
    """Compute a model from a list of groups (youngest first)."""
    frame = gp.data.StructuralFrame(
        structural_groups=groups, color_gen=gp.data.ColorsGenerator()
    )
    model = gp.create_geomodel(
        project_name=name, extent=EXTENT, resolution=RESOLUTION,
        structural_frame=frame,
    )
    start = time.time()
    gp.compute_model(model, CONFIG)
    print(f"{name}: computed in {time.time() - start:.1f} s")
    return model


# sphinx_gallery_start_ignore
def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    if legend is not None:
        legend.set_loc("upper left")
        legend.set_bbox_to_anchor((1.01, 1.0))


# sphinx_gallery_end_ignore

# %%
# Points on a 3 x 3 grid for the flat strata, and the group that holds them. Every
# model below reuses this group.

# %%
gx, gy = (a.ravel() for a in np.meshgrid([100.0, 500.0, 900.0], [100.0, 500.0, 900.0]))


def strata_group():
    return gp.data.StructuralGroup(
        name="strata",
        structural_relation=RELATION.ERODE,
        elements=[
            element("upper", "#e5a03c", gx, gy, gx * 0 + 300, [(500, 500, 300)],
                    [(0, 0, 1)]),
            element("lower", "#a1c349", gx, gy, gx * 0 + 150, [(500, 500, 150)],
                    [(0, 0, 1)]),
        ],
    )


# %%
# Pinch-out: a younger group that onlaps
# --------------------------------------
# Two older units (group ``old``, relation ``ERODE``) dip west at 12 degrees, so they
# rise to the east. A
# younger group, ``young``, has the relation ``ONLAP``: its units stop where they meet
# the top of the older group instead of cutting it (see
# :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py`). ``young_lower`` has its
# base dipping 5 degrees east, so it thickens eastward until it meets the rising top of
# the older group, where it onlaps and thins to zero. ``young_upper`` is flat at 380 m. The
# surfaces are known on three lines along y, so that the dip is held along strike too.

# %%
px, py = np.tile([100.0, 500.0, 900.0], 3), np.repeat([100.0, 500.0, 900.0], 3)
tan12 = np.tan(np.radians(12))
old = gp.data.StructuralGroup(
    name="old",
    structural_relation=RELATION.ERODE,
    elements=[
        element("old_upper", "#8e7cc3", px, py, 200 + (px - 100) * tan12,
                [(500, 500, 200 + 400 * tan12)], [(-tan12, 0, 1)]),
        element("old_lower", "#6aa84f", px, py, 100 + (px - 100) * tan12,
                [(500, 500, 100 + 400 * tan12)], [(-tan12, 0, 1)]),
    ],
)

# %%
# The younger group is listed first when the model is built, so it sits on top of the
# tilted one.

# %%
tan5 = np.tan(np.radians(5))
young = gp.data.StructuralGroup(
    name="young",
    structural_relation=RELATION.ONLAP,
    elements=[
        element("young_upper", "#e5a03c", px, py, px * 0 + 380, [(500, 500, 380)],
                [(0, 0, 1)]),
        element("young_lower", "#f1c232", px, py, 260 - (px - 500) * tan5,
                [(500, 500, 260)], [(tan5, 0, 1)]),
    ],
)
pinch = build([young, old], "pinch_out")
gpv.plot_2d(pinch, direction="y", position=500.0, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The purple ``old_upper`` wedge in the west is the top unit of the older group; it fills
# up to the base of the younger group and thins out eastward. The yellow
# ``young_lower`` is a wedge. The table below gives its thickness in columns of the
# middle section, counted from the lithology block (unit ids follow the order of the elements,
# so ``young_lower`` is id 2). It is 80 to 110 m thick west of x = 500 m, then thins
# east, and is thinner than one cell in the last column. The same construction fits sediment that
# fills against a tilted surface, such as a basin margin or an older high.

# %%
lith = pinch.solutions.raw_arrays.lith_block.reshape(RESOLUTION)
cell_z = (EXTENT[5] - EXTENT[4]) / RESOLUTION[2]
mid = RESOLUTION[1] // 2
columns = np.arange(2, RESOLUTION[0], 5)
pd.DataFrame({
    "x (m)": ((columns + 0.5) * 20).astype(int),
    "young_lower thickness (m)": ((lith[columns, mid, :] == 2).sum(axis=1)
                                  * cell_z).astype(int),
}).set_index("x (m)")

# %%
# Channel: an erosional base and a younger cap
# --------------------------------------------
# A channel is cut into older strata and filled with sand, and a flat unit covers it.
# Three groups do this, listed youngest first:
#
# 1. ``cap``: one flat surface at 340 m (the base of the shale cap), relation ``ERODE``.
# 2. ``channel``: one surface, the concave-up base of the channel fill (``sand_fill``),
#    relation ``ERODE``. Where the surface is below the strata it cuts them.
# 3. ``strata``: the host rock.
#
# The channel surface runs through the whole model like any other, so the points
# outside the incision, the *shoulders*, must lie at or above the base of the cap. The
# cap then replaces the sand there and the sand is left only in the incision. Here the
# shoulders are at 345 m, above the cap base at 340 m. Points are on five lines along y
# (0, 250, 500, 750 and 1000 m) so that the incision is straight along strike.

# %%
cx = np.array([0, 300, 400, 450, 500, 550, 600, 700, 1000.0])
cz = np.array([345, 345, 300, 270, 260, 270, 300, 345, 345.0])


def cap_group():
    return gp.data.StructuralGroup(
        name="cap", structural_relation=RELATION.ERODE,
        elements=[element("shale_cap", "#6d9eeb", gx, gy, gx * 0 + 340,
                          [(500, 500, 340)], [(0, 0, 1)])],
    )


# %%
# ``cx`` and ``cz`` are the cross profile of the channel base. Every value above the
# cap base is a shoulder point, so the shoulder height can be changed in one place.

# %%
def channel_model(shoulder, name):
    z = np.tile(np.where(cz > 340, shoulder, cz), 5)
    channel = gp.data.StructuralGroup(
        name="channel", structural_relation=RELATION.ERODE,
        elements=[element(
            "sand_fill", "#ffe599", np.tile(cx, 5),
            np.repeat([0, 250, 500, 750, 1000.0], cx.size), z,
            [(200, 500, shoulder), (500, 500, 260)], [(0, 0, 1), (0, 0, 1)],
        )],
    )
    return build([cap_group(), channel, strata_group()], name)


# %%
# With the shoulders at 345 m, 5 m above the cap base, the section through the middle
# of the model shows the intended geometry.

# %%
channel = channel_model(345.0, "channel")
gpv.plot_2d(channel, direction="y", position=500.0, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The sand is confined to the incision, 80 m deep and about 340 m wide at the base of
# the cap. The cap lies on top and the strata end against the channel flanks. The
# stepped flanks are the 20 x 10 m cells of the section.
#
# The pitfall is a shoulder *below* the cap base. The channel surface is then below the
# cap base outside the incision as well, so the channel group replaces the strata
# there too, and a thin sheet of sand lies under the cap across the whole model. With the
# shoulders at 330 m instead of 345 m, the check below counts the sand in a column at the
# western edge of the model, far from the incision.

# %%
sand_id = 2  # shale_cap = 1, sand_fill = 2
sand_thickness = {}
for shoulder in (345.0, 330.0):
    test = channel if shoulder == 345.0 else channel_model(shoulder, "channel_330")
    column = test.solutions.raw_arrays.lith_block.reshape(RESOLUTION)[2, 25, :]
    sand_thickness[int(shoulder)] = int((column == sand_id).sum() * cell_z)
pd.Series(sand_thickness, name="sand thickness at x = 50 m (m)").rename_axis(
    "shoulders at (m)")

# %%
# Lens: a closed surface
# ----------------------
# A lens needs no other group to bound it. It ends laterally because its surface is closed. The
# rule is the one for any body known by its outline (see
# :doc:`/guides/glossary`, and the page :ref:`sphx_glr_how_to_structures_c03_intrusions.py`): the unit lies on
# the side the orientations point to. A lens needs orientations that point *into* the
# body: ``(0, 0, -1)`` on its top, so that the field increases downward there, and
# ``(0, 0, 1)`` on its bottom.
#
# The synthetic lens is an oblate ellipsoid, centred at (500, 500, 220) m, with a radius of
# 300 m and a half-thickness of 30 m. It is described by 96 points (8 azimuths times 12
# angles). The lens is its own ``ERODE`` group above ``strata``.

# %%
az = np.linspace(0, 2 * np.pi, 9)[:-1]
ang = np.linspace(0, 2 * np.pi, 13)[:-1]
points = np.array(
    [[500 + 300 * np.cos(t) * np.cos(a), 500 + 300 * np.cos(t) * np.sin(a),
      220 + 30 * np.sin(t)]
     for a in az for t in ang]
)

# %%
# The two orientations sit at the top and the bottom of the ellipsoid and both point
# towards its centre.

# %%
lens_group = gp.data.StructuralGroup(
    name="lens",
    structural_relation=RELATION.ERODE,
    elements=[
        element("sand_lens", "#f1c232", points[:, 0], points[:, 1], points[:, 2],
                [(500, 500, 250), (500, 500, 190)], [(0, 0, -1), (0, 0, 1)])
    ],
)
lens = build([lens_group, strata_group()], "lens")
gpv.plot_2d(lens, direction="y", position=500.0, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The lens is 600 m wide and 60 m thick. Its volume follows from the cell counts of the
# lithology block times the volume of one cell (see
# :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py` for more on volumes). The
# exact volume of the ellipsoid is shown for comparison. Cells are 20 x 20 x 10 m, so
# the estimate is rough for a body 60 m thick, and the rim of the lens in the section is
# blocky for the same reason; the cell size, not the data, sets that.

# %%
cell_volume = np.prod([
    (EXTENT[2 * i + 1] - EXTENT[2 * i]) / RESOLUTION[i] for i in range(3)])
lens_cells = (lens.solutions.raw_arrays.lith_block == 1).sum()
print(f"lens volume from cells: {lens_cells * cell_volume / 1e6:.1f} million m3",
      f"ellipsoid, 4/3 pi a b c: {4 / 3 * np.pi * 300 * 300 * 30 / 1e6:.1f} million m3",
      sep="\n")

# %%
# Null space: empty space above a land surface
# --------------------------------------------
# The null-space flag is a different tool. A group with ``null_space=True`` marks the
# region it covers as *void*, not as a unit: the cells get the id ``-1`` in the
# lithology block and the group has no unit. It serves for the air above a modelled land
# surface, or for a region that you do not model. The group below, ``air``, has its
# points on an incised valley: 450 m at the sides and 250 m in the middle. The valley
# is known on five lines along y; five lines are used here, and with two the surface
# sags between them.
#
# ``null_space=True`` is a keyword of ``StructuralGroup``; the attribute can also be set
# on a group afterwards (``group.null_space = True``). A null-space group must be
# ``ERODE`` or ``ONLAP`` unless it is the last group, and GemPy checks this when the
# model is validated.

# %%
vx = np.array([0, 200, 400, 500, 600, 800, 1000.0])
vz = np.array([450, 440, 330, 250, 330, 440, 450.0])
air = gp.data.StructuralGroup(
    name="air",
    structural_relation=RELATION.ERODE,
    null_space=True,
    elements=[
        element("land_surface", "#dddddd", np.tile(vx, 5),
                np.repeat([0, 250, 500, 750, 1000.0], vx.size),
                np.tile(vz, 5), [(500, 500, 250)], [(0, 0, 1)])
    ],
)

# %%
# The air group is listed first, as the youngest, above the same two strata. After
# computing, the ids in the lithology block show what became void.

# %%
valley = build([air, strata_group()], "valley")
ids, counts = np.unique(valley.solutions.raw_arrays.lith_block, return_counts=True)
units = [e.name for e in valley.structural_frame.structural_elements_filtered]
print(f"ids and cells per id: {dict(zip(ids.tolist(), counts.tolist()))}",
      f"elements without the null element: {units}", sep="\n")

# %%
# ``-1`` is the void above the valley. The units get the ids ``1`` to ``3`` in the
# order of the second list (id *k* is element *k* - 1 of that list, so ``upper`` is 1,
# ``lower`` is 2 and ``basement`` is 3). The null element is skipped when numbering the
# units. A null-space surface exports no mesh.
#
# What the 2D plot shows
# ^^^^^^^^^^^^^^^^^^^^^^
# ``gempy_viewer`` colours the ids from the list that *includes* the null element, so
# every unit is drawn with the colour of the element before it. In the default plot
# below, ``upper`` is grey, ``lower`` has the colour of ``upper`` and the basement the
# colour of ``lower``. The void is grey as well, so the valley sides above 300 m cannot be told apart from
# ``upper``; only the floor, where the valley cuts below 300 m, shows as a notch.

# %%
gpv.plot_2d(valley, direction="y", position=500.0, show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The workaround below is a limitation of the viewer, not of the model. It gives
# ``plot_2d`` its own array of ids through ``override_regular_grid``, so that the void is
# drawn with the colour of the null element (light grey) and each unit with its own
# colour. If a later ``gempy_viewer`` fixes the colour shift, this cell is no longer needed.

# %%
lith_block = valley.solutions.raw_arrays.lith_block
n_null = 1  # one null-space element, listed first in the frame
shifted = np.where(lith_block > 0, lith_block + n_null, 1)
gpv.plot_2d(valley, direction="y", position=500.0, override_regular_grid=shifted,
            show_boundaries=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Which tool for which situation
# ------------------------------
# .. list-table::
#    :header-rows: 1
#    :widths: 22 32 14 32
#
#    * - Situation
#      - Construction
#      - Relation
#      - Example on this page
#    * - Unit thins out against an older surface
#      - Younger group over a tilted older one
#      - ``ONLAP``
#      - ``young_lower``
#    * - Channel fill cut into older rock
#      - Own group with the channel base, plus a younger flat cap
#      - ``ERODE``
#      - ``sand_fill`` under ``shale_cap``
#    * - Lens or isolated body
#      - Closed surface, orientations pointing into the body
#      - ``ERODE``
#      - ``sand_lens``
#    * - Air above land, or a region that is not modelled
#      - Group with ``null_space=True``
#      - ``ERODE``
#      - ``land_surface``
#
# Null space does not make lenses or pinch-outs. The null region is void, not rock:
# it has no unit and no mesh, and the cells are not counted in the unit volumes. A unit
# that should end against another rock needs a relation between groups, as above.
# (The older enum value ``StackRelationType.NULL_SPACE`` is converted to ``ERODE`` plus
# ``null_space=True``. Use the flag.) The relations between groups are described in
# :doc:`/guides/geological_relations`.
#
# For bodies that are thin compared with the spacing of the data, see
# :ref:`sphx_glr_how_to_structures_d04_dykes_sills_veins.py`.

# sphinx_gallery_thumbnail_number = 5
