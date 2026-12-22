"""
Stacking Layers: Order and Groups
=================================

How GemPy decides which unit lies above which, and what a structural group is

A geological model is a pile of units, and the pile has an order. This page builds a
small model with three units plus the basement, and shows how the order of the units
and their division into *structural groups* decide the picture. It also shows what
goes wrong when the order is wrong, and how to fix it.

.. card:: Requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in a few seconds`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer

.. admonition:: Terms used on this page
   :class: tip

   The :doc:`/guides/glossary` defines every term. The ones that matter here: a *surface* is
   a boundary, a *unit* (or layer) is the rock between surfaces, and a *structural group*
   (*group* for short) is a set of units that GemPy interpolates together.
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
# The geology
# -----------
# The model has three units and a basement. The oldest two, **Sandstone** and **Shale**,
# were deposited flat, then tilted and eroded. **Cover** was deposited later, flat, on
# top of the eroded surface. The contact between Cover and the tilted units is an
# unconformity: older rock is cut off by younger rock.
#
# GemPy takes each surface as surface points, and the dip as orientations. A surface point
# marks the **bottom** of its unit. So the three units give three surfaces, and the rock
# below the lowest surface is the basement.
#
# Cover is flat at z = 600 m. Sandstone and Shale fall towards the east by 0.25 m for every
# metre, and they are 160 m apart in depth. Each unit gets eight surface points and one
# orientation. The orientation is the pole to the surface, pointing up.

# %%
EXTENT = [0, 1000, 0, 1000, 0, 800]
X = np.array([100.0, 400.0, 700.0, 900.0] * 2)
Y = np.array([250.0] * 4 + [750.0] * 4)
# name: (z at x = 500, slope of the surface towards the east)
UNITS = {"Cover": (600.0, 0.0), "Sandstone": (520.0, 0.25), "Shale": (360.0, 0.25)}


# %%
# Two functions turn a list of unit names into the input tables. The first puts the
# surface points of each unit on its plane.

# %%
def make_surface_points(unit_names):
    """Eight surface points for each of the given units, on its plane."""
    z = [UNITS[name][0] - UNITS[name][1] * (X - 500.0) for name in unit_names]
    names = [name for name in unit_names for _ in X]
    return gp.data.SurfacePointsTable.from_arrays(
        x=np.tile(X, len(unit_names)), y=np.tile(Y, len(unit_names)),
        z=np.concatenate(z), names=names,
    )


# %%
# The second gives each unit one orientation, with the slope of its plane.

# %%
def make_orientations(unit_names):
    """One orientation for each of the given units, at the middle of the model."""
    z_at, slope = np.array([UNITS[name] for name in unit_names]).T
    n = len(unit_names)
    return gp.data.OrientationsTable.from_arrays(
        x=np.full(n, 500.0), y=np.full(n, 500.0), z=z_at,
        G_x=slope, G_y=np.zeros(n), G_z=np.ones(n), names=list(unit_names),
    )


# %%
# Every model on this page is built from these two tables by the same function, so
# the models differ only in the units they are given and in how those are grouped.

# %%
def build_model(name, unit_names=("Cover", "Sandstone", "Shale")):
    """A fresh model. Like any model made from tables, it starts with one group."""
    return gp.create_geomodel(
        project_name=name, extent=EXTENT, refinement=5,
        structural_frame=gp.data.StructuralFrame.from_data_tables(
            make_surface_points(unit_names), make_orientations(unit_names)),
    )


# %%
# Structural groups
# -----------------
# GemPy does not interpolate each surface alone. It interpolates one *scalar field* per
# group: a smooth 3D function whose isosurfaces are the surfaces of the units in that
# group. A group is therefore a set of units that follow one continuous sequence. Units in
# one group are **conformable**: they are parallel, deposited one after the other with no
# gap or erosion between them.
#
# A *structural group* is the object that holds those units. Older pages and API names
# call it a *series* or a *stack*; for example, the function ``map_stack_to_surfaces``
# used below.
#
# Two orders matter, and in both the **first entry is the youngest**:
#
# - the order of the groups in the model, which you set, and
# - the order of the units inside a group, which GemPy sorts for you (next sections).
#
# So a list of groups reads like a geological column, from the top down.
#
# A model built from data tables starts with all its units in one group, named
# ``default_formation``. ``map_stack_to_surfaces`` then sets the groups. It takes a
# dictionary of group name to unit names, and the order of the dictionary is the order of
# the groups, youngest first.

# %%
# The correct model
# -----------------
# Sandstone and Shale are conformable, so they share a group. Cover is separated from them
# by an unconformity, so it gets a group of its own, and since it is younger it comes
# first.

# %%
model = build_model("stacking")
gp.map_stack_to_surfaces(
    model, {"Cover_group": "Cover", "Tilted_group": ("Sandstone", "Shale")}
)
gp.compute_model(model)

# %%
# ``structural_groups`` lists the groups from youngest to oldest. ``structural_elements``
# lists every unit, in the same order, and the basement comes last.

# %%
[group.name for group in model.structural_frame.structural_groups]

# %%
[element.name for element in model.structural_frame.structural_elements]

# %%
gpv.plot_2d(model, direction="y", show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Cover lies flat and cuts the tilted units. The tilted units are cut off at the west,
# where Shale lies directly under Cover and Sandstone is gone.
#
# The basement
# ------------
# The unit at the bottom, which is not in the legend, is the **basement**. You do not define
# it: you give no surface points for it, and GemPy adds it automatically as the oldest
# unit. It fills everything below the lowest surface of the last group, so its top is the
# Shale surface, and it moves when the Shale points move. It is always the last entry in
# ``structural_elements``.
#
# So a model made of three surfaces has four units. The stepped edges in the section are the
# cells of the model's grid; a finer ``refinement`` would smooth them.

# %%
# The order inside a group
# ------------------------
# Inside a group, GemPy sorts the units after each computation, by the value of the
# group's scalar field at their surfaces, highest first. The field grows in the direction
# the orientations point. When the orientations point up, towards younger rock, as they do
# here, the sorted order is youngest first. So with such data the order you give inside a
# group is a starting point, and the result is still youngest first.
#
# Here the group is given oldest first, which is backwards. After computing, GemPy has
# sorted the units, and Sandstone, the younger unit, comes first.

# %%
tilted = build_model("tilted", unit_names=("Sandstone", "Shale"))
gp.map_stack_to_surfaces(tilted, {"Tilted_group": ("Shale", "Sandstone")})
given = [e.name for e in tilted.structural_frame.structural_groups[0].elements]
gp.compute_model(tilted)
ordered = [e.name for e in tilted.structural_frame.structural_groups[0].elements]
print(f"given:  {given}", f"sorted: {ordered}", sep="\n")

# %%
# The order *between* groups is not sorted this way, because there is no single field to
# compare them in. It is the geological age you give, and GemPy follows it.
#
# When units share a group, and when not
# --------------------------------------
# Put units in the same group when they follow one continuous sequence: they were
# deposited parallel to each other and one surface does not cut another. Put them in
# separate groups when a younger surface cuts an older one, or when the dip of one
# changes relative to the other. Here that gives:
#
# - Sandstone and Shale: parallel, no gap: **same group**.
# - Cover and Sandstone: different dip, Cover truncates Sandstone: **separate groups**.
#
# What if we get this wrong? The next two sections show two mistakes.

# %%
# Mistake 1: everything in one group
# ----------------------------------
# With all three units in one group, GemPy has to find one smooth field whose isosurfaces
# are a flat surface and two tilted ones. The flat surface and the tilted ones cross, and
# the isosurfaces of one field never cross. We skip ``map_stack_to_surfaces``, so the model
# keeps its single group.

# %%
one_group = build_model("one_group")
gp.compute_model(one_group)
print([e.name for e in one_group.structural_frame.structural_groups[0].elements])
gpv.plot_2d(one_group, direction="y", show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The printed list is the order GemPy found: Sandstone, then Cover, then Shale. Cover now
# sits just below Sandstone instead of above it, so the unit is left as thin slivers, and
# Sandstone takes over the region above its surface. The contacts also bend to
# compromise between the data. Units in one group cannot truncate each other.
#
# Mistake 2: groups in the wrong order
# ------------------------------------
# Now the groups are separate but the order is reversed: the older group is first, which
# tells GemPy it is the *youngest*.

# %%
reversed_order = build_model("reversed")
gp.map_stack_to_surfaces(
    reversed_order, {"Tilted_group": ("Sandstone", "Shale"), "Cover_group": "Cover"}
)
gp.compute_model(reversed_order)
print([group.name for group in reversed_order.structural_frame.structural_groups])
gpv.plot_2d(reversed_order, direction="y", show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The tilted units now erode the flat Cover, which is the opposite of the geology. Sandstone
# fills everything above its surface, including the region where Cover should be, and the
# Cover points sit inside the tilted units instead of on a contact. When a section looks
# wrong in this way, print the group names and check that the youngest group is first.

# %%
# Fixing the order
# ----------------
# The fix is to give the groups youngest first. Build the model again from its data and
# pass the mapping in the right order, as for the correct model. This works because the
# new model has a single group, so every group in the mapping is new. Note that
# ``map_stack_to_surfaces`` inserts new groups at their position in the dictionary but does
# not move groups that already exist, so calling it a second time on
# ``reversed_order`` would not reorder it.

# %%
fixed = build_model("fixed")
gp.map_stack_to_surfaces(
    fixed, {"Cover_group": "Cover", "Tilted_group": ("Sandstone", "Shale")}
)
gp.compute_model(fixed)
print([group.name for group in fixed.structural_frame.structural_groups])
gpv.plot_2d(fixed, direction="y", show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The section matches the correct model. In short:
#
# - the first group is the youngest; inside a group GemPy sorts the units by their field;
# - the basement is added for you, at the bottom;
# - units that follow one another without erosion share a group;
# - a surface that cuts older rock needs its own, younger, group.
#
# The :doc:`/guides/glossary` lists the other relations (``ONLAP``, ``FAULT``) that go
# beyond ``ERODE``.

# sphinx_gallery_thumbnail_number = 1
