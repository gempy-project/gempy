"""
Fault Throw
===========

How GemPy gets the throw of a fault: from the surface points on both sides, not from a parameter

GemPy has no "throw" parameter. A fault adds a step to the scalar field of each group it
offsets, and the size of the step is fixed by the surface points of that group on both
sides of the fault. This page builds one synthetic normal fault, measures the throw the
model actually produces, changes it by moving points, shows why a growth fault needs its
horizons in separate groups, and says where to place points.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas

   **Beyond core GemPy:** ``gempy_viewer`` (2D sections), ``matplotlib`` (figures),
   ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py` builds a first faulted
   model and explains ``set_is_fault`` and the fault relations.
"""

# %%
# The data are synthetic and written out in the page: a box of 1000 m on each side, a
# fault dipping 60 degrees to the east and two horizons, ``A`` at 600 m and ``B`` at 400 m
# west of the fault. The east block is the one that moves down.

# %%
import warnings

import numpy as np
import pandas as pd

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    if legend is not None:
        legend.set_loc("upper left")
        legend.set_bbox_to_anchor((1.01, 1.0))
# sphinx_gallery_end_ignore

# %%
# Every element of the page, fault or horizon, is made from coordinates typed into one
# helper.

# %%
def make_element(name, x, y, z, ox, oy, oz, gradient, color):
    """A structural element from points (x, y, z) and orientations (ox, oy, oz)."""
    gradient = np.atleast_2d(np.asarray(gradient, dtype=float))
    orientations = gp.data.OrientationsTable.from_arrays(
        x=np.atleast_1d(np.asarray(ox, dtype=float)),
        y=np.atleast_1d(np.asarray(oy, dtype=float)),
        z=np.atleast_1d(np.asarray(oz, dtype=float)),
        G_x=gradient[:, 0], G_y=gradient[:, 1], G_z=gradient[:, 2], names=name,
    )
    points = gp.data.SurfacePointsTable.from_arrays(
        x=np.asarray(x, dtype=float), y=np.asarray(y, dtype=float),
        z=np.asarray(z, dtype=float), names=name,
    )
    return gp.data.StructuralElement(name=name, color=color, surface_points=points,
                                     orientations=orientations)


# %%
# The fault and the horizons then differ only in where their points sit. A horizon takes
# its throw as the height difference between its west and east points.

# %%
DIP = np.radians(60)


def fault_element():
    """A plane through x = 500 at z = 500, dipping 60 degrees to the east."""
    # three depths on two lines
    z = np.array([900, 500, 100.0] * 2)
    x = 500 + (500 - z) / np.tan(DIP)
    y = np.repeat([200.0, 800.0], 3)
    # normal of the plane
    pole = (np.sin(DIP), 0, np.cos(DIP))
    return make_element("fault", x, y, z, 500, 500, 500, pole, "#333333")


def horizon_element(name, z_west, throw, color, west=(100, 300), east=(700, 900)):
    """A flat horizon at z_west in the west block, z_west - throw in the east."""
    # two points per block, two lines
    x = np.array([*west, *east] * 2, dtype=float)
    y = np.repeat([200.0, 800.0], 4)
    z = np.where(x > 500, z_west - throw, z_west)
    # One upward orientation per block, at the level of that block's points.
    return make_element(name, x, y, z, [200, 800], [500, 500], [z_west, z_west - throw],
                        [(0, 0, 1), (0, 0, 1)], color)


# %%
# Base case: 100 m of throw on two horizons in one group
# ------------------------------------------------------
# The fault is the first group, which makes it the youngest. Horizons ``A`` and ``B`` share
# one group. Their east-side points sit 100 m lower than their west-side points. That is the
# only place where the throw is stated.


# %%
EXTENT = [0, 1000, 0, 1000, 0, 1000]


def fault_group_of_page():
    """The FAULT group that holds the page's one fault."""
    return gp.data.StructuralGroup(
        name="fault_group", elements=[fault_element()],
        structural_relation=gp.data.StackRelationType.FAULT)


# %%
# The horizons go into one group or into two, which the page compares further down.

# %%
def horizon_groups(a, b, split_groups):
    """The ERODE groups holding horizons A and B: one shared, or one each."""
    erode = gp.data.StackRelationType.ERODE
    if split_groups:
        return [
            gp.data.StructuralGroup(name="group_A", elements=[a],
                                    structural_relation=erode),
            gp.data.StructuralGroup(name="group_B", elements=[b],
                                    structural_relation=erode),
        ]
    return [gp.data.StructuralGroup(name="strata", elements=[a, b],
                                    structural_relation=erode)]


# %%
# ``build_model`` puts the fault group first and tells GemPy which groups it offsets.

# %%
def build_model(name, throw_a, throw_b, split_groups=False):
    """Fault group first; horizons A and B in one group, or one group each."""
    a = horizon_element("A", 600, throw_a, "#e6a43b")
    b = horizon_element("B", 400, throw_b, "#4c8fbd")
    groups = [fault_group_of_page(), *horizon_groups(a, b, split_groups)]
    frame = gp.data.StructuralFrame(structural_groups=groups,
                                    color_gen=gp.data.ColorsGenerator())
    model = gp.create_geomodel(project_name=name, extent=EXTENT, refinement=5,
                               structural_frame=frame)
    # This page sets the relations directly instead of calling gp.set_is_fault.
    # fault_relations[i, j] is True when group i offsets group j.
    relations = np.zeros((len(groups), len(groups)), dtype=bool)
    relations[0, 1:] = True
    model.structural_frame.fault_relations = relations
    return model


# %%
# The base case has 100 m on both horizons.

# %%
base = build_model("fault_throw_base", throw_a=100, throw_b=100)
gp.compute_model(base)
gpv.plot_2d(base, direction="y", cell_number="mid", show_data=True)
legend_outside()

# %%
# Measuring the modelled throw
# ----------------------------
# The picture shows a step, but not its size. ``gp.evaluate_fields`` returns the raw
# scalar field of every group at points you choose, without recomputing the model. A
# horizon is where the field of its group equals the value stored for its surface points,
# in ``model.solutions.raw_arrays.scalar_field_at_surface_points``. That attribute is a
# list with one array per group (the arrays have different lengths); the first group is the
# fault, so the horizons start at index 1.
#
# The helper below samples a vertical line, finds where the field crosses each stored
# value and returns the heights. The points go in as a C-contiguous array
# (``np.ascontiguousarray``).


# %%
def crossing_height(z, f):
    """Height of the first sign change of f, interpolated between the two samples."""
    i = np.flatnonzero(np.diff(np.sign(f)) != 0)[0]
    return z[i] - f[i] * (z[i + 1] - z[i]) / (f[i + 1] - f[i])


# %%
# Each stored value of each requested group gives one horizon height.

# %%
def horizon_heights(model, x, y=500.0, groups=(1,)):
    """Height of each horizon of each offset group on the vertical line at (x, y).

    ``groups``: group indices to read (the fault group is 0). Heights in m, in group
    order and in the order of each group's stored surface values.
    """
    # 0.5 m spacing
    z = np.linspace(0, 1000, 2001)
    points = np.ascontiguousarray(np.column_stack(
        [np.full_like(z, x), np.full_like(z, y), z]))
    # shape (groups, points)
    fields = gp.evaluate_fields(model, points)
    surface_values = model.solutions.raw_arrays.scalar_field_at_surface_points
    heights = []
    for g in groups:
        for level in np.ravel(surface_values[g]):
            heights.append(crossing_height(z, fields[g] - float(level)))
    return heights


# %%
# The throw of a horizon is its height on a line in the west block minus its height on a
# line in the east block.

# %%
def throw_table(model, groups):
    """Heights west (x = 50) and east (x = 950), and their difference, per horizon."""
    west = horizon_heights(model, 50, groups=groups)
    east = horizon_heights(model, 950, groups=groups)
    # The surface values of one group are stored in order of the group's elements. Sort
    # by height so that the rows read A, B from the top whatever the group layout.
    order = np.argsort(west)[::-1]
    return pd.DataFrame({
        "horizon": ["A", "B"],
        "west x=50 (m)": np.array(west)[order].round(1),
        "east x=950 (m)": np.array(east)[order].round(1),
        "throw (m)": (np.array(west)[order] - np.array(east)[order]).round(1),
    })


# %%
# The two lines sit far from the data (x = 50 and x = 950 are outside the data columns at
# 100 and 900), so the table shows what the interpolation did, not what was typed in.

# %%
throw_table(base, groups=[1])

# %%
# Both horizons are reproduced: 600 and 400 m in the west, 500 and 300 m in the east, a
# throw of 100 m each. Later tables in this page use the same helper.

# %%
# Changing the throw
# ------------------
# To make the throw 200 m, move the east points of both horizons down another 100 m and
# compute again. Nothing else changes: not the fault, not the orientations, not the group
# layout.

# %%
bigger = build_model("fault_throw_200", throw_a=200, throw_b=200)
gp.compute_model(bigger)
throw_table(bigger, groups=[1])

# %%
# The modelled throw is 200 m on both horizons.

# %%
gpv.plot_2d(bigger, direction="y", cell_number="mid", show_data=True)
legend_outside()

# %%
# Growth faults: one offset per fault and group
# ---------------------------------------------
# A fault adds one step to the scalar field of a group, not one per horizon. If the
# horizons of one group need different throws, as in a growth fault where the older,
# deeper horizon has moved more, the single step becomes a compromise. Here ``A``, the
# younger horizon, has 50 m of throw and ``B``, the older, 100 m, both in one group.

# %%
growth_one = build_model("growth_one_group", throw_a=50, throw_b=100)
gp.compute_model(growth_one)
throw_table(growth_one, groups=[1])

# %%
# The model gives about 63 m on ``A`` and 86 m on ``B``, neither of the data values. Putting
# each horizon in a group of its own gives each group its own step, and the fault offsets
# both groups.

# %%
growth_split = build_model("growth_split", throw_a=50, throw_b=100, split_groups=True)
gp.compute_model(growth_split)
throw_table(growth_split, groups=[1, 2])

# %%
# Now the throws are 50 m on ``A`` and 100 m on ``B``, as in the data. The group order is
# the stratigraphic order: the younger horizon is the first group after the fault. The cost is that the two horizons are
# no longer in one continuous field, so ``A`` is the younger group and cuts ``B``
# wherever they would meet. That is acceptable when ``B`` lies below ``A`` everywhere, as
# here.
#
# Where a contact meets the fault, the section shows a staircase about one cell wide
# (about 31 m at ``refinement=5``). It comes from the cell size along the inclined fault
# and appears in every section on this page; the heights in the tables are read from the
# field, not from the cells. The thin lines in the figures are contours that join the
# nodes of the section grid, so they ramp across the step; the field itself steps at the
# fault.

# %%
gpv.plot_2d(growth_split, direction="y", cell_number="mid", show_data=True)
legend_outside()

# %%
# Where to place the points
# -------------------------
# - **Both sides, for every offset group.** The step is the difference between the west
#   and east points of that group. A group with points on one side only has no step.
# - **Near the fault for the cutoffs, far from it for the regional level.** Points close
#   to the fault fix the throw at the fault; points far away fix the level of the
#   horizon in each block.
# - **Not on the fault plane.** Keep the points of an offset group away from the fault
#   surface by more than about ``1e-4`` of the model diagonal (about 0.2 m here); closer
#   points can fall on the wrong side in float32. See :doc:`/numerical_robustness`. The
#   closest points above are about 20 m from the fault plane, far more than 0.2 m.
# - **At least two lines along strike.** The data above sit on ``y = 200`` and ``y = 800``,
#   with orientations on ``y = 500``. A horizon that is not flat needs more lines, or it
#   sags between them.

# %%
# What happens with points on one side only? The group below has the east points removed.
# The engine drops the fault relation for that group and says so with a warning. Capture
# it with ``warnings.catch_warnings`` to read it.

# %%
# Horizon A with its two west points per line only.
west_only = make_element(
    "A", [100, 300] * 2, np.repeat([200.0, 800.0], 2), [600.0] * 4, 200, 500, 600,
    (0, 0, 1), "#e6a43b")
one_sided = gp.create_geomodel(
    project_name="one_sided", extent=EXTENT, refinement=5,
    structural_frame=gp.data.StructuralFrame(
        structural_groups=[
            fault_group_of_page(),
            gp.data.StructuralGroup(
                name="strata", elements=[west_only],
                structural_relation=gp.data.StackRelationType.ERODE),
        ],
        color_gen=gp.data.ColorsGenerator()))
one_sided.structural_frame.fault_relations = np.array([[False, True], [False, False]])

# %%
# The relation is set as before. Computing the model is what raises the warning.

# %%
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    gp.compute_model(one_sided)
for w in caught:
    if "fault_one_sided" in str(w.message):
        print(w.message)

# %%
# The fault no longer offsets the group, so ``A`` runs straight through it.

# %%
gpv.plot_2d(one_sided, direction="y", cell_number="mid", show_data=True)
legend_outside()

# %%
# When the throw changes along strike
# -----------------------------------
# A fault in ``gp.data.StructuralFrame`` as above cuts the whole model with the same step.
# A throw that dies out toward a tip line needs a finite fault; see
# :ref:`sphx_glr_tutorials_c_advanced_f06_finite_faults.py`, which covers ``FiniteFault``
# and its slip multiplier. For a fault with a fixed step, ``gp.evaluate_fields`` as above
# is how to check it; the field-query tools are described in
# :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`.

# %%
# Checklist
# ---------
# - Every horizon group the fault offsets has points on **both** sides of the fault.
# - Horizons with different throws are in **separate groups**, listed from youngest to
#   oldest after the fault group.
# - The east and west points differ by the throw you intend; measure the modelled throw
#   with ``gp.evaluate_fields`` on lines away from the data, as in ``throw_table``.
# - The throw direction comes from the data, not from the polarity of the fault
#   orientation: reversing the orientation of the fault does not turn a down-to-east
#   step into a down-to-west one.
#
# Next: :ref:`sphx_glr_how_to_structures_h08_fault_networks.py` for faults
# that meet. The relations between groups are listed in
# :doc:`/guides/geological_relations`.

# sphinx_gallery_thumbnail_number = 1
