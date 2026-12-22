"""
Several Faults: Which Cuts Which
================================

How GemPy orders faults in time, and how to say which groups each fault offsets

In a model with one fault, the fault offsets everything it crosses. With two
or three faults, new questions come up. Which fault is older? Does the younger fault
offset the older one, or does the older one cut straight through? And can a fault leave
the youngest rocks alone, as when a fault is buried by later deposits? GemPy answers all
of these with two things: the *order* of the structural groups, and a *fault relation
matrix*. This page builds a small model with two faults and shows what each setting does.

.. admonition:: Before this page
   :class: tip

   The terms *surface*, *unit*, *surface points*, *orientations* and *structural group*
   are defined in the :doc:`/guides/glossary`. Older pages and some API names call a
   structural group a "series" or a "stack" (for example ``map_stack_to_surfaces``).
   This page says "group".
"""

# %%
import numpy as np
import pandas as pd

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
import matplotlib.pyplot as plt


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))


# sphinx_gallery_end_ignore

# %%
# Two faults and two horizons
# ---------------------------
# The model has a 1000 x 1000 x 600 m box, and nothing in it changes along y, so every
# section is the same. Two normal faults dip east. The *early* fault dips 45 degrees and
# drops its east side by 50 m. The *late* fault is steeper, 70 degrees, and drops its east
# side by 60 m. The two planes cross at x = 400 m, z = 250 m. Two flat horizons are
# offset by both faults.
#
# The input data are built in the page, so it needs no downloads. The helpers below place
# surface points on a fault plane and on the horizons, with the throws already applied.
# They are not part of GemPy, so you can skip to the next cell.

# %%
EARLY = dict(dip_deg=45.0, throw_m=50.0)
LATE = dict(dip_deg=70.0, throw_m=60.0)


def fault_x(fault, z):
    """x (m) of a fault plane at z. All planes pass through x = 400 m, z = 250 m."""
    return 400.0 + (250.0 - z) / np.tan(np.radians(fault["dip_deg"]))


def fault_points(fault, moved_by=None):
    """Points on a fault plane. ``moved_by`` is a younger fault that displaces them."""
    z = np.repeat([60.0, 180.0, 300.0, 420.0, 540.0], 3)
    y = np.tile([200.0, 500.0, 800.0], 5)
    x = fault_x(fault, z)
    if moved_by is not None:  # the east side of the younger fault has dropped
        z = np.where(x > fault_x(moved_by, z), z - moved_by["throw_m"], z)
    return x, y, z


# %%
# A horizon point drops once for every fault it lies east of. ``plane_gradient`` gives
# the orientation of a fault from its dip.

# %%
def horizon_points(z0, xs):
    """A flat horizon at height z0, dropped by each fault whose east side it lies on."""
    x = np.array(xs, dtype=float)
    z = np.full_like(x, z0)
    z = np.where(x > fault_x(EARLY, z), z - EARLY["throw_m"], z)
    z = np.where(x > fault_x(LATE, z), z - LATE["throw_m"], z)
    return np.repeat(x, 2), np.tile([200.0, 800.0], len(xs)), np.repeat(z, 2)


def plane_gradient(dip_deg):
    """Gradient of a fault plane dipping east: it points up and to the east."""
    dip = np.radians(dip_deg)
    return (np.sin(dip), 0.0, np.cos(dip))


# %%
# The surface points come as ``{name: (x, y, z)}``, one entry per surface. GemPy wants
# them in a single table with a name for every point.

# %%
def points_table(surfaces):
    """GemPy surface points from ``{name: (x, y, z)}``."""
    return gp.data.SurfacePointsTable.from_arrays(
        x=np.concatenate([xyz[0] for xyz in surfaces.values()]),
        y=np.concatenate([xyz[1] for xyz in surfaces.values()]),
        z=np.concatenate([xyz[2] for xyz in surfaces.values()]),
        names=[name for name, xyz in surfaces.items() for _ in xyz[0]],
    )


# %%
# The orientations are given as ``{name: ((x, y, z), (G_x, G_y, G_z))}``, one
# measurement per surface. Both tables together make a structural frame.

# %%
def orientations_table(orientations, name_id_map):
    """GemPy orientations, one row per surface name."""
    at = np.array([a for a, _ in orientations.values()], dtype=float)
    grad = np.array([g for _, g in orientations.values()], dtype=float)
    return gp.data.OrientationsTable.from_arrays(
        x=at[:, 0], y=at[:, 1], z=at[:, 2],
        G_x=grad[:, 0], G_y=grad[:, 1], G_z=grad[:, 2],
        names=list(orientations),
        name_id_map=name_id_map,
    )


def frame_from(surfaces, orientations):
    points = points_table(surfaces)
    # both tables share the name-to-id map of the points
    orients = orientations_table(orientations, points.name_id_map)
    return gp.data.StructuralFrame.from_data_tables(surface_points=points,
                                                    orientations=orients)


# %%
# The order of the groups is the age of the faults
# ------------------------------------------------
# The tables become a structural frame and the frame becomes a model, as in the
# previous page. Every surface starts in one group. ``map_stack_to_surfaces`` then puts
# each fault in a group of its own. GemPy reads the groups from the youngest to the
# oldest: the first group is the youngest, the last is the oldest. Here the late fault
# comes first, then the early fault, then the group with the horizons. (Older pages and
# API names call a group a "series" or a "stack", hence ``map_stack_to_surfaces``.)

# %%
surfaces = {
    "late": fault_points(LATE),
    "early": fault_points(EARLY, moved_by=LATE),
    "top": horizon_points(460.0, [40, 110, 250, 280, 420, 700, 950]),
    "bottom": horizon_points(140.0, [40, 200, 330, 400, 475, 580, 800, 950]),
}
orientations = {
    "late": ((fault_x(LATE, 250.0), 500.0, 250.0), plane_gradient(LATE["dip_deg"])),
    "early": ((fault_x(EARLY, 250.0), 500.0, 250.0), plane_gradient(EARLY["dip_deg"])),
    "top": ((40.0, 500.0, 460.0), (0.0, 0.0, 1.0)),
    "bottom": ((40.0, 500.0, 140.0), (0.0, 0.0, 1.0)),
}

# %%
# The model covers the 1000 x 1000 x 600 m box. Four cells along y are enough, since
# nothing changes in that direction.

# %%
model = gp.create_geomodel(
    project_name="several_faults",
    extent=[0, 1000, 0, 1000, 0, 600],
    resolution=[150, 4, 60],  # a section of a model that does not change along y
    structural_frame=frame_from(surfaces, orientations),
)

# %%
# Now the groups, listed from the youngest to the oldest, and the two faults are
# declared as faults.

# %%
gp.map_stack_to_surfaces(
    gempy_model=model,
    mapping_object={
        "late fault": "late",
        "early fault": "early",
        "strata": ("top", "bottom"),
    },
)
gp.set_is_fault(model, ["late fault", "early fault"])

# %%
# A fault can only offset groups that are *older than itself*, that is, groups listed after
# it. The late fault can act on the early fault and on the strata. The early fault can
# act on the strata, but never on the late fault. Whatever is younger than a fault is
# untouched by it.
#
# The input data follow the same story. The early fault is the older one, so the late
# fault moved it after it formed. ``fault_points(EARLY, moved_by=LATE)`` therefore puts
# the early fault's points where you would measure them today: where the early fault lies
# on the east side of the late fault, its points have dropped 60 m.

# %%
# The fault relation matrix
# -------------------------
# The relations between groups live in one square matrix, one row and one column per
# group, in the same order as the list above. A ``True`` in row *i*, column *j* reads:
# "the fault in group *i* offsets group *j*". Rows are the faults that cut, columns are the
# groups that are cut. Because a fault only offsets older groups, every ``True`` sits above
# the diagonal.
#
# ``set_is_fault`` fills the matrix with its default: a fault offsets every group listed
# after it that is not itself a fault. Here that says the late fault offsets the strata
# and the early fault offsets the strata. Neither fault offsets the other.

# %%
def show_matrix(frame):
    """Show the fault relation matrix as a table, rows cut columns."""
    names = [group.name for group in frame.structural_groups]
    table = pd.DataFrame(frame.fault_relations, index=names, columns=names)
    table.index.name = "cuts (row)  /  is cut (column)"
    return table


show_matrix(model.structural_frame)

# %%
# The row "strata" is all ``False`` because the strata are not a fault: the row of a group
# that is not a fault is ignored. The diagonal is always ``False``, since a fault does not
# offset itself.

# %%
# Computing the model
# -------------------

# %%
gp.compute_model(model)
gpv.plot_2d(model, direction="y", cell_number="mid", show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Both horizons step down to the east at each fault, 50 m at the early fault and 60 m at
# the late one, so 110 m in total. The fault lines are drawn too: the steeper line is the
# late fault, the 45 degree line is the early fault. Both are drawn through the whole
# section, because a fault's scalar field exists everywhere in the model. The small
# steps in the lowest unit between the two faults come from the grid resolution, not
# from the geology.
#
# The strata are right, but look at the early fault. It is not a straight line: it bends
# near the late fault. The next section shows why.

# %%
# Does the late fault offset the early fault?
# -------------------------------------------
# The entry in row "late fault", column "early fault" decides whether the late fault
# moves the early one. In the default matrix it is ``False``. To see what that does, look
# at the early fault's own scalar field, the field GemPy interpolates from the early
# fault's surface points and orientation. Each group has one, selected with ``series_n``:
# the position of the group in the list, counting from 0, so the early fault is
# ``series_n=1``. The coloured bands are contours of the field.
#
# With ``False``, GemPy treats the early fault's data as a surface that nothing has moved.
# The points on the east side of the late fault do not lie on the plane through the points
# above, so the early fault's surface has to bend to pass through all of them. The contours
# curve and the early fault is drawn as a curve, with no step. That curve is an artefact of
# the ``False`` entry: the early fault has not become curved in the ground. GemPy has not
# been told that the late fault moved it.

# %%
gpv.plot_2d(
    model,
    direction="y",
    cell_number="mid",
    series_n=1,
    show_scalar=True,
    show_lith=False,
    show_data=True,
)

# %%
# Now we change the entry. ``set_fault_relation`` takes the whole matrix; we set the first
# row to ``[0, 1, 1]`` so that the late fault offsets the early fault and the strata.
# Nothing else in the model changes.

# %%
gp.set_fault_relation(
    model.structural_frame,
    np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]]),
)
show_matrix(model.structural_frame)

# %%
gp.compute_model(model)
gpv.plot_2d(
    model,
    direction="y",
    cell_number="mid",
    series_n=1,
    show_scalar=True,
    show_lith=False,
    show_data=True,
)

# %%
# With ``True``, GemPy treats the early fault's data as a plane that the late fault has
# displaced. Below the crossing the early fault lies on the east side of the late fault,
# so its points sit 60 m lower than the plane through the points above. The contours of
# the field are therefore straight on each side of the late fault and step where they
# meet it: look along the late fault, the steeper line, between about z = 250 m and
# z = 150 m. The two straight pieces of the early fault are the same plane, offset by the
# late fault.

# %%
gpv.plot_2d(model, direction="y", cell_number="mid", show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The strata hardly change between the two settings, because the late fault offsets them
# in both. Which fault is the younger is a geological decision, made from cross-cutting
# relations in your data. GemPy does not infer it, and the matrix is where you record it.

# %%
# A fault that cuts only some groups
# ----------------------------------
# A fault does not have to cut every group. A common case is a fault that stopped moving
# before the youngest rocks were deposited. Those rocks are younger than the fault, so they
# go first in the list of groups, ahead of the fault. In the next model the groups, from
# the youngest, are ``cover`` (one surface), ``fault``, and ``lower`` (two horizons).
#
# ``cover`` is listed before the fault, so the fault is older than the cover and cannot
# offset it. The two horizons of ``lower`` come after the fault, so the fault can offset
# them, and the matrix says it does. The result is an unconformity: the cover lies flat
# over faulted rocks.

# %%
FAULT_DIP = 60.0


def fault_plane_x(z):
    """x (m) of a fault dipping 60 degrees east, through x = 500 m at z = 250 m."""
    return 500.0 + (250.0 - z) / np.tan(np.radians(FAULT_DIP))


def lower_horizon(z0, west, east, throw=80.0):
    """A horizon at height z0 on the west side and z0 - throw on the east side."""
    x = np.array(west + east, dtype=float)
    z = np.where(x > fault_plane_x(z0), z0 - throw, z0)
    return np.repeat(x, 2), np.tile([200.0, 800.0], len(x)), np.repeat(z, 2)


# %%
# The data of this model are one fault dipping 60 degrees, a flat ``cover`` that no
# throw applies to, and two horizons with an 80 m drop.

# %%
fault_z = np.repeat([40.0, 120.0, 200.0, 280.0, 360.0], 3)
buried_surfaces = {
    "cover": lower_horizon(420.0, [100, 300, 500, 700, 900], [], 0.0),
    "fault": (fault_plane_x(fault_z), np.tile([200.0, 500.0, 800.0], 5), fault_z),
    "upper horizon": lower_horizon(300.0, [100, 250, 400], [680, 800, 950]),
    "lower horizon": lower_horizon(170.0, [100, 250, 400], [680, 800, 950]),
}
buried_orientations = {
    "cover": ((100.0, 500.0, 420.0), (0.0, 0.0, 1.0)),
    "fault": ((500.0, 500.0, 250.0), plane_gradient(FAULT_DIP)),
    "upper horizon": ((100.0, 500.0, 300.0), (0.0, 0.0, 1.0)),
    "lower horizon": ((100.0, 500.0, 170.0), (0.0, 0.0, 1.0)),
}

# %%
# The group order is what buries the fault: ``cover`` comes first, so it is younger
# than the fault.

# %%
buried_model = gp.create_geomodel(
    project_name="buried_fault",
    extent=[0, 1000, 0, 1000, 0, 500],
    resolution=[100, 4, 50],
    structural_frame=frame_from(buried_surfaces, buried_orientations),
)
gp.map_stack_to_surfaces(
    gempy_model=buried_model,
    mapping_object={
        "cover": "cover",
        "fault": "fault",
        "lower": ("upper horizon", "lower horizon"),
    },
)
gp.set_is_fault(buried_model, ["fault"])

# %%
# The matrix is the default that ``set_is_fault`` gives, and no call to
# ``set_fault_relation`` is needed. The fault is in row 1 and only the group ``lower``
# (column 2) is marked. The entry for ``cover`` (column 0) is ``False``, and it could not
# be ``True``: it would sit below the diagonal, and a fault never offsets a group that
# is listed before it. The order of the list alone keeps the cover unfaulted.

# %%
show_matrix(buried_model.structural_frame)

# %%
gp.compute_model(buried_model)
gpv.plot_2d(buried_model, direction="y", cell_number="mid", show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The two lower horizons step down 80 m across the fault, and the surface at the base of
# the cover, 420 m, runs straight over it. The green unit is therefore thicker east of the
# fault than west of it, which is what an unconformity looks like in a section. The fault
# line is drawn up through the cover as well, because a fault's field exists everywhere,
# but the cover is not displaced.
#
# Two more points about the row of a fault.
#
# * A fault that cuts only some of the older groups is the case of the default matrix
#   above: the late fault with the row ``[0, 0, 1]`` cuts the strata and leaves the early
#   fault alone. Set the row to ``True`` only for the groups the fault really cuts.
# * A fault can only offset a group that has data on *both* sides of it. If a group has
#   data on one side only, GemPy warns (``fault_one_sided``) and drops that relation, so
#   the fault does not offset that group and its layers continue across it. The previous
#   page shows this case.

# %%
# Summary
# -------
# * The order of the structural groups is the order in time, youngest first. A fault can
#   only offset groups listed after it.
# * ``frame.fault_relations`` is a square matrix; ``set_is_fault`` fills it so that a fault
#   offsets every older group that is not a fault. ``True`` in row *i*, column *j* means the
#   fault of group *i* offsets group *j*. Set it with ``gp.set_fault_relation``.
# * A fault does not offset another fault by default. Set the entry of a younger fault on an
#   older fault to ``True`` when the younger fault moved it. With ``False``, GemPy bends the
#   older fault to fit its displaced data. With ``True``, the older fault is one plane with
#   a step where the younger fault crosses it.
# * To keep a fault from cutting a group, either put that group before the fault in the
#   list (it is younger), or leave its entry ``False``.
#
# The faults here are infinite planes. Faults that end inside the model are covered in
# :ref:`sphx_glr_tutorials_c_advanced_f06_finite_faults.py`.
#
# For a branch fault that stops at a main fault, see
# :ref:`sphx_glr_how_to_structures_h08_fault_networks.py`.

# sphinx_gallery_thumbnail_number = 4
