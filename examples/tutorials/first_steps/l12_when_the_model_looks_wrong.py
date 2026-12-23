"""
When the Model Looks Wrong
==========================

A symptom, its usual cause and the fix, each reproduced on a tiny model

A model that computes without an error can still look wrong. This page goes through
the most common symptoms. For each one, a small model reproduces it, a short section
names the cause, and a second figure shows the fixed model. The last section covers
the errors GemPy raises when you call ``compute_model``.

All models here are small 3D models (a 100 x 100 x 100 box) with inline data, all at
y = 50. Each figure shows the vertical section at y = 50, so the data are visible in it. Terms used below (*surface
points*, *orientations*, *structural groups*) are defined in :doc:`/guides/glossary`.
Structural groups are called *series* or *stacks* in older pages and in API names such
as ``map_stack_to_surfaces``. The first group in the list is the youngest.

.. note::
   When a symptom survives everything below, the cause may be numerical rather than
   geological. See :doc:`/numerical_robustness` for those.
"""

# %%
import warnings

import numpy as np

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore


def make_model(points, orientations, groups, faults=()):
    """Build a 2D-section model (y = 50) from inline data.

    points: {surface name: [(x, z), ...]}, in the order of the surface ids.
    orientations: [(surface name, x, z, gradient_x, gradient_z), ...]; may be empty.
    groups: {group name: (surface names)}, youngest group first.
    faults: names of the groups to set as faults.
    """
    ids = {name: i for i, name in enumerate(points)}
    xs, zs, names = [], [], []
    for name, pts in points.items():
        for x, z in pts:
            xs.append(x), zs.append(z), names.append(name)
    surface_points = gp.data.SurfacePointsTable.from_arrays(
        x=np.array(xs, dtype=float), y=np.full(len(xs), 50.0),
        z=np.array(zs, dtype=float),
        names=names, name_id_map=ids)
    if orientations:
        o = list(zip(*orientations))
        orientation_table = gp.data.OrientationsTable.from_arrays(
            x=np.array(o[1], dtype=float), y=np.full(len(o[1]), 50.0),
            z=np.array(o[2], dtype=float),
            G_x=np.array(o[3], dtype=float), G_y=np.zeros(len(o[3])),
            G_z=np.array(o[4], dtype=float),
            names=list(o[0]), name_id_map=ids)
    else:
        orientation_table = gp.data.OrientationsTable.initialize_empty()
    frame = gp.data.StructuralFrame.from_data_tables(surface_points, orientation_table)
    model = gp.create_geomodel(project_name='tiny', extent=[0, 100, 0, 100, 0, 100],
                               refinement=5, structural_frame=frame)
    gp.map_stack_to_surfaces(model, groups)
    if faults:
        gp.set_is_fault(model, list(faults))
    return model
# sphinx_gallery_end_ignore

# %%
# The reference: a working model
# ------------------------------
# A small helper, hidden on this page, builds every model below with public calls.
# It creates the model with ``gp.create_geomodel`` (extent 0 to 100 in each
# direction, refinement 5), places all data at y = 50, maps the groups with
# ``gp.map_stack_to_surfaces`` and calls ``gp.set_is_fault`` for the groups named in
# ``faults``. Points are given as ``{surface: [(x, z), ...]}``, orientations as
# ``(surface, x, z, gradient_x, gradient_z)`` and groups as a dictionary, youngest
# group first. To build a model step by step with the public API, see
# :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.
#
# GemPy computes a *scalar field*, a number at every point of the box. Each surface is
# the line where this number takes one value, and the number grows towards younger
# rock.
#
# Every case below starts from this one. Two surfaces, ``Sandstone`` at z = 70 and
# ``Shale`` at z = 40, with three surface points each. A surface marks the *bottom*
# of the unit that carries its name, so ``Sandstone`` is the unit above z = 70. Below
# ``Shale`` is the ``basement``, which GemPy adds itself. One orientation says which
# way the layers face: a gradient pointing up, ``(0, 1)`` in x and z, means that
# the scalar field grows upwards, towards the younger rock.

# %%
points = {
    'Sandstone': [(10, 70), (50, 70), (90, 70)],
    'Shale': [(10, 40), (50, 40), (90, 40)],
}
orientations = [('Sandstone', 50, 70, 0, 1)]   # name, x, z, gradient x, gradient z

model = make_model(points, orientations, {'Strat': ('Sandstone', 'Shale')})
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# Symptom 1: a unit is missing
# ----------------------------
# Here ``Sandstone`` has been put in its own group, and that group is listed
# *after* the group holding ``Shale``. The order of groups is the order of age,
# youngest first, and a group erodes everything below it in the list. The
# ``Shale`` group is now the youngest and cuts away the ``Sandstone``. Its points
# are still in the plot, but no cells carry its colour.

# %%
model = make_model(
    points,
    [('Sandstone', 50, 70, 0, 1), ('Shale', 50, 40, 0, 1)],
    {'Shale_group': ('Shale',), 'Sandstone_group': ('Sandstone',)},
)
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **Cause.** A group erodes the groups after it in the list. A unit that sits above
# another one in the field must be in a group that comes earlier, or in the same
# group.
#
# **Fix.** Put the younger group first, or put both surfaces in one group. Both
# groups need an orientation, as they do here.

# %%
model = make_model(
    points,
    [('Sandstone', 50, 70, 0, 1), ('Shale', 50, 40, 0, 1)],
    {'Sandstone_group': ('Sandstone',), 'Shale_group': ('Shale',)},
)
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# Inside one group the order in the mapping does not matter in this model. After
# computing, GemPy sorts the surfaces of a group by the value of the scalar field at
# their points, so listing
# ``('Shale', 'Sandstone')`` gives the same result as the reference model.
#
# A related mistake is to give points the wrong surface name, for example by
# swapping the names of two surfaces when reading a table. The surface then
# follows the wrong points, and a unit can end up in the wrong place.
# Plot the input data on its own and check which colour each point has:
# ``gpv.plot_2d(model, show_lith=False)``.

# %%
# Symptom 2: the layers are upside down
# -------------------------------------
# An orientation is a gradient vector: it points towards higher values of the
# scalar field, which is the younger side of the surface. Give it the opposite sign
# (the polarity) and the field is inverted. In the figure the ``basement`` now sits
# on top and each unit lies *below* its own surface instead of above it: ``Sandstone``
# fills the old ``Shale`` band and ``Shale`` fills everything below z = 40, although
# every surface point is where it was. The legend lists ``Shale`` first because, after
# computing, GemPy re-sorts the surfaces of a group by their scalar-field value.

# %%
model = make_model(points, [('Sandstone', 50, 70, 0, -1)],
                   {'Strat': ('Sandstone', 'Shale')})
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **Cause.** The gradient of the orientation points down, so the younger rock is
# below the surface.
#
# **Fix.** Flip the sign of the gradient so that it points towards the younger
# unit. If you enter orientations with ``gp.add_orientations`` as azimuth, dip and
# polarity, change the sign of the polarity; if you use ``pole_vector``, flip the
# vector.

# %%
model = make_model(points, [('Sandstone', 50, 70, 0, 1)],
                   {'Strat': ('Sandstone', 'Shale')})
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# Symptom 3: everything is one colour
# -----------------------------------
# The section shows a single unit, or the whole box has one colour. Here the depths
# were entered as negative numbers, so every surface point and the orientation lie
# below the box, which spans z = 0 to 100.

# %%
below_points = {
    'Sandstone': [(10, -30), (50, -30), (90, -30)],
    'Shale': [(10, -60), (50, -60), (90, -60)],
}
model = make_model(below_points, [('Sandstone', 50, -30, 0, 1)],
                   {'Strat': ('Sandstone', 'Shale')})
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **Cause.** The data lie outside the model extent, so no surface crosses the box and
# every cell falls on the same side of all of them. Typical reasons are depths entered
# as positive numbers below the surface, a wrong sign, or data and extent in different
# units or coordinate systems. With the data above the box, the whole section takes
# the ``basement`` colour instead.
#
# **Fix.** Correct the values, or set the extent so that it contains the data.

# %%
below_fixed = {
    'Sandstone': [(10, 70), (50, 70), (90, 70)],
    'Shale': [(10, 40), (50, 40), (90, 40)],
}
model = make_model(below_fixed, [('Sandstone', 50, 70, 0, 1)],
                   {'Strat': ('Sandstone', 'Shale')})
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# Symptom 4: the fault does not offset anything
# ---------------------------------------------
# The next model has a vertical fault at x = 55. The right block has moved down by
# ten units. The fault is a surface of its own, with its own group and an orientation
# that points to the right.
#
# The data for the layers: the ``Sandstone`` is at z = 60 on the left and z = 50
# on the right, the ``Shale`` at z = 30 and z = 20.

# %%
fault_points = {
    'Fault': [(55, 10), (55, 50), (55, 90)],
    'Sandstone': [(10, 60), (30, 60), (70, 50), (90, 50)],
    'Shale': [(10, 30), (30, 30), (70, 20), (90, 20)],
}
fault_orientations = [('Fault', 55, 50, 1, 0), ('Sandstone', 20, 60, 0, 1)]
fault_groups = {'Fault_group': ('Fault',), 'Strat': ('Sandstone', 'Shale')}

# %%
# **4a. The group is not marked as a fault.** Without ``set_is_fault`` the fault
# group is a normal stratigraphic group. Its surface becomes the boundary of a unit
# called ``Fault``, and nothing is offset. In the figure the ``Fault`` unit fills the
# right half, because its orientation points right and the right side counts as
# younger, and it hides the layers there.

# %%
model = make_model(fault_points, fault_orientations, fault_groups)
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **Fix.** Call ``gp.set_is_fault`` with the name of the group, then compute again.

# %%
gp.set_is_fault(model, ['Fault_group'])
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **4b. The fault group is listed after the layers.** A fault can only offset the
# groups that come after it. Listed last, it does not offset the layers: they bend
# smoothly between the data on the two sides, and a ``Fault``-coloured unit appears
# in the lower right, below the ``Shale``.

# %%
model = make_model(fault_points, fault_orientations,
                   {'Strat': ('Sandstone', 'Shale'), 'Fault_group': ('Fault',)},
                   faults=['Fault_group'])
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **Fix.** Put the fault group first. ``gp.map_stack_to_surfaces`` sets the order
# of the groups from the order of the dictionary.

# %%
model = make_model(fault_points, fault_orientations, fault_groups,
                   faults=['Fault_group'])
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **4c. There are no layer data on both sides.** A fault can only offset a layer if
# the layer has data on each side of it. Here the layers have points only to the left
# of x = 55. The engine warns that the fault does not separate the data, drops the
# relation and the layers continue straight through. In the warning, stack 0 is
# ``Fault_group`` and stack 1 is ``Strat``. The warning is captured here so that it
# appears next to the figure.

# %%
one_sided_points = {
    'Fault': [(55, 10), (55, 50), (55, 90)],
    'Sandstone': [(10, 60), (30, 60)],
    'Shale': [(10, 30), (30, 30)],
}
model = make_model(one_sided_points, fault_orientations, fault_groups,
                   faults=['Fault_group'])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    gp.compute_model(model)
for w in caught:
    if 'fault' in str(w.message):
        print(w.message)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **Fix.** Add surface points to the layers on the other side of the fault. The
# same two points per layer as in the first fault model are enough.

# %%
gp.add_surface_points(
    model,
    x=[70, 90, 70, 90], y=[50, 50, 50, 50], z=[50, 50, 20, 20],
    elements_names=['Sandstone', 'Sandstone', 'Shale', 'Shale'],
)
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# Symptom 5: wild bulges far from the data
# ----------------------------------------
# The interpolation fills the space between data with the smoothest field that
# honours them. Where there are no data, it has nothing to hold on to. Below, all
# the points are in the left part of the box, and one orientation sets the dip. On
# the right the surfaces carry on the trend of the nearest data and drift away from
# the flat layers, because nothing constrains them there.

# %%
sparse_points = {
    'Sandstone': [(5, 70), (15, 74), (25, 70)],
    'Shale': [(5, 40), (15, 44), (25, 40)],
}
model = make_model(sparse_points, [('Sandstone', 15, 74, 0, 1)],
                   {'Strat': ('Sandstone', 'Shale')})
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# **Cause.** Too few data, and all of them in one place. The model is a
# prediction there, not a measurement.
#
# **Fix.** Add data where the model is uncertain: surface points on the far side, and
# an orientation there. One orientation per group is the minimum, but it does
# not control a surface that is a long way from it. Here two points per surface and
# one orientation on the right reduce the bulge a lot. The surfaces are still
# not perfectly flat; more data would flatten them further.

# %%
gp.add_surface_points(
    model,
    x=[80, 95, 80, 95], y=[50, 50, 50, 50], z=[68, 68, 38, 38],
    elements_names=['Sandstone', 'Sandstone', 'Shale', 'Shale'],
)
gp.add_orientations(
    model,
    x=[88], y=[50], z=[68], elements_names=['Sandstone'],
    pole_vector=[np.array([0, 0, 1])],
)
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# Errors when computing
# ---------------------
# ``gp.compute_model`` first validates the model and raises an error before
# computing anything if the input is not enough. The most common one is a group
# with surface points but no orientation. Here the model of the first section is
# built without any orientation:

# %%
model = make_model(points, [], {'Strat': ('Sandstone', 'Shale')})
try:
    gp.compute_model(model)
except gp.ModelValidationError as error:
    print(type(error).__name__, error, sep="\n")

# %%
# GemPy raises ``gp.ModelValidationError``, so you can catch it by name. The error names the group.
# The message itself says what to do: add an orientation to that group and compute again. The same check also raises an error for a surface
# that has no surface points.

# %%
gp.add_orientations(
    model,
    x=[50], y=[50], z=[70], elements_names=['Sandstone'],
    pole_vector=[np.array([0, 0, 1])],
)
gp.compute_model(model)

# %%
gpv.plot_2d(model, direction='y', cell_number='mid')

# %%
# If it still looks wrong
# -----------------------
# - Plot the input data alone, with ``show_lith=False``, and check each point's colour
#   and each orientation's direction.
# - Check that all data lie inside the model extent.
# - When the geology is right but a few cells in the units change with the
#   precision, or the fault surface is rough, read :doc:`/numerical_robustness`.

# sphinx_gallery_thumbnail_number = 13
