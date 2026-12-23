"""
How GemPy Works, in Pictures
============================

The mental model behind GemPy, before any API

A GemPy model starts from a handful of observations and ends as a full 3D geological
model. This page explains what happens in between, with small 2D pictures and almost no
code. Nothing here needs to be memorised: the *First steps* pages that follow build real
models, and they make more sense once you have seen this picture.

The page uses vertical cross-sections of tiny models, built from a few made-up points.
Most of the plotting code is hidden. The few lines you can see are the ones that matter.
Terms that are new on this page are collected in the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 3 s`
   :bdg-secondary-line:`inline data`

A note on the code: ``make_model`` on this page is a helper written for this page, not a
GemPy function. It wraps ``gp.create_geomodel`` and ``gp.compute_model`` and is hidden
because it is plumbing. The *First steps* pages show the real calls. In the data lists,
each surface point is ``(x, z)`` and each orientation is ``(x, z, direction_x,
direction_z)``, the direction being the gradient vector.
"""

# %%
import numpy as np

import gempy as gp

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt

EXTENT = [0, 100, -5, 5, -80, 0]
RESOLUTION = (80, 3, 64)


def make_model(groups, faults=()):
    """Build and compute a small 2D-like model.

    ``groups`` is a list of ``(group_name, {element_name: (points, orientations)})``, youngest
    group first. ``points`` is a list of (x, z); ``orientations`` is a list of
    (x, z, pole_x, pole_z). All data sit on the plane y = 0.
    """
    structural_groups = []
    for group_name, elements in groups:
        structural_elements = []
        for name, (points, orients) in elements.items():
            pts = np.array(points, dtype=float)
            surface_points = gp.data.SurfacePointsTable.from_arrays(
                x=pts[:, 0], y=np.zeros(len(pts)), z=pts[:, 1], names=name)
            if orients:
                o = np.array(orients, dtype=float)
                orientations = gp.data.OrientationsTable.from_arrays(
                    x=o[:, 0], y=np.zeros(len(o)), z=o[:, 1],
                    G_x=o[:, 2], G_y=np.zeros(len(o)), G_z=o[:, 3], names=name)
            else:
                orientations = gp.data.OrientationsTable.initialize_empty()
            structural_elements.append(gp.data.StructuralElement(
                name=name, color='#888888', surface_points=surface_points,
                orientations=orientations))
        structural_groups.append(gp.data.StructuralGroup(
            name=group_name, elements=structural_elements,
            structural_relation=gp.data.StackRelationType.ERODE))
    frame = gp.data.StructuralFrame(structural_groups, gp.data.ColorsGenerator())
    model = gp.create_geomodel(project_name='picture', extent=EXTENT,
                               resolution=RESOLUTION,
                               structural_frame=frame)
    if faults:
        gp.set_is_fault(model, list(faults))
    model.update_transform(gp.data.GlobalAnisotropy.NONE)
    gp.compute_model(model)
    return model


def field_of(model, group=0):
    """Scalar field of one group on the y = 0 section, as an (z, x) array."""
    res = model.grid.regular_grid.resolution
    values = model.solutions.raw_arrays.scalar_field_matrix[group].reshape(res)
    return values[:, res[1] // 2, :].T


def level_of(model, group=0, element=0):
    return model.solutions.raw_arrays.scalar_field_at_surface_points[group][element]


def lith_of(model):
    res = model.grid.regular_grid.resolution
    return model.solutions.raw_arrays.lith_block.reshape(res)[:, res[1] // 2, :].T


def base_axes(ax, title=None):
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[4], EXTENT[5])
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('z (depth)')
    if title:
        ax.set_title(title)


def draw_data(ax, points, orients, arrow=14):
    p = np.array(points, dtype=float)
    ax.scatter(p[:, 0], p[:, 1], s=50, color='black', zorder=5, label='surface points')
    for k, (x, z, gx, gz) in enumerate(orients):
        n = np.hypot(gx, gz)
        ax.annotate('', xy=(x + arrow * gx / n, z + arrow * gz / n), xytext=(x, z),
                    arrowprops=dict(arrowstyle='-|>', lw=2.5, color='black'), zorder=6)
        ax.scatter([x], [z], s=50, marker='s', color='black', zorder=6,
                   label='orientation' if k == 0 else None)


def draw_field(ax, model, group=0, levels=None, highlight=None, labels=True):
    f = field_of(model, group)
    img = ax.imshow(f, origin='lower',
                    extent=[EXTENT[0], EXTENT[1], EXTENT[4], EXTENT[5]],
                    cmap='viridis', aspect='equal')
    xs = np.linspace(EXTENT[0], EXTENT[1], f.shape[1])
    zs = np.linspace(EXTENT[4], EXTENT[5], f.shape[0])
    if levels is None:
        levels = np.linspace(f.min(), f.max(), 14)[1:-1]
    ax.contour(xs, zs, f, levels=levels, colors='white', linewidths=0.8, alpha=0.8,
               negative_linestyles='solid')
    if highlight is not None:
        for h in np.atleast_1d(highlight):
            ax.contour(xs, zs, f, levels=[h], colors='red', linewidths=3,
                       negative_linestyles='solid')
    return img
# sphinx_gallery_end_ignore

# %%
# The starting point: a few observations
# --------------------------------------
# A field geologist cannot see a whole surface. What exists are scattered observations.
# GemPy works with two kinds, and only two:
#
# - **Surface points** are x, y, z positions that lie on a surface, for example where a
#   borehole or a map trace crosses a contact. A *surface* is a boundary between two
#   rock units.
# - **Orientations** are dip measurements: a position and the direction the surface faces.
#   Technically an orientation is the *gradient* of the surface, a vector perpendicular
#   to it, and for a surface pointing "up" that vector points up.
#
# Here are five observations of one boundary, drawn in a vertical cross-section. Dots are
# surface points; the square with an arrow is an orientation.

# %%
points = [(8, -40), (30, -32), (55, -30), (95, -42)]
orientations = [(55, -30, 0.0, 1.0)]

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(8, 4.5))
draw_data(ax, points, orientations)
base_axes(ax, 'Observations only')
ax.legend(loc='lower left')
# sphinx_gallery_end_ignore

# %%
# Between and beyond these observations there is nothing: no line, no surface. GemPy's
# job is to fill that gap with a smooth, geologically reasonable guess.

# %%
# Step 1: a scalar field through the data
# ---------------------------------------
# GemPy builds a **scalar field**: a function that gives every position in the model a
# single number. Think of it as a smooth landscape of values, defined everywhere in the
# volume. The field is chosen so that it fits the observations:
#
# - every surface point of one surface gets the *same* value, and
# - the field increases in the direction each orientation points.
#
# A scalar field is easiest to see as a colour map with contour lines, like a
# topographic map. The next figure shows the field for the five observations above.
# Red marks the contour that passes through the surface points.

# %%
model = make_model([('Group', {'Top': (points, orientations)})])

# sphinx_gallery_start_ignore
fig, ax = plt.subplots(figsize=(8, 4.5))
img = draw_field(ax, model, highlight=level_of(model))
draw_data(ax, points, orientations)
base_axes(ax, 'Scalar field (colour), contours (white), surface (red)')
fig.colorbar(img, ax=ax, label='scalar field value', shrink=0.8)
# sphinx_gallery_end_ignore

# %%
# Three things to read from this picture:
#
# 1. The colours change smoothly everywhere, including far from any data.
# 2. The four surface points sit exactly on one contour (red). They all have the same
#    field value, which is what "on the same surface" means to GemPy.
# 3. The arrow points toward higher values (towards yellow). The field climbs in the
#    direction of the orientation and falls in the opposite direction.
#
# The scalar field is an intermediate result. You usually look at the surfaces and units
# it produces, but when a model looks wrong, looking at the field is often the quickest
# way to see why.

# %%
# Step 2: surfaces are contours, units are what lies between
# ----------------------------------------------------------
# A *surface* in GemPy is one contour (a *level set*, in the jargon) of the scalar field:
# all positions where the field equals the value measured at the surface points. A *unit*
# is the rock between two surfaces. With one surface the model has two units: the rock on
# the high-field side of the surface, and the rock on the other side, which is classed as
# *basement*.
#
# Adding a second surface to the same field adds a second contour. Surface points on the
# second surface need no orientation of their own: they share the field, and its
# gradient, with the first surface. That is why layers in one group stay roughly
# parallel to each other.

# %%
model_two = make_model([('Group', {
    'Top': (points, orientations),
    'Middle': ([(20, -62), (80, -64)], []),
})])

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
draw_field(axes[0], model_two,
           highlight=model_two.solutions.raw_arrays.scalar_field_at_surface_points[0])
draw_data(axes[0], points + [(20, -62), (80, -64)], orientations)
base_axes(axes[0], 'Two surfaces = two contours of one field')
lith = lith_of(model_two)
axes[1].imshow(lith, origin='lower', extent=[0, 100, -80, 0], cmap='Pastel1', vmin=0.5,
               vmax=9, aspect='equal')
axes[1].contour(np.linspace(0, 100, lith.shape[1]), np.linspace(-80, 0, lith.shape[0]),
                lith, levels=[1.5, 2.5], colors='black', linewidths=1.5)
for z, name in [(-15, 'Top (unit)'), (-52, 'Middle (unit)'), (-74, 'basement')]:
    axes[1].text(50, z, name, ha='center', va='center')
base_axes(axes[1], 'The units between the surfaces')
# sphinx_gallery_end_ignore

# %%
# The right panel shows what GemPy ultimately delivers: every position in the volume is
# labelled with the unit it belongs to. By GemPy's convention, surface points mark the
# **bottom** of a unit, so each unit lies on the high-field side of its own surface.

# %%
# Why orientations are needed
# ---------------------------
# Surface points alone fail to answer two questions. First, *which side is up?* Two
# points on a contour do not say which side of the surface is the younger rock. Second,
# *what happens between the points?* Many different smooth surfaces pass through the same
# points, and only a dip measurement tells GemPy which one is more reasonable.
#
# The figure below uses the same two surface points three times and changes only the
# orientation in the middle. The surface still passes through both points each time, but
# its shape between them follows the dip, and the colours of the units flip when the
# arrow flips.

# %%
two_points = [(15, -40), (85, -40)]
variants = {
    'Flat, facing up': (50, -40, 0.0, 1.0),
    'Tilted': (50, -40, np.sin(np.radians(25)), np.cos(np.radians(25))),
    'Flat, facing down': (50, -40, 0.0, -1.0),
}
variant_models = {name: make_model([('Group', {'Top': (two_points, [o])})])
                  for name, o in variants.items()}

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for ax, (name, o) in zip(axes, variants.items()):
    m = variant_models[name]
    ax.imshow(lith_of(m), origin='lower', extent=[0, 100, -80, 0], cmap='Pastel1',
              vmin=0.5, vmax=9, aspect='equal')
    f = field_of(m)
    ax.contour(np.linspace(0, 100, f.shape[1]), np.linspace(-80, 0, f.shape[0]), f,
               levels=[level_of(m)], colors='red', linewidths=3,
               negative_linestyles='solid')
    draw_data(ax, two_points, [o], arrow=18)
    ax.text(50, -8, 'unit' if o[3] > 0 else 'basement', ha='center')
    ax.text(50, -74, 'basement' if o[3] > 0 else 'unit', ha='center')
    base_axes(ax, name)
# sphinx_gallery_end_ignore

# %%
# In the left and middle panels the unit is the rock the arrow points into. In the right
# panel the arrow points down, so the rock below the surface is the unit and the rock
# above is classed as basement. GemPy cannot know from the points alone which of the two
# you meant. In practice you measure dip and way-up in the field, and you give GemPy
# orientations that point towards the younger rock.
#
# The practical rule that follows: every surface needs surface points (two or more to pin
# it down), and every group needs at least one orientation. The page
# :ref:`sphx_glr_tutorials_first_steps_b02_points_and_orientations.py` covers this in
# detail.
#
# In the tilted panel the surface bends between the two points. It has to pass through both
# points, which are at the same depth, and also match the dip in the middle, so it takes an
# S shape. That is GemPy doing what it was asked, not a mistake.

# %%
# Groups: several fields, combined by age
# ---------------------------------------
# One scalar field describes one set of layers that were deposited and tilted together.
# Real geology has more than that: an unconformity cuts older layers, an intrusion
# crosses them. GemPy handles this by splitting the units into **structural groups**
# (older pages and API names, such as ``map_stack_to_surfaces``, call them *series* or
# *stacks*). Each group gets its **own** scalar field, built only from its own data.
#
# The groups are ordered by age. The first entry is the youngest. Where a group's
# relation is ``erode``, its units cut off whatever is older, wherever it is present.
# The picture below has a tilted older group and a flat younger one on top. How groups meet
# is the subject of :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py`, and
# :ref:`sphx_glr_tutorials_first_steps_c03_stacking_layers.py` shows how to build them.

# %%
old_orient = [(50, -40, 0.62, 1.0)]
group_model = make_model([
    ('Younger', {'Cover': ([(10, -25), (50, -25), (90, -25)], [(50, -25, 0.0, 1.0)])}),
    ('Older', {'Layer A': ([(10, -5), (90, -55)], old_orient),
               'Layer B': ([(10, -30), (90, -80)], [])}),
])

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, g, title in [(axes[0], 0, 'Field of the younger group'),
                     (axes[1], 1, 'Field of the older group')]:
    draw_field(ax, group_model, g,
               highlight=group_model.solutions.raw_arrays.scalar_field_at_surface_points[g][
        :(1 if g == 0 else 2)])
    base_axes(ax, title)
lith = lith_of(group_model)
axes[2].imshow(lith, origin='lower', extent=[0, 100, -80, 0], cmap='Pastel1', vmin=0.5,
               vmax=9, aspect='equal')
axes[2].contour(np.linspace(0, 100, lith.shape[1]), np.linspace(-80, 0, lith.shape[0]),
                lith,
                levels=np.arange(0.5, lith.max() + 0.5, 1), colors='black',
                linewidths=1.5)
base_axes(axes[2], 'Combined: younger group erodes older')
# sphinx_gallery_end_ignore

# %%
# Each of the first two panels is a complete scalar field with its own contours. The third
# panel is the combination: starting from the youngest group, wherever its unit exists it
# claims the space; the older group's layers only show where the younger group does not
# cover them. The older layers dip to the right, the cover is flat, and the contact
# between them is an erosional unconformity.
#
# Other relations exist: ``onlap`` (the younger layers pile up against older relief),
# ``fault``, and ``basement``. They are defined in the :doc:`/guides/glossary`.

# %%
# Faults are fields too
# ---------------------
# A fault is not a special object. It is another group, with its own scalar field built
# from surface points and orientations measured on the fault plane. What makes it a fault
# is its relation: the field of the fault group splits the model into two blocks, and the
# field of the layer group is allowed to jump across the boundary between them. GemPy
# fits the size of the jump from the layer data on both sides. You do not enter a slip.
#
# In the figure, the layer points on the right are 15 units lower than on the left, and
# that offset comes from the data. The fault group (left panel) carries only data
# measured on the fault plane. The layer group (middle panel) has its own field, which
# jumps across the fault: the contours are discontinuous where they cross it. The right
# panel is the result, with the fault plane as a dashed line. Building one yourself is
# the topic of :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py`.

# %%
fault_model = make_model([
    ('Fault',
     {'Main fault': ([(38, -10), (50, -35), (62, -60)], [(50, -35, 0.93, 0.37)])}),
    ('Layers',
     {'Layer': ([(12, -25), (30, -25), (72, -40), (90, -40)], [(20, -25, 0.0, 1.0)])}),
], faults=['Fault'])

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
draw_field(axes[0], fault_model, 0, highlight=level_of(fault_model, 0))
draw_data(axes[0], [(38, -10), (50, -35), (62, -60)], [(50, -35, 0.93, 0.37)])
base_axes(axes[0], 'Field of the fault group')
draw_field(axes[1], fault_model, 1, highlight=level_of(fault_model, 1))
draw_data(axes[1], [(12, -25), (30, -25), (72, -40), (90, -40)], [(20, -25, 0.0, 1.0)])
base_axes(axes[1], 'Field of the layer group')
lith = lith_of(fault_model)
axes[2].imshow(lith, origin='lower', extent=[0, 100, -80, 0], cmap='Pastel1', vmin=0.5,
               vmax=9, aspect='equal')
axes[2].contour(np.linspace(0, 100, lith.shape[1]), np.linspace(-80, 0, lith.shape[0]),
                lith,
                levels=np.arange(0.5, lith.max() + 0.5, 1), colors='black',
                linewidths=1.5)
ff = field_of(fault_model, 0)
axes[2].contour(np.linspace(0, 100, ff.shape[1]), np.linspace(-80, 0, ff.shape[0]), ff,
                levels=[level_of(fault_model, 0)], colors='black', linewidths=1.5,
                linestyles='dashed')
base_axes(axes[2], 'Combined: layer offset by the fault')
# sphinx_gallery_end_ignore

# %%
# What GemPy does not do
# ----------------------
# GemPy does not know any geology beyond what the data and the group relations tell it.
# Three consequences are worth keeping in mind.
#
# - **It does not invent structure.** A fold that has no data on it will not appear, and
#   a fault that you did not enter will not be found.
# - **Far from data, the result is a smooth guess.** The field is defined everywhere, so
#   the field has a value everywhere, so GemPy draws surfaces and units across the whole
#   model, including where no data supports them.
# - **One more observation can change a lot.** A single extra point or orientation
#   reshapes the surface in the region around it and further out.
#
# The next figure shows the last two points. Both models have the same data on the left
# of the section. The right-hand model has one extra point on the right edge.

# %%
left_points = [(8, -40), (25, -36), (42, -34)]
left_orient = [(42, -34, 0.1, 1.0)]
extra = [(92, -55)]
no_extra = make_model([('Group', {'Top': (left_points, left_orient)})])
with_extra = make_model([('Group', {'Top': (left_points + extra, left_orient)})])

# sphinx_gallery_start_ignore
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, m, pts, title in [(axes[0], no_extra, left_points, 'Data only on the left'),
                          (axes[1], with_extra, left_points + extra,
                           'One point added on the right')]:
    f = field_of(m)
    xs, zs = np.linspace(0, 100, f.shape[1]), np.linspace(-80, 0, f.shape[0])
    ax.imshow(lith_of(m), origin='lower', extent=[0, 100, -80, 0], cmap='Pastel1',
              aspect='equal',
              vmin=0.5, vmax=9)
    ax.contour(xs, zs, f, levels=[level_of(m)], colors='red', linewidths=3,
               negative_linestyles='solid')
    draw_data(ax, pts, left_orient)
    ax.axvspan(0, 45, color='black', alpha=0.08)
    ax.text(22, -76, 'data here', ha='center')
    base_axes(ax, title)
# sphinx_gallery_end_ignore

# %%
# Where there is data (shaded), the surface is constrained. To the right of it the
# surface in the left panel is an extrapolation: smooth and plausible, but not an
# observation. A single point is enough to move it substantially. Treat model regions
# far from data as hypotheses, and add data, or use the uncertainty tools later in the
# documentation, where it matters.

# %%
# Where to go next
# ----------------
# You now have the whole mental model:
#
# 1. Observations: surface points and orientations.
# 2. A scalar field per group, fitted through them.
# 3. Surfaces are contours of the field; units are the rock between surfaces.
# 4. Several groups are combined by age, with relations such as erode, onlap and fault.
#
# The First steps pages turn this into working code. Start with
# :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`, which builds a complete model.
# If a word on this page was unfamiliar, the :doc:`/guides/glossary` defines it.

# sphinx_gallery_thumbnail_number = 2
