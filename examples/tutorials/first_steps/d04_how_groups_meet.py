"""
How Groups Meet: Erode, Onlap and Basement
==========================================

The same data under different group relations, one picture each

When a model has more than one structural group (see
:ref:`sphx_glr_tutorials_first_steps_c03_stacking_layers.py`; some API names such
as ``map_stack_to_surfaces`` call a group a "stack"), GemPy has to decide where
one group ends and the next one starts. That decision is the group's *relation*.
This page builds one small model, computes it with the two common relations, and
then explains the ``BASEMENT`` relation. For the terms used here, see the
:doc:`glossary </guides/glossary>`.

The groups are listed with the youngest first, and a relation describes how a
group meets the groups *older* than it.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
from matplotlib.colors import BoundaryNorm, ListedColormap


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))
# sphinx_gallery_end_ignore

# %%
# The data
# --------
# The model has two groups, four units in total, and the ``basement`` unit that
# GemPy always adds below them. A *surface point* lies on a surface and an
# *orientation* is a dip measurement. GemPy's convention is that the points of a
# unit lie on its lower boundary, so a unit is the rock *above* its points, up to
# the next surface.
#
# * The old group, ``Old``, has two tilted surfaces that dip to the right. Its units are
#   ``Old_upper`` and ``Old_lower``.
# * The young group, ``Young``, has two flat surfaces. Its units are
#   ``Young_upper`` and ``Young_lower``.
#
# All the data is written inline, in a few arrays. Each group should have at
# least one orientation, which gives its dip; here one per group is enough.

# %%
x = np.array([100., 500., 900.])
y = np.full(3, 500.)

surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=np.tile(x, 4),
    y=np.tile(y, 4),
    z=np.concatenate([
        -200 + (-130 / 400) * (x - 100),    # Old_upper, dipping
        -350 + (-130 / 400) * (x - 100),    # Old_lower, dipping
        np.full(3, -300.),                  # Young_lower, flat
        np.full(3, -150.),                  # Young_upper, flat
    ]),
    names=np.repeat(['Old_upper', 'Old_lower', 'Young_lower', 'Young_upper'], 3),
)

# %%
# The two orientations are a dipping one for the old group and a flat one for the
# young group.

# %%
orientations = gp.data.OrientationsTable.from_arrays(
    x=np.array([500., 500.]), y=np.array([500., 500.]), z=np.array([-330., -250.]),
    G_x=np.array([130 / 400, 0.]), G_y=np.array([0., 0.]), G_z=np.array([1., 1.]),
    names=np.array(['Old_upper', 'Young_upper']),
    # The orientations name only two of the four surfaces, so they must use the
    # point table's name-to-id map to attach to the right elements.
    name_id_map=surface_points.name_id_map,
)

# %%
# The function below builds the model from these tables, puts the units into the
# two groups, sets the relation of the ``Young`` group and computes the result.
# The only argument is the relation, so that the two models differ in nothing else.
#
# The relation is an attribute of the group: ``structural_relation``. Its values
# come from ``gp.data.StackRelationType``. A group made by
# ``map_stack_to_surfaces`` starts with ``ERODE``.

# %%
def build_model(young_relation):
    model = gp.create_geomodel(
        project_name=f'groups_{young_relation.name.lower()}',
        extent=[0, 1000, 0, 1000, -800, 0], resolution=(100, 10, 60),
        structural_frame=gp.data.StructuralFrame.from_data_tables(
            surface_points, orientations),
    )
    gp.map_stack_to_surfaces(model, {
        'Young': ('Young_upper', 'Young_lower'),   # first entry is the youngest
        'Old': ('Old_upper', 'Old_lower'),
    })
    young_group = model.structural_frame.get_group_by_name('Young')
    young_group.structural_relation = young_relation
    gp.compute_model(model)
    return model


# %%
# GemPy has four relations: ``ERODE``, ``ONLAP``, ``FAULT`` and ``BASEMENT``.
# (``gp.data.StackRelationType`` also lists ``NULL_SPACE``, a legacy value that
# is outside the scope of this page.)

# %%
# Erode: the default
# ------------------
# With ``ERODE``, a group cuts through everything older than itself. The lowest
# surface of the young group is the cutting surface: above it, the older rock is
# replaced by the young group, and below it, the older rock stays. This is an
# *unconformity*, an erosion surface with younger rock on top. Here the flat base of
# ``Young_lower`` truncates the tilted old units, so they meet it at an angle.
#
# The lines in the plot are the interpolated surfaces, drawn whole; the colours
# show which rock the relation keeps. So the ``Old_upper`` line continues into the
# young rock, where the young group has replaced the old one.

# %%
erode = build_model(gp.data.StackRelationType.ERODE)
gpv.plot_2d(erode, show_data=True, cell_number='mid')
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Onlap
# -----
# With ``ONLAP``, the young group no longer cuts the older one. Instead, its
# units stop where they meet the top surface of the older group, as sediment
# fills against a tilted sea floor. The ``Old_upper`` surface is kept whole,
# and where it rises above the base of the young group, the young units end
# against it. Where it lies below that base, the picture is the same as before.
#
# The data is the same as before. Only the relation of ``Young`` has changed.
# Again the lines are whole surfaces: the ``Young_lower`` line also runs through
# the old units on the left, where the old rock is kept.

# %%
onlap = build_model(gp.data.StackRelationType.ONLAP)
gpv.plot_2d(onlap, show_data=True, cell_number='mid')
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Side by side
# ------------
# The two results on one figure, to compare them. In the left panel, the flat
# base of the young group is a straight cut through the old units. In the right
# panel, the tilted ``Old_upper`` surface is the boundary on the left, and the
# young units end against it.

# %%

# sphinx_gallery_start_ignore
def side_by_side(models, titles):
    """The middle section of each model, drawn from its lithology block."""
    elements = models[0].structural_frame.structural_elements
    cmap = ListedColormap([e.color for e in elements])
    norm = BoundaryNorm(np.arange(len(elements) + 1) + .5, len(elements))
    grid = models[0].grid.regular_grid
    nx, ny, nz = grid.resolution
    extent = (*grid.extent[:2], *grid.extent[4:])
    fig, axes = plt.subplots(1, len(models), sharey=True, layout='constrained')
    for ax, model, title in zip(axes, models, titles):
        block = model.solutions.raw_arrays.lith_block.astype(int).reshape(nx, ny, nz)
        ax.imshow(block[:, ny // 2, :].T, origin='lower', extent=extent, cmap=cmap,
                  norm=norm,
                  interpolation='nearest')
        ax.set(title=title, xlabel='x (m)')
    axes[0].set_ylabel('z (m)')
    return fig, axes
# sphinx_gallery_end_ignore

# %%

# sphinx_gallery_start_ignore
fig, axes = side_by_side([erode, onlap], ['Young: ERODE', 'Young: ONLAP'])
handles = [plt.Rectangle(
    (0, 0), 1, 1, color=e.color) for e in erode.structural_frame.structural_elements]
axes[1].legend(handles, [e.name for e in erode.structural_frame.structural_elements],
               loc='upper left', bbox_to_anchor=(1.01, 1.0))
# sphinx_gallery_end_ignore

# %%
# How to choose
# -------------
# Ask what the contact looked like when the rock was formed.
#
# * The young rock was laid down on land that had been tilted and then eroded
#   flat: use ``ERODE``. The old units end at an angle against the young base.
# * The young rock filled a basin and its layers end against the basin's wall:
#   use ``ONLAP``. The old surface stays whole, and the young units end against it.
#
# The fourth relation, ``FAULT``, is a different case: a fault group does not
# stack units, it displaces them, and it has its own tutorials. A model with several
# onlapping groups in a row follows the same idea as above, each one onlapping the
# next older group. The
# :ref:`video tutorial on onlap <sphx_glr_tutorials_a_getting_started_video_tutorial_model_3_onlap.py>`
# builds a basin fill from CSV data.

# %%
# Basement
# --------
# ``BASEMENT`` is the relation of the oldest group. A group with this relation
# has no cutting surface of its own: it owns whatever the younger groups leave.
#
# You do not choose it. GemPy always treats the oldest group (the last one in the
# frame) as ``BASEMENT``, and whatever relation you set on that group is ignored.
# The reverse is an error: setting ``BASEMENT`` on any other group makes
# ``compute_model`` raise a validation error.
#
# The ``basement`` unit that GemPy adds at the bottom of every model is a
# different thing: a unit that is always present, below the last surface.
#
# As a demonstration, we set ``Old``, our oldest group, to ``BASEMENT`` and
# compare the lithology block with the one from the ``ERODE`` model.

# %%
basement = build_model(gp.data.StackRelationType.ERODE)
basement.structural_frame.get_group_by_name(
    'Old').structural_relation = gp.data.StackRelationType.BASEMENT
gp.compute_model(basement)

same = np.array_equal(basement.solutions.raw_arrays.lith_block,
                      erode.solutions.raw_arrays.lith_block)
print(f"Lithology block identical to the ERODE model: {same}")

# %%
# The blocks are identical, because the relation set on the oldest group is
# replaced by ``BASEMENT`` in either case.

# %%
# What you learned
# ----------------
# * A group's ``structural_relation`` says how it meets the groups older than
#   it. ``gp.data.StackRelationType`` holds the choices.
# * ``ERODE`` (the default) makes the group cut what is below: an unconformity.
# * ``ONLAP`` makes the group end against an older surface, which stays whole.
# * ``BASEMENT`` is always the relation of the oldest group; what you set there is
#   ignored, and setting it on another group is an error.

# sphinx_gallery_thumbnail_number = 3
