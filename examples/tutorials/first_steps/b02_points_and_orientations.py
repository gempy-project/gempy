"""
Surface Points and Orientations
===============================

The two kinds of input data GemPy needs, and what happens to the model when you edit them

A GemPy model is built from two kinds of measurements: *surface points*, which say where a
surface is, and *orientations*, which say how that surface is tilted. This page builds a
small model from a handful of numbers, looks at what each kind of data tells GemPy,
and then edits the data to see how the model reacts. Terms are collected in the
:doc:`/guides/glossary`.

The model has two units, Sandstone on top of Shale, with the basement below them. It is a
vertical section, so every point sits at ``y = 500``.
"""

# %%
import numpy as np

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import io
import matplotlib.pyplot as plt


def side_by_side(plots, titles, width=10, height=5.2):
    """Put the figures of several ``plot_2d`` calls next to each other in one figure."""
    images = []
    for plot, title in zip(plots, titles):
        plot.axes[0].set_title(title)
        buffer = io.BytesIO()
        plot.fig.savefig(buffer, format='png', dpi=200, bbox_inches='tight',
                         pad_inches=0.05)
        buffer.seek(0)
        images.append(plt.imread(buffer))
        plt.close(plot.fig)
    fig, axes = plt.subplots(1, len(images), figsize=(width, height),
                             layout='constrained')
    fig.get_layout_engine().set(wspace=0.02, w_pad=0.02)
    for ax, image in zip(np.atleast_1d(axes), images):
        ax.imshow(image)
        ax.axis('off')
    return fig


def label_units(plot, names_and_z):
    """Write each unit name inside its unit, at the given height."""
    for name, z in names_and_z:
        plot.axes[0].text(500, z, name, ha='center', va='center')
# sphinx_gallery_end_ignore

# %%
# Surface points
# --------------
# A *surface point* is an x, y, z position known to lie on a surface. GemPy does not
# need many of them, but it needs them on every surface you want in the model.
#
# One convention matters more than any other: with the usual orientations (polarity 1,
# explained below), a surface point marks the **bottom** of a unit, that is, the surface
# *below* it. The points named ``Sandstone`` below sit on the
# contact between the Sandstone and the Shale underneath, not on the top of the Sandstone.
# The same is true of the Shale points, which mark where the Shale ends and the
# basement begins.
#
# The function below builds a model from plain lists of numbers. Each unit gets its
# points, and a table of orientations is added afterwards. Nothing is read from files.
# A model needs a *structural group*, a set of units that share one geometry. Here
# GemPy puts both units in a single group named ``default_formation``. Older pages and
# some API names, such as ``map_stack_to_surfaces``, call groups "series" or "stacks".

# %%
def build_frame(sandstone_x, sandstone_z, shale_x, shale_z):
    """Surface points of the two units on a vertical section at y = 500."""
    x = np.array(sandstone_x + shale_x, dtype=float)
    z = np.array(sandstone_z + shale_z, dtype=float)
    names = ['Sandstone'] * len(sandstone_x) + ['Shale'] * len(shale_x)
    surface_points = gp.data.SurfacePointsTable.from_arrays(
        x=x, y=np.full(len(x), 500.), z=z, names=names
    )
    return gp.data.StructuralFrame.from_data_tables(
        surface_points, gp.data.OrientationsTable.initialize_empty()
    )


# %%
# ``build_model`` puts those points into a 1000 m cube and adds the orientations, all at
# the same place on the Sandstone surface.

# %%
def build_model(sandstone_x, sandstone_z, shale_x, shale_z, orientations=((90, 0, 1),)):
    """Two units on a vertical section; ``orientations``: (azimuth, dip, polarity)."""
    model = gp.create_geomodel(
        project_name='points_and_orientations',
        extent=[0, 1000, 0, 1000, 0, 1000], resolution=(100, 5, 100),
        structural_frame=build_frame(sandstone_x, sandstone_z, shale_x, shale_z)
    )
    if orientations is not None:
        n = len(orientations)
        gp.add_orientations(
            model, x=[500] * n, y=[500] * n, z=[650] * n,
            elements_names=['Sandstone'] * n,
            orientation=[list(o) for o in orientations]
        )
    return model


# %%
# Two points per surface, at the same height, give two flat surfaces:

# %%
geo_model = build_model(
    sandstone_x=[200, 800], sandstone_z=[650, 650],
    shale_x=[200, 800], shale_z=[300, 300],
)
geo_model.structural_frame.surface_points_copy.df.drop(columns='id')

# %%
# The table has one row per point. ``X``, ``Y`` and ``Z`` are the position. ``nugget``
# is a per-point tolerance that lets the surface miss the point slightly; the default
# is used for all the models on this page. A single orientation, a horizontal one in the middle of the Sandstone
# contact, was added by ``build_model``. The next section explains how to read it.
# Computing the model shows what GemPy makes of these points:

# %%
gp.compute_model(geo_model)
p2d = gpv.plot_2d(geo_model, show=False)
# sphinx_gallery_start_ignore
label_units(p2d, [('Sandstone', 850), ('Shale', 480), ('basement', 150)])
# sphinx_gallery_end_ignore

# %%
# Each unit lies *above* the points that carry its name. The ``Sandstone`` points sit at
# z = 650, and the Sandstone fills the space above that surface up to the top of the model
# box. The ``Shale`` points sit at z = 300, so the Shale is the band between 300 and 650,
# where it meets the base of the Sandstone. Below the lowest surface GemPy adds a
# *basement* unit on its own, so you do not need points for it. No point marks the top
# of the Sandstone: the top of the model box is its upper limit.

# %%
# Orientations
# ------------
# Points say where a surface is, but a few points leave a lot of room between them. An
# *orientation* says which way the surface is tilted at one location, which tells GemPy
# how to continue the surface away from the points. In geology this is a dip
# measurement. GemPy stores it as the direction that is perpendicular to the surface
# (the *pole vector*, with components ``G_x``, ``G_y`` and ``G_z``), but you can enter it
# in the way a field geologist records it, with three numbers:
#
# - **dip**: how steeply the surface is inclined, in degrees. 0 is horizontal, 90 is vertical.
# - **azimuth**: the compass direction in which the surface dips downward, in degrees
#   measured from the +y axis ("north") towards +x ("east"). Azimuth 90 means the surface
#   goes down towards +x, azimuth 0 towards +y.
# - **polarity**: 1 or -1. It says which side of the surface the pole vector points to.
#
# ``gp.add_orientations`` takes each orientation as ``[azimuth, dip, polarity]``, in that
# order, and not in the order of the list above.
#
# GemPy converts the three numbers to a pole vector with
# ``G_x = sin(dip) * sin(azimuth) * polarity``,
# ``G_y = sin(dip) * cos(azimuth) * polarity`` and
# ``G_z = cos(dip) * polarity``.
# For any dip below 90 degrees, polarity 1 makes the vector point up from the surface, so a horizontal surface with
# polarity 1 has the pole vector (0, 0, 1). The next cell adds four orientations to a
# model with ``gp.add_orientations`` and prints the pole vectors GemPy stored.

# %%
demo = build_model([200, 800], [650, 650], [200, 800], [300, 300], orientations=None)
demo_orientations = [
    (90, 0, 1),     # horizontal
    (90, 30, 1),    # dips 30 degrees towards +x
    (0, 30, 1),     # dips 30 degrees towards +y
    (90, 30, -1),   # the same surface with the opposite polarity
]
gp.add_orientations(
    demo,
    x=[100, 200, 300, 400], y=[500] * 4, z=[650] * 4,
    elements_names=['Sandstone'] * 4,
    orientation=[list(o) for o in demo_orientations]
)
demo.structural_frame.orientations_copy.df.drop(columns=['id', 'nugget'])

# %%
# The first row is the horizontal case, a vector pointing straight up. The second row
# leans towards +x because the azimuth is 90, and the third leans towards +y because the
# azimuth is 0. The last row is the second row with the sign of all three components
# reversed. If you already have a pole vector, ``gp.add_orientations`` also accepts
# ``pole_vector=`` instead of ``orientation=``.

# %%
# What polarity means
# ~~~~~~~~~~~~~~~~~~~
# Polarity tells GemPy which way is "younger" within a group. One rule holds for both
# signs: a unit lies on the side of its surface that the pole vectors point to. With polarity 1 the
# pole vector points upward, so the units get younger going up, which is the normal
# way of stacking layers. With polarity -1 the pole vector points down and GemPy reads
# the stack as upside down, so the order of the units along the vertical flips.
#
# The two models below have identical surface points. Only the polarity of the single
# orientation differs:

# %%
normal = build_model([200, 800], [650, 650], [200, 800], [300, 300],
                     orientations=[(90, 0, 1)])
flipped = build_model([200, 800], [650, 650], [200, 800], [300, 300],
                      orientations=[(90, 0, -1)])
for model in (normal, flipped):
    gp.compute_model(model)

p_normal = gpv.plot_2d(normal, show=False, legend=False)
p_flipped = gpv.plot_2d(flipped, show=False, legend=False)
# sphinx_gallery_start_ignore
label_units(p_normal, [('Sandstone', 850), ('Shale', 480), ('basement', 150)])
label_units(p_flipped, [('basement', 850), ('Sandstone', 480), ('Shale', 150)])
fig = side_by_side([p_normal, p_flipped], ['polarity 1', 'polarity -1'])
# sphinx_gallery_end_ignore

# %%
# With polarity -1 the whole order reverses: the basement lands on top and the Shale at
# the bottom, and each unit now lies *below* the points that carry its name, so each name
# marks the top of its unit. The surfaces stay where the points put them. The pole vectors
# point down, so each unit lies on the downward side of its surface. GemPy orders the units
# of a group by the scalar field value at their points after computing, which is why the
# order follows the polarity. If a model
# comes out upside down, flipping the polarity of the orientations in that group
# is the first thing to try. Orientations in the same group should use the same polarity,
# unless beds are overturned, where the pole vectors really do point down.

# %%
# How much data is enough?
# ------------------------
# Before computing, GemPy checks the input. Two of its checks concern the amount of data: each
# surface needs at least one surface point, and each structural group needs at least
# one orientation. A group with no orientation is rejected with a message that says so:

# %%
no_orientation = build_model([200, 800], [650, 650], [200, 800], [300, 300],
                             orientations=None)
try:
    gp.compute_model(no_orientation)
except Exception as error:
    print(error)

# %%
# In practice, give every surface at least two points. With a single point, the shape
# of that surface comes only from the orientations and the other surfaces of the group;
# a second point tells GemPy something about the surface itself. One orientation per
# group is the bare minimum as well: it suffices for parallel, gently varying layers, but
# a group that bends or folds needs more, as the following sections show. All the units
# in one group share the orientations, so you do not give each unit its own.

# %%
# Experiment 1: move a surface point
# ----------------------------------
# Editing a model is a matter of changing the numbers in its tables.
# ``gp.modify_surface_points`` changes the rows you select. The next cell lifts the
# right-hand Sandstone point, the row with index 1, from 650 to 800 and computes the model
# again.

# %%
before = build_model([200, 800], [650, 650], [200, 800], [300, 300])
after = build_model([200, 800], [650, 650], [200, 800], [300, 300])
gp.modify_surface_points(after, slice=1, Z=800)
for model in (before, after):
    gp.compute_model(model)

p_before = gpv.plot_2d(before, show=False, legend=False)
p_after = gpv.plot_2d(after, show=False, legend=False)
# sphinx_gallery_start_ignore
for plot in (p_before, p_after):
    label_units(plot, [('Sandstone', 900), ('Shale', 480), ('basement', 150)])
fig = side_by_side([p_before, p_after],
                   ['before', 'after: right Sandstone point raised'])
# sphinx_gallery_end_ignore

# %%
# The Sandstone contact now rises to the right and follows the moved point. The Shale
# surface has the same points as before but bends a little as well: the units of one
# group are interpolated together and share the orientation, so a change in one surface
# reaches the others. The surface
# between the two Sandstone points is a smooth slope, not a kinked line: the orientation
# in the middle is horizontal, so the surface levels out there, and the interpolation
# joins the three pieces of data into one curve.

# %%
# Experiment 2: change a dip
# --------------------------
# Now the opposite experiment: keep the points and change the dip. Both models have the
# same flat points. The first has a horizontal orientation (dip 0), the second has the
# orientation changed to dip 30 and azimuth 90, so the surface should go down towards +x
# where the orientation sits. ``gp.modify_orientations`` edits the selected rows; here
# the slice picks the first (and only) orientation:

# %%
flat = build_model([200, 800], [650, 650], [200, 800], [300, 300],
                   orientations=[(90, 0, 1)])
tilted = build_model([200, 800], [650, 650], [200, 800], [300, 300],
                     orientations=[(90, 0, 1)])
gp.modify_orientations(tilted, slice=slice(0, 1), azimuth=90, dip=30)
for model in (flat, tilted):
    gp.compute_model(model)

p_flat = gpv.plot_2d(flat, show=False, legend=False)
p_tilted = gpv.plot_2d(tilted, show=False, legend=False)
# sphinx_gallery_start_ignore
for plot in (p_flat, p_tilted):
    label_units(plot, [('Sandstone', 900), ('Shale', 480), ('basement', 150)])
fig = side_by_side([p_flat, p_tilted],
                   ['orientation: dip 0', 'orientation: dip 30, azimuth 90'])
# sphinx_gallery_end_ignore

# %%
# Around the orientation, at the centre of the section, the surfaces now go down towards
# +x, as azimuth 90 says. Away from it the surfaces return to the height of the points,
# which have not moved. GemPy fits both kinds of data, and where they disagree it
# bends the surface to satisfy both. The bends in the tilted model are such a case: the points ask
# for flat surfaces and the orientation asks for a tilt. A kink in a real model is often
# an orientation that does not match its neighbouring points.

# %%
# Where to put orientations
# -------------------------
# A few habits make orientations work better:
#
# - **Put them near the data.** An orientation describes the surface in the place where
#   it was measured, so use the position of the field measurement, or a point on the
#   surface that is near the surface points you use.
# - **Use representative dips.** One orientation steers the whole group, so use a dip
#   that is typical of the area and not the one outlier measurement.
# - **Add more where the geometry changes.** A tilted limb of a fold, a flat crest, and
#   the other limb each deserve an orientation of their own. Flat layers can do with one.
# - **Do not stack orientations at one location.** Two orientations at the same position in
#   one group are redundant or contradictory, and they make the model numerically fragile.
#
# The previous page, :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`, builds a first
# model end to end. The page :ref:`sphx_glr_tutorials_b_fundamentals_b02_cross_section.py` shows a model that is
# built up point by point in more detail.
#
# To turn compass readings into orientations, see
# :ref:`sphx_glr_how_to_data_d04_compass_readings.py`.

# sphinx_gallery_thumbnail_number = 3
