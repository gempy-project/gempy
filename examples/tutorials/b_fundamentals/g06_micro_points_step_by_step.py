"""
Micro Points, Step by Step
==========================

Bend a smooth surface to one more contact, and see in 3D what happens around it

A GemPy surface goes through its surface points and is smooth between them. Sometimes that
is too smooth: a new well finds the contact 90 m deeper than the model says. A *micro
point* bends the surface to this contact, and only near it. This page shows how, with one
surface and one new contact at a time.

Two kinds of points appear in every picture:

* **black balls:** the normal surface points. They make the smooth model. When micro points
  are used, they are also called *macro points*;
* **red balls:** the micro points. They bend the smooth model locally.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 30 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy matplotlib pandas pyvista

   **Beyond core GemPy:** ``pyvista`` (3D views), ``matplotlib`` (figures),
   ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   You should have built a model before, for example in
   :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv

import gempy as gp

# sphinx_gallery_start_ignore
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse

# keep the engine's progress messages off the page
import gempy.API.compute_API as _compute
import gempy.API.grid_API as _grid
import gempy_engine.modules.evaluator.generic_evaluator as _evaluator

for _module in (_compute, _grid, _evaluator):
    _module.print = lambda *args, **kwargs: None
# sphinx_gallery_end_ignore

# %%
# Step 1: a smooth surface from nine points
# -----------------------------------------
# The surface is the top of a sandstone, a gentle dome in a box of 2 km by 2 km. We know it at
# nine places.

# %%
def dome(x, y):
    """Elevation of the gentle dome (m)."""
    return 380 - 90 * (((x - 1000) / 1000) ** 2 + ((y - 1000) / 1000) ** 2)


where = [200.0, 1000.0, 1800.0]
x, y = [g.ravel() for g in np.meshgrid(where, where)]
macro_points = np.column_stack([x, y, dome(x, y)])

# %%
# ``build`` makes and computes the model. It can take micro points too; we come to them in
# step 3.

# %%
CELLS = (50, 50, 60)


def top_surface(points, micro):
    """The top of the sandstone: surface points, one dip and the micro points."""
    top = gp.data.StructuralElement(
        name="top", color="#d9a441",
        surface_points=gp.data.SurfacePointsTable.from_arrays(*points.T, names="top"),
        orientations=gp.data.OrientationsTable.from_arrays(
            x=[1000], y=[1000], z=[380], G_x=[0], G_y=[0], G_z=[1], names="top"))
    if len(micro):
        top.micro_points = gp.data.MicroPointsTable.from_transforms(
            np.array(micro), "top")
    return top


# %%
def build(points=macro_points, micro=(), faults=()):
    """Compute a model of one surface, with micro points if there are any."""
    layers = gp.data.StructuralGroup(
        "layers", [top_surface(points, micro)], gp.data.StackRelationType.ERODE)
    frame = gp.data.StructuralFrame([*faults, layers], gp.data.ColorsGenerator())
    model = gp.create_geomodel(
        project_name="micro", extent=[0, 2000, 0, 2000, 0, 600], resolution=CELLS,
        structural_frame=frame)
    if faults:
        gp.set_is_fault(model, [fault.name for fault in faults])
    model.update_transform()  # the same scale in all directions
    model.interpolation_options.micro_options.enabled = True
    model.interpolation_options.micro_options.align_to_macro = False
    gp.compute_model(model)
    return model


# %%
# The two ``micro_options`` lines are all it takes to switch micro points on. The second one
# keeps their direction as we write it.
#
# To draw the surface we read its height in every column of the grid.

# %%
def height(model):
    """Height of the surface on the 50 x 50 map grid (m)."""
    results = model.solutions
    field = np.asarray(results.raw_arrays.scalar_field_matrix)[-1].reshape(CELLS)
    field = field - np.ravel(results.scalar_field_at_surface_points)[-1]
    k = np.argmax(np.sign(field[..., :-1]) != np.sign(field[..., 1:]), axis=2)
    i, j = np.indices(k.shape)
    share = field[i, j, k] / (field[i, j, k] - field[i, j, k + 1])
    return 5 + 10 * (k + share)  # the cells are 10 m high


smooth = height(build())

# sphinx_gallery_start_ignore
xy = np.linspace(20, 1980, 50)
SHIFT = LinearSegmentedColormap.from_list(
    "shift", ["#123f6b", "#5b94bf", "#eed9ae", "#e08a3c", "#9c4a10"])


def balls(plotter, centers, color):
    """Balls that stay round when the picture is stretched two times in height."""
    for center in np.atleast_2d(centers):
        ball = pv.Sphere(radius=36, theta_resolution=24, phi_resolution=24)
        ball.points = ball.points * [1, 1, 0.5] + center
        plotter.add_mesh(ball, color=color, smooth_shading=True)


def draw(plotter, surface, before=smooth, macro=macro_points, micro=(), reach=True,
         bar=True, opacity=1.0):
    """The surface, coloured by how far it moved, with all points and reaches."""
    gx, gy = np.meshgrid(xy, xy, indexing="ij")
    grid = pv.StructuredGrid(gx, gy, surface)
    grid["shift"] = (surface - before).ravel(order="F")
    moved = np.abs(surface - before).max() > 0.5
    plotter.add_mesh(
        grid, scalars="shift", cmap=SHIFT, clim=(-90, 90), smooth_shading=True,
        ambient=0.35, diffuse=0.65, opacity=opacity, show_scalar_bar=bar and moved,
        scalar_bar_args=dict(title="moved up or down (m)", n_labels=3, position_x=0.3,
                             width=0.4, color="black", fmt="%.0f"))
    for k in range(0, 50, 7):  # thin lines on the surface show its shape
        for line in (np.column_stack([gx[k], gy[k], surface[k] + 1]),
                     np.column_stack([gx[:, k], gy[:, k], surface[:, k] + 1])):
            plotter.add_mesh(pv.lines_from_points(line), color="#8a7a55", opacity=0.6)
    balls(plotter, macro, "black")
    for matrix in micro:
        balls(plotter, matrix[:3, 3], "#c1121f")
        if reach:
            ellipsoid = pv.Sphere(theta_resolution=24, phi_resolution=13, radius=1.0)
            plotter.add_mesh(ellipsoid.transform(matrix, inplace=False), color="#333333",
                             style="wireframe", opacity=0.3)


def finish(plotter, camera=(-1500, -3000, 2700), zoom=1.2):
    plotter.add_mesh(pv.Box([0, 2000, 0, 2000, 0, 600]).outline(), color="#999999")
    plotter.set_scale(zscale=2)
    plotter.camera_position = [camera, (1000, 1000, 560), (0, 0, 1)]
    plotter.camera.zoom(zoom)


# sphinx_gallery_end_ignore

# %%
plotter = pv.Plotter()
draw(plotter, smooth)
finish(plotter)
plotter.show()

# %%
# The surface goes through all nine black balls. Between them GemPy chooses the smoothest shape.
# The picture is stretched two times in height, like all 3D views on this page.
#
# Step 2: a new contact that does not fit
# ---------------------------------------
# A new well finds the top of the sandstone 90 m below the surface.

# %%
new_contact = np.array([700.0, 1300.0, dome(700, 1300) - 90])

plotter = pv.Plotter()
draw(plotter, smooth, opacity=0.6)
# sphinx_gallery_start_ignore
plotter.add_mesh(pv.Line([700, 1300, 600], new_contact), color="#c1121f", line_width=4)
balls(plotter, new_contact, "#c1121f")
# sphinx_gallery_end_ignore
finish(plotter, camera=(-1900, -3300, 1300))
plotter.show()

# %%
# The red line is the well and the red ball the contact. It hangs under the surface, which is
# drawn half transparent here.
#
# We could add it as a tenth surface point. Then GemPy would look for a new smooth surface
# through all ten points, and the surface would change everywhere. That is right if the
# dome itself is different from what we thought. It is wrong if the well has found
# something local, such as a small channel.
#
# Step 3: the reach
# -----------------
# A micro point needs a contact and a **reach**: how far around the contact the surface may
# move. The reach is an ellipsoid. We write it with three lengths and a direction on the map,
# and GemPy wants both together, contact and reach, in one 4 x 4 matrix.

# %%
def micro_point(contact, lengths, angle=0):
    """A contact and its reach along three axes (m), turned by an angle on the map."""
    cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]) * lengths
    matrix[:3, 3] = contact
    return matrix


round_reach = micro_point(new_contact, (300, 300, 150))
round_reach.round().astype(int)

# %%
# The first three columns are the axes of the ellipsoid, here 300 m, 300 m and 150 m long. The
# last column is the contact. Now we compute the model again, with the micro point.

# %%
bent = height(build(micro=[round_reach]))

plotter = pv.Plotter()
draw(plotter, bent, micro=[round_reach])
finish(plotter)
plotter.show()

# %%
# The surface now goes down to the red ball. The grey net is the reach. The colour shows how
# far the surface moved: blue is down, sand colour is not at all. Outside the net the surface
# returns to the smooth shape, and it still goes through all black balls. Open the *Interactive* tab to
# turn the picture.
#
# A cut through the red ball shows the same with numbers:

# %%

# sphinx_gallery_start_ignore


def cut_figure():
    row = np.argmin(abs(xy - 1300))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(xy, smooth[:, row], "--", color="0.35", label="smooth surface")
    ax.plot(xy, bent[:, row], color="#d9a441", lw=3, label="with the micro point")
    ax.add_patch(Ellipse(new_contact[[0, 2]], 600, 300, color="#c1121f", alpha=0.12,
                         label="reach"))
    ax.plot(*new_contact[[0, 2]], "o", color="#c1121f", ms=9, label="micro point")
    ax.set(xlabel="x (m)", ylabel="elevation (m)", ylim=(100, 460), xlim=(0, 2000),
           title="West-east cut at y = 1300 m")
    ax.legend(loc="lower right")


# sphinx_gallery_end_ignore
cut_figure()
plt.show()

# %%
# The reach is not a hard border. The effect gets smaller with distance: strong inside the
# ellipse, weak just outside, zero far away.
#
# Step 4: change the reach
# ------------------------
# The contact stays the same. Only the ellipsoid changes: small, large, and long in one
# direction.

# %%
reaches = {"150 m": micro_point(new_contact, (150, 150, 150)),
           "600 m": micro_point(new_contact, (600, 600, 150)),
           "700 m by 150 m": micro_point(new_contact, (700, 150, 150), angle=45)}

plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 560))
for column, (title, matrix) in enumerate(reaches.items()):
    plotter.subplot(0, column)
    plotter.add_text(title, font_size=12, color="black")
    draw(plotter, height(build(micro=[matrix])), micro=[matrix], bar=False)
    finish(plotter, zoom=0.95)
plotter.show()

# %%
# All three surfaces go through the red ball, and all three honour the black ones. The data
# cannot tell which is right. **You decide with the reach what the contact means:** a small hole,
# a wide basin or a channel. So choose it from the geology, not from the picture that looks best.
#
# Step 5: many micro points
# -------------------------
# With more contacts the shape comes from the data. Suppose twelve wells follow a channel, 80 m
# deep, that crosses the dome from south-west to north-east. Each gets the same long reach.

# %%
def channel(x, y):
    """The dome with a channel cut into it."""
    away = (y - x - 600) / np.sqrt(2)  # distance from the axis of the channel
    return dome(x, y) - 80 * np.exp(-((away / 150) ** 2))


along = np.linspace(150, 1250, 6)
wells = np.array([(x + side, x + 600 - side) for x in along for side in (-40, 40)])
contacts = np.column_stack([wells, channel(*wells.T)])
many = [micro_point(contact, (400, 150, 150), angle=45) for contact in contacts]

# %%
# We build the model twice: once with the wells as normal surface points, and once as micro
# points. The left picture is the truth, which we know because the example is synthetic.

# %%
map_line = np.linspace(20, 1980, 50)
gx, gy = np.meshgrid(map_line, map_line, indexing="ij")
surfaces = {
    "Truth": channel(gx, gy),
    "Wells as surface points": height(build(np.vstack([macro_points, contacts]))),
    "Wells as micro points": height(build(micro=many)),
}

plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 560))
for column, (title, surface) in enumerate(surfaces.items()):
    plotter.subplot(0, column)
    plotter.add_text(title, font_size=12, color="black")
    draw(plotter, surface, micro=many, reach=False, bar=False)
    finish(plotter, zoom=0.95)
plotter.show()

# %%
# As surface points, the wells pull the whole dome out of shape. As micro points they cut
# a channel and leave the rest alone. The mean error of the surface, in metres:

# %%
errors = {title: np.abs(surface - surfaces["Truth"]).mean().round(1)
          for title, surface in {"Smooth surface": smooth, **surfaces}.items()}
pd.Series(errors, name="mean error (m)").to_frame()

# %%
# Step 6: be careful near a fault
# -------------------------------
# Micro points do not know about faults. Here a fault runs through the dome, and the eastern
# side is 100 m lower. The new contact is 200 m west of the fault.

# %%
FAULT_X = 900.0
corners = np.array([[FAULT_X, y, z] for y in (200, 1800) for z in (100, 500)])
faulted_points = macro_points - np.outer(macro_points[:, 0] > FAULT_X, [0, 0, 100])


def fault_group():
    """A vertical fault that runs from south to north."""
    points = gp.data.SurfacePointsTable.from_arrays(*corners.T, names="fault")
    fault = gp.data.StructuralElement(
        name="fault", color="#444444", surface_points=points,
        orientations=gp.data.OrientationsTable.from_arrays(
            x=[FAULT_X], y=[1000], z=[300], G_x=[1], G_y=[0], G_z=[0], names="fault"))
    return gp.data.StructuralGroup("fault", [fault], gp.data.StackRelationType.FAULT)


faulted = height(build(faulted_points, faults=[fault_group()]))

# %%
west_contact = [700, 1300, faulted[17, 32] - 90]  # column 17, 32 is x = 700, y = 1300
near_fault = {
    "Reach 500 m, across the fault": micro_point(west_contact, (500, 500, 150)),
    "Reach 200 m, up to the fault": micro_point(west_contact, (200, 500, 150))}

plotter = pv.Plotter(shape=(1, 2), window_size=(1300, 620))
east_moves = {}
for column, (title, matrix) in enumerate(near_fault.items()):
    surface = height(build(faulted_points, [matrix], [fault_group()]))
    east_moves[title] = float(np.abs(surface - faulted)[24:].max().round())
    plotter.subplot(0, column)
    plotter.add_text(title, font_size=12, color="black")
    draw(plotter, surface, faulted, faulted_points, [matrix], bar=False)
    # sphinx_gallery_start_ignore
    plotter.add_mesh(pv.Plane(center=(FAULT_X, 1000, 300), direction=(1, 0, 0),
                              i_size=600, j_size=2000),
                     color="#444444", opacity=0.25)
    # sphinx_gallery_end_ignore
    finish(plotter, camera=(-600, -3400, 2700), zoom=1.05)
plotter.show()

# %%
# The left reach goes through the fault, and the eastern side moves as well, although the
# contact says nothing about it. On the right the reach stops at the fault, and the eastern
# side stays almost where it was. The largest move east of the fault, in metres:

# %%
pd.Series(east_moves, name="largest move (m)").to_frame()

# %%
# If you see odd patches next to a fault in a model with micro points, check two things: does a
# reach go across the fault, and is a fault missing or longer than in reality? Micro
# points add detail to a model. They also make its mistakes easier to see.
#
# What to remember
# ----------------
# * **Surface points** (black) make the smooth model. Use few of them, spread over the area.
# * **Micro points** (red) bend it to local contacts. The black points stay where they are.
# * **The reach** says how far a contact counts. It is your geological decision.
# * Begin with a reach of about twice the distance between the micro points, longer in the
#   direction in which the structure continues, and not further than the nearest fault.
# * Begin with few micro points. Add more only while they improve the model at contacts that
#   you left out.
# * Without a reason for a local change, use normal surface points instead.

# %%
# Where to go next
# ----------------
# * All options and limits, on a model with two surfaces:
#   :ref:`sphx_glr_tutorials_b_fundamentals_g07_micro_anisotropy.py`.
# * How to stop a fault at another fault:
#   :ref:`sphx_glr_how_to_structures_h08_fault_networks.py`.
# * Test a model with data it has not seen:
#   :ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`.

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


{name: installed_version(name) for name in ("gempy", "gempy_engine", "pyvista")}

# sphinx_gallery_thumbnail_number = 3
