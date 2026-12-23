"""
Fault Networks
==============

How to stop a fault against another fault, and how to let a fault die out

A GemPy fault cuts the whole model in two, from one side to the other. Real faults do
not: a branch ends where it meets the main fault, and other faults lose throw along
strike until nothing is left. This page shows one recipe for each case, on two small
maps:

* **The fault ends against another fault.** Let the main fault offset the branch.
* **The fault dies out.** Make it a finite fault.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`finite faults are alpha` :bdg-secondary-line:`runs in about 25 s`
   :bdg-secondary-line:`maintained in core GemPy`

   **Beyond core GemPy:** ``matplotlib`` (maps and sections), ``pyvista`` (3D blocks),
   ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py` adds one fault and
   :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py` explains which fault
   offsets which.
"""

# %%
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv

# %%
# The problem: three blocks, two faults
# -------------------------------------
# One flat horizon, ``top``, lies at 600 m. The **main fault** runs north and drops
# everything east of it by 150 m. The **branch** starts at the main fault, runs
# north-east, and drops its south-east side by another 80 m. The result is three flat
# blocks, and the branch does not exist west of the main fault.
#
# The data are synthetic: 36 boreholes, irregularly spaced, each giving the elevation of
# ``top``. Both faults are vertical, so that the map says everything.

# %%

# where the branch meets the main fault
JUNCTION = np.array([1000., 1110.])
# strike of the branch, to the north-east
ALONG = np.array([1., 1.]) / np.sqrt(2)
# normal of the branch, to the south-east
ACROSS = np.array([1., -1.]) / np.sqrt(2)


def true_top(x, y):
    """Elevation of ``top``: 600 m, minus the throw of each fault on its low side."""
    east = x > 1000.
    south_east = east & ((x - JUNCTION[0]) * ACROSS[0] + (y - JUNCTION[1]) * ACROSS[
        1] > 0)
    return 600. - 150. * east - 80. * south_east


# boreholes: one per 333 m square, moved up to 110 m at random
rng = np.random.default_rng(0)
x, y = np.meshgrid(np.arange(6) * 333. + 167., np.arange(6) * 333. + 167.)
x, y = (a.ravel() + rng.uniform(-110., 110., a.size) for a in (x, y))
top_y = true_top(x, y)

# sphinx_gallery_start_ignore
fig, ax = plt.subplots()
branch_end = JUNCTION + 890. * np.sqrt(2) * ALONG
ax.fill([0, 1000, 1000, 0], [0, 0, 2000, 2000], color="#e9d8a6")
ax.fill([1000, 1000, branch_end[0]], [1110, 2000, 2000], color="#94d2bd")
ax.fill([1000, 2000, 2000, branch_end[0], 1000], [0, 0, 2000, 2000, 1110],
        color="#4a9fb5")
ax.plot(x, y, "ko", ms=4)
ax.plot([1000, 1000], [0, 2000], "k-", lw=3)
ax.plot([1000, branch_end[0]], [1110, 2000], "-", color="#ae2012", lw=3)
box = dict(facecolor="white", edgecolor="none", alpha=0.85)
for xt, yt, text in ((500, 1000, "west block\ntop at 600 m"), (1230, 1700, "450 m"),
                     (1500, 800, "south-east block\n370 m")):
    ax.text(xt, yt, text, ha="center", va="center", bbox=box)
ax.text(940, 300, "main fault", rotation=90, ha="right", va="center", bbox=box)
ax.text(1560, 1540, "branch", rotation=45, ha="center", va="center", color="#ae2012",
        bbox=box)
ax.set(xlim=(0, 2000), ylim=(0, 2000), aspect="equal", xlabel="x (m)", ylabel="y (m)",
       title="What the model should look like (map view)")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Helpers
# -------
# The models are assembled from small pieces. The constants come first: they set the
# map grid on which the results are read, 50 m columns sampled every 5 m in depth.

# %%
CELL = 50.
map_x = np.arange(CELL / 2, 2000., CELL)
map_z = np.arange(302.5, 650., 5.)
map_points = np.stack(np.meshgrid(map_x, map_x, map_z, indexing="ij"), axis=-1)
engine_config = gp.data.GemPyEngineConfig(dtype="float64")


# %%
# ``element`` is a surface with its points and one orientation, and ``vertical_fault``
# turns a map trace into a fault group.

# %%
def element(name, points, location, pole):
    """A surface with its points and one orientation."""
    return gp.data.StructuralElement(
        name=name, color="#888888",
        surface_points=gp.data.SurfacePointsTable.from_arrays(*np.transpose(
            points), names=name),
        orientations=gp.data.OrientationsTable.from_arrays(
            *np.reshape(location, (3, 1)), *np.reshape(pole, (3, 1)), names=name))


def vertical_fault(name, map_trace, normal):
    """A vertical fault group from trace points (x, y) and the horizontal normal."""
    points = [(px, py, pz) for px, py in map_trace for pz in (100., 500., 900.)]
    return gp.data.StructuralGroup(
        name=name, structural_relation=gp.data.StackRelationType.FAULT,
        elements=[element(name, points, points[1], (*normal, 0.))])


# %%
# The faults cut one group of strata, which holds the horizon.

# %%
def horizon_group(top):
    """The strata: the horizon ``top`` at the elevations of the boreholes."""
    return gp.data.StructuralGroup(
        name="strata", structural_relation=gp.data.StackRelationType.ERODE,
        elements=[element("top", np.column_stack([x, y, top]), (100., 100., 600.),
                          (0., 0., 1.))])


# %%
# ``build`` puts the faults (youngest first) over one group with the horizon. Its
# ``offsets`` argument says which groups each fault displaces, and becomes the matrix
# ``fault_relations``: entry ``[i, j]`` is true when group ``i`` offsets group ``j``.

# %%
def build(name, faults, top, offsets):
    """A model with ``offsets`` given as {fault name: [groups it displaces]}."""
    groups = [*faults, horizon_group(top)]
    model = gp.create_geomodel(
        project_name=name, extent=[0, 2000, 0, 2000, 0, 1000], refinement=4,
        structural_frame=gp.data.StructuralFrame(
            structural_groups=groups, color_gen=gp.data.ColorsGenerator()))
    model.structural_frame.fault_relations = np.array(
        [[other.name in offsets.get(group.name, ()) for other in groups]
         for group in groups])
    gp.set_custom_grid(model.grid, map_points.reshape(-1, 3))
    return model


# %%
# ``top_map`` reads the elevation of ``top`` from a computed model. It asks for the
# unit in a column of points every 5 m and takes the height where the column leaves
# the basement.

# %%
def top_map(model):
    """Elevation of ``top`` on the map grid, as an array [x, y]."""
    ids = np.asarray(model.solutions.raw_arrays.custom).round().reshape(
        map_points.shape[:3])
    below_top = ids == ids.max()                       # the basement has the highest id
    return map_z[0] - 2.5 + 5. * below_top.sum(axis=2)


# %%
# First try: two ordinary faults
# ------------------------------
# Both faults displace the strata, and nothing says that the branch should stop.

# %%
main_trace = [(1000., 300.), (1000., 1700.)]
branch_trace = [JUNCTION + 200. * ALONG, JUNCTION + 900. * ALONG]

model_try = build(
    "first_try",
    [vertical_fault("main", main_trace, (1., 0.)),
     vertical_fault("branch", branch_trace, ACROSS)],
    top_y,
    offsets={"main": ["strata"], "branch": ["strata"]})
gp.compute_model(model_try, engine_config=engine_config)

# %%
# The fix: let the main fault offset the branch
# ---------------------------------------------
# When a younger fault cuts an older one, the older fault continues on the other side,
# but displaced. Use that. Tell GemPy that the main fault offsets the branch, and give
# the branch two extra points **west** of the main fault, on a continuation displaced so
# far south that it lies outside the model. West of the main fault the branch then never
# enters the model, and east of it nothing changes.
#
# The displaced trace must miss the whole west block. Here it is moved 1000 m to the
# south-east; the farthest corner of the west block is only 785 m away in that direction.
#
# This is a modelling device, not an interpretation: the extra points do not say that
# the branch really exists south of the area.

# %%
SHIFT = 1000.
displaced_trace = [JUNCTION + SHIFT * ACROSS + d * ALONG for d in (-2200., -1300.)]
farthest = (np.array([1000., 0.]) - JUNCTION) @ ACROSS
print(f"displaced branch points (x, y): {np.round(displaced_trace).tolist()}",
      f"south-east corner of the west block: {farthest:.0f} m from the branch, "
      f"shift {SHIFT:.0f} m", sep="\n")

model_fix = build(
    "branch_ends",
    # first in the list: the youngest
    [vertical_fault("main", main_trace, (1., 0.)),
     vertical_fault("branch", branch_trace + displaced_trace, ACROSS)],
    top_y,
    offsets={"main": ["branch", "strata"], "branch": ["strata"]})
gp.compute_model(model_fix, engine_config=engine_config)

# %%
# Two details matter. The fault that does the cutting must come **before** the one that
# ends, because a fault can only offset groups that are older than itself, and GemPy reads
# the list youngest first. And the extra points must lie on the other side of the
# cutting fault (x < 1000 m here).

# %%
# What each model looks like
# --------------------------
# The blocks show the rock below ``top``, seen from the south-east and stretched three
# times vertically. The high block at the back is the west block.

# %%
STRETCH = 3.
elevation_try, elevation_fix = top_map(model_try), top_map(model_fix)


def rock_below(elevation, floor=250., step=5.):
    """The rock below ``top`` as a PyVista mesh of cells."""
    levels = np.arange(floor + step / 2, 650., step)
    grid = pv.ImageData(dimensions=(map_x.size + 1, map_x.size + 1, levels.size + 1),
                        spacing=(CELL, CELL, step * STRETCH))
    grid.cell_data["rock"] = (levels < elevation[:, :, None]).ravel(order="F").astype(
        float)
    grid.cell_data["elevation of top (m)"] = np.repeat(
        elevation[:, :, None], levels.size, axis=2).ravel(order="F")
    return grid.threshold(0.5, scalars="rock")


# %%
# Both blocks use the same colour range and camera, so any difference between them
# comes from the model.

# %%
plotter = pv.Plotter(shape=(1, 2), border=False)
for i, (elevation, title) in enumerate(((elevation_try, "Two ordinary faults"),
                                        (elevation_fix,
                                         "Main fault offsets the branch"))):
    plotter.subplot(0, i)
    plotter.add_mesh(rock_below(elevation), scalars="elevation of top (m)",
                     clim=(360, 640),
                     show_scalar_bar=False)
    plotter.add_text(title, font_size=12)
    plotter.camera_position = [(4700, -2600, 3900), (1000, 950, 350), (0, 0, 1)]
    plotter.camera.zoom(0.85)
plotter.show()

# %%
# On the left there is a **fault that does not exist**: a step runs across the west block,
# in line with the branch, and the beds on both sides are bent. No borehole in that block
# saw it. They all found ``top`` at 600 m. On the right the west block is flat, and the
# branch stops at the main fault.
#
# A section from south to north through the west block, at x = 700 m, shows what you would
# hand to somebody who has to drill there:

# %%
column = int(700. // CELL)
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, elevation, title in ((axes[0], elevation_try, "Two ordinary faults"),
                             (axes[1], elevation_fix, "Main fault offsets the branch")):
    ax.fill_between(map_x, elevation[column], 500., step="mid", color="#6c8ead")
    ax.fill_between(map_x, elevation[column], 700., step="mid", color="#e9d8a6")
    ax.axhline(600., color="black", ls="--", lw=1)
    ax.set(xlim=(25, 1975), ylim=(500, 700), xlabel="y (m)", title=title)
axes[0].set_ylabel("elevation (m)")
plt.show()

# %%
# The dashed line is the true ``top``. The false fault appears because GemPy fits one throw
# per fault along its whole length. The boreholes east of the main fault ask for 80 m and
# those west of it for zero, so the interpolation offsets the horizon and then bends it back
# to reach the boreholes.
#
# The table measures it: the range of elevations in the west block (it should be 600 m
# everywhere), and the throw of the branch at three distances from the junction (it
# should be 80 m).

# %%
def at(elevation, point):
    """Map value at the cell that contains a point."""
    i, j = (np.asarray(point) // CELL).astype(int)
    return elevation[i, j]


rows = {}
for label, elevation in (("two ordinary faults", elevation_try),
                         ("main offsets branch", elevation_fix)):
    west = elevation[map_x < 950.]
    row = {"west block, lowest (m)": west.min(), "west block, highest (m)": west.max()}
    for d in (100., 300., 800.):
        p = JUNCTION + d * ALONG
        row[f"branch throw {d:.0f} m from junction (m)"] = (
            at(elevation, p - 70. * ACROSS) - at(elevation, p + 70. * ACROSS))
    rows[label] = row
pd.DataFrame(rows).round(0)

# %%
# A fault that dies out: the relay ramp
# -------------------------------------
# Two parallel faults overlap. The first loses its throw towards the north while the
# second takes over, and the strip between them, the *relay ramp*, tilts to connect the
# high side with the low side. Neither fault ends against anything, so the recipe above
# does not apply. This is what a ``FiniteFault`` is for: a centre, where the throw is
# largest, and a radius along strike, where it reaches zero.
#
# The fault then needs ``set_finite_fault`` on its group, and the model an isotropic
# transform.

# %%
finite = {
    "first": gp.data.FiniteFault(center=(800., 700., 500.), strike_radius=700.,
                                 dip_radius=3000.),
    "second": gp.data.FiniteFault(center=(1200., 1300., 500.), strike_radius=700.,
                                  dip_radius=3000.)}
pole = np.array([1., 0., 0.])

# synthetic data again: 150 m of throw at the centre of each fault, zero at its tips
top_relay = np.full(x.size, 600.)
for fault in finite.values():
    on_plane = np.column_stack([
        np.full(x.size, fault.center[0]), y, np.full(x.size, 500.)])
    slip = fault.calculate_slip(on_plane, pole)
    top_relay -= 150. * slip * (x > fault.center[0])

# %%
# Each fault gets its ellipse with ``set_finite_fault`` before the model is computed.
# Both offset the strata, and neither offsets the other.

# %%
faults = [vertical_fault("second", [(1200., 1000.), (1200., 1600.)], pole[:2]),
          vertical_fault("first", [(800., 400.), (800., 1000.)], pole[:2])]
model_relay = build("relay_ramp", faults, top_relay,
                    offsets={"first": ["strata"], "second": ["strata"]})
for group in faults:
    group.set_finite_fault(finite[group.name])
model_relay.update_transform(gp.data.GlobalAnisotropy.NONE)
gp.compute_model(model_relay, engine_config=engine_config)

# %%

# sphinx_gallery_start_ignore
fig, ax = plt.subplots()
image = ax.pcolormesh(map_x, map_x, top_map(model_relay).T, shading="nearest")
fig.colorbar(image, ax=ax, label="elevation of top (m)")
ax.plot(x, y, "k.")
ax.plot([800, 800], [0, 1400], "k-", lw=3)
ax.plot([1200, 1200], [600, 2000], "k-", lw=3)
box = dict(facecolor="white", edgecolor="none", alpha=0.85)
ax.text(770, 350, "first fault", rotation=90, ha="right", va="center", bbox=box)
ax.text(1170, 1700, "second fault", rotation=90, ha="right", va="center", bbox=box)
ax.text(1000, 1000, "ramp", ha="center", va="center", bbox=box)
ax.set(xlim=(0, 2000), ylim=(0, 2000), aspect="equal", xlabel="x (m)", ylabel="y (m)",
       title="Relay ramp between two finite faults")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Walk north along the ramp, between the two faults, and the horizon climbs from the low
# side to the high side:

# %%
relay = top_map(model_relay)
pd.DataFrame({
    f"y = {yy:.0f} m": {f"{name} (x = {xx:.0f} m)": at(relay, (xx, yy)) for name, xx in
                                  (("west of both", 400.), ("on the ramp", 1000.),
                                   ("east of both", 1600.))}
              for yy in (600., 800., 1000., 1200., 1400.)}).round(0)

# %%
# Which recipe to use
# -------------------
#
# ================================================  ==============================================
# What the fault does                               In GemPy
# ================================================  ==============================================
# Crosses the whole area                            An ordinary fault
# Ends against another fault, with throw up to it   The other fault offsets it, with a displaced
#                                                   continuation outside the model
# Dies out, its throw fading to zero                ``FiniteFault``
# ================================================  ==============================================
#
# A finite fault with its tip on the main fault is not a substitute for the first recipe:
# its throw is zero at the tip, so the branch would fade out just where it should meet the
# main fault.
#
# Limits
# ------
#
# * **Dipping faults** work the same way. Displace the whole plane, and check that it
#   misses the block at every depth, not only on the map.
# * **Data on both sides.** GemPy finds the throw from the horizon points on the two sides
#   of a fault. Without points on one side the throw is not constrained, see
#   :ref:`sphx_glr_how_to_structures_g07_fault_throw.py`.
# * **Fields.** ``gp.evaluate_fields`` does not accept a fault that offsets another
#   fault. Ask for units on a custom grid instead, as ``top_map`` does.
# * **Tips.** The surface meshes of finite faults can show artefacts near the tips, see
#   :ref:`sphx_glr_tutorials_c_advanced_f06_finite_faults.py`.

# sphinx_gallery_thumbnail_number = 2
