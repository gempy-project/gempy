"""
Salt Domes and Diapirs
======================

How to model a mushroom-shaped salt body with an overhang, the strata dragged up against it and the cover over its crest

A salt diapir is a closed body that pierces the strata around it. Its cap can be wider
than its stem, so a vertical well beside the stem meets strata, then salt, then strata
again. This page builds such a body from picks of its boundary, first as a 2.5D salt
wall extruded along y and then as a full 3D diapir. It checks the overhang with a well
column, shows why the younger cover cannot be an ``ONLAP`` group, and ends with the
cover draped over the crest. All data on this page are synthetic.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 30 s on a CPU, faster on a GPU`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas scipy pyvista

   **Beyond core GemPy:** ``gempy_viewer`` (2D and 3D views), ``matplotlib`` (figures),
   ``pandas`` (reading the pick files), ``scipy`` (connected-body check), ``pyvista`` (3D view of the salt)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_how_to_structures_c03_intrusions.py` explains polarity: the unit lies
   on the side the orientations point to. :doc:`/guides/glossary` defines the terms. For how groups meet see
   :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py` and
   :doc:`/guides/geological_relations`; for other closed bodies see
   :ref:`sphx_glr_how_to_structures_d04_dykes_sills_veins.py`.
"""

# %%
# What the model needs
# --------------------
# A *surface* is a boundary and a *unit* is the rock between surfaces. A salt body is
# one unit enclosed by one closed surface. In GemPy it is one structural element in its
# own structural group (a "group"; older names are series or stack) with the relation
# ``ERODE``, and its orientations point **into** the salt, because the unit lies on the
# side the orientations point to. The first group in the mapping is the youngest, so the
# order is ``[cover, salt, strata]``: the salt cuts away the strata it pierces, and the
# cover, being the youngest, sits on top of everything.
#
# The overhang needs no special treatment. It is part of the closed surface: on the
# underside of the cap the surface faces down, so the orientation that points into the
# salt points *up*. A vertical well through the cap then crosses strata, salt, strata.
#
# GemPy does not create the upturn of the strata against the salt (drag). It exists in
# the model only if the picks of the horizons near the salt rise toward it.

# %%
# Engine configuration
# --------------------
# The page uses a GPU when PyTorch can find one and otherwise runs on the CPU with
# NumPy. Measured CPU time is about 30 s; it is faster on a GPU.

# %%

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore
import gempy as gp
import gempy_viewer as gpv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from scipy import ndimage

# %%
# One engine configuration is used for every model on the page.

# %%
try:
    import torch  # optional: only used to find a GPU

    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.PYTORCH if use_gpu
    else gp.data.AvailableBackends.numpy,
    use_gpu=use_gpu,
    dtype="float64",
)
RELATION = gp.data.StackRelationType
print("Engine:", "PyTorch on the GPU" if use_gpu else "NumPy on the CPU")

# %%
# The picks
# ---------
# A salt interpretation usually arrives as three kinds of file: picks of the salt
# boundary, dips measured on it, and picks of the horizons. The next (hidden) cell
# writes synthetic versions of them into a temporary folder; the code after it reads
# them like your own files. The files are:
#
# - ``salt_picks.csv``: ``X, Y, Z, formation``, picks on the closed salt boundary,
# - ``salt_dips.csv``: ``X, Y, Z, G_x, G_y, G_z, formation``, orientations on the
#   boundary, pointing into the salt,
# - ``horizons.csv`` and ``horizon_dips.csv``: picks (``X, Y, Z, formation``) and flat
#   orientations of two strata, ``s1`` and ``s2``,
# - ``cover_flat.csv`` and ``cover_draped.csv``: picks of the base of the cover.
#
# The model is 2000 x 1000 x 1000 m. The salt wall runs along y; the five pick lines
# are at y = 100, 300, 500, 700 and 900 m.

# %%

# sphinx_gallery_start_ignore
import tempfile
from pathlib import Path

DATA = Path(tempfile.mkdtemp(prefix="gempy_salt_")).resolve()

# Salt profile (x, z), traversed up the left flank, over the crest and down the right flank.
profile = np.array(
    [[850, 0], [860, 200], [880, 400], [870, 550], [750, 620], [650, 700], [700, 800],
     [850, 860], [1000, 880], [1150, 860], [1300, 800], [1350, 700], [1250, 620],
     [1130, 550], [1120, 400], [1140, 200], [1150, 0]],
    dtype=float,
)
tangent = np.gradient(profile, axis=0)
into_salt = np.column_stack([tangent[:, 1], -tangent[:, 0]])
into_salt /= np.linalg.norm(into_salt, axis=1)[:, None]
lines = np.array([100.0, 300.0, 500.0, 700.0, 900.0])
# profile positions that get an orientation (4 and 12 are on the underside of the cap)
on_profile = [2, 4, 5, 8, 11, 12, 14]

pd.DataFrame({
    "X": np.tile(profile[:, 0], lines.size), "Y": np.repeat(lines, len(profile)),
    "Z": np.tile(profile[:, 1], lines.size), "formation": "salt",
}).to_csv(DATA / "salt_picks.csv", index=False)
pd.DataFrame({
    "X": np.tile(profile[on_profile, 0], lines.size),
    "Y": np.repeat(lines, len(on_profile)),
    "Z": np.tile(profile[on_profile, 1], lines.size),
    "G_x": np.tile(into_salt[on_profile, 0], lines.size), "G_y": 0.0,
    "G_z": np.tile(into_salt[on_profile, 1], lines.size), "formation": "salt",
}).to_csv(DATA / "salt_dips.csv", index=False)


def dragged(x, z0):
    """Horizon height: flat at z0 far from the salt, up to 150 m higher at the flank."""
    distance = np.minimum(np.abs(x - 860), np.abs(x - 1140))
    return z0 + 150 * np.exp(-distance / 150)


far = np.array([100.0, 300.0, 500.0, 650.0, 1350.0, 1500.0, 1700.0, 1900.0])
frames, dip_frames = [], []
for name, z0 in [("s1", 500.0), ("s2", 300.0)]:
    frames.append(pd.DataFrame({
        "X": np.tile(far, lines.size), "Y": np.repeat(lines, far.size),
        "Z": np.tile(dragged(far, z0), lines.size), "formation": name}))
    # one orientation per horizon, far from the salt on each side
    dip_frames.append(pd.DataFrame({
        "X": [100.0, 1900.0], "Y": [500.0, 500.0], "Z": [z0, z0], "formation": name,
        "G_x": [0.0, 0.0], "G_y": [0.0, 0.0], "G_z": [1.0, 1.0]}))
pd.concat(frames).to_csv(DATA / "horizons.csv", index=False)
pd.concat(dip_frames).to_csv(DATA / "horizon_dips.csv", index=False)

# Cover base: flat at 750 m away from the salt, or draped over the crest.
cover_far = np.array([100.0, 300.0, 500.0, 1500.0, 1700.0, 1900.0])
pd.DataFrame({
    "X": np.tile(cover_far, lines.size), "Y": np.repeat(lines, cover_far.size),
    "Z": 750.0, "formation": "cover"}).to_csv(DATA / "cover_flat.csv", index=False)
cover_x = np.array([100.0, 300.0, 500.0, 700.0, 850.0, 1000.0, 1150.0, 1300.0, 1500.0,
                    1700.0, 1900.0])
pd.DataFrame({
    "X": np.tile(cover_x, lines.size), "Y": np.repeat(lines, cover_x.size),
    "Z": np.tile(750 + 150 * np.exp(-(((cover_x - 1000) / 450) ** 2)), lines.size),
    "formation": "cover"}).to_csv(DATA / "cover_draped.csv", index=False)
# sphinx_gallery_end_ignore

# %%
# (The files were written to a temporary folder; the page does not write into the
# source tree.)

# %%
salt_picks = pd.read_csv(DATA / "salt_picks.csv")
salt_dips = pd.read_csv(DATA / "salt_dips.csv")
horizons = pd.read_csv(DATA / "horizons.csv")
horizon_dips = pd.read_csv(DATA / "horizon_dips.csv")
print(salt_picks.shape, salt_dips.shape, horizons.shape, horizon_dips.shape)
salt_dips.head(5)

# %%
# Before computing anything, look at the orientations on one pick line. They are unit
# vectors normal to the boundary and all point into the salt. On the stem they point
# sideways, on the roof down, and on the underside of the overhang up and inward. If
# one of them pointed out of the salt, GemPy would receive contradictory data on that
# flank.

# %%
line = salt_picks[salt_picks["Y"] == 500]
dips = salt_dips[salt_dips["Y"] == 500]
fig, ax = plt.subplots()
ax.plot(line["X"], line["Z"], "k.-", label="salt picks")
ax.quiver(dips["X"], dips["Z"], dips["G_x"], dips["G_z"], color="tab:red", angles="xy",
          scale_units="xy", scale=1 / 80, width=0.005,
          label="orientations (into the salt)")
ax.set_aspect("equal")
ax.set_xlabel("X (m)")
ax.set_ylabel("Z (m)")
ax.set_title("Picks and orientations on the line y = 500 m")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15))
plt.show()


# %%
# A helper to build a structural element
# --------------------------------------
# Surface points come from a ``X, Y, Z`` table and orientations from a
# ``X, Y, Z, G_x, G_y, G_z`` table.

# %%
def element(name, color, points, dips):
    """A structural element from a table of picks and a table of orientations."""
    surface_points = gp.data.SurfacePointsTable.from_arrays(
        x=points["X"].to_numpy(), y=points["Y"].to_numpy(), z=points["Z"].to_numpy(),
        names=name
    )
    orientations = gp.data.OrientationsTable.from_arrays(
        x=dips["X"].to_numpy(), y=dips["Y"].to_numpy(), z=dips["Z"].to_numpy(),
        G_x=dips["G_x"].to_numpy(), G_y=dips["G_y"].to_numpy(),
        G_z=dips["G_z"].to_numpy(),
        names=name,
    )
    return gp.data.StructuralElement(
        name=name, color=color, surface_points=surface_points, orientations=orientations
    )


# %%
# The strata and the cover are made with the same helper. The two strata come from the
# horizon files.

# %%
def strata_elements():
    return [
        element(name, color, horizons[horizons["formation"] == name],
                horizon_dips[horizon_dips["formation"] == name])
        for name, color in [("s1", "#a1c349"), ("s2", "#e5a03c")]
    ]


def cover_element(table):
    # The cover base needs one orientation: flat, pointing up (the cover lies above it).
    dip = pd.DataFrame({"X": [100.0], "Y": [500.0], "Z": [750.0], "G_x": [0.0],
                        "G_y": [0.0], "G_z": [1.0]})
    return element("cover", "#ffcc00", table, dip)


# %%
# ``build`` turns a list of groups into a computed model.

# %%
def build(groups, extent, refinement, name):
    frame = gp.data.StructuralFrame(structural_groups=groups,
                                    color_gen=gp.data.ColorsGenerator())
    model = gp.create_geomodel(project_name=name, extent=extent, refinement=refinement,
                               structural_frame=frame)
    # only the lithology block is used here
    model.interpolation_options.mesh_extraction = False
    gp.compute_model(model, engine_config=engine_config)
    return model


# %%
# The page combines three groups in different ways, so each has its own definition.

# %%
EXTENT_WALL = [0, 2000, 0, 1000, 0, 1000]
salt_group = gp.data.StructuralGroup(
    name="salt", structural_relation=RELATION.ERODE,
    elements=[element("salt", "#b9c4f5", salt_picks, salt_dips)],
)


def strata_group():
    return gp.data.StructuralGroup(
        name="strata", structural_relation=RELATION.ERODE, elements=strata_elements()
    )


def cover_group(csv_name, relation):
    return gp.data.StructuralGroup(
        name="cover", structural_relation=relation,
        elements=[cover_element(pd.read_csv(DATA / csv_name))],
    )


# %%
# The last two helpers read a well from a computed model. The first finds the grid cell
# that holds a coordinate.

# %%
def grid_index(value, low, high, n_cells):
    """Index of the grid cell that holds `value`, limited to the grid."""
    return int(np.clip((value - low) / (high - low) * n_cells, 0, n_cells - 1))


# %%
# The second lists the units met in one column of the regular grid, each once per
# interval.

# %%
def well_column(model, x, y):
    """Unit names in the grid column nearest to (x, y), from bottom to top."""
    grid = model.grid.regular_grid
    blocks = model.solutions.raw_arrays.lith_block.reshape(grid.resolution)
    i = grid_index(x, grid.extent[0], grid.extent[1], grid.resolution[0])
    j = grid_index(y, grid.extent[2], grid.extent[3], grid.resolution[1])
    # lith id k is names[k - 1]
    names = [e.name for e in model.structural_frame.structural_elements]
    column = blocks[i, j, :]
    sequence = [int(column[0])]
    for value in column[1:]:
        if value != sequence[-1]:
            sequence.append(int(value))
    return [names[k - 1] for k in sequence]


# %%
# The salt wall and the strata
# ----------------------------
# First the salt and the two strata, without cover. The group order is
# ``[salt, strata]``.

# %%
wall = build([salt_group, strata_group()], EXTENT_WALL, 5, "salt_wall")
gpv.plot_2d(wall, direction="y", position=500.0, show_boundaries=False, show_data=False)

# %%
# The strata rise toward the salt on both sides. That is the drag in the picks of
# ``horizons.csv`` (the nearest picks, about 210 m from the stem at x = 650 m and
# 1350 m, are about 37 m above the regional level; the 150 m of the generating formula
# is only reached at the salt itself, where there are no picks), not something GemPy
# adds. The upturn is therefore small, which is why thin drag zones need picks close
# to the salt (see the pitfalls). The overhang is visible: the cap is wider than the stem.
#
# Check it with a well. ``well_column`` reads the lithology of one column of the
# regular grid (``lith_block`` reshaped to the grid resolution, bottom to top along the
# last axis; index 0 is the lowest cell). The lithology ids run 1, 2, ... in the order of the elements in the
# frame, and the basement comes last. ``element.id`` is a hash and is not the lithology
# id.

# %%
wall_names = [e.name for e in wall.structural_frame.structural_elements]
print(f"elements: {wall_names}",
      f"well at x = 720 m, bottom to top: {well_column(wall, 720.0, 500.0)}",
      f"well at x = 300 m, bottom to top: {well_column(wall, 300.0, 500.0)}",
      sep="\n")

# %%
# At x = 720 m the well starts in the basement, crosses ``s2`` and ``s1``, enters the
# salt below the cap, leaves it above the cap and finishes in ``s1`` again. The sequence
# ``s2, s1, salt, s1`` is the overhang. The well at x = 300 m, away from the salt, has
# no salt. A compute with ``compute_model_at`` would not give this column: that call
# switches off the regular grid, so use the grid itself for a well check (see
# :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`).

# %%
# Cover over the salt
# -------------------
# The cover is younger than the salt and lies above it. Three ways to model its base,
# in the order a modeller tends to try them.
#
# **Attempt 1: ``ONLAP`` onto the salt.** It looks natural, since the cover onlaps
# the flanks of a diapir. In GemPy it does not work. An ``ONLAP`` group is truncated
# against the older surface using that surface's scalar field, and the side that the
# rule keeps is the "above" side of the salt field, which is the *inside* of the salt.
# The cover therefore appears only in the top of the cap.

# %%
# The two failed attempts are computed at refinement 4 to save time; the lower
# resolution shows in the staircase edges.

# %%
onlap = build(
    [cover_group("cover_flat.csv", RELATION.ONLAP), salt_group, strata_group()],
    EXTENT_WALL, 4, "cover_onlap",
)
gpv.plot_2d(onlap, direction="y", position=500.0, show_boundaries=False,
            show_data=False)

# %%
# The yellow cover is a patch at the top of the cap, where the salt body is, not a layer on top of the structure.
# This reflects how the rule works for a closed body; GemPy gives no warning.
#
# **Attempt 2: a flat ``ERODE`` cover.** An ``ERODE`` group cuts everything below its
# base. With the base at 750 m everywhere, it works for the strata and cuts the top of
# the cap off.

# %%
flat = build(
    [cover_group("cover_flat.csv", RELATION.ERODE), salt_group, strata_group()],
    EXTENT_WALL, 4, "cover_flat",
)
gpv.plot_2d(flat, direction="y", position=500.0, show_boundaries=False, show_data=False)

# %%
# The salt now ends at 750 m and the cover lies on a flat truncated cap. That is a
# valid geological model of a salt body whose top was eroded, but not of a diapir whose
# crest reaches 880 m.
#
# **Attempt 3: a draped ``ERODE`` cover.** The base of the cover must stay *above* the
# crest of the salt everywhere and may be lower in the rim synclines on either side.
# ``cover_draped.csv`` has the base at 750 m away from the salt and at 900 m over the
# crest, with points over the flanks too. The cover is still an ``ERODE`` group; the
# drape is in the picks.

# %%
draped = build(
    [cover_group("cover_draped.csv", RELATION.ERODE), salt_group, strata_group()],
    EXTENT_WALL, 5, "cover_draped",
)
gpv.plot_2d(draped, direction="y", position=500.0, show_boundaries=False,
            show_data=False)

# %%
print(f"well at x = 720 m, bottom to top: {well_column(draped, 720.0, 500.0)}",
      f"well at x = 1000 m, bottom to top: {well_column(draped, 1000.0, 500.0)}",
      sep="\n")

# %%
# The salt is complete and the cover lies over its crest. The well at x = 1000 m reads
# salt, ``s1``, cover: a thin roof of ``s1``, one cell, lies between the salt crest
# (880 m) and the cover base (900 m). That roof is the 20 m gap between the picks of the
# crest and of the cover base, and it is the green strip over the crest in the figure.

# %%
# A full 3D diapir
# ----------------
# The same recipe works for a body that is round in plan. The profile below gives the
# radius ``r`` of the boundary at each height ``z`` (stem radius 140 m, cap radius
# up to 350 m at 700 m height, crest at 880 m) around the centre (1000, 1000). The code
# rotates it onto eight azimuths to get surface points, and puts 20 orientations on four
# azimuths. The strata are picked on a 9 x 9 grid that excludes the stem
# (r < 160 m), with the same drag as before. The cover base is 750 m at distance
# r > 600 m and rises over the crest. Everything is generated here in code because the
# recipe is the point.

# %%
CENTER = 1000.0
EXTENT_3D = [0, 2000, 0, 2000, 0, 1000]
profile_rz = np.array(
    [[140, 0], [140, 200], [140, 400], [140, 550], [250, 620], [350, 700], [300, 800],
     [150, 860], [0, 880]],
    dtype=float,
)
arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile_rz, axis=0), axis=1))]
# 16 points on the profile, plus the apex added below
sample = np.linspace(0, arc[-1], 17)[:-1]
r = np.interp(sample, arc, profile_rz[:, 0])
z = np.interp(sample, arc, profile_rz[:, 1])
dr = np.gradient(np.r_[r, 0.0])[:-1]
dz = np.gradient(np.r_[z, 880.0])[:-1]
inward = np.column_stack([-dz, dr])
# (radial, vertical) components, pointing into the salt
inward /= np.linalg.norm(inward, axis=1)[:, None]

# %%
# Rotating the profile around the centre turns those distances and inward directions
# into 3D points and vectors.

# %%
azimuths = np.deg2rad(np.arange(0, 360, 45))
points = pd.DataFrame({
    "X": np.r_[CENTER, np.concatenate([CENTER + r * np.cos(a) for a in azimuths])],
    "Y": np.r_[CENTER, np.concatenate([CENTER + r * np.sin(a) for a in azimuths])],
    "Z": np.r_[880.0, np.tile(z, azimuths.size)],
})
rows = []
for a in np.deg2rad([0, 90, 180, 270]):
    for i in [2, 5, 8, 11, 14]:
        rows.append((CENTER + r[i] * np.cos(a), CENTER + r[i] * np.sin(a), z[i],
                     inward[i, 0] * np.cos(a), inward[i, 0] * np.sin(a), inward[i, 1]))
dips3d = pd.DataFrame(rows, columns=["X", "Y", "Z", "G_x", "G_y", "G_z"])
print(len(points), "surface points,", len(dips3d), "orientations")

# %%
grid = np.linspace(0, 2000, 9)
gx, gy = (a.ravel() for a in np.meshgrid(grid, grid))
radius = np.hypot(gx - CENTER, gy - CENTER)
keep = radius >= 160
strata3d = []
for name, color, z0 in [("s1", "#a1c349", 500.0), ("s2", "#e5a03c", 300.0)]:
    table = pd.DataFrame({
        "X": gx[keep], "Y": gy[keep],
        "Z": z0 + 150 * np.exp(-(radius[keep] - 150) / 150)})
    flat_dips = pd.DataFrame({
        "X": [100.0, 1900.0, 100.0, 1900.0], "Y": [100.0, 100.0, 1900.0, 1900.0],
                              "Z": z0, "G_x": 0.0, "G_y": 0.0, "G_z": 1.0})
    strata3d.append(element(name, color, table, flat_dips))

# %%
# The cover base is picked on the whole grid, including the points over the salt, and
# the three groups are listed youngest first.

# %%
cover_z = np.where(radius > 600, 750.0, 750 + 150 * np.exp(-((radius / 450) ** 2)))
cover3d = element(
    "cover", "#ffcc00", pd.DataFrame({"X": gx, "Y": gy, "Z": cover_z}),
    pd.DataFrame({"X": [100.0, 1900.0], "Y": [100.0, 1900.0], "Z": [750.0, 750.0],
                  "G_x": 0.0, "G_y": 0.0, "G_z": 1.0}),
)
groups3d = [
    gp.data.StructuralGroup(name="cover", structural_relation=RELATION.ERODE,
                            elements=[cover3d]),
    gp.data.StructuralGroup(name="salt", structural_relation=RELATION.ERODE,
                            elements=[element("salt", "#b9c4f5", points, dips3d)]),
    gp.data.StructuralGroup(name="strata", structural_relation=RELATION.ERODE,
                            elements=strata3d),
]

# %%
# This cell runs at refinement 4 (about 18 s on a CPU); at refinement 5 the 3D compute
# alone took 52 to 58 s. At refinement 4 the stem, 280 m across, is only a few cells wide,
# so its walls are stepped.

# %%
diapir = build(groups3d, EXTENT_3D, 4, "diapir_3d")

# %%
# Check that the salt is one body, and read the well in the grid column at about r = 300 m (the column from x = 1250 to 1375 m), which passes beside
# the stem and through the cap.

# %%
grid3d = diapir.grid.regular_grid
blocks = diapir.solutions.raw_arrays.lith_block.reshape(grid3d.resolution)
names3d = [e.name for e in diapir.structural_frame.structural_elements]
salt_id = names3d.index("salt") + 1
_, n_bodies = ndimage.label(blocks == salt_id)
well_3d = well_column(diapir, CENTER + 300.0, CENTER)
print(f"lithology ids: {np.unique(blocks)} {names3d}",
      f"connected salt bodies: {n_bodies} | salt cells: "
      f"{int((blocks == salt_id).sum())}",
      f"well at r = 300 m, bottom to top: {well_3d}", sep="\n")

# %%
# One connected salt body, and a well at r = 300 m that reads basement, ``s2``, ``s1``,
# salt, ``s1``, cover: the overhang again, now in 3D.
#
# Plan slices make the overhang visible. Below the cap (z = 500 m) the salt is the
# narrow stem, surrounded by a ring of ``s2`` where the dragged base of ``s1`` has been lifted above this level; at z = 700 m the cap is wider.

# %%
gpv.plot_2d(diapir, direction="z", position=500.0, show_boundaries=False,
            show_data=False)

# %%
gpv.plot_2d(diapir, direction="z", position=700.0, show_boundaries=False,
            show_data=False)

# %%
gpv.plot_2d(diapir, direction="y", position=1000.0, show_boundaries=False,
            show_data=False)

# %%
# The section at y = 1000 m through the centre: the stem, the cap overhanging both
# sides, a thin layer of ``s1`` over the shoulders of the cap, under the draped cover,
# and the strata rising toward the stem. The picks are hidden in these three views
# because the viewer would draw picks from half the model, not only those near the
# slice.

# %%
cells = pv.ImageData(
    dimensions=tuple(np.array(blocks.shape) + 1),
    spacing=((2000.0 / blocks.shape[0]), (2000.0 / blocks.shape[1]),
             (1000.0 / blocks.shape[2])),
    origin=(0.0, 0.0, 0.0),
)
cells.cell_data["lith"] = blocks.ravel(order="F")  # PyVista runs x fastest
salt_body = cells.threshold([salt_id - 0.5, salt_id + 0.5], scalars="lith")
plotter = pv.Plotter()
plotter.add_mesh(cells.outline(), color="black")
plotter.add_mesh(salt_body.extract_surface(), color="#b9c4f5", show_edges=False)
plotter.show_bounds(grid="back", location="outer", xtitle="X (m)", ytitle="Y (m)",
                    ztitle="Z (m)", fmt="%.0f", n_zlabels=3)
plotter.show()

# %%
# The salt body alone, extracted from the lithology block: the stem, the cap that is
# wider than the stem and the crest.

# %%
# Pitfalls
# --------
# - **Polarity on every flank.** All orientations on the salt boundary must point into
#   the salt. A flank whose orientations point out contradicts the other data. In a test with the right-flank
#   orientations flipped, the salt swapped sides along that flank: strata filled the
#   right part of the stem and cap, and the whole section to the right of the salt
#   became salt, from the base of the model to the top.
# - **The cover must clear the crest.** Everywhere the cover base is below the salt
#   top, the cover erodes the salt, as in attempt 2. Check the picks against the
#   highest salt pick.
# - **Thin drag zones need picks close to the salt.** The strata rise over a few
#   hundred metres at the flank; with picks only far from the salt the model has no
#   way of knowing about the upturn.
# - **Resolution.** The stem is 280 m across in the 3D model, which is only a few cells
#   at refinement 4. Narrower stems need a finer octree, or a smaller extent.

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


packages = ("gempy", "gempy_engine", "gempy_viewer", "pandas", "pyvista", "scipy")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 8
