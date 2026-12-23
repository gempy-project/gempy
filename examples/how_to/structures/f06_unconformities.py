"""
Several Unconformities in One Model
===================================

How to turn a written geological history into five structural groups, and which relations keep the cover unfaulted

A basin or regional model often has more than one gap in the rock record. Tilted strata are
intruded by a granite, a fault offsets both, the whole is eroded flat and covered, and a
second, smaller erosion surface lies inside the cover. Geologists give these surfaces
different names, but GemPy does not: every one of them is an ``ERODE`` or ``ONLAP``
boundary between two structural groups. This page builds such a model from a written
history, sets the fault relations so that the cover is *not* offset, and shows where
each kind of unconformity appears in the result.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 1 min on a CPU, faster on a GPU`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas

   **Beyond core GemPy:** ``gempy_viewer`` (2D sections and maps), ``matplotlib``
   (the event timeline and the side-by-side panels), ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py` explains ``ERODE`` and
   ``ONLAP``, and :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py` explains the
   fault relation matrix. The relations are summarised in
   :doc:`/guides/geological_relations`. Terms are collected in :doc:`/guides/glossary`.
   The simplest case, one erosion surface, is in
   :ref:`sphx_glr_examples_geometries_f06_unconformity.py`.
"""

# %%
# From the history to the groups
# ------------------------------
# Start from what happened, oldest first. The model of this page has this history:
#
# 1. Strata are deposited and tilted 20 degrees to the east.
# 2. A granite intrudes them. Only its roof is modelled.
# 3. A normal fault dipping east drops the east side by 120 m. It offsets the strata and
#    the granite.
# 4. Erosion planes everything flat, at about 700 m. The new surface cuts the tilted strata
#    at an angle, cuts the granite, and cuts off the top of the fault. Sediment (the *lower
#    cover*) is deposited on it. The fault does not offset this cover.
# 5. A second, short erosion cuts shallow channels into the lower cover. The *upper cover*
#    is deposited on that surface, parallel to the lower cover.
#
# A *structural group* holds the units that share one interpolated scalar field, and the
# first group in the list is the youngest. So the list is the history read backwards:
# ``cover_upper``, ``cover_lower``, ``fault``, ``granite``, ``tilted_strata``. The relation
# of a group says how it meets the groups older than itself.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 24 30 46
#
#    * - Name in geology
#      - Where on this page
#      - In GemPy
#    * - Angular unconformity
#      - base of ``cover_lower`` over the tilted strata
#      - ``cover_lower`` is an ``ERODE`` group
#    * - Nonconformity
#      - base of ``cover_lower`` over the granite
#      - the same surface, the same ``ERODE`` group
#    * - Disconformity
#      - base of ``cover_upper`` over ``cover_lower``
#      - ``cover_upper`` is an ``ERODE`` group of its own
#    * - Fault sealed by the cover
#      - the fault ends at the base of ``cover_lower``
#      - both cover groups are listed before the fault, and the fault relations have
#        ``False`` for them

# %%
# The data
# --------
# The data are synthetic and are written by the hidden cell below into a temporary folder
# (the page does not write into the source tree). Two CSV files are written, in the way
# field data usually come: ``contacts.csv`` with ``X, Y, Z, formation`` (surface points) and
# ``dips.csv`` with ``X, Y, Z, azimuth, dip, polarity, formation`` (orientations). The model
# is 2000 m long (x, east), 1000 m wide (y, north) and 1000 m high.
#
# * ``strata_1`` to ``strata_3`` are three surfaces dipping 20 degrees east. Their points
#   lie only where the rock exists today: outside the granite, below the erosion surface,
#   on both sides of the fault.
# * ``granite`` has points on its roof, a dome with its crest at x = 600 m and 850 m
#   high. Real data would give the roof only below the erosion surface (about 700 m),
#   for example from drillholes. The granite points and orientations above 700 m are
#   **synthetic and stand for a reconstruction of the eroded crest**, not observations;
#   GemPy needs the dome to extend above 700 m so that the erosion surface cuts it.
#   Its orientations have polarity ``-1`` because the points are on the top of the
#   body (see :ref:`sphx_glr_how_to_structures_c03_intrusions.py`).
# * ``fault`` is a N-S plane dipping 60 degrees east, through x = 1300 m at z = 500 m, with
#   a vertical throw of 120 m, down to the east.
# * ``cover_lower`` has its base near 700 m with about 20 m of relief, and
#   ``cover_upper`` has its base near 850 m, with two shallow channels 25 m deep.
#
# The data are on five lines of constant y (100 to 900 m).

# %%

# sphinx_gallery_start_ignore
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path(tempfile.mkdtemp(prefix="unconformities_")).resolve()

TILT, THROW = 20.0, 120.0           # strata dip (degrees east) and fault throw (m)
FAULT_DIP = 60.0


def fault_x(z):
    """x of the fault plane at height z (it dips east, through x = 1300 m at z = 500 m)."""
    return 1300.0 + (500.0 - np.asarray(z)) / np.tan(np.radians(FAULT_DIP))


def roof(x, y):
    """Granite roof before the fault moved it: a dome with its crest at x = 600 m, y = 500 m."""
    r2 = ((np.asarray(x) - 600.0) / 300.0) ** 2 + ((np.asarray(y) - 500.0) / 500.0) ** 2
    return 150.0 + 700.0 / (1.0 + r2)


def roof_now(x, y):
    """Granite roof today: 120 m lower east of the fault."""
    return roof(x, y) - (THROW if x > 1400 else 0.0)


contacts, dips = [], []
ys = [100.0, 300.0, 500.0, 700.0, 900.0]

# tilted strata: three surfaces dipping east; keep the points that exist today
for k, z0 in enumerate([960.0, 860.0, 760.0], start=1):
    for y in ys:
        for x in [950, 1050, 1150, 1250, 1600, 1700, 1800, 1900]:
            east = x > 1400
            z = z0 - np.tan(np.radians(TILT)) * x - (THROW if east else 0.0)
            on_side = (x > fault_x(z) + 40) if east else (x < fault_x(z) - 40)
            if on_side and roof_now(x, y) + 25.0 < z < 640.0:
                contacts.append((x, y, z, f"strata_{k}"))
for k, z0 in enumerate([960.0, 860.0, 760.0], start=1):
    for x in [1050, 1800]:
        z = z0 - np.tan(np.radians(TILT)) * x - (THROW if x > 1400 else 0.0)
        if roof_now(x, 500.0) + 25.0 < z < 640.0:
            dips.append((x, 500.0, z, 90.0, TILT, 1, f"strata_{k}"))

# granite roof, west and east of the fault; polarity -1 because the points are on top
for y in ys:
    for x in [350, 500, 600, 700, 850, 1000, 1150]:
        contacts.append((x, y, float(roof(x, y)), "granite"))
    for x in [1650, 1800, 1950]:
        contacts.append((x, y, float(roof(x, y) - THROW), "granite"))
for x, y in [(600, 500), (450, 500), (750, 500), (600, 250), (600, 750), (900, 500),
             (1100, 500), (1800, 500), (1800, 250)]:
    h = 1.0
    gx = (roof(x + h, y) - roof(x - h, y)) / (2 * h)
    gy = (roof(x, y + h) - roof(x, y - h)) / (2 * h)
    slope = np.hypot(gx, gy)
    z = float(roof_now(x, y))
    azimuth = np.degrees(np.arctan2(-gx, -gy)) % 360.0 if slope > 1e-9 else 0.0
    dips.append((x, y, z, azimuth, float(np.degrees(np.arctan(slope))), -1, "granite"))

# fault plane: points on four levels, all below the cover (a sealed fault has no
# observations in the cover), orientations at two of them
for z in [100.0, 300.0, 500.0, 650.0]:
    for y in ys:
        contacts.append((float(fault_x(z)), y, z, "fault"))
for z in [300.0, 500.0]:
    dips.append((float(fault_x(z)), 500.0, z, 90.0, FAULT_DIP, 1, "fault"))

# lower cover base: about 700 m with roughly 20 m of relief
for y in ys:
    for x in np.arange(100.0, 2000.0, 200.0):
        z = 700.0 + 7.0 * np.sin(2 * np.pi * x / 700.0) + 3.0 * np.cos(
            2 * np.pi * y / 900.0)
        contacts.append((float(x), y, float(z), "cover_lower"))
dips.append((1000.0, 500.0, 700.0, 0.0, 0.0, 1, "cover_lower"))

# upper cover base: 850 m with two N-S channels, 25 m deep
for y in ys:
    for x in np.arange(100.0, 2000.0, 100.0):
        z = 850.0 - 25.0 * np.exp(-(((x - 700.0) / 120.0) ** 2)) - 25.0 * np.exp(-(
            ((x - 1500.0) / 120.0) ** 2))
        contacts.append((float(x), y, float(z), "cover_upper"))
dips.append((1000.0, 500.0, 850.0, 0.0, 0.0, 1, "cover_upper"))

pd.DataFrame(contacts, columns=["X", "Y", "Z", "formation"]).round(2).to_csv(
    DATA_DIR / "contacts.csv", index=False)
pd.DataFrame(dips,
             columns=["X", "Y", "Z", "azimuth", "dip", "polarity",
                      "formation"]).round(3).to_csv(
    DATA_DIR / "dips.csv", index=False)

# the two-group model of the ERODE/ONLAP comparison: the cover and the strata west of the fault
pd.DataFrame(contacts, columns=["X", "Y", "Z", "formation"]).query(
    "(formation.str.startswith('strata') and X < 1400) or formation == 'cover_lower'").round(2).to_csv(
    DATA_DIR / "contacts_cover.csv", index=False)
pd.DataFrame(dips,
             columns=["X", "Y", "Z", "azimuth", "dip", "polarity", "formation"]).query(
    "(formation.str.startswith('strata') and X < 1400) or formation == 'cover_lower'").round(3).to_csv(
    DATA_DIR / "dips_cover.csv", index=False)
# sphinx_gallery_end_ignore

# %%
import gempy as gp
import gempy_viewer as gpv

contacts_table = pd.read_csv(DATA_DIR / "contacts.csv")
dips_table = pd.read_csv(DATA_DIR / "dips.csv")
print(contacts_table.groupby("formation").size().to_string())
dips_table.head(4)

# %%
# Loading the files and making the groups
# ---------------------------------------
# ``ImporterHelper`` reads the two files. The importer puts every surface into one group
# called ``default_formation``. ``gp.map_stack_to_surfaces`` (*stack* is an
# older name for a group) then splits them into the five groups of the history, listed
# youngest first (inside a group, too, the first entry is the youngest). Every group made
# this way starts as ``ERODE``. The function below builds the model.

# %%
EXTENT = [0, 2000, 0, 1000, 0, 1000]
ERODE, ONLAP = gp.data.StackRelationType.ERODE, gp.data.StackRelationType.ONLAP


def load_model(resolution):
    """A model with the data of the two files, all in one group."""
    return gp.create_geomodel(
        project_name="unconformities",
        extent=EXTENT,
        resolution=resolution,
        importer_helper=gp.data.ImporterHelper(
            path_to_surface_points=str(DATA_DIR / "contacts.csv"),
            path_to_orientations=str(DATA_DIR / "dips.csv"),
        ),
    )


# %%
# ``build`` then does the grouping and marks the fault.

# %%
def build(resolution=(120, 24, 100)):
    """The model of this page, with the fault relations of the next section."""
    model = load_model(resolution)
    gp.map_stack_to_surfaces(model, {
        "cover_upper": "cover_upper",
        "cover_lower": "cover_lower",
        "fault": "fault",
        "granite": "granite",
        "tilted_strata": ("strata_1", "strata_2", "strata_3"),
    })
    gp.set_is_fault(model, ["fault"])
    return model


# %%
# The model used from here on. The table lists its groups, youngest first, with their
# relation and surfaces.

# %%
model = build()
pd.DataFrame(
    [(group.name, group.structural_relation.name,
      [element.name for element in group.elements])
     for group in model.structural_frame.structural_groups],
    columns=["group", "relation", "surfaces"])

# %%
# ``gp.set_is_fault`` changed the relation of ``fault`` to ``FAULT``. The oldest group,
# ``tilted_strata``, is always treated as the ``BASEMENT``: GemPy replaces its relation
# when it builds the engine input, so the ``ERODE`` shown above does not matter.

# %%
# Which groups the fault offsets
# ------------------------------
# A fault offsets only groups that are older than itself, which are the groups *after* it
# in the list. The two cover groups are before the fault, so it cannot offset them. That
# is what makes the fault buried. The fault must offset ``granite`` and
# ``tilted_strata``. The relations of a model are one square matrix of booleans, in group
# order: row *i*, column *j* is ``True`` when the fault in group *i* offsets group *j*.
# The matrix is set as a whole. (The default of ``set_is_fault`` would give the same
# answer here, but a model with several faults needs the matrix written out, as in
# :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py`.)

# %%
names = [group.name for group in model.structural_frame.structural_groups]
relations = np.zeros((5, 5), dtype=bool)
relations[names.index("fault"), names.index("granite")] = True
relations[names.index("fault"), names.index("tilted_strata")] = True
model.structural_frame.fault_relations = relations

matrix = pd.DataFrame(relations, index=names, columns=names)
matrix.index.name = "cuts (row)  /  is cut (column)"
matrix

# %%
# Only the row ``fault`` has entries. The row of a group that is not a fault is ignored.
# There is no ``True`` in the ``cover_upper`` or ``cover_lower`` columns, so the covers
# pass over the fault without a step.

# %%
# Data on both sides of the fault
# -------------------------------
# For a group to be offset, it needs surface points on both sides of the fault. If all the
# points of a group lie on one side, GemPy drops the relation for that group and warns
# (``fault_one_sided``): the group is then not offset. The table counts the points of the
# two offset groups on each side of the fault plane.

# %%
FAULT_DIP = 60.0  # degrees, dip of the fault plane to the east


def fault_x(z):
    """x of the fault plane at z (it dips east, through x = 1300 m at z = 500 m)."""
    return 1300.0 + (500.0 - np.asarray(z)) / np.tan(np.radians(FAULT_DIP))


# with real data, the side of each point comes from the fault plane you interpreted
points = contacts_table[contacts_table["formation"] != "fault"].copy()
east = points["X"] > fault_x(points["Z"])
points["group"] = np.where(points["formation"] == "granite", "granite", "tilted_strata")
points = points[points["formation"].isin(
    ["granite", "strata_1", "strata_2", "strata_3"])]
pd.crosstab(points["group"],
            np.where(east[points.index], "east of fault", "west of fault"))

# %%
# Both groups have points on both sides, so both are offset across the fault, by the 120
# m step that their data show. GemPy does not take a throw as input. The surfaces of
# ``tilted_strata`` share one scalar field, so what counts is the group.

# %%
# Computing the model
# -------------------
# The model has five groups and 288 000 cells (17 m by 42 m by 10 m). The whole page
# takes about 1 min on a CPU, and less on a GPU. The cell below uses a GPU when PyTorch
# finds one and the CPU otherwise.

# %%
try:
    import torch  # optional: only used to find a GPU
    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.PYTORCH if use_gpu
    else gp.data.AvailableBackends.numpy,
    use_gpu=use_gpu, dtype="float64")
print("Engine:", "PyTorch on the GPU" if use_gpu else "NumPy on the CPU")

gp.compute_model(model, engine_config=engine_config)
[u.name for u in model.structural_frame.structural_elements]

# %%
# The east-west section
# ---------------------
# The section at y = 500 m runs across everything: the basement at the left edge,
# the granite dome at x = 600 m, the tilted strata east of it, the fault at x = 1300 m, and
# the two covers on top. Boundary
# lines are switched off (``show_boundaries=False``). The viewer draws the fault plane
# through the whole model, including the covers it does not offset, which would suggest a
# step that is not in the colours. Read the units from the colours.
#
# Look at the base of ``cover_lower``, the flat surface near 700 m:
#
# * Where it is over the tilted strata, the strata end against it at an angle. That is
#   the angular unconformity.
# * Where it is over the granite, the granite ends against the same surface. That is the
#   nonconformity.
# * The fault stops at that surface. Below it, the strata and the granite step down to the
#   east by 120 m. Above it, ``cover_lower`` and ``cover_upper`` are continuous.
#
# The base of ``cover_upper`` is a nearly flat surface parallel to ``cover_lower``, with
# two shallow channels (25 m deep, at x = 700 m and x = 1500 m) that are only 2 to 3 grid
# cells deep at this resolution and are faint in the section: the disconformity.
#
# The light purple (lilac) unit at the left edge is ``basement``: the rock below ``strata_3``, which
# GemPy adds below the last surface of the last group.

# %%
gpv.plot_2d(model, direction="y", position=500.0, show_boundaries=False)

# %%
# The map below the cover
# -----------------------
# A horizontal slice at z = 500 m is below the erosion surface (about 700 m), so it shows
# what the cover hides. The map has no legend; from west to east the colours are: light
# purple (lilac) basement, olive granite (an oval body, longer north-south), green
# ``strata_3``, red ``strata_2`` and dark purple ``strata_1``. The fault cannot be seen at
# this level: its trace (x near 1300 m at z = 500 m) lies inside ``strata_1`` on both
# sides, so nothing marks it. The contact near x = 1260 m is the bedding contact between
# ``strata_2`` and ``strata_1``, not the fault.

# %%
gpv.plot_2d(model, direction="z", position=500.0, show_boundaries=False,
            show_data=False)

# %%
# The history as a timeline
# -------------------------
# The same history, oldest on the left, with the group that records each event. The group
# list is this timeline read from right to left.

# %%
events = [
    ("1  Strata,\ntilted 20 deg E", "tilted_strata"),
    ("2  Granite\nintrudes", "granite"),
    ("3  Fault, 120 m\ndown to the east", "fault"),
    ("4  Erosion, then\ncover_lower", "cover_lower"),
    ("5  Channels, then\ncover_upper", "cover_upper"),
]

# %%
# Each event is one point on the arrow, with its group written below.

# %%
fig, ax = plt.subplots(layout="constrained")
ax.annotate("", xy=(len(events) - 0.4, 0), xytext=(-0.4, 0),
            arrowprops=dict(arrowstyle="->"))
for i, (label, group) in enumerate(events):
    ax.plot(i, 0, "o")
    ax.text(i, 0.25, label, ha="center", va="bottom")
    ax.text(i, -0.25, f"group:\n{group}", ha="center", va="top")
ax.set(xlim=(-0.6, len(events) - 0.2), ylim=(-0.8, 0.8),
       xlabel="geological time, older to younger")
ax.set_yticks([])
ax.set_xticks([])
ax.spines["left"].set_visible(False)

# %%
# ERODE or ONLAP for the cover
# ----------------------------
# The cover can be described in two ways. With ``ERODE``, the base of ``cover_lower`` is a
# surface that cuts everything older. With ``ONLAP``, the cover fills against the top of
# the older group and does not cut it; the older rock stays whole. ONLAP acts against the
# *next older group* only. For a clean comparison, the two panels below use a reduced
# model with two groups only: ``cover_lower`` over ``tilted_strata``, with the data
# west of the fault (files ``contacts_cover.csv`` and ``dips_cover.csv`` of the same
# temporary folder). Only the relation of ``cover_lower`` differs. For a longer
# explanation of the two relations, see :doc:`/guides/geological_relations`.

# %%
def load_cover_model():
    """The reduced model: the data of the cover and of the strata west of the fault."""
    return gp.create_geomodel(
        project_name="cover_only",
        extent=EXTENT,
        resolution=(100, 8, 50),
        importer_helper=gp.data.ImporterHelper(
            path_to_surface_points=str(DATA_DIR / "contacts_cover.csv"),
            path_to_orientations=str(DATA_DIR / "dips_cover.csv"),
        ),
    )


# %%
# The reduced model has two groups, and the relation of the cover is the argument.

# %%
def build_cover(relation):
    """``cover_lower`` over ``tilted_strata`` with the given relation of the cover."""
    reduced = load_cover_model()
    gp.map_stack_to_surfaces(reduced, {
        "cover_lower": "cover_lower",
        "tilted_strata": ("strata_1", "strata_2", "strata_3"),
    })
    reduced.structural_frame.get_group_by_name(
        "cover_lower").structural_relation = relation
    gp.compute_model(reduced, engine_config=engine_config)
    return reduced


# %%
# The same function computes both variants.

# %%
erode = build_cover(ERODE)
onlap = build_cover(ONLAP)

# %%

# sphinx_gallery_start_ignore
from matplotlib.colors import BoundaryNorm, ListedColormap

elements = erode.structural_frame.structural_elements
# the colours of the full model, by name, so that a unit keeps one colour on the page
colors = {e.name: e.color for e in model.structural_frame.structural_elements}
cmap = ListedColormap([colors[e.name] for e in elements])
norm = BoundaryNorm(np.arange(len(elements) + 1) + 0.5, len(elements))
fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
for ax, m, title in zip(axes, [erode, onlap],
                        ["cover_lower: ERODE", "cover_lower: ONLAP"]):
    nx, ny, nz = m.grid.regular_grid.resolution
    block = m.solutions.raw_arrays.lith_block.astype(int).reshape(nx, ny, nz)
    ax.imshow(block[:, ny // 2, :].T, origin="lower", extent=(0, 2000, 0, 1000),
              cmap=cmap,
              norm=norm, interpolation="nearest")
    ax.set(title=title, xlabel="x (m)")
axes[0].set_ylabel("z (m)")
handles = [plt.Rectangle((0, 0), 1, 1, color=colors[e.name]) for e in elements]
axes[1].legend(handles, [e.name for e in elements], loc="upper left",
               bbox_to_anchor=(1.01, 1.0))
# sphinx_gallery_end_ignore

# %%
# With ``ERODE``, the base of ``cover_lower`` cuts the tilted strata at an angle, as in
# the section above. With ``ONLAP``, the cover does not cut the strata: they continue up
# to the ``strata_1`` surface, which reaches about 960 m at the west edge. West of about
# x = 715 m the cover lies on that surface, which is the top of the ``strata_2`` unit.
# Further east it lies on its own base at 700 m, above the ``strata_1`` unit. This is
# the picture for sediment filling a tilted sea floor, which fits only the western half
# of the section. The model on this page is an erosion surface, so it uses ``ERODE``.
#
# In the full model of this page the next older group below ``cover_lower`` is the
# granite, so ``ONLAP`` on ``cover_lower`` would not describe the strata at all. The group
# list has to match the geology.

# %%
# Notes
# -----
# * The type of unconformity is not stored anywhere. Angular unconformity, nonconformity
#   and disconformity are descriptions of the same thing in GemPy: a group with the
#   relation ``ERODE`` (or ``ONLAP``) above an older group. What the old rock looks like
#   under the surface depends only on the data of the old groups.
# * A disconformity with truly parallel beds and no relief need not be a separate group:
#   both covers can be one group with two surfaces. Here ``cover_upper`` cuts channels
#   into ``cover_lower``, so it needs a group of its own.
# * A relation acts between groups, never inside one. Two surfaces that must cut each
#   other have to be in separate groups.
# * A fault that should offset the cover has to be listed before ``cover_lower`` (and
#   before ``cover_upper``), because a fault offsets only the groups after it.

# sphinx_gallery_thumbnail_number = 1
