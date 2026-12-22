"""
Folds: From an Outcrop to an Overturned Limb
============================================

What the contacts, the dip readings and the polarity on one hillside each add to a fold

You walk over a hill and map a fold. At four places a contact between two beds reaches
the surface, and at five places you can put a compass on the bedding. Two boreholes,
one on each side of the hill, reach the same contacts at depth. This page turns that
field sketch into a GemPy model three times:

1. with the contacts and a single dip reading,
2. with all the dip readings,
3. with all the dip readings, but without noting that one limb is upside down.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 15 s`
   :bdg-secondary-line:`maintained in core GemPy`

   **Beyond core GemPy:** ``matplotlib`` (figures), ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   *Surface points*, *orientations* and *polarity* are introduced in
   :ref:`sphx_glr_tutorials_first_steps_b02_points_and_orientations.py`, and defined in
   the :doc:`/guides/glossary`.
"""

# %%
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
# The outcrop
# -----------
# The section below runs west to east through the hill. Coloured rock is what you can
# see: a strip along the ground surface. The three units are, from young to old, the
# ``cover``, the ``marker`` bed (100 m thick) and the ``core``. Black dots are the
# contacts, the short bars show the measured dip, and the small stalk on each bar points
# to the **younger** side. Everything under the strip is unknown, except in the two
# boreholes.
#
# The hill and the fold are synthetic, so the page can compare each model with the
# true fold at the end.

# %%

# sphinx_gallery_start_ignore
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as Outline
from scipy.interpolate import PchipInterpolator

# The true fold: the middle of the marker bed as a curve given by its tangent angle. The
# two contacts lie 50 m on either side, measured along the normal.
arc = np.linspace(0, 2600, 5200)
angle = (np.radians(55) * np.exp(-((arc - 450) / 300) ** 2)
         - np.radians(105) * np.exp(-((arc - 1450) / 250) ** 2))
x_mid = 100 + np.cumsum(np.cos(angle)) * (arc[1] - arc[0])
z_mid = 300 + np.cumsum(np.sin(angle)) * (arc[1] - arc[0])
TRUE_FOLD = {"top": (x_mid - 50 * np.sin(angle), z_mid + 50 * np.cos(angle)),
             "base": (x_mid + 50 * np.sin(angle), z_mid - 50 * np.cos(angle))}
ground = PchipInterpolator([0, 250, 450, 650, 900, 1040, 1120, 1230, 1400, 2000],
                           [470, 510, 570, 640, 675, 650, 570, 470, 410, 390])
UNIT_COLORS = ["#e9d8a6", "#ca6702", "#6c8ead"]          # cover, marker, core
SECTION_X, SECTION_Z = np.linspace(0, 2000, 400), np.linspace(0, 1000, 200)


def crossings(values):
    return np.flatnonzero(np.diff(np.sign(values)))


contact_rows, dip_rows = [], []
for surface, (xs, zs) in TRUE_FOLD.items():
    for i in crossings(zs - ground(np.clip(xs, 0, 2000))):
        if not 0 < xs[i] < 2000:
            continue
        # the same contact on five traverses
        for y_line in (100., 300., 500., 700., 900.):
            contact_rows.append((round(xs[i]), y_line, round(zs[i]), surface,
                                 "outcrop"))
        polarity = 1 if np.cos(angle[i]) > 0 else -1
        up_x, up_z = -np.sin(angle[i]) * polarity, np.cos(angle[i]) * polarity
        dip_rows.append((round(xs[i]), 500., round(zs[i]), 90 if up_x > 0 else 270,
                         round(np.degrees(np.arccos(up_z))), polarity, surface))
    for hole_x in (250., 1600.):
        i = crossings(xs - hole_x)[0]
        contact_rows.append((hole_x, 500., round(zs[i]), surface, "borehole"))
# flat beds on the hilltop
dip_rows.append((900, 500., round(float(ground(900))), 90, 0, 1, "base"))
contacts = pd.DataFrame(contact_rows, columns=["X", "Y", "Z", "surface", "source"])
dips = pd.DataFrame(dip_rows,
                    columns=["X", "Y", "Z", "azimuth", "dip", "polarity", "surface"])
dips = dips.sort_values("X").reset_index(drop=True)

# the true unit in the section: scan up each column and count the contacts passed
inside = np.zeros((SECTION_X.size, SECTION_Z.size), int)
for surface in ("top", "base"):
    xs, zs = TRUE_FOLD[surface]
    xs = np.r_[-10., xs, 2100., 2100., -10.]
    zs = np.r_[zs[0], zs, zs[-1], -10., -10.]
    points = np.stack(np.meshgrid(SECTION_X, SECTION_Z, indexing="ij"),
                      axis=-1).reshape(-1, 2)
    inside += Outline(np.column_stack([xs, zs])).contains_points(points).reshape(
        inside.shape)


def pole(readings):
    """Unit vectors (east, up) towards the younger side."""
    azimuth, dip = np.radians(readings["azimuth"]), np.radians(readings["dip"])
    return (np.sin(dip) * np.sin(azimuth) * readings["polarity"]).to_numpy(), \
        (np.cos(dip) * readings["polarity"]).to_numpy()


def draw_field_data(ax, readings):
    """Ground, contacts, boreholes and dip symbols (bar = bedding, stalk = younger side)."""
    ax.plot(SECTION_X, ground(SECTION_X), color="black", lw=2)
    for hole_x in (250., 1600.):
        ax.plot([hole_x] * 2, [60, ground(hole_x)], color="black", lw=1)
    east_, up_ = pole(readings)
    for px, pz, e, u in zip(readings["X"], readings["Z"], east_, up_):
        ax.plot([px - 55 * u, px + 55 * u], [pz + 55 * e, pz - 55 * e], color="#ae2012",
                lw=3, zorder=4)
        ax.plot([px, px + 70 * e], [pz, pz + 70 * u], color="#ae2012", lw=2, zorder=4)
    here = contacts[contacts["Y"] == 500.]
    ax.plot(here["X"], here["Z"], "ko", ms=5, zorder=5)
    ax.set(xlim=(0, 2000), ylim=(0, 1000), aspect="equal", xlabel="x (m)")


fig, ax = plt.subplots()
depth = ground(SECTION_X)[:, None] - SECTION_Z[None, :]
hole = np.zeros(inside.shape, bool)
for hole_x in (250., 1600.):
    hole |= np.abs(SECTION_X - hole_x)[:, None] < 14
visible = (depth >= 0) & ((depth < 45) | (hole & (SECTION_Z[None, :] > 60)))
ax.contourf(SECTION_X, SECTION_Z, (depth >= 0).T, levels=[0.5, 1.5], colors=["#f1f1f1"])
ax.imshow(np.ma.masked_where(~visible, inside).T, origin="lower",
          extent=[0, 2000, 0, 1000],
          cmap=ListedColormap(UNIT_COLORS), vmin=-0.5, vmax=2.5,
          interpolation="nearest", zorder=2)
draw_field_data(ax, dips)
for px, pz, dx, text in ((250, 545, 0, "borehole 1"), (1600, 440, 0, "borehole 2")):
    ax.text(px + dx, pz, text, ha="center")
ax.text(1010, 270, "?", ha="center", va="center", color="grey", fontsize="xx-large")
ax.legend(handles=[
    *(Patch(color=c, label=n) for c,
      n in zip(UNIT_COLORS, ("cover (youngest)", "marker", "core (oldest)"))),
                   Line2D([], [], marker="o", color="black", ls="", label="contact"),
                   Line2D([], [], color="#ae2012", lw=3, label="dip reading")],
          loc="upper right", ncol=2)
ax.set(ylabel="z (m)", title="The field sketch: outcrop and two boreholes")
plt.show()
# sphinx_gallery_end_ignore

# %%
# From the sketch to tables
# -------------------------
# GemPy needs two tables. The **contacts** become surface points. A surface is the bottom
# of a unit, so ``top`` is where ``cover`` ends and ``base`` is where ``marker`` ends. Each
# outcrop contact was followed along the hill on five parallel traverses, 200 m apart,
# which tells the model that the fold runs straight along y.

# %%
print(contacts.groupby(["surface", "source"]).size().to_string(), "\n")
contacts[contacts["Y"] == 500.]

# %%
# The **dip readings** become orientations. ``azimuth`` is the dip direction. On the west
# side the beds dip west, as they should on the west limb of an anticline. On the east side
# they dip steeply west *as well*: that limb has rotated past vertical and is
# **overturned**. A compass cannot tell you that. You know it from way-up evidence, such as
# graded beds or the order of the units, and you record it as ``polarity`` -1.

# %%
dips

# %%
# Two readings to notice. The one at x = 900 m is on the hilltop, where the beds are flat:
# it was taken inside the ``core``, not on a contact, and that is fine, because an
# orientation gives the attitude of the layering at its own position. The two at
# x > 1100 m are the overturned ones.

# %%
def element(surface, color, readings):
    """One surface with its contact points and its dip readings."""
    points = contacts[contacts["surface"] == surface]
    dip_rows = readings[readings["surface"] == surface]
    azimuth, dip = np.radians(dip_rows["azimuth"]), np.radians(dip_rows["dip"])
    return gp.data.StructuralElement(
        name=surface, color=color,
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            *points[["X", "Y", "Z"]].to_numpy(float).T, names=surface),
        orientations=gp.data.OrientationsTable.from_arrays(
            *dip_rows[["X", "Y", "Z"]].to_numpy(float).T,
            G_x=(np.sin(dip) * np.sin(azimuth) * dip_rows["polarity"]).to_numpy(),
            G_y=(np.sin(dip) * np.cos(azimuth) * dip_rows["polarity"]).to_numpy(),
            G_z=(np.cos(dip) * dip_rows["polarity"]).to_numpy(), names=surface))


# %%
# ``build`` puts both surfaces in one group, computes the model and also evaluates it on
# a vertical section across the hill.

# %%
def build(name, readings):
    """The fold model from all contacts and a table of dip readings."""
    elements = [element("top", UNIT_COLORS[0], readings),
                element("base", UNIT_COLORS[1], readings)]
    # both contacts in one group: they belong to the same folded sequence
    fold = gp.data.StructuralGroup(
        name="fold", structural_relation=gp.data.StackRelationType.ERODE,
        elements=elements)
    model = gp.create_geomodel(
        project_name=name, extent=[0, 2000, 0, 1000, 0, 1000], refinement=4,
        structural_frame=gp.data.StructuralFrame(
            structural_groups=[fold], color_gen=gp.data.ColorsGenerator()))
    gp.set_section_grid(model.grid, {"hill": ([0, 500], [2000, 500], [400, 200])})
    gp.compute_model(model, engine_config=gp.data.GemPyEngineConfig(dtype="float64"))
    return model


# %%
# The section comes back as one flat array. Rounded and reshaped, it can be drawn and
# compared cell by cell with the true fold.

# %%
def section(model):
    """Unit in the section: 0 cover, 1 marker, 2 core. Array [x, z] of 5 m cells."""
    return np.asarray(model.solutions.raw_arrays.sections).round().reshape(400, 200) - 1


# sphinx_gallery_start_ignore
def draw_model(model, readings, title):
    fig, ax = plt.subplots()
    ax.imshow(section(model).T, origin="lower", extent=[0, 2000, 0, 1000],
              cmap=ListedColormap(UNIT_COLORS), vmin=-0.5, vmax=2.5,
              interpolation="nearest")
    above = np.linspace(0, 2000, 400)
    ax.fill_between(above, ground(above), 1000, color="white", alpha=0.65, lw=0)
    for xs, zs in TRUE_FOLD.values():
        ax.plot(xs, zs, "k--", lw=1)
    draw_field_data(ax, readings)
    ax.text(40, 930, "eroded")
    ax.set(ylabel="z (m)", title=title)
    plt.show()


# sphinx_gallery_end_ignore

# %%
# 1. The contacts and one dip reading
# -----------------------------------
# GemPy needs at least one orientation per group. Here it gets exactly one, on the west
# limb. The dashed lines are the true fold. The faded part above the ground has been
# eroded; the model fills it anyway, and it shows how the fold closed over the hill.

# %%
one_reading = dips.iloc[[0]]
model_1 = build("one_reading", one_reading)

# sphinx_gallery_start_ignore
draw_model(model_1, one_reading, "1. Contacts and one dip reading")
# sphinx_gallery_end_ignore

# %%
# The contacts alone do most of the work: the fold is there, and it closes. But the marker
# bed is squeezed on the west limb, the crest sits too far east, and the east limb drops
# straight down. Nothing in the data says that this limb is overturned.

# %%
# 2. All the dip readings
# -----------------------

# %%
model_2 = build("all_readings", dips)

# sphinx_gallery_start_ignore
draw_model(model_2, dips, "2. Contacts and all dip readings")
# sphinx_gallery_end_ignore

# %%
# The marker bed now has an even thickness on both limbs, and the east limb turns under
# itself, as in the true fold. What is left is outside the two boreholes: the true beds
# flatten there, but no reading says so, and the model carries on with the slope it has.

# %%
# 3. The same readings, polarity forgotten
# ----------------------------------------
# Now suppose that the way-up evidence was missed, and all five readings go in with
# polarity +1. The dips themselves are still correct.

# %%
no_polarity = dips.assign(polarity=1)
model_3 = build("polarity_forgotten", no_polarity)

# sphinx_gallery_start_ignore
draw_model(model_3, no_polarity, "3. Polarity forgotten on the east limb")
# sphinx_gallery_end_ignore

# %%
# The model still passes through every contact, but it is no longer a fold. The two readings
# on the east limb now say that the beds get younger towards the west, so the
# interpolation puts ``cover`` in the middle of the hill, where the outcrop shows ``core``.
# If a model turns inside out like this, check the polarity first.

# %%
# How wrong is each model?
# ------------------------
# The table gives the share of the rock below the ground where the model has the wrong unit,
# for the ground between the two boreholes and for the whole section.

# %%

# sphinx_gallery_start_ignore
below_ground = SECTION_Z[None, :] <= ground(SECTION_X)[:, None]
# the true curves start near x = 100 m
whole = below_ground & (SECTION_X[:, None] > 150)
between = below_ground & (SECTION_X[:, None] > 250) & (SECTION_X[:, None] < 1600)
# sphinx_gallery_end_ignore
models = {"1. one reading": model_1, "2. all readings": model_2,
          "3. polarity forgotten": model_3}
pd.DataFrame({
    label: {"between the boreholes (%)": 100 * (section(model) != inside)[
        between].mean(),
                      "whole section (%)": 100 * (section(model) != inside)[
                          whole].mean()}
              for label, model in models.items()}).T.round(1)

# %%
# The step from one reading to five looks small in per cent, because the contacts already hold
# most of the fold in place. It is the part that matters, though: only the second model has
# the overturned limb.

# %%
# What to take to the field
# -------------------------
# * **Measure where the dip changes**: at least one reading on each limb and one near the
#   hinge. A tight fold needs them close to the hinge, or the limbs merge.
# * **Always write down the way-up.** If you do not know it, leave the reading out: the
#   contacts alone gave a better model than a reading with the wrong polarity.
# * **Look at the section where the data are sparse.** A wrong polarity can hide where many
#   contacts hold the surface in place.
# * **Readings do not have to sit on a contact.** Any bedding reading in the folded
#   sequence helps.
#
# See also :ref:`sphx_glr_how_to_data_d04_compass_readings.py` to convert field
# notations, :ref:`sphx_glr_how_to_data_e05_check_data_before_computing.py` for
# stereonets, and :ref:`sphx_glr_tutorials_first_steps_m13_interpolation_settings.py` for the
# range, which controls how far a reading reaches.

# sphinx_gallery_thumbnail_number = 3
