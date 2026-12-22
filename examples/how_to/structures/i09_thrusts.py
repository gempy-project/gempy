"""
Thrusts and Repeated Stratigraphy
=================================

A low-angle thrust that stacks the same units twice in one borehole

In a fold-and-thrust belt a borehole can log the same unit twice: once in the
hanging-wall sheet and once, deeper, in the footwall. This page builds a planar thrust
that carries a sheet of three horizons over the same stratigraphy, enters the repeated
picks from a borehole table, and compares the modelled log with the drilled log. It also
shows that the repeated picks only work because the fault is in the model, and says
what GemPy does not do (it does not compute fault-bend folds).

The page assumes you know fault groups from
:ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py`. For picks read from
borehole tables in general see :ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py`.
Terms are defined in the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 40 s`
   :bdg-secondary-line:`maintained in core GemPy`

   **Beyond core GemPy:** ``gempy_viewer`` (2-D sections), ``matplotlib`` (strip logs),
   ``pandas`` (the borehole table)

   ``pip install gempy gempy_viewer matplotlib pandas``
"""

# %%
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt

import gempy as gp
import gempy_viewer as gpv

# %%
# The data
# --------
# The data are **synthetic**. The model box is 2000 m in x, 1000 m in y and 1100 m
# in z. Three horizons, ``A``, ``B`` and ``C``, are flat and lie at 650, 450 and 250 m
# in the footwall. A planar thrust dips 25 degrees to the west and passes through
# ``x = 1000, z = 500``. The hanging wall, the rock above the thrust, has moved up by
# 350 m, so its copies of the horizons lie at 1000, 800 and 600 m.
#
# A surface point of an element marks the **bottom** of the unit with that name (see
# :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`): the rock above horizon ``A``
# is unit ``A``, and the rock below ``C`` is the basement.
#
# Five vertical holes start at the top of the box and are logged at the elevations where
# they cross a horizon or the thrust. The hidden cell below writes two small files into a
# temporary folder: ``boreholes.csv`` (one row per pick, with a 5 m random error on the
# elevation) and ``thrust_trace.csv`` (points on the fault plane, from 100 to 900 m
# elevation on five lines in y). They stand in for files you would get from a driller and
# from a fault interpretation, for example one picked on seismic sections.

# %%

# sphinx_gallery_start_ignore
rng = np.random.default_rng(8)
workdir = Path(tempfile.mkdtemp(prefix="gempy_thrusts_")).resolve()

DIP_DEG = 25
DIP = np.radians(DIP_DEG)
X0, Z0, UPLIFT = 1000.0, 500.0, 350.0


def fault_z(x):
    """Elevation of the thrust plane at x."""
    return Z0 + (x - X0) * np.tan(DIP)


rows = []
for hole, x in zip(["TH1", "TH2", "TH3", "TH4", "TH5"], [300, 700, 1150, 1500, 1900]):
    zf = fault_z(x)
    picks = []
    for name, z in (("A", 650.0), ("B", 450.0), ("C", 250.0)):
        if z + UPLIFT > zf and z + UPLIFT <= 1100:   # hanging-wall copy
            picks.append((name, z + UPLIFT))
        if z < zf:                                    # footwall copy
            picks.append((name, z))
    picks.append(("thrust", zf))
    for name, z in picks:
        rows.append((hole, x, 500.0, round(z + rng.normal(0, 5), 1), name))
boreholes_path = workdir / "boreholes.csv"
pd.DataFrame(rows, columns=["hole_id", "X", "Y", "Z", "unit"]).to_csv(
    boreholes_path, index=False)

# the fault plane as points on five lines in y
trace = []
for y in (100, 300, 500, 700, 900):
    for z in (100, 300, 500, 700, 900):
        x = X0 + (z - Z0) / np.tan(DIP)
        trace.append((round(x + rng.normal(0, 5), 1), y, z))
trace_path = workdir / "thrust_trace.csv"
pd.DataFrame(trace, columns=["X", "Y", "Z"]).to_csv(trace_path, index=False)
# sphinx_gallery_end_ignore

# %%
# Reading the picks
# -----------------
# ``boreholes.csv`` has one row per pick: the hole, the x, y and z of the pick and a
# ``unit`` column. For a horizon the ``unit`` is the name of the unit **above** the pick,
# which is the name of the element in GemPy. A pick on the thrust is called ``thrust``.
# Because the thrust is logged in the same file, the log itself tells which picks belong
# to the hanging wall (above the ``thrust`` pick in the hole) and which to the footwall
# (below it).

# %%
picks = pd.read_csv(boreholes_path)
picks[picks.hole_id == "TH3"].sort_values("Z", ascending=False)

# %%
# Hole ``TH3`` (x = 1150 m) crosses ``A``, ``B`` and ``C``, then the thrust, then ``B`` and
# ``C`` again. The first three picks are the hanging-wall sheet, the last two the
# footwall.
#
# It is good practice to give every horizon picks on both sides of the fault, because
# the picks on both sides pin the offset of each horizon. GemPy drops a fault relation
# only when all the data of a group lie on one side (it warns, ``fault_one_sided``);
# a horizon with picks on one side only is not an engine error, but its offset is then
# not constrained. See :doc:`/guides/geological_relations`.
# The table below counts the picks of each unit in each block and shows that every
# horizon has picks on both sides. The block of a pick comes from the ``thrust`` pick of
# its own hole: above it is hanging wall, below it is footwall.

# %%
thrust_z = picks[picks.unit == "thrust"].set_index("hole_id").Z
counts = picks[picks.unit != "thrust"].assign(
    block=lambda d: np.where(d.Z > d.hole_id.map(thrust_z), "hanging wall", "footwall")
)
counts.groupby(["unit", "block"]).size().unstack()

# %%
# Every pick is a point of the surface ``unit``, so **both** picks of ``B`` in ``TH3`` go
# into the same element.

# %%
# Surface points and orientations
# -------------------------------
# The picks become one surface-points table, with the thrust points from the trace file
# added under the name ``thrust``. A horizon needs at least one orientation. The thrust
# is a plane dipping 25 degrees to the west, so its pole (the vector perpendicular to the
# plane, pointing up) is ``(-sin 25, 0, cos 25)``. The horizons are flat: ``(0, 0, 1)``.

# %%
trace_pts = pd.read_csv(trace_path)
fault_pts = trace_pts.assign(unit="thrust")
sp_df = pd.concat([picks[["X", "Y", "Z", "unit"]], fault_pts], ignore_index=True)

surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=sp_df.X.to_numpy(float), y=sp_df.Y.to_numpy(float), z=sp_df.Z.to_numpy(float),
    names=sp_df.unit.to_list(),
)

# %%
# The orientations reuse the name-to-id map of the surface points, so that both tables
# number the elements in the same way.

# %%
pole = np.array([-np.sin(DIP), 0.0, np.cos(DIP)])
ori_names = ["A", "B", "C", "thrust"]
orientations = gp.data.OrientationsTable.from_arrays(
    x=np.array([1900.0, 1900.0, 1900.0, 1000.0]),
    y=np.full(4, 500.0),
    z=np.array([650.0, 450.0, 250.0, 500.0]),
    G_x=np.array([0.0, 0.0, 0.0, pole[0]]),
    G_y=np.zeros(4),
    G_z=np.array([1.0, 1.0, 1.0, pole[2]]),
    names=ori_names,
    name_id_map=surface_points.name_id_map,
)

# %%
# The model is built in a function, so that the same data can be used again without the
# fault group. The thrust is placed in its own group above the strata, because the first
# group is the youngest, and marked as a fault with ``set_is_fault``.

# %%
def assign_groups(model, with_fault):
    """Put the thrust in its own fault group, or stack it with the horizons."""
    if with_fault:
        gp.map_stack_to_surfaces(
            model, {"Thrust_Group": "thrust", "Strat_Group": ("A", "B", "C")}
        )
        gp.set_is_fault(model, ["Thrust_Group"])
    else:
        gp.map_stack_to_surfaces(model, {"Strat_Group": ("A", "B", "C", "thrust")})


# %%
# Both versions of the model share the data, the extent and the refinement, and differ
# only in this assignment.

# %%
def make_model(project_name, with_fault=True):
    frame = gp.data.StructuralFrame.from_data_tables(
        surface_points=surface_points, orientations=orientations
    )
    model = gp.create_geomodel(
        project_name=project_name,
        extent=[0, 2000, 0, 1000, 0, 1100],
        refinement=6,
        structural_frame=frame,
    )
    assign_groups(model, with_fault)
    return model


geo_model = make_model("thrusts")
geo_model.structural_frame.fault_relations

# %%
# The thrust group offsets the strata group (the ``True`` in the first row). The
# relations of fault groups are described in :doc:`/guides/geological_relations`, and the
# throw of a fault in :ref:`sphx_glr_how_to_structures_g07_fault_throw.py`. Before
# computing, the section at ``y = 500`` m shows the input data. The thrust points lie on
# one plane and the horizons are in two stacks.

# %%
gpv.plot_2d(geo_model, direction="y", cell_number="mid", show_data=True)

# %%
# Compute and look at the section
# -------------------------------
# The model takes about 20 s on a CPU at refinement 6.

# %%
gp.compute_model(geo_model)
gpv.plot_2d(geo_model, direction="y", cell_number="mid", show_data=True)

# %%
# Above the thrust the hanging-wall sheet carries ``A``, ``B`` and ``C`` at the heights
# of the data. Below it, the footwall units ``A``, ``B`` and ``C`` lie at their own heights
# and are cut off by the thrust: ``C`` and ``B`` reach it in the west, ``A`` in the east. At ``x = 1150 m`` a vertical line crosses the
# hanging wall, the thrust and then the footwall: that is the repeated sequence.

# %%
# Modelled log against drilled log
# --------------------------------
# ``gp.compute_model_at`` is not used here: it calls ``set_custom_grid(..., reset=True)``,
# which leaves only the custom grid active, so ``lith_block`` on the regular grid is no
# longer computed (see :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`). The log is
# read from the regular grid instead.
#
# The modelled log of a hole is the column of the regular-grid ``lith_block`` that is
# nearest to the hole. The block ids start at 1 for the first element of
# ``structural_elements_filtered`` (the thrust first, then ``A``, ``B``, ``C`` and the
# basement), so ``id k`` is ``structural_elements_filtered[k - 1]``. The thrust itself
# never appears in a log, because the block holds the unit on each side of it.

# %%
rg = geo_model.grid.regular_grid
lith = geo_model.solutions.raw_arrays.lith_block.reshape(rg.resolution)
names = [str(e.name) for e in geo_model.structural_frame.structural_elements_filtered]
print(names)

dx, dy, dz = (2000 / rg.resolution[0], 1000 / rg.resolution[1], 1100 / rg.resolution[2])
xc = (np.arange(rg.resolution[0]) + 0.5) * dx
yc = (np.arange(rg.resolution[1]) + 0.5) * dy
zc = (np.arange(rg.resolution[2]) + 0.5) * dz


def modelled_log(x, y):
    """Unit names down a column of the grid, top to bottom, with the cell centres."""
    i, j = np.argmin(abs(xc - x)), np.argmin(abs(yc - y))
    ids = lith[i, j, ::-1]
    return [names[k - 1] for k in ids], zc[::-1]


# %%
# The drilled log is derived from the picks. The unit between two picks is the unit that
# is above the lower pick, unless the lower pick is the thrust. In that case it is the
# unit below the upper pick, which is the next one in the stack (``A`` to ``B``, ``B`` to
# ``C``, ``C`` to the basement). Below the last pick the same rule gives the unit at the
# bottom of the hole. This log is built from the same picks that made the model, so the
# comparison tests the model, not the picks.

# %%
STACK = {"A": "B", "B": "C", "C": "basement"}


def unit_between(u, k):
    """Unit of interval ``k`` (0 is the top one), given the picks ``u`` from the top."""
    if k == 0:
        # a hole starting on the thrust would need the hanging-wall unit;
        # not the case here
        return u[0] if u[0] != "thrust" else "basement"
    upper = u[k - 1]
    lower = u[k] if k < len(u) else None
    if lower is not None and lower != "thrust":
        return lower
    return STACK[upper] if upper != "thrust" else "basement"


# %%
# Applied from the top of the box to its bottom, the rule gives the intervals of each
# hole as (top, bottom, unit).

# %%
def drilled_log(df, top=1100.0, bottom=0.0):
    """Intervals (top, bottom, unit) from a table of picks of one hole."""
    df = df.sort_values("Z", ascending=False)
    z = [top] + df.Z.tolist() + [bottom]
    u = df.unit.tolist()
    return [(z[k], z[k + 1], unit_between(u, k)) for k in range(len(z) - 1)]


print(*[f"{hole} {[(round(a), round(b), u) for a, b, u in drilled_log(df)]}"
        for hole, df in picks.groupby("hole_id")], sep="\n")

# %%
# The modelled log is compared hole by hole. Each strip shows the drilled log to the
# left and the modelled log to the right; the picks are marked with black ticks (dashed for the thrust).

# %%
palette = {e.name: e.color
           for e in geo_model.structural_frame.structural_elements_filtered}
fig, axes = plt.subplots(1, 5, sharey=True)
for ax, (hole, df) in zip(axes, picks.groupby("hole_id")):
    x = df.X.iloc[0]
    for a, b, unit in drilled_log(df):
        ax.bar(0, a - b, bottom=b, width=0.9, color=palette[unit], align="center")
    mod, zs = modelled_log(x, 500.0)
    for unit, z in zip(mod, zs):
        ax.bar(1, dz, bottom=z - dz / 2, width=0.9, color=palette[unit], align="center")
    for z, u in zip(df.Z, df.unit):
        ax.plot([-0.5, 0.5], [z, z], color="k", lw=1, ls="--" if u == "thrust" else "-")
    ax.set_title(f"{hole}\nx={x:.0f}")
    ax.set_xticks([0, 1], ["drilled", "model"])
# sphinx_gallery_start_ignore
axes[0].set_ylabel("z (m)")
fig.legend(
    handles=[matplotlib.patches.Patch(color=palette[u], label=u) for u in (
        "A", "B", "C", "basement")],
    loc="outside lower center", ncol=4)
# sphinx_gallery_end_ignore
plt.show()

# %%
# In every hole the model reproduces the drilled log. The unit boundaries differ only by
# the grid step (one grid cell in z, see ``dz`` in the code). In ``TH3`` the strip shows ``B`` and ``C``
# twice with the basement between them. The elevations of the repeated tops in that hole are
# listed below.

# %%
mod, zs = modelled_log(1150.0, 500.0)
tops = [(zs[k] + dz / 2, mod[k - 1], mod[k]) for k in range(1, len(mod)) if mod[
    k] != mod[k - 1]]
th3 = picks[picks.hole_id == "TH3"].sort_values("Z", ascending=False)
print("drilled picks:", th3[["Z", "unit"]].round(0).values.tolist())
pd.DataFrame(tops, columns=["z (m)", "unit above", "unit below"]).round(1)

# %%
# What happens without the fault
# ------------------------------
# Here GemPy honours the two picks of one surface on one vertical line only because the
# fault separates them; without a fault it would need a fold that the data do not
# describe. If the thrust is not a fault group, the strata group must make
# one continuous scalar field from picks that sit at two heights on the same vertical.
# The same data are used again below, with the ``thrust`` picks treated as one more
# horizon of the stack and no fault group.

# %%
no_fault = make_model("thrusts_no_fault", with_fault=False)
gp.compute_model(no_fault)
gpv.plot_2d(no_fault, direction="y", cell_number="mid", show_data=True)

# %%
# The section does not reproduce the picks. The figure shows closed, nested bodies:
# rings of ``A``, ``thrust``, ``B``, ``C`` and basement around the picks of holes
# ``TH1``-``TH2`` and ``TH3``-``TH4``, and blobs near ``TH5``, instead of continuous
# horizons. The ``thrust`` picks, treated as one more horizon, become a unit of their
# own. After computing, GemPy orders the elements by the scalar value at their points,
# so the unit lands between ``A`` and ``B`` even though the mapping lists it last.
#
# The reason is the vertical line. Down ``TH3`` the strata field would have to fall
# and then rise again (``A``, ``B``, ``C``, then ``B``, ``C``). One scalar field can do
# that only by folding the horizons back on themselves. With flat orientations and no
# fold data, the interpolator closes the surfaces into rings instead. The thrust must
# exist as a fault, so that each block has its own copy of the horizon.

# %%
# Pitfall: points along the dip
# -----------------------------
# A low-angle fault needs points along its dip direction. Here the fault picks of the
# holes already span five elevations along the dip on ``y = 500``, and the trace file
# adds points on five lines in y, four of them off the borehole section. The risky case
# is fault points that lie only along strike, for example a map trace at one elevation.
# Then only the orientation controls the dip, and the plane can steepen or flatten at
# depth. Overlay the fault points on the section and compare them with the computed
# boundary before trusting the model.

# %%
# Limits
# ------
# - A thrust here is one planar surface with a constant offset of the horizons. GemPy
#   does not model kinematics: it does not create a fault-bend or fault-propagation
#   fold from a ramp-flat geometry.
# - A ramp-and-flat thrust can be entered as one fault surface. The hanging-wall fold
#   that follows the ramp has to come from data: points and orientations that you
#   digitise. In a test with such data the footwall below the lower flat was extrapolated
#   badly unless extra footwall orientations were added, and the model needed about a
#   minute at refinement 4.
# - Give every horizon picks on both sides of the thrust, so that its offset is
#   constrained.

# sphinx_gallery_thumbnail_number = 2
