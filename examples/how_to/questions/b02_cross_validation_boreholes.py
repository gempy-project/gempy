"""
Cross-Validation with Boreholes
===============================

How well does the model predict boreholes it has not seen?

A model that reproduces its own boreholes says little about how well it predicts the
next one. This page holds out whole wells, rebuilds the model without them, predicts
where the held-out wells meet each horizon and reports the misfit in metres. It uses 67
real wells from a regional basin model with four horizons, and it uses the held-out
error to choose the kernel range and to judge the nugget, two interpolation settings
that change the predictions strongly for this data. The input tables follow :ref:`the borehole recipe
<sphx_glr_how_to_data_g07_boreholes_with_pandas.py>`; terms such as *surface points*
and *orientations* are defined in the :doc:`/guides/glossary`.

.. card:: Requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 35 s on a CPU, faster on a GPU`

   **Beyond core GemPy:** ``pooch`` (downloads the well tops once and caches them),
   ``pandas``, ``scipy`` (hull and nearest-well distances), ``matplotlib``,
   ``gempy_viewer``
"""

# %%
# The data
# --------
# The well tops are the ``kim_ready.csv`` file from the test data of the ``subsurface``
# package. It has 721 rows for 69 wells. ``x`` and ``y`` are projected coordinates in
# metres (the file does not say which coordinate system), ``altitude`` is the ground
# elevation, and ``top`` is the depth of the top of each logged interval below the
# ground. The provenance of the data is not documented, so treat it as a real regional
# data set of unknown origin, not as a published study area. ``pooch`` downloads the file
# once, checks its hash and keeps it in your user cache folder.

# %%
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
from scipy.spatial import ConvexHull, Delaunay, cKDTree

import gempy as gp
import gempy_viewer as gpv

# %%
csv_path = pooch.retrieve(
    url="https://raw.githubusercontent.com/softwareunderground/subsurface/"
        "main/tests/data/borehole/kim_ready.csv",
    known_hash="a91445cb960526398e25d8c1d2ab3b3a32f7d35feaf33e18887629b242256ab6",
)
logs = pd.read_csv(csv_path)
print(f"{len(logs)} rows, {logs['name'].nunique()} wells")
logs[["name", "x", "y", "altitude", "top", "base", "formation"]].head(6)

# %%
# Quality control
# ---------------
# Three things need attention before anything is computed.
#
# 1. 69 rows have no formation. They are the closing row of a well at its total depth,
#    not a contact. We drop them.
# 2. The order of the formations has to be the same in every well. The median depth of
#    each top gives the order of the whole data set. The row called ``topo`` is the ground
#    surface and must be the first row of each well. Two wells break this.
# 3. Only the formations that become horizons are kept, so the table has one top per
#    well and horizon.

# %%
rows_without_formation = logs["formation"].isna().sum()
logs = logs[logs["formation"].notna()]

order = logs.groupby("formation")["top"].median().sort_values()
print(f"rows without formation dropped: {rows_without_formation}",
      "formations by median depth of their top (m):",
      order.round(0).to_string(), sep="\n")

# %%
# For each well we sort the rows by depth and test whether ``topo`` comes first.

# %%
first_row = logs.sort_values(["name", "top"]).groupby("name")["formation"].first()
inconsistent = first_row[first_row != "topo"].index.tolist()
surface_rows = logs["name"].isin(inconsistent) & (logs["formation"] == "topo")
print(f"wells whose log order contradicts the others: {inconsistent}",
      logs[surface_rows][["name", "top", "altitude"]].round(0).to_string(index=False),
      sep="\n")

# %%
# In both wells the ground surface is logged 1.7 to 1.8 km below the collar, so the depths
# of those wells cannot be trusted and the wells are dropped. That leaves 67 wells.
#
# The horizons are the tops of ``olcese``, ``vedder``, ``cretaceous`` and ``basement``.
# GemPy surface points mark the *bottom* of a unit, so the top of ``olcese`` is the
# bottom of everything above it, which we lump into one unit called ``upper_fill``.
# The four units, from top to bottom, are ``upper_fill``, ``olcese_freeman_jewett``,
# ``vedder`` and ``cretaceous``. Below the last surface GemPy fills in the basement.
# The contact elevation is the ground elevation minus the depth of the top. We never use
# the closing depth of a well, because the total depth of a hole is not a contact.

# %%

# top of each, shallow to deep
HORIZONS = ["olcese", "vedder", "cretaceous", "basement"]
# unit above each top
ELEMENTS = ["upper_fill", "olcese_freeman_jewett", "vedder", "cretaceous"]
LABELS = [f"top {h}" for h in HORIZONS]

good = logs[~logs["name"].isin(inconsistent)]
depth_of_top = good[good["formation"].isin(HORIZONS)].pivot_table(
    index="name", columns="formation", values="top"
)[HORIZONS]
collar = good.groupby("name")[["x", "y", "altitude"]].first()

# elevation of each top
wells = collar.join(depth_of_top.rsub(collar["altitude"], axis=0))
wells = wells.rename(columns=dict(zip(HORIZONS, LABELS)))
print("wells per surface:", wells[LABELS].notna().sum().to_string(), sep="\n")
wells.head()

# %%
# Not every well reaches every horizon: 61 of the 67 wells reach the top of the basement.

# %%
# The model, built from training wells only
# -----------------------------------------
# ``build_model`` takes a table of wells and returns a ``GeoModel``. The surface points
# are the contacts of those wells. Boreholes carry no dip, so the orientations come from
# the contacts: one orientation per surface, placed at the mean of that surface's points,
# with the normal of the least-squares plane through them (the plane fit of
# :ref:`the borehole recipe <sphx_glr_how_to_data_g07_boreholes_with_pandas.py>`,
# done per surface). **The orientations must be rebuilt from the training wells in each
# fold.** If they were computed once from all wells, every held-out well would have
# helped to place them and the test would be optimistic.
#
# The extent is 51 km by 50 km by 4.9 km. The kernel range is an argument. The default is
# 1.7; the sweep further down explains the value 10. The range has to be a float, because
# an integer fails the serialization check that runs when a model is saved or validated. The model is set up for queries: no mesh
# extraction, and a large evaluation chunk size, which makes the one dense computation at
# the end of the page faster.

# %%
EXTENT = [274_000, 325_000, 3_913_000, 3_963_000, -4_500, 400]
try:
    import torch  # optional: only used to find a GPU

    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.PYTORCH if use_gpu
    else gp.data.AvailableBackends.numpy,
    use_gpu=use_gpu, dtype="float64",
)
print("Engine:", "PyTorch on the GPU" if use_gpu else "NumPy on the CPU")


# %%
# The builder works in three steps. The first collects the contacts of the given wells as
# points, one per well and horizon reached, each labelled with the unit above the top.

# %%
NAME_ID_MAP = {element: i + 1 for i, element in enumerate(ELEMENTS)}


def contact_points(tops):
    """x, y, z and unit name of every contact logged in a table of wells."""
    xs, ys, zs, names = [], [], [], []
    for element, label in zip(ELEMENTS, LABELS):
        has_top = tops[label].notna()
        xs += tops.loc[has_top, "x"].tolist()
        ys += tops.loc[has_top, "y"].tolist()
        zs += tops.loc[has_top, label].tolist()
        names += [element] * int(has_top.sum())
    return tuple(map(np.asarray, (xs, ys, zs, names)))


# %%
# The second fits the orientations to those points and to nothing else, which is what
# keeps the held-out wells out of the dip data.

# %%
def plane_normal(xyz):
    """Upward unit normal of the least-squares plane z = a x + b y + c through xyz."""
    design = np.column_stack([xyz[:, 0], xyz[:, 1], np.ones(len(xyz))])
    (a, b, _), *_ = np.linalg.lstsq(design, xyz[:, 2], rcond=None)
    n = np.array([-a, -b, 1.0])
    return n / np.linalg.norm(n)


# %%
# Each unit gets one such plane.

# %%
def plane_orientations(xs, ys, zs, names):
    """One orientation per unit: the plane fitted to its points, at their mean."""
    centre, normal = [], []
    for element in ELEMENTS:
        xyz = np.column_stack([xs, ys, zs])[names == element]
        centre.append(xyz.mean(axis=0))
        normal.append(plane_normal(xyz))
    centre, normal = np.array(centre), np.array(normal)
    return gp.data.OrientationsTable.from_arrays(
        x=centre[:, 0], y=centre[:, 1], z=centre[:, 2],
        G_x=normal[:, 0], G_y=normal[:, 1], G_z=normal[:, 2],
        names=ELEMENTS, name_id_map=NAME_ID_MAP,
    )


# %%
# The settings for queries go on the finished model: the kernel range if one is given,
# a large evaluation chunk size and no mesh extraction.

# %%
def set_query_options(model, range_):
    """Kernel range (None keeps the default), large chunks and no meshes."""
    options = model.interpolation_options
    if range_ is not None:
        options.kernel_options.range = float(range_)
    options.evaluation_options.evaluation_chunk_size = 5_000_000
    options.evaluation_options.mesh_extraction = False


# %%
# The third step puts points and orientations into a model and applies those settings.
# The nugget is left at GemPy's default unless one is given.

# %%
def build_model(tops, range_=10.0, nugget=None, resolution=(50, 50, 40)):
    """A GeoModel from a table of wells (columns x, y and one elevation per surface)."""
    xs, ys, zs, names = contact_points(tops)
    points = gp.data.SurfacePointsTable.from_arrays(
        x=xs, y=ys, z=zs, names=names, name_id_map=NAME_ID_MAP,
        nugget=None if nugget is None else np.full(len(xs), nugget),
    )
    orientations = plane_orientations(xs, ys, zs, names)
    frame = gp.data.StructuralFrame.from_data_tables(points, orientations)
    model = gp.create_geomodel(
        project_name="kim", extent=EXTENT, resolution=list(resolution), refinement=1,
        structural_frame=frame,
    )
    set_query_options(model, range_)
    return model


# %%
# A model of all the wells with the default range shows what GemPy set up, and how
# steep the fitted plane of each surface is.

# %%
model_default = build_model(wells, range_=None)
groups = [(g.name, g.structural_relation.name)
          for g in model_default.structural_frame.structural_groups]
print(f"GemPy's default kernel range: "
      f"{model_default.interpolation_options.kernel_options.range}",
      f"surface points: {len(model_default.surface_points_copy.df)} | groups: {groups}",
      sep="\n")
dips = {}
for label in LABELS:
    xyz = wells.loc[wells[label].notna(), ["x", "y", label]].to_numpy()
    dips[label] = np.degrees(np.arccos(plane_normal(xyz)[2]))
pd.Series(dips, name="dip of the fitted plane (degrees)").round(1)

# %%
# The fitted planes dip about 6 degrees. Over 50 km that is an elevation change of more
# than 5 km, so the plane is a first approximation of a basin, not a description of it.
# It is only used as the dip data where the interpolation has no other information.

# %%
# Fast held-out queries
# ---------------------
# To predict a held-out well we need the unit at many depths along its vertical line,
# not a whole 3D block. ``gp.set_custom_grid`` puts a list of points on the model. With
# ``reset=True`` only that custom grid is active, so GemPy skips the dense grid. Naming
# the points of each well in a dictionary lets us cut the answer back into wells with
# ``grid.custom_grid.split``. The line of a well starts at the ground elevation and runs
# to the base of the model every 5 m, so a predicted contact below the logged total depth
# is still found. Scanning down, the first sample whose unit id is higher than the id of
# the unit above the horizon marks the contact, which we place midway between that sample
# and the one above. The resolution of a prediction is therefore the 5 m of sampling, not
# the size of a cell of the model.
#
# *Misfit* is predicted minus logged elevation: positive means the model puts the horizon
# too high.

# %%
SAMPLE_STEP = 5.0


def query_lines(held_out):
    """Points every SAMPLE_STEP down each well, from the ground to the model base."""
    lines = {}
    for name, w in held_out.iterrows():
        z = np.arange(w["altitude"], EXTENT[4], -SAMPLE_STEP)
        x, y = np.full_like(z, w["x"]), np.full_like(z, w["y"])
        lines[name] = np.column_stack([x, y, z])
    return lines


# %%
# The unit ids read back along a line are then scanned from the top down, once for each
# horizon.

# %%
def contacts_on_line(line_ids, z):
    """Elevation where the unit ids along one line first pass below each horizon."""
    line_ids = np.rint(line_ids).astype(int)
    found = []
    for k in range(1, len(HORIZONS) + 1):
        deeper = np.flatnonzero(line_ids > k)
        found.append(
            0.5 * (z[deeper[0]] + z[deeper[0] - 1]) if len(deeper) and deeper[0] > 0
            else np.nan
        )
    return found


# %%
# ``predict_contacts`` puts the two together: it computes the model on the lines of all
# held-out wells at once and reads the contacts off each line.

# %%
def predict_contacts(model, held_out):
    """Predicted elevation of each surface per well of `held_out` (NaN if not found)."""
    lines = query_lines(held_out)
    gp.set_custom_grid(model.grid, lines, reset=True)
    gp.compute_model(model, engine_config)
    ids = model.grid.custom_grid.split(model.solutions.raw_arrays.custom)
    predicted = {name: contacts_on_line(line_ids, lines[name][:, 2])
                 for name, line_ids in ids.items()}
    return pd.DataFrame(predicted, index=LABELS).T


# %%
# The page computes the model about 30 times, which takes about 35 s on a CPU and less
# on a GPU, when one is found. GemPy prints ``Active grids: ...`` at each compute; it is
# GemPy's own log line and the page does not repeat it.

# %%
t0 = time.perf_counter()
demo = predict_contacts(build_model(wells.iloc[10:]), wells.iloc[:10])
seconds = time.perf_counter() - t0
print(f"build the model from 57 wells and predict 10 others: {seconds:.1f} s")
demo.head(3).round(0)

# %%
# Folds
# -----
# Five folds of whole wells: the wells are shuffled with a fixed seed and cut into five
# groups, and each group is held out once. Holding out *whole wells* matters. A well gives
# one contact per horizon and those contacts are not independent. Leaving out single
# contacts would leave the other contacts of the same well in the training data, and the
# test would look better than the model is.

# %%
rng = np.random.default_rng(7)
folds = np.array_split(rng.permutation(wells.index.to_numpy()), 5)
print("fold sizes:", [len(f) for f in folds])


# %%
# Each prediction is stored with what helps to read its error: the distance to the
# nearest training well, and whether the well lies outside the hull of the training wells.

# %%
def fold_prediction(held, range_, nugget):
    """Predict the wells in `held` from a model of all the other wells."""
    test = wells.loc[held]
    train = wells.drop(index=held)
    predicted = predict_contacts(build_model(train, range_, nugget), test)
    train_xy, test_xy = train[["x", "y"]].to_numpy(), test[["x", "y"]].to_numpy()
    distance, _ = cKDTree(train_xy).query(test_xy)
    outside = Delaunay(train_xy).find_simplex(test_xy) < 0
    return test, predicted, {"distance_m": distance, "outside_hull": outside}


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


# %%
# ``cross_validate`` runs every fold and stacks one row per well and logged surface.

# %%
def cross_validate(folds, range_=10.0, nugget=None):
    """Held-out prediction of every well. One row per well and surface."""
    out = []
    for i, held in enumerate(folds):
        test, predicted, context = fold_prediction(held, range_, nugget)
        for label in LABELS:
            frame = pd.DataFrame({
                "fold": i, "well": test.index, "surface": label,
                "x": test["x"].to_numpy(), "y": test["y"].to_numpy(),
                "logged": test[label].to_numpy(),
                "predicted": predicted.loc[test.index, label].to_numpy(), **context})
            out.append(frame[frame["logged"].notna()])
    result = pd.concat(out, ignore_index=True)
    return result.assign(misfit=result["predicted"] - result["logged"])


# %%
# The kernel range decides the result
# -----------------------------------
# The kernel range has a large effect on the held-out prediction here.
# It is not a distance in metres (the :ref:`interpolation settings page
# <sphx_glr_tutorials_first_steps_m13_interpolation_settings.py>` explains it). We run the
# same five folds for three ranges and print the root-mean-square (RMS) misfit of each
# surface.

# %%
sweep = {}
t0 = time.perf_counter()
for r in (1.7, 10.0, 30.0):
    sweep[r] = cross_validate(folds, range_=r)
seconds = time.perf_counter() - t0

table = pd.DataFrame(
    {r: res.groupby("surface")["misfit"].apply(rms) for r, res in sweep.items()}
).loc[LABELS]
table.columns.name = "kernel range"
print(f"3 ranges x 5 folds: {seconds:.0f} s", "held-out RMS misfit in metres:",
      table.round(0).astype(int).to_string(), sep="\n")

# %%
# At the default range of 1.7 the top of the Vedder is off by 349 m RMS; at a range of
# 10 the error is 93 m. On three of the four surfaces the held-out error at 10 is the
# lowest of the three ranges tested. Ranges 10 and 30 are close (30 is better on the
# cretaceous by 2 m and worse on the other three surfaces), and with 13 to 14 wells per
# fold we do not read the difference between them as meaningful. We use 10. Why a longer
# range helps here is not established. A hedged reason that fits both the code and the
# nugget table further down: the nugget is a fixed number on the diagonal, while the
# kernel values between nearby points get smaller as the range grows, so at a longer
# range the same nugget weighs more and smooths these noisy picks more. GemPy rescales
# the input to the extent of the data first, so the size of the basin in kilometres is
# not by itself the reason the default does not suit it.

# %%
BEST = 10.0
held_out = sweep[BEST]

# %%
# Why the misfit at the wells you used is not a quality measure
# -------------------------------------------------------------
# An interpolator reproduces its data points, up to the nugget. We can check that on one
# fold: predict 14 training wells of fold 0 with the model that left fold 0 out.

# %%
train0 = wells.drop(index=folds[0])
in_sample_wells = train0.iloc[:14]
in_sample = predict_contacts(build_model(train0, BEST), in_sample_wells)
in_misfit = (in_sample - in_sample_wells[LABELS]).stack()
print("in-sample RMS misfit of 14 training wells, default nugget (m):",
      in_misfit.groupby(level=1).apply(rms).reindex(LABELS).round(0).to_string(),
      sep="\n")

# %%
# These are not near zero. It is tempting to suspect the code that turns the computed
# units back into contact depths, but the cause is the *nugget*. The nugget is a number
# added to the diagonal of the interpolation system for each data point, and it lets the
# surface miss that point (the :ref:`settings page
# <sphx_glr_tutorials_first_steps_m13_interpolation_settings.py>` shows it on a small
# model). The default nugget of the surface points is 0.00002. It is an absolute number,
# and its effect grows with the range. With elevations that differ by hundreds of metres
# between neighbouring wells, as here, the default nugget is large enough to move the
# surfaces 50 to 165 m (RMS) away from the wells they are built from. With a tiny nugget the
# training wells are reproduced much better:

# %%
in_tiny = predict_contacts(build_model(train0, BEST, nugget=1e-12), in_sample_wells)
in_tiny_misfit = (in_tiny - in_sample_wells[LABELS]).stack()
print("in-sample RMS misfit, surface-point nugget 1e-12 (m):",
      in_tiny_misfit.groupby(level=1).apply(rms).reindex(LABELS).round(1).to_string(),
      sep="\n")

# %%
# Top of the Olcese and of the basement are reproduced to about 1.5 m RMS. Two surfaces keep
# larger misfits, and they come from a few wells:

# %%
big = in_tiny_misfit[in_tiny_misfit.abs() > 20].round(0)
print("in-sample misfits above 20 m at nugget 1e-12:", big.to_string(), sep="\n")

# %%
# We did not trace why these wells stay off. It is probably that a neighbouring well
# logs a very different thickness of the unit, so no smooth surface passes through both.
# A fit this close to the training wells says nothing about wells you have not drilled.
# The held-out error shows what the nugget does there. The same folds, range 10, two
# nuggets (the first column is the result already computed above):

# %%
nugget_table = {2e-5: held_out.groupby("surface")["misfit"].apply(rms)}
for n in (1e-12,):
    res = cross_validate(folds, range_=BEST, nugget=n)
    nugget_table[n] = res.groupby("surface")["misfit"].apply(rms)
nugget_table = pd.DataFrame(nugget_table).loc[LABELS]
nugget_table.columns.name = "nugget"
print("held-out RMS misfit in metres, range 10:",
      nugget_table.round(0).astype(int).to_string(), sep="\n")

# %%
# The held-out error is 8 to 15 times larger at a nugget of 1e-12, while the in-sample
# error falls (to under 2 m on two surfaces). The two move in opposite directions. This is consistent with a
# tiny nugget forcing the surfaces through every point, including the wells that disagree
# with their neighbours, so that between the wells the surfaces swing. A very small
# nugget also makes the system poorly conditioned, so numerics may play a part too. We did
# not separate the two. The default nugget
# smooths the data a little and predicts new wells far better. Keep the default nugget on
# noisy borehole picks, and judge any change to it by the held-out error, never by the
# fit at the wells.

# %%
# Summary at the chosen settings
# ------------------------------
# For every surface: the number of held-out wells, the bias (mean misfit), the RMS, the
# 90th percentile of the absolute misfit and its maximum, at range 10 and the default
# nugget.

# %%
summary = held_out.groupby("surface").agg(
    n=("misfit", "size"),
    bias=("misfit", "mean"),
    rms=("misfit", rms),
    p90=("misfit", lambda m: np.percentile(np.abs(m), 90)),
    max_abs=("misfit", lambda m: np.abs(m).max()),
).loc[LABELS]
summary.round(0)

# %%
# The typical error (RMS) is 93 to 148 m on a basin 5 km thick, and the worst single
# contact is off by 465 m (top of the Olcese). The bias is the mean misfit: it is small
# (within 22 m) for the three deeper surfaces, so their error is scatter. The top of
# the Olcese has a bias of -84 m, which means that on average the model puts it 84 m too
# low. We did not investigate the reason. Quote all columns: an RMS of 93 m with a P90
# of 160 m tells a planner how far off one well in ten can be.
#
# The five worst wells at the top of the Vedder, with the distance to the nearest
# training well of their fold:

# %%
vedder = held_out[held_out["surface"] == "top vedder"].copy()
vedder["abs_misfit"] = vedder["misfit"].abs()
worst = vedder.sort_values("abs_misfit", ascending=False).head(5)
worst[["well", "misfit", "distance_m", "outside_hull"]].round(0).reset_index(drop=True)

# %%
# Where the model is wrong
# ------------------------
# Figure 1 maps the misfit of the top of the Vedder. Colour is the sign (red: the model is
# too high), size is the size of the error, and the dotted line is the hull of all wells.
# Figure 2 plots the absolute misfit of every held-out contact against the distance from
# the well to the nearest well that was in its training set.

# %%
all_xy = wells[["x", "y"]].to_numpy()
hull = ConvexHull(all_xy)
hull_ring = np.append(hull.vertices, hull.vertices[0])

# %%
# The names on the map are the five worst wells of the table above.

# %%
fig, ax = plt.subplots()
ax.plot(all_xy[hull_ring, 0] / 1e3, all_xy[hull_ring, 1] / 1e3, ":", color="0.4")
ax.scatter(all_xy[:, 0] / 1e3, all_xy[:, 1] / 1e3, s=4, color="0.5")
sc = ax.scatter(
    vedder["x"] / 1e3, vedder["y"] / 1e3, s=15 + vedder["abs_misfit"] / 2,
    c=vedder["misfit"],
    cmap="RdBu_r", vmin=-300, vmax=300, edgecolor="k", linewidth=0.5,
)
for _, row in worst.iterrows():
    ax.annotate(row["well"], (row["x"] / 1e3, row["y"] / 1e3), xytext=(5, -10),
                textcoords="offset points")
ax.set(aspect="equal", xlabel="x (km)", ylabel="y (km)",
       title="Held-out misfit at the top of the Vedder")
fig.colorbar(sc, label="held-out misfit, top Vedder (m)")
plt.show()

# %%
fig, ax = plt.subplots()
for label in LABELS:
    sub = held_out[held_out["surface"] == label]
    ax.scatter(sub["distance_m"] / 1e3, sub["misfit"].abs(), s=14, alpha=0.7,
               label=label)
ax.set_xlabel("distance to the nearest training well (km)")
ax.set_ylabel("absolute misfit (m)")
ax.set_title("Error against distance to data")
ax.legend()
plt.show()

# %%
n_out = int(vedder["outside_hull"].sum())
by_hull = vedder.groupby("outside_hull")["abs_misfit"].mean().round(0).to_dict()
print("top Vedder wells outside the hull of their fold's training wells: "
      f"{n_out} of {len(vedder)}",
      f"mean absolute misfit (m), inside / outside the hull: {by_hull}", sep="\n")

# %%
# The same question for distance, using every held-out contact of all four surfaces.

# %%
distance_bins = pd.cut(held_out["distance_m"] / 1e3, [0, 2.5, 5, 10, 25])
by_distance = held_out.groupby(distance_bins, observed=True)["misfit"].agg(
    n="size", median_abs=lambda m: np.abs(m).median())
far_wells = held_out[held_out["distance_m"] > 10_000]["well"].nunique()
print("contacts and median absolute misfit (m) by distance to the nearest "
      "training well (km):",
      by_distance.round(0).to_string(), f"wells beyond 10 km: {far_wells}", sep="\n")

# %%
# The worst wells are not all far from the data. Two of the five lie outside the hull of
# their fold's training wells: SUPERIOR_TENNECO_GAUTXX in the north-west corner, 19 km
# from the nearest well of its fold, and Shell_Magee_GlideXX on the east edge, 3.5 km away.
# The other three are inside it, 2.4 to 6.4 km from a training well. In all four besides
# SUPERIOR_TENNECO the model is too high, by 170 to 210 m. Figure 2 shows the trend: the median absolute
# misfit is 45 m within 2.5 km of a training well, 64 m between 2.5 and 5 km, 111 m between
# 5 and 10 km and 242 m beyond 10 km (the printout above). Wells outside the hull of their
# training wells have a larger mean error (94 m against 65 m at the top of the Vedder).
# These are the wells to treat as extrapolation. Only a few wells lie beyond 10 km, so the
# last number rests on a few wells (the counts are printed above).

# %%
# An E-W section of the chosen model
# ----------------------------------
# One dense computation of the model with all 67 wells, at resolution 50 by 50 by 40 and
# one octree refinement. The section is the E-W plane closest to the median y of the wells.
# The wells within 4 km of it are drawn on top as lines to their deepest picked horizon.
# The vertical exaggeration is 10, so the 5 km of thickness shows against 50 km of width.

# %%
t0 = time.perf_counter()
final = build_model(wells, BEST)
gp.compute_model(final, engine_config)
print(f"dense computation: {time.perf_counter() - t0:.1f} s")

# %%
# The plane is the row of grid cells that holds the median y. ``plot_2d`` draws the
# units there, and the wells are added to its axes by hand.

# %%
y_mid = float(wells["y"].median())
cell = int(np.clip((y_mid - EXTENT[2]) / (EXTENT[3] - EXTENT[2]) * 50, 0, 49))
y_plane = EXTENT[2] + (cell + 0.5) * (EXTENT[3] - EXTENT[2]) / 50
plot = gpv.plot_2d(final, direction=["y"], cell_number=[cell], show_data=False, ve=10,
                   show=False)
ax = plot.fig.axes[0]
for name, w in wells[np.abs(wells["y"] - y_plane) < 4000].iterrows():
    bottom = w[LABELS].dropna().min()
    ax.plot([w["x"], w["x"]], [w["altitude"], bottom], "k-", linewidth=1)
    ax.plot(w["x"], w["altitude"], "k^", markersize=4)
ax.set_title(
    f"E-W section at y = {y_plane / 1e3:.0f} km, wells within 4 km of the plane")
plt.show()

# %%
# From top to bottom the units are ``upper_fill``, ``olcese_freeman_jewett``, ``vedder``
# and ``cretaceous``, then the basement. The steps along the surfaces are the cells of the
# 50 by 50 by 40 grid. The horizons dip towards the west along this section.

# %%
# Pitfalls
# --------
# * **Hold out whole wells.** Holding out single contacts leaves the rest of the well in
#   the training data.
# * **Random folds are optimistic when wells cluster.** A random held-out well usually has
#   a neighbour in the training set. For a stricter test hold out spatial blocks, as the
#   next cell does with five bands of x, and compare.
# * **Rebuild the orientations in each fold** from the training wells. Taking them from all
#   wells leaks the held-out data.
# * **The vertical resolution of a prediction is the sampling of the query line** (5 m
#   here; at 2 m the contacts moved by at most 2.5 m), not the size of a cell of the model.
# * **The settings were chosen on these folds.** The number you quote for the chosen
#   range is the error of the best of several settings on the same wells, a little
#   better than what a new well would see.

# %%
blocks = np.array_split(wells.sort_values("x").index.to_numpy(), 5)
blocked = cross_validate(blocks, range_=BEST)
compare = pd.DataFrame({
    "random folds": held_out.groupby("surface")["misfit"].apply(rms),
    "x bands": blocked.groupby("surface")["misfit"].apply(rms),
}).loc[LABELS]
distances = (held_out["distance_m"].mean() / 1e3, blocked["distance_m"].mean() / 1e3)
print("held-out RMS misfit in metres, range 10:",
      compare.round(0).astype(int).to_string(),
      "mean distance to the nearest training well (km): "
      "random folds %.1f, x bands %.1f" % distances, sep="\n")

# %%
# The bands are not a harder test here: the error is the same or smaller than with random
# folds on every surface. They do put the held-out wells further from their training
# wells (5.5 km on average against 3.5 km). The wells of this data set are spread over the
# basin rather than in clusters, and an x band is bounded by training wells on both sides
# except at the two ends. Do not read this as a general result. On a field with
# clustered wells the difference can be the other way, and the check costs one more run.

# %%
# Export the misfit table
# -----------------------
# The per-well table is what a report appendix needs. It is written to a temporary folder
# and deleted again at the end of the page; nothing is written to the source tree.

# %%
workdir = Path(tempfile.mkdtemp(prefix="gempy_cv_")).resolve()
csv_out = workdir / "held_out_misfit.csv"
held_out.round(1).to_csv(csv_out, index=False)
size_kib = csv_out.stat().st_size / 1024
print(f"{csv_out.name} {size_kib:.0f} KiB, {len(held_out)} rows",
      pd.read_csv(csv_out).head(3).to_string(index=False), sep="\n")

# %%
csv_out.unlink()
workdir.rmdir()
print("temporary folder removed:", not workdir.exists())

# %%
# Where to go next
# ----------------
# * Add one well and see how the model changes:
#   :ref:`a new borehole <sphx_glr_how_to_questions_c03_new_borehole_update.py>`.
# * Plan a well with the model and quote the uncertainty:
#   :ref:`a deviated well <sphx_glr_how_to_questions_e05_plan_a_deviated_well.py>`.
# * Propagate input uncertainty instead of testing predictions:
#   :ref:`Monte Carlo <sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py>`.
# * When a computed model looks wrong:
#   :ref:`when the model looks wrong <sphx_glr_tutorials_first_steps_l12_when_the_model_looks_wrong.py>`.
# * Read a model at any list of points, as this page does at the wells:
#   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.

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


packages = ("gempy", "gempy_engine", "gempy_viewer", "pandas", "pooch", "scipy")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
