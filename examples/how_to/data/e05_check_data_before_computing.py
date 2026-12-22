"""
Check Your Data Before You Compute
==================================

Stereonets, outliers, duplicates and name mismatches in orientation and contact tables

Most surprises in a model come from the input tables, not from the interpolation. This page
checks the Ales tables the way GemPy will read them, without computing anything: orientations as
stereonets per unit and per fault, outliers, units that disagree inside one group, duplicate
points, names that do not match the mapping and points outside the extent. Afterwards you have a
routine to run on your own tables before you build the model. The checks work on plain pandas
tables, so they run in a few seconds.

If a term is new, see the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in a few seconds`

   .. code-block:: bash

      pip install mplstereonet pandas scipy matplotlib

   **Beyond core GemPy:** ``mplstereonet`` (stereonets), ``pandas`` and ``scipy``
   (table checks and nearest-neighbour searches), ``matplotlib``
"""

# %%
import os
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplstereonet
from scipy.spatial import cKDTree

import gempy as gp

# %%
# A note on ``plot_stereonet``
# ----------------------------
# ``gempy_viewer.plot_stereonet`` is GemPy 2 code. With a GemPy 3 model it fails with
# ``AttributeError: 'GeoModel' object has no attribute 'model'``, and its code also uses
# ``DataFrame.append``, which pandas 2 removed. This page does not call it. It reads the
# orientations from the GemPy 3 model and draws them with ``mplstereonet`` directly.
#
# Load the tables
# ---------------
# The data are the Ales tables that ship with the GemPy repository, in
# ``examples/data/input_data/AlesModel`` (the same data as
# :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`). The path works when the
# page is run from its own folder, as the documentation build does. Replace the two file names
# with yours to check your own tables. The model is built without computing it, with the same
# mapping as the topography page: three faults, one group with ``TRIAS`` and ``LIAS`` (the
# younger rocks) and one group with ``CARBO`` below an unconformity.
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.

# %%
data_dir = os.path.abspath("../../data/input_data/AlesModel")
path_orientations = os.path.join(data_dir, "2018_orient_clust_n_init5_0.csv")
path_surface_points = os.path.join(data_dir, "2018_interf.csv")
extent = [729500.0, 751500.0, 1913400.0, 1923700.0, -1800.0, 800.0]
mapping = {
    "fault_left": "fault_left",
    "fault_right": "fault_right",
    "fault_lr": "fault_lr",
    "Trias_Series": ("TRIAS", "LIAS"),
    "Carbon_Series": "CARBO",
}

# %%
# The model gets the two files, the groups of the mapping and the three fault flags.

# %%
geo_model = gp.create_geomodel(
    project_name="ales_data_check",
    extent=extent,
    refinement=1,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_orientations,
        path_to_surface_points=path_surface_points,
    ),
)
gp.map_stack_to_surfaces(gempy_model=geo_model, mapping_object=mapping,
                         remove_unused_series=True)
fault_groups = [geo_model.structural_frame.get_group_by_name(name)
                for name in ("fault_left", "fault_right", "fault_lr")]
gp.set_is_fault(geo_model, fault_groups)

# %%
# Nothing has been computed. Each structural element already holds its orientations as a table
# with the columns ``X, Y, Z, G_x, G_y, G_z, id, nugget``. ``GemPy`` also adds an element
# ``basement`` below the mapped groups; it has no data, which is expected.

# %%
elements = geo_model.structural_frame.structural_elements
names_with_data = [e.name for e in elements if len(e.orientations.data) > 0]
pd.DataFrame({
    "orientations": [len(e.orientations.data) for e in elements],
    "surface points": [len(e.surface_points.data) for e in elements],
}, index=[e.name for e in elements])

# %%
# What GemPy stores
# -----------------
# The tables have ``azimuth``, ``dip`` and ``polarity`` columns, so GemPy computes the gradient
# from them and ignores any ``G_x``, ``G_y``, ``G_z`` columns in the file:
# ``G = polarity * (sin(dip) sin(azimuth), sin(dip) cos(azimuth), cos(dip))``. Every check below
# works on the pole (the normal to the bedding or fault plane), which is what the gradient is.
#
# To read a gradient back as dip and dip direction, use numpy. The pole is the gradient
# divided by its length; polarity is the sign of ``G_z``. Do not use
# GemPy's ``compute_adp_from_gradients`` for this: it assumes unit vectors and always returns
# polarity 1. The functions below return the dip, the dip
# direction and the right-hand-rule strike (strike = dip direction minus 90 degrees), which is
# the convention ``mplstereonet`` expects.

# %%
def gradients_to_planes(g):
    """Polarity, dip, dip direction and RHR strike (degrees) of gradients (n, 3)."""
    g = np.asarray(g, dtype=float)
    polarity = np.where(g[:, 2] >= 0, 1, -1)
    n = g * polarity[:, None] / np.linalg.norm(g, axis=1)[:, None]
    dip = np.degrees(np.arccos(np.clip(n[:, 2], -1, 1)))
    dip_dir = np.degrees(np.arctan2(n[:, 0], n[:, 1])) % 360
    return polarity, dip, dip_dir, (dip_dir - 90) % 360


# %%
# For the other direction, from the columns of a table to the gradient, we write the
# formula above. The angle between two poles is the measure used by several checks.

# %%
def table_to_gradients(df):
    """The gradient GemPy builds from azimuth, dip and polarity columns."""
    az, dip = np.radians(df["azimuth"]), np.radians(df["dip"])
    return df["polarity"].values[:, None] * np.column_stack(
        [np.sin(dip) * np.sin(az), np.sin(dip) * np.cos(az), np.cos(dip)])


def angle_between(a, b):
    """Angle in degrees between vectors, ignoring the sign (a plane has two normals)."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


# %%
# As a round-trip check, read the gradients out of the model, convert them to dip and dip
# direction, and compare with the file. The comparison is between planes (the angle between
# the normals), so that a reading written as dip 102 degrees, which is an overturned plane that
# GemPy keeps as it is, does not count as an error of the conversion.

# %%
csv_orient = pd.read_csv(path_orientations)
frames = []
for element in elements:
    o = element.orientations.data
    if len(o) == 0:
        continue
    f = pd.DataFrame({k: o[k] for k in ("X", "Y", "Z", "G_x", "G_y", "G_z")})
    f["formation"] = element.name
    frames.append(f)
stored = pd.concat(frames, ignore_index=True)
planes = gradients_to_planes(stored[["G_x", "G_y", "G_z"]].values)
stored["polarity"], stored["dip"], stored["dip_dir"], stored["strike"] = planes

# %%
# The model stores the orientations per element, in the order of the stack, so rows are matched
# to the file by their coordinates.

# %%
merged = stored.merge(csv_orient, on=["X", "Y", "Z"], suffixes=("", "_csv"),
                      validate="1:1")
from_file = table_to_gradients(
    merged[["azimuth", "dip_csv", "polarity_csv"]].rename(
        columns={"dip_csv": "dip", "polarity_csv": "polarity"}))
diff = angle_between(merged[["G_x", "G_y", "G_z"]].values, from_file)
steep = merged[merged["dip_csv"] > 90]
print(f"{len(merged)} of {len(csv_orient)} readings matched to the file by coordinates",
      f"largest angle between stored and re-computed pole: {diff.max():.2e} degrees",
      f"readings with dip > 90 in the file: {len(steep)}; recovered dip "
      f"{steep['dip'].round(1).tolist()}, polarity {steep['polarity'].tolist()}",
      sep="\n")

# %%
# The stored poles agree with the file to rounding error. The file does contain one reading
# with a dip above 90 degrees (the valid range for a dip is 0 to 90 degrees): a ``CARBO``
# reading with dip 102 degrees. GemPy does not reject it, because a gradient has no such
# limit: dip 102 degrees with polarity +1 is the same plane as dip 78 degrees in the opposite
# direction with polarity -1. We come back to it in the table checks.
#
# Orientations as stereonets
# --------------------------
# A stereonet shows the orientation of every reading at once. For bedding, plot the poles and a
# density contour (exponential Kamb contours): a good unit gives one tight cluster. For a fault with
# only a few readings, great circles are more readable than poles. The black cross is the mean pole:
# the normalised mean of the poles of all readings of the unit, after turning every pole to the
# same side of the horizontal plane (``n_z >= 0``). ``mplstereonet.fit_pole`` gives the same
# point within 0.3 degrees on these units; the numpy version is used so that the mean is
# computed the same way in every check on this page. The marker size
# follows ``n_points``, one of the extra columns in the file (see the end of the page). The
# faults have no ``n_points`` and few readings, so they get great circles only.

# %%
def pole_vectors(df):
    """Unit poles with n_z >= 0 for a table with azimuth, dip, polarity columns."""
    g = table_to_gradients(df)
    up = np.where(g[:, 2] < 0, -1, 1)[:, None]
    return g * up / np.linalg.norm(g, axis=1)[:, None]


def mean_pole(poles):
    m = poles.mean(axis=0)
    return m / np.linalg.norm(m)


def vector_to_strike_dip(n):
    n = np.atleast_2d(n)
    dip = np.degrees(np.arccos(np.clip(n[:, 2], -1, 1)))
    return (np.degrees(np.arctan2(n[:, 0], n[:, 1])) % 360 - 90) % 360, dip


# %%
# The readings are now split into one table per unit and per fault, each with the
# colour that the element has in the model.

# %%
unit_names = ["CARBO", "TRIAS", "LIAS"]
fault_names = ["fault_left", "fault_lr", "fault_right"]
tables = {name: csv_orient[csv_orient["formation"] == name].reset_index(drop=True)
          for name in unit_names + fault_names}
colors = {name: geo_model.structural_frame.get_element_by_name(name).color
          for name in unit_names + fault_names}

# %%
fig = plt.figure(layout="constrained")
for i, name in enumerate(unit_names):
    ax = fig.add_subplot(1, 3, i + 1, projection="stereonet")
    df = tables[name]
    poles = pole_vectors(df)
    strike, dip = vector_to_strike_dip(poles)
    ax.density_contourf(strike, dip, measurement="poles", cmap="Greys", alpha=0.6)
    ax.scatter(*mplstereonet.pole(strike, dip), color=colors[name], alpha=0.8,
               s=np.clip(df["n_points"].values, 1, 20) * 4)
    ms, md = vector_to_strike_dip(mean_pole(poles))
    ax.pole(ms, md, marker="+", markersize=14, markeredgewidth=2, color="k")
    ax.grid(True)
    ax.set_azimuth_ticks([])
    ax.set_title(f"{name}  (n = {len(df)})", pad=8)
fig.suptitle("Units: poles with exponential Kamb density, mean pole (+)")

# %%
fig = plt.figure(layout="constrained")
for i, name in enumerate(fault_names):
    ax = fig.add_subplot(1, 3, i + 1, projection="stereonet")
    df = tables[name]
    strike, dip = vector_to_strike_dip(pole_vectors(df))
    ax.plane(strike, dip, color=colors[name], linewidth=1.5)
    ax.grid(True)
    ax.set_azimuth_ticks([])
    ax.set_title(f"{name}  (n = {len(df)})", pad=8)
fig.suptitle("Faults: great circles")

# %%
# Each unit shows one cluster with a mean pole near the vertical, so the units are gently
# dipping. ``CARBO`` spreads the most, which is expected in older rocks that are folded and
# faulted; its mean pole sits a little away from ``TRIAS`` and ``LIAS``. The great circles of
# ``fault_left`` have dips of 70 to 80 degrees. One of them is written with polarity -1 and a
# dip direction of 57 degrees, while the other four dip towards 244 to 265 degrees: the net
# shows it as a plane dipping the other way. That may be correct for a fault, but a table check
# on polarity or on azimuth would not tell you, so look at the faults on a net.
#
# Units that share a group
# ------------------------
# ``TRIAS`` and ``LIAS`` are in one group. A group is interpolated as a single scalar field, so
# the orientations of all its units are used together. If the poles of two units in one group
# form two separate clusters, the field has to satisfy two contradictory sets of gradients. The
# group check is therefore to overlay the units of a group and compare the mean poles. ``CARBO``
# is a separate group below an unconformity, so it may differ. The rule: units whose orientations
# disagree should not share a group (see :doc:`/guides/geological_relations`).

# %%
means = {name: mean_pole(pole_vectors(tables[name])) for name in unit_names}
pairs = [("TRIAS", "LIAS"), ("TRIAS", "CARBO"), ("LIAS", "CARBO")]
pd.Series({f"{a} / {b}": angle_between(means[a], means[b]) for a, b in pairs},
          name="angle between mean poles (degrees)").round(1)

# %%
# The net of a group shows the poles of its units together, each with its mean.

# %%
def plot_group(ax, group):
    """Poles and mean pole (+) of each unit of one structural group."""
    for name in group:
        strike, dip = vector_to_strike_dip(pole_vectors(tables[name]))
        ax.pole(strike, dip, marker="o", color=colors[name], alpha=0.7,
                markersize=4, label=name, markeredgewidth=0)
        ms, md = vector_to_strike_dip(means[name])
        ax.pole(ms, md, marker="+", markersize=14, markeredgewidth=2,
                color=colors[name])
    ax.grid(True)
    ax.set_azimuth_ticks([])
    ax.legend(loc="lower left")
    kind = " (one group)" if len(group) > 1 else " (own group)"
    ax.set_title(" + ".join(group) + kind, pad=8)


# %%
fig = plt.figure(layout="constrained")
for i, group in enumerate([("TRIAS", "LIAS"), ("CARBO",)]):
    plot_group(fig.add_subplot(1, 2, i + 1, projection="stereonet"), group)

# %%
# The mean poles of ``TRIAS`` and ``LIAS`` are within a few degrees, so they can share a
# group. The mean pole of ``CARBO`` is further away, which supports putting it in its own group
# with an erosional relation.
#
# Outliers
# --------
# A reading that is far from the mean pole of its unit is either a real local structure
# (a fold limb, drag along a fault) or a mistake: the wrong unit, a strike written as a dip
# direction, a typing error. GemPy cannot tell the difference, and one bad reading bends the
# scalar field around it. The function below computes the angle between each pole and the
# mean pole of its unit (a dot product) and lists the readings above a threshold.

# %%
def find_outliers(df, units, threshold=30.0):
    rows = []
    for name in units:
        sub = df[df["formation"] == name]
        if len(sub) < 3:
            continue
        poles = pole_vectors(sub)
        angle = angle_between(poles, mean_pole(poles))
        flagged = sub.assign(angle_from_mean=angle)[angle > threshold]
        rows.append(flagged)
    cols = ["formation", "X", "Y", "Z", "azimuth", "dip", "polarity", "angle_from_mean"]
    return pd.concat(rows)[cols] if rows else pd.DataFrame(columns=cols)


# %%
# Run it on the three units with the threshold of 30 degrees.

# %%
outliers = find_outliers(csv_orient, unit_names)
print(
    f"readings more than 30 degrees from the mean pole of their unit: {len(outliers)}")
outliers.round(1)

# %%
# Plot them on the net and on a plan-view map, together with the surface points. On the map,
# look for outliers that sit next to a fault or at the edge of the data, where a local
# deviation is plausible, and for those in the middle of a quiet area, which are more likely
# mistakes.

# %%
def outlier_net(ax, bad):
    """Poles of the three units, with the outliers ringed in red."""
    for name in unit_names:
        strike, dip = vector_to_strike_dip(pole_vectors(tables[name]))
        ax.pole(strike, dip, marker="o", color=colors[name], alpha=0.6, label=name,
                markersize=4, markeredgewidth=0)
    if len(bad):
        strike, dip = vector_to_strike_dip(pole_vectors(bad))
        ax.pole(strike, dip, marker="o", markersize=10, markerfacecolor="none",
                markeredgecolor="red", markeredgewidth=2, label="outlier")
    ax.grid(True)
    ax.set_azimuth_ticks([])
    ax.legend(loc="lower left")
    ax.set_title("Poles of the three units", pad=8)


# %%
# The map shows where the flagged readings are. The marker size of an orientation
# again follows ``n_points``.

# %%
def outlier_map(ax, points, bad):
    """Plan view of surface points, orientations and outliers."""
    for name in unit_names + fault_names:
        p = points[points["formation"] == name]
        ax.scatter(p["X"], p["Y"], s=8, color=colors[name], marker="s", alpha=0.6)
        o = tables[name]
        ax.scatter(o["X"], o["Y"], s=np.clip(o["n_points"].fillna(1), 1, 30) * 3,
                   color=colors[name], edgecolor="k", linewidth=0.4, label=name)
    if len(bad):
        ax.scatter(bad["X"], bad["Y"], s=140, facecolor="none", edgecolor="red",
                   linewidth=2, label="outlier")
    # sphinx_gallery_start_ignore
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("Plan view: surface points (squares), orientations (circles)")
    # sphinx_gallery_end_ignore


# %%
# Both views go into one figure.

# %%
csv_points = pd.read_csv(path_surface_points)
fig = plt.figure(layout="constrained")
outlier_net(fig.add_subplot(1, 2, 1, projection="stereonet"), outliers)
outlier_map(fig.add_subplot(1, 2, 2), csv_points, outliers)

# %%
# A second, spatial check finds orientations that are far from any contact point of the same
# unit. GemPy does not need them to be close, but a reading that is kilometres from every
# surface point of its unit can be a reading assigned to the wrong unit; check it against the
# map. The search uses a k-d tree on
# the horizontal coordinates.

# %%
def far_from_contacts(orient_df, point_df, max_distance=2000.0):
    rows = []
    for name, sub in orient_df.groupby("formation"):
        pts = point_df[point_df["formation"] == name]
        if len(pts) == 0:
            rows.append(sub.assign(nearest_point_m=np.inf))
            continue
        d, _ = cKDTree(pts[["X", "Y"]].values).query(sub[["X", "Y"]].values)
        rows.append(sub.assign(nearest_point_m=d)[d > max_distance])
    out = pd.concat(rows)
    return out[["formation", "X", "Y", "Z", "nearest_point_m"]]


# %%
# The count per unit shows where to look first.

# %%
far = far_from_contacts(csv_orient, csv_points)
print("orientations more than 2 km from the nearest surface point "
      f"of their unit: {len(far)}",
      far["formation"].value_counts().to_dict(), sep="\n")
far.round(0)

# %%
# The tables cannot tell whether a flagged reading lies in an outcrop with no mapped contact
# or is assigned to the wrong unit. The flagged ``CARBO`` readings form two groups. Nine are in
# the west (X 734.9 to 737.6 km), among the 33 ``CARBO`` contact points, which lie between
# X 732.6 and 740.3 km. The other 13 form a cluster at X 742.2 to 744.4 km, Y 1916.0 to
# 1918.0 km, 2 to 4 km east of the easternmost ``CARBO`` contact point. Check that eastern
# cluster, and the six ``TRIAS`` readings at X 742.5 to 742.7 km, Y 1919.6 to 1920.7 km,
# against the geological map. The one ``LIAS`` reading (X 741.9 km, Y 1913.3 km) lies just
# south of the model extent.

# %%
# Table checks before building anything
# -------------------------------------
# The rest are checks on the tables themselves. They do not need GemPy, so you can run them
# the moment you have the files. ``check_tables`` collects the checks of this page. For each
# check it prints either what is wrong or that the table passes.
#
# - **Names.** Every formation name in the files must appear in the mapping, and every mapped
#   name must have data. ``map_stack_to_surfaces`` prints ``Could not find element ...`` for a
#   mapped name without data. A misspelt name has two outcomes. In the surface-points file it
#   stays as an element in a leftover import group (``default_formation``) at the bottom of
#   the stack. A name that appears only in the orientations file makes
#   ``gp.create_geomodel`` raise ``KeyError``.
# - **Duplicates.** Points at the same place make the interpolation matrix singular without
#   the nugget. With GemPy's small default nugget on every surface point the model still
#   computes, but the system is badly conditioned. Near-duplicates (here: closer than 1 m) make it nearly
#   singular; see :doc:`/numerical_robustness`.
# - **Extent.** Points outside the extent are not an error, but they do not constrain the
#   model where it is evaluated and often point to a wrong coordinate system.
# - **Counts.** Every group needs at least one orientation. A unit needs at least two surface
#   points (a rule of this page, not a GemPy
#   requirement, that catches units with a single stray point).
# - **Ranges.** Azimuth 0 to 360, dip 0 to 90, polarity either +1 or -1.

# %%
def report(ok, text):
    """Print one line of the report and return the number of problems (0 or 1)."""
    print(("pass  " if ok else "FAIL  ") + text)
    return 0 if ok else 1


def check_names(orient_df, point_df, mapping):
    mapped = {n for v in mapping.values() for n in ([v] if isinstance(v, str) else v)}
    in_files = set(orient_df["formation"]) | set(point_df["formation"])
    unknown = sorted(in_files - mapped)
    unused = sorted(mapped - in_files)
    return (report(not unknown, f"names in the files but not in the mapping: {unknown}")
            + report(not unused, f"mapped names without data: {unused}"))


# %%
# Exact and near duplicates are counted separately. A k-d tree finds the pairs of
# surface points that are closer than ``near`` metres.

# %%
def check_duplicates(orient_df, point_df, near):
    xyz = point_df[["X", "Y", "Z"]]
    dup = point_df.duplicated(subset=["X", "Y", "Z"], keep="first")
    near_pairs = [(i, j) for i, j in cKDTree(xyz.values).query_pairs(near)
                  if not (xyz.iloc[i] == xyz.iloc[j]).all()]
    dup_o = orient_df.duplicated(subset=["X", "Y", "Z"], keep="first")
    return (
        report(not dup.any(), f"exact duplicate surface points: {int(dup.sum())}")
        + report(not near_pairs, f"near-duplicate surface points "
                 f"(closer than {near} m): {len(near_pairs)}")
        + report(not dup_o.any(), f"exact duplicate orientations: {int(dup_o.sum())}"))


# %%
# The extent check looks at both tables.

# %%
def check_extent(orient_df, point_df, extent):
    problems = 0
    x0, x1, y0, y1, z0, z1 = extent
    for label, df in (("surface points", point_df), ("orientations", orient_df)):
        outside = ~(df["X"].between(x0, x1) & df["Y"].between(y0, y1)
                    & df["Z"].between(z0, z1))
        problems += report(not outside.any(),
                           f"{label} outside the extent: {int(outside.sum())}")
    return problems


# %%
# The counts are checked for every group of the mapping and every element.

# %%
def check_counts(orient_df, point_df, mapping):
    problems = 0
    for group, value in mapping.items():
        members = [value] if isinstance(value, str) else list(value)
        n_o = int(orient_df["formation"].isin(members).sum())
        problems += report(n_o >= 1, f"group {group}: {n_o} orientation(s)")
    counts = point_df["formation"].value_counts()
    few = counts[counts < 2]
    return problems + report(
        few.empty, f"elements with fewer than 2 surface points: {dict(few)}")


# %%
# Last come the ranges of the angles. ``check_tables`` then runs all the checks and
# returns the number that failed.

# %%
def check_ranges(orient_df):
    bad_dip = orient_df[~orient_df["dip"].between(0, 90)]
    return (
        report(orient_df["azimuth"].between(0, 360).all(), "azimuth within 0-360")
        + report(bad_dip.empty, f"dip within 0-90 (outside: {len(bad_dip)})")
        + report(orient_df["polarity"].isin([-1, 1]).all(), "polarity is +1 or -1"))


def check_tables(orient_df, point_df, mapping, extent, near=1.0):
    return (check_names(orient_df, point_df, mapping)
            + check_duplicates(orient_df, point_df, near)
            + check_extent(orient_df, point_df, extent)
            + check_counts(orient_df, point_df, mapping)
            + check_ranges(orient_df))


# %%
n_problems = check_tables(csv_orient, csv_points, mapping, extent)
print("\nchecks failed:", n_problems)

# %%
# The Ales tables have few problems and none of the typical typing errors: they pass the name,
# near-duplicate, count, azimuth and polarity checks. They fail four others (three kinds of
# finding, because the extent check counts twice, for points and for orientations). These are
# real findings in a file that has been used for published examples, and none of them stops a
# model from computing:
#
# - **Duplicates.** One surface point of ``fault_right`` is listed three times (two extra
#   copies). Identical points add nothing and make the system badly conditioned, so
#   remove the copies.
# - **Extent.** Three surface points and seven orientations lie south of the extent used on
#   the topography page, by up to about 1 km (``Y`` below 1913400 m). They do not constrain the
#   model inside the extent in the same way as points within it. The remedy is either to
#   widen the extent or to drop the points, and the choice depends on the question.
# - **Dip range.** The ``CARBO`` reading with dip 102 degrees. GemPy handles it correctly (see
#   the round trip above), but a dip above 90 in your own table is worth a look: it can be a real
#   overturned reading, a typing error, or a convention that records overturned beds with dips of 90 to
#   180 degrees.
#
# What a failure looks like
# -------------------------
# Real tables rarely pass on the first try. To show what the
# checks report, the next (hidden) cell writes a copy of the two files into a temporary
# folder with three errors **injected on purpose**: one formation name misspelt (``TRIAS`` in
# three orientations is written ``TRAIS``), one surface point repeated, and the azimuth of one
# ``CARBO`` reading written as a strike (dip direction minus 90 degrees). The original files
# are not touched. These copies would already fail at ``gp.create_geomodel`` (the name that
# appears only in the orientations file raises ``KeyError``), which is why the checks of this
# page run on pandas tables.

# %%

# sphinx_gallery_start_ignore
tmp_dir = tempfile.mkdtemp(prefix="gempy_check_data_")
bad_o = csv_orient.copy()
bad_o.loc[bad_o.index[bad_o["formation"] == "TRIAS"][:3], "formation"] = "TRAIS"
# pick the unflagged CARBO reading for which the strike mistake moves the pole the most
carbo_idx = csv_orient.index[(csv_orient["formation"] == "CARBO")
                             & ~csv_orient.index.isin(find_outliers(
                                 csv_orient, unit_names).index)]
carbo_mean = mean_pole(pole_vectors(csv_orient.loc[csv_orient["formation"] == "CARBO"]))
trial = csv_orient.loc[carbo_idx].assign(azimuth=lambda d: (d["azimuth"] - 90) % 360)
carbo_row = carbo_idx[np.argmax(angle_between(pole_vectors(trial), carbo_mean))]
bad_o.loc[carbo_row, "azimuth"] = (bad_o.loc[carbo_row, "azimuth"] - 90) % 360
bad_p = pd.concat([csv_points, csv_points.iloc[[40]]], ignore_index=True)
bad_o.to_csv(os.path.join(tmp_dir, "orientations_with_errors.csv"), index=False)
bad_p.to_csv(os.path.join(tmp_dir, "points_with_errors.csv"), index=False)
# sphinx_gallery_end_ignore

# %%
# The visible code reads the copy and runs the same checks.

# %%
copy_o = pd.read_csv(os.path.join(tmp_dir, "orientations_with_errors.csv"))
copy_p = pd.read_csv(os.path.join(tmp_dir, "points_with_errors.csv"))
n_problems = check_tables(copy_o, copy_p, mapping, extent)
print("\nchecks failed:", n_problems)

# %%
# Two of the three injected errors are caught by the table checks: the misspelt name is
# reported as a name that is not in the mapping (and the ``Trias_Series`` group has three
# orientations fewer), and the repeated point raises the number of exact duplicates from 2 to 3.
# The other findings are the ones of the original tables. The wrong azimuth passes every
# table check, because the number is a valid azimuth. Only the outlier check can find it.

# %%
copy_outliers = find_outliers(copy_o, unit_names)
is_new = ~copy_outliers[["X", "Y", "Z"]].apply(tuple, axis=1).isin(
    outliers[["X", "Y", "Z"]].apply(tuple, axis=1))
print(f"outliers in the copy: {len(copy_outliers)} (the original has {len(outliers)})",
      "outliers that are not in the original list:", sep="\n")
copy_outliers[is_new].round(1)

# %%
# The total is not 22 plus one. The renamed ``TRAIS`` readings were not outliers, and the
# three ``TRIAS`` outliers stay in the list. Two ``CARBO`` readings (30.4 and 30.2 degrees)
# drop out, because the changed azimuth shifts the mean pole of ``CARBO`` and they fall slightly
# below 30 degrees. The table shows the readings that are new in the list. It holds the
# reading whose azimuth was changed. Before the change it was 29 degrees from the mean pole of
# ``CARBO``, close to the threshold; with the strike written as azimuth it is 46 degrees
# away. A mistake of this kind is not always large: on a
# gentle dip the pole moves little, so the outlier check complements the table checks and does
# not replace them.
#
# The extra columns
# -----------------
# The file has three columns that GemPy ignores: ``beta``, ``kappa`` and ``n_points``. By
# their values, ``kappa`` and ``n_points`` look like the concentration (Fisher's kappa) and the
# number of raw measurements of orientations that were clustered into one mean orientation.
# Many ``kappa`` values look like placeholders, not concentrations: of the 189 unit readings,
# 116 have ``kappa`` exactly 666 or 9999, and every row with ``n_points`` of 1 has 9999.
# Limit the Fisher reading to the other rows. The
# history of the file is not documented, so treat that as a reading of the numbers, not as
# a fact. If your own table has such columns, they are a better quality measure than the
# outlier angle: a reading with ``n_points`` of 1 deserves less trust than one that averages
# twenty. GemPy has no per-orientation weight except ``nugget``, a column of the orientations
# table (see :doc:`/numerical_robustness`); a large nugget lets the interpolation deviate from
# that reading.
#
# A checklist
# -----------
# Before you compute a model from your own tables:
#
# 1. Names in the files match the names in the mapping, in both directions.
# 2. No exact duplicates, and no near-duplicates that are closer than your data accuracy.
# 3. All points are inside the extent, in the same coordinate system.
# 4. Every group has at least one orientation, every unit at least two surface points.
# 5. Azimuth, dip and polarity are in range; know what a dip above 90 means in your file.
# 6. One stereonet per unit and per fault. Poles of one unit form one cluster.
# 7. Units that share a group have mean poles that agree; units that do not agree go into
#    different groups.
# 8. Readings more than about 30 degrees from the unit mean are read once more against the
#    field notes or the map.
# 9. Readings far from every contact of their unit are in the right unit.
#
# These are checks on the input. When a model fails to compute or looks wrong, GemPy runs its own
# checks and can raise a ``ModelValidationError``; see
# :ref:`sphx_glr_tutorials_first_steps_l12_when_the_model_looks_wrong.py`. To turn compass
# notebooks into tables like these, see
# :ref:`sphx_glr_how_to_data_d04_compass_readings.py`; for the points
# and orientations themselves, see
# :ref:`sphx_glr_tutorials_first_steps_b02_points_and_orientations.py`.

# %%
# Built with
# ----------
# The package versions this page was generated with.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "mplstereonet", "pandas", "scipy", "matplotlib")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
