"""
Plan a Well: Predicted Log and Depth to the Target
==================================================

Query a planned deviated well for the units it will meet, and for the MD, TVD and elevation where it enters the target

Before a well is drilled, the geologist wants to know what it will meet, and where.
This page plans a build-and-hold well to the top of the Vedder sand in the Kim basin
model. It computes the well path with minimum curvature, asks the model for the unit
at every 2 m of measured depth (MD), and reports the depths of each contact along the
hole. The same query is made for a vertical well from the same pad. The page ends
with how far the prediction can be trusted. It assumes you have read
:ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 15 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas pooch scipy

   **Beyond core GemPy:** ``pooch`` (downloads the data), ``pandas`` (tables),
   ``scipy`` (interpolation and nearest-well search), ``matplotlib`` (figures) and
   ``gempy_viewer`` (the section plot)
"""

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pooch
from matplotlib.patches import Patch
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import warnings

# Skip repeated warnings.
warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore

# %%
# The data and the model
# ----------------------
# The data are real vertical-well tops from the test data of the ``subsurface``
# package: 721 logged intervals in 69 wells. The file does not say where it comes
# from or which coordinate reference system the x and y columns use, so this page
# treats them as projected metres without claiming a CRS. ``altitude`` is the ground
# elevation of each well, ``top`` and ``base`` are depths below ground.
#
# The model is built exactly as on :ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`,
# which explains each step, including why the kernel range is 10.0. Here it is
# compact: drop intervals with no formation, drop the two wells whose logged order
# contradicts all the others, and convert the top of each formation to an elevation.
# Each unit is bounded below by the top of the next formation, so surface points
# are the tops of *olcese*, *vedder*, *cretaceous* and *basement*. Rows without a
# formation mark the total depth of each well; they are dropped, because the bottom
# of a hole is not a contact.

# %%
URL = ("https://raw.githubusercontent.com/softwareunderground/subsurface/"
       "main/tests/data/borehole/kim_ready.csv")
HASH = "a91445cb960526398e25d8c1d2ab3b3a32f7d35feaf33e18887629b242256ab6"
csv_path = pooch.retrieve(url=URL, known_hash=HASH)

raw = pd.read_csv(csv_path)
logged = raw[raw["formation"].notna()]

FORM = ["olcese", "vedder", "cretaceous", "basement"]
ELEMS = ["upper_fill", "olcese_freeman_jewett", "vedder", "cretaceous"]
BAD = ["Bishop_FeeXXX", "USLXXX"]  # ground surface logged 1.7-1.8 km below the collar
print("Wells dropped because their logged order contradicts the others:", BAD)

# %%
# The result is one row per well, with its position and the elevation of each top.
# A well does not reach every unit, so the number of contacts differs per surface.

# %%
tops = logged[logged["formation"].isin(FORM)].pivot_table(
    index="name", columns="formation", values="top")[FORM]
tops = tops.join(logged.groupby("name")[["x", "y", "altitude"]].first()).drop(index=BAD)
wells = pd.concat(
    [tops[["x", "y", "altitude"]],
     pd.DataFrame({f: tops["altitude"] - tops[f] for f in FORM})],
    axis=1)
print(f"{len(wells)} wells; contacts per surface:", wells[FORM].notna().sum().to_dict())

# %%
EXTENT = [274000, 325000, 3913000, 3963000, -4500, 400]


def surface_points(wells_df):
    """The picked tops as a surface points table, plus their coordinates and names."""
    xs, ys, zs, names = [], [], [], []
    for elem, form in zip(ELEMS, FORM):
        has = wells_df[form].notna()
        xs += list(wells_df["x"][has]); ys += list(wells_df["y"][has])
        zs += list(wells_df[form][has]); names += [elem] * int(has.sum())
    xs, ys, zs, names = map(np.array, (xs, ys, zs, names))
    points = gp.data.SurfacePointsTable.from_arrays(
        x=xs, y=ys, z=zs, names=names,
        name_id_map={e: i + 1 for i, e in enumerate(ELEMS)})
    return points, np.column_stack([xs, ys, zs]), names


# %%
# Each surface also needs an orientation. The logs have none, so a plane is fitted
# to the picks of each surface and placed at their centre.

# %%
def plane_fit(xyz):
    """Least-squares plane z = a x + b y + c: its centre and upward unit normal."""
    design = np.column_stack([xyz[:, 0], xyz[:, 1], np.ones(len(xyz))])
    (a, b, _), *_ = np.linalg.lstsq(design, xyz[:, 2], rcond=None)
    normal = np.array([-a, -b, 1.0])
    return xyz.mean(axis=0), normal / np.linalg.norm(normal)


def plane_orientations(xyz, names, name_id_map):
    """One orientation per element from its fitted plane, and the plane normals."""
    centres, normals = zip(*[plane_fit(xyz[names == e]) for e in ELEMS])
    centres, normals = np.array(centres), np.array(normals)
    orientations = gp.data.OrientationsTable.from_arrays(
        x=centres[:, 0], y=centres[:, 1], z=centres[:, 2],
        G_x=normals[:, 0], G_y=normals[:, 1], G_z=normals[:, 2],
        names=ELEMS, name_id_map=name_id_map)
    return orientations, normals


# %%
# The two tables make the model. Meshes are switched off, because the page only
# queries unit ids and the scalar field.

# %%
def build_model(wells_df, project_name="kim"):
    points, xyz, names = surface_points(wells_df)
    orientations, normals = plane_orientations(xyz, names, points.name_id_map)
    frame = gp.data.StructuralFrame.from_data_tables(points, orientations)
    model = gp.create_geomodel(project_name=project_name, extent=EXTENT,
                               resolution=[50, 50, 40],
                               refinement=1, structural_frame=frame)
    # a float; see the cross-validation page
    model.interpolation_options.kernel_options.range = 10.0
    model.interpolation_options.evaluation_options.evaluation_chunk_size = 5_000_000
    model.interpolation_options.evaluation_options.mesh_extraction = False
    return model, normals


geo_model, normals = build_model(wells)
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64")

# %%
# The well plan
# -------------
# The pad is a point inside the data hull that is at least 2.5 km from the nearest
# well, chosen to be the one closest to the centroid of the wells. That leaves a
# real prediction to make: the nearest well is about 6 km away. The ground elevation
# at the pad is interpolated linearly from the collar altitudes, since this page has
# no DEM, and the kelly bushing (KB), the depth reference of MD and TVD, is set equal
# to it (a real KB is a few metres above the ground).
#
# The well goes vertical to a kick-off point (KOP) at 600 m MD, builds at 3 degrees
# per 30 m to 35 degrees of inclination, then holds that inclination at a fixed
# azimuth to a total depth of 4000 m MD. Inclination is measured from vertical
# downward, as is usual in drilling. The azimuth points down dip of the fitted plane
# through the top of the Vedder, so the well heads for the deeper basin. All numbers
# are design choices of this example.

# %%
PAD = np.array([302800.0, 3933784.0])
ground = float(griddata(wells[["x", "y"]].to_numpy(), wells["altitude"].to_numpy(),
                        PAD[None, :],
                        method="linear")[0])
KB = ground
nearest_well = np.min(np.hypot(wells["x"] - PAD[0], wells["y"] - PAD[1]))

# down-dip horizontal direction of the top-Vedder plane (x east, y north)
dip_dir = normals[1][:2]
azimuth = np.arctan2(dip_dir[0], dip_dir[1])  # radians clockwise from north
dip = np.degrees(np.arccos(normals[1][2]))
print(f"Ground and KB at the pad: {ground:.0f} m; "
      f"nearest well: {nearest_well / 1000:.2f} km",
      f"Top Vedder plane dips {dip:.2f} degrees toward azimuth "
      f"{np.degrees(azimuth) % 360:.0f}", sep="\n")

# %%
# Collected in one place, the design of the well is:

# %%
plan = pd.DataFrame({
    "parameter": ["KOP (m MD)", "build rate (deg / 30 m)", "hold inclination (deg)",
                                   "azimuth (deg from north)", "TD (m MD)"],
                     "value": [600, 3, 35, round(np.degrees(azimuth) % 360), 4000]})
plan

# %%
# Minimum curvature
# -----------------
# The planned path is defined at stations every 30 m of MD by inclination and
# azimuth. The minimum-curvature method joins two stations by a circular arc. With
# the dogleg angle beta between them, the ratio factor is
# ``RF = 2 / beta * tan(beta / 2)`` (1 where beta is close to zero), and the
# increments in north, east and TVD are the average of the two direction vectors
# times RF times the course length. This is a planned path, not a survey. For drilled
# holes with surveys, use the ``subsurface`` reader on
# :ref:`sphx_glr_how_to_data_i09_deviated_drillholes.py`, and mind its
# inclination convention. Elevation is ``KB - TVD``.

# %%
def minimum_curvature(md, inc, azi):
    """North, east and TVD (m) from stations.

    ``inc`` from vertical, ``azi`` from north, both in radians.
    """
    i1, i2, a1, a2 = inc[:-1], inc[1:], azi[:-1], azi[1:]
    beta = np.arccos(np.clip(
        np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1 - np.cos(a2 - a1)), -1, 1))
    safe = np.where(beta < 1e-9, 1.0, beta)
    rf = np.where(beta < 1e-9, 1.0, 2 / safe * np.tan(safe / 2))
    half = 0.5 * np.diff(md) * rf
    d_n = half * (np.sin(i1) * np.cos(a1) + np.sin(i2) * np.cos(a2))
    d_e = half * (np.sin(i1) * np.sin(a1) + np.sin(i2) * np.sin(a2))
    d_v = half * (np.cos(i1) + np.cos(i2))
    return [np.concatenate([[0.0], np.cumsum(d)]) for d in (d_n, d_e, d_v)]


# %%
# The stations follow the plan above. The computed path is then resampled every
# 2 m of MD, and a vertical well from the same pad is sampled at the same depths.

# %%
KOP, TD, HOLD = 600.0, 4000.0, np.radians(35.0)
md_st = np.arange(0.0, TD + 1e-9, 30.0)
# 3 degrees per 30 m
inc_st = np.clip((md_st - KOP) / 30.0 * np.radians(3.0), 0.0, HOLD)
azi_st = np.full_like(md_st, azimuth)
north, east, tvd = minimum_curvature(md_st, inc_st, azi_st)

# Resample every 2 m of MD
md = np.arange(0.0, TD + 1e-9, 2.0)
n_, e_, tvd_ = (np.interp(md, md_st, v) for v in (north, east, tvd))
planned = np.column_stack([PAD[0] + e_, PAD[1] + n_, KB - tvd_])
vertical = np.column_stack([np.full_like(md, PAD[0]), np.full_like(md, PAD[1]),
                            KB - md])
depart = np.hypot(e_, n_)
md_eob = md_st[np.argmax(inc_st >= HOLD)]  # end of build
# Stations are 30 m apart, so the build ends at the first station at 35 degrees: the
# last build course goes from 33 to 35 degrees, which ends it at 960 m rather than
# 950 m.
print(f"End of build at {md_eob:.0f} m MD; at TD: TVD {tvd_[-1]:.0f} m, "
      f"horizontal departure {depart[-1]:.0f} m")
assert planned[:, 2].min() > EXTENT[4] and vertical[:, 2].min() > EXTENT[4]

# %%
# One query for both wells
# ------------------------
# A custom grid holds the points to evaluate, one named segment per well. Setting it
# with ``gp.set_custom_grid`` *adds* it to the active grids, so the dense regular grid
# stays active and one ``gp.compute_model`` fills everything, without switching
# the dense grid off. A section grid along the well azimuth is added first, for the figure
# below. Querying only the custom grid with ``gp.compute_model_at`` would also work,
# but it switches the other grids off; see :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.
# The section runs from 300 m behind the pad to 3.5 km beyond it along the well
# azimuth, so its horizontal coordinate is the horizontal departure from the pad plus 300 m.

# %%
# The section starts 300 m behind the pad so that the vertical well is not drawn on
# the left edge of the figure.
BACK = 300.0
direction = np.array([np.sin(azimuth), np.cos(azimuth)])
start = PAD - BACK * direction
far = PAD + 3500.0 * direction
gp.set_section_grid(geo_model.grid,
                    {"well_plan": (tuple(start), tuple(far), [200, 150])})
gp.set_custom_grid(geo_model.grid, {"planned": planned, "vertical": vertical})

# %%
gp.compute_model(geo_model, engine_config=engine_config)

# Unit ids are returned as floats
by_well = geo_model.grid.custom_grid.split(geo_model.solutions.raw_arrays.custom)
unit_id = {k: np.rint(v).astype(int) for k, v in by_well.items()}

# %%
# The ids 1 to 4 are the elements in the order of the name-id map; the rock below the
# lowest surface gets the next id (5), the basement. An element names the rock *above*
# the surface it describes, so ``vedder`` is the unit that starts at the top of the
# Vedder sand.

# %%
UNIT = {i + 1: name for i, name in enumerate(ELEMS)}
UNIT[len(ELEMS) + 1] = "basement"
print(UNIT, "| ids met:", {k: np.unique(v).tolist() for k, v in unit_id.items()})

# %%
# The predicted log
# -----------------
# The unit at every 2 m of MD is grouped into runs. For each run the table gives the
# top MD, top TVD, top elevation and the length along the hole. The resolution of the
# contact depths is the 2 m sampling.

# %%
def log_table(ids, md_arr, tvd_arr, z_arr):
    change = np.r_[True, np.diff(ids) != 0]
    start = np.flatnonzero(change)
    end = np.r_[start[1:], len(ids)]
    return pd.DataFrame({
        "unit": [UNIT[i] for i in ids[start]],
        "top MD (m)": md_arr[start],
        "top TVD (m)": tvd_arr[start],
        "top elevation (m)": z_arr[start],
        "along-hole length (m)": md_arr[np.minimum(end, len(md_arr) - 1)]
        - md_arr[start],
    })


# %%
# The same function reads both wells, so the two logs can be compared row by row.

# %%
log_planned = log_table(unit_id["planned"], md, tvd_, planned[:, 2])
log_vertical = log_table(unit_id["vertical"], md, md, vertical[:, 2])
print("Planned deviated well",
      log_planned.round(0).to_string(index=False),
      "\nVertical well from the same pad",
      log_vertical.round(0).to_string(index=False), sep="\n")

# %%
# The target is the top of the Vedder sand, the first sample of the unit
# ``vedder``. The difference in MD to reach it is the price of drilling it at an angle; part of it (about 124 m) is extra TVD, because the entry is about 1 km down dip on a plane that dips about 6 degrees.

# %%
TARGET = "vedder"
row_p = log_planned[log_planned["unit"] == TARGET].iloc[0]
row_v = log_vertical[log_vertical["unit"] == TARGET].iloc[0]
entry = planned[int(round(row_p["top MD (m)"] / 2))]
departure = depart[int(row_p["top MD (m)"] / 2)]
print(f"Target entry, planned well:  MD {row_p['top MD (m)']:.0f} m, "
      f"TVD {row_p['top TVD (m)']:.0f} m, "
      f"elevation {row_p['top elevation (m)']:.0f} m, departure {departure:.0f} m",
      f"Target entry, vertical well: MD {row_v['top MD (m)']:.0f} m, "
      f"TVD {row_v['top TVD (m)']:.0f} m, "
      f"elevation {row_v['top elevation (m)']:.0f} m",
      f"Extra MD to reach the target at an angle: "
      f"{row_p['top MD (m)'] - row_v['top MD (m)']:.0f} m (resolution 2 m)", sep="\n")

# %%
# Figure 1: the section along the well
# ------------------------------------
# The section is drawn at true scale (no vertical exaggeration) and cut off below
# -3800 m. The pad is at the left; the units dip gently to the right, away from the
# pad, which is the down-dip direction that the well takes. The path is drawn from the
# horizontal departure and the elevation, because the horizontal position on a section
# is the distance from its start; the tick labels give the x, y coordinates of that
# position. KOP, end of build and target entry are marked on the path.

# %%
p = gpv.plot_2d(geo_model, section_names=["well_plan"], show_data=False, show=False)
ax = p.axes[0]
xs = depart + BACK  # the section starts BACK metres behind the pad
ax.plot(xs, planned[:, 2], "k-", lw=2, label="planned well")
ax.plot([BACK, BACK], [KB, vertical[-1, 2]], "k--", lw=1.5, label="vertical well")
i_kop, i_eob, i_t = int(KOP / 2), int(md_eob / 2), int(row_p["top MD (m)"] / 2)
for i, label in [(i_kop, "KOP"), (i_eob, "end of build"), (i_t, "target entry")]:
    ax.plot(xs[i], planned[i, 2], "wo", mec="k", ms=8, zorder=5)
    ax.annotate(label, (xs[i], planned[i, 2]), xytext=(10, 6),
                textcoords="offset points",
                bbox=dict(boxstyle="round", fc="white", alpha=0.85), zorder=6)
# sphinx_gallery_start_ignore
# plot_2d draws a legend only with show_data=True, so the units get their own patches
unit_names = [e.name for e in geo_model.structural_frame.structural_elements]
unit_colors = [e.color for e in geo_model.structural_frame.structural_elements]
handles, labels = ax.get_legend_handles_labels()
handles += [Patch(fc=c, ec="k", label=n) for n, c in zip(unit_names, unit_colors)]
leg = ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.95)
leg.set_zorder(10)
# sphinx_gallery_end_ignore
ax.set_ylim(-3800, 300)
ax.set_title("Section along the well azimuth")
plt.show()

# %%
# Figure 2: plan view
# -------------------
# The top of the target as filled elevation contours comes from the dense grid. The
# function below is copied from
# :ref:`sphx_glr_how_to_outputs_b02_structure_contour_maps.py`, where it
# is explained: in every x-y column it finds the first sign change of
# ``field - level`` and interpolates linearly between the two cell centres, so
# elevations are interpolated linearly between cell centres. The scalar field is
# the one of the single group, limited to the dense grid. The level of the top of the
# Vedder is the field value at the points of element ``olcese_freeman_jewett``,
# whose bottoms are the tops of the Vedder.

# %%
def surface_elevation(field, z, level):
    """Elevation of ``field == level`` in every (x, y) column; NaN if none."""
    d = field - level
    # sign change between cell k and k+1
    crossing = d[..., :-1] * d[..., 1:] <= 0
    k = np.where(crossing.any(axis=-1), crossing.argmax(axis=-1), 0)
    i, j = np.indices(k.shape)
    d0, d1 = d[i, j, k], d[i, j, k + 1]
    denom = np.where(d0 == d1, 1.0, d0 - d1)
    elevation = z[k] + (z[k + 1] - z[k]) * d0 / denom
    return np.where(crossing.any(axis=-1), elevation, np.nan)


# %%
# The field and the cell centres are reshaped to the grid. The function assumes that
# the field grows upwards, so the share of cell pairs where it does is printed as a
# check.

# %%
dense = geo_model.grid.dense_grid
nx, ny, nz = geo_model.grid.regular_grid.resolution
field = np.asarray(geo_model.solutions.raw_arrays.scalar_field_matrix[0]).reshape(
    nx, ny, nz)
grid_xyz = dense.values.reshape(nx, ny, nz, 3)
xc, yc, zc = grid_xyz[:, 0, 0, 0], grid_xyz[0, :, 0, 1], grid_xyz[0, 0, :, 2]
print("Share of cell pairs where the field increases upwards:",
      round(float(np.mean(np.diff(field, axis=2) > 0)), 2))
element_names = [e.name for e in geo_model.structural_frame.structural_elements]
level = np.asarray(geo_model.solutions.scalar_field_at_surface_points).ravel()[
    element_names.index("olcese_freeman_jewett")]
top_target = surface_elevation(field, zc, level)

# %%
# On the map, compare the path of the well with the control wells: the contours are
# constrained where the black dots are.

# %%
fig, ax = plt.subplots()
levels = np.arange(np.floor(np.nanmin(top_target) / 250) * 250,
                   np.nanmax(top_target) + 250, 250)
cs = ax.contourf(xc / 1e3, yc / 1e3, top_target.T, levels=levels, cmap="viridis")
fig.colorbar(cs, ax=ax, label="top of Vedder, elevation (m)")
ax.scatter(wells["x"] / 1e3, wells["y"] / 1e3, s=8, c="k", label="control wells")
ax.plot(PAD[0] / 1e3, PAD[1] / 1e3, "r*", ms=14, label="pad")
ax.plot(planned[:, 0] / 1e3, planned[:, 1] / 1e3, "r-", lw=2, label="well trace")
ax.plot(entry[0] / 1e3, entry[1] / 1e3, "wo", mec="k", label="target entry")
ax.set_aspect("equal"); ax.set_xlabel("X (km)"); ax.set_ylabel("Y (km)")
ax.legend(loc="upper left", frameon=True, framealpha=0.95)
ax.set_title("Top of Vedder from the dense grid")
plt.show()

# %%
# How far to trust the prediction
# -------------------------------
# The model is an interpolator of 259 contacts (66 of them tops of the Vedder) in an area of 2500 square kilometres,
# so its reliability depends on where it is queried. A first indication is the
# distance from the target entry to the nearest well that has a Vedder top.

# %%
vw = wells[wells["vedder"].notna()]
dist, idx = cKDTree(vw[["x", "y"]].to_numpy()).query(entry[:2])
print(f"Target entry is {dist / 1000:.1f} km from the nearest well "
      f"with a Vedder top ({vw.index[idx]}).")

# %%
# This page does not compute an uncertainty. The held-out error of the top Vedder at
# comparable distances from the nearest training well is measured on
# :ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`;
# read it before quoting a depth tolerance. The same page explains why the settings
# of this model (kernel range 10.0) matter more than the number of points. Faults are
# not in this model, so the position of a fault along the path is a separate question
# that :ref:`sphx_glr_how_to_questions_g07_fault_crossing_probability.py`
# treats. For the contour map of other surfaces, see
# :ref:`sphx_glr_how_to_outputs_b02_structure_contour_maps.py`.

# %%
# Limits
# ------
# * The path is planned, so surface location, KB and survey error are not modelled.
# * The ground surface is interpolated from collar altitudes: there is no DEM.
# * Contact depths have a 2 m resolution along the hole; the model's own error is
#   far larger (see the distance above).
# * The model has no faults and no unconformities, and each surface has one orientation,
#   the plane through its picks. Structure between the wells is not constrained.
# * The model only knows the units of the logged wells; it cannot predict another one.
#
# See also: :ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py` for
# turning well tables into surface points, and
# :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py` for reading the depth of a
# contact along a hole without a new solve.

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
