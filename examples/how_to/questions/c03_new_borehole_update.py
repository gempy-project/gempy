"""
A New Borehole Arrives
======================

Use the well as a blind test, add its contacts, recompute and map what changed

A new well is a free independent check of a borehole model (the well is drilled anyway),
and it is independent only once. This page first compares what the current model predicts at the
new well with what the well logged. Then it adds the well's contacts, recomputes, and
measures how the model moved: the change in elevation of one surface, the volume of rock
that changed unit, how far from the well the change reaches and whether the fit at the
other wells stayed intact. The numbers end up in a one-row update log that you can keep
for every future well. The page assumes you have seen
:ref:`sphx_glr_tutorials_first_steps_n14_editing_a_model.py` (editing a model) and
:ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`, which
builds the same model and explains its settings in detail.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 45 s on a CPU, faster on a GPU`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas pooch scipy

   **Beyond core GemPy:** ``pooch`` (downloads the well tops once and caches them),
   ``pandas`` (tables), ``scipy`` (hull, nearest-well distances and connected regions),
   ``matplotlib`` (figures), ``gempy_viewer`` (section plot)
"""

# %%
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pooch
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore",
                        message="GemPy model serialization is still in development")
# sphinx_gallery_end_ignore

# %%
# The data and the model
# ----------------------
# The wells are real vertical-well tops from the ``subsurface`` project's test data: a
# regional borehole data set with 69 wells and the depth of the top of each formation
# below ground. Its provenance is not documented, and the coordinates are projected
# metres whose coordinate reference system is not stated, so the page makes no claim
# about either. The page works with four surfaces: the top of the Olcese, Vedder and
# Cretaceous formations and the top of the basement.
#
# The next two cells build the same model as the cross-validation page, which explains
# the choices: two wells are dropped because their logged order contradicts all the
# others, a contact is the bottom of the unit above it (the last logged interval of a
# well is where drilling stopped, not a contact), each surface gets one orientation from
# a least-squares plane through its points, all four units sit in one erosional group,
# and the kernel range is 10.0 instead of the default 1.7, because the default
# oversmooths a basin 50 km across.

# %%
URL = ("https://raw.githubusercontent.com/softwareunderground/subsurface/main/"
       "tests/data/borehole/kim_ready.csv")
HASH = "a91445cb960526398e25d8c1d2ab3b3a32f7d35feaf33e18887629b242256ab6"
raw = pd.read_csv(pooch.retrieve(URL, known_hash=HASH))

# the top of each is a surface
FORMATIONS = ["olcese", "vedder", "cretaceous", "basement"]
ELEMENTS = ["upper_fill", "olcese_freeman_jewett", "vedder", "cretaceous"]
LABELS = ["top Olcese", "top Vedder", "top Cretaceous", "top basement"]
EXTENT = [274000, 325000, 3913000, 3963000, -4500, 400]

# %%
# The table has one row per logged formation top. We turn it into one row per well,
# with a column for each of the four contacts; a well without a contact keeps a gap.

# %%
raw = raw[raw["formation"].notna()]
# their logged order contradicts all other wells
inconsistent = ["Bishop_FeeXXX", "USLXXX"]
tops = raw[raw["formation"].isin(FORMATIONS)].pivot_table(
    index="name", columns="formation", values="top")[FORMATIONS]
tops = tops.join(raw.groupby("name")[["x", "y", "altitude"]].first()).drop(
    index=inconsistent)

# Elevation of each contact: ground elevation minus the depth of the formation top.
wells = pd.concat(
    [tops[["x", "y", "altitude"]],
     pd.DataFrame({f: tops["altitude"] - tops[f] for f in FORMATIONS})],
    axis=1)
print(f"{len(wells)} wells; contacts per surface:",
      wells[FORMATIONS].notna().sum().to_dict())

# %%
ID_MAP = {element: i + 1 for i, element in enumerate(ELEMENTS)}


def contact_points(well_table):
    """x, y, z and element name of every contact logged in ``well_table``."""
    xs, ys, zs, names = [], [], [], []
    for element, formation in zip(ELEMENTS, FORMATIONS):
        has = well_table[formation].notna()
        xs += list(well_table["x"][has])
        ys += list(well_table["y"][has])
        zs += list(well_table[formation][has])
        names += [element] * int(has.sum())
    return map(np.array, (xs, ys, zs, names))


# %%
# Orientations are not logged in these wells, so each surface gets one, placed at the
# centre of its points: the normal of the least-squares plane through them.

# %%
def plane_orientations(xs, ys, zs, names):
    """One orientation per surface, from the plane through its points."""
    centres, normals = [], []
    for element in ELEMENTS:
        pts = np.column_stack([xs, ys, zs])[names == element]
        c = pts.mean(axis=0)
        design = np.column_stack([pts[:, :2] - c[:2], np.ones(len(pts))])
        slope_x, slope_y, _ = np.linalg.lstsq(design, pts[:, 2] - c[2], rcond=None)[0]
        n = np.array([-slope_x, -slope_y, 1.0])
        centres.append(c)
        normals.append(n / np.linalg.norm(n))
    x, y, z = np.array(centres).T
    G_x, G_y, G_z = np.array(normals).T
    return gp.data.OrientationsTable.from_arrays(
        x=x, y=y, z=z, G_x=G_x, G_y=G_y, G_z=G_z, names=ELEMENTS, name_id_map=ID_MAP)


# %%
# The model is built from whichever wells it is given, so the same function serves the
# cross-validation folds, the model without the new well and any later update.

# %%
def build_model(well_table, kernel_range=10.0):
    """Build the model from the contacts of the wells in ``well_table``."""
    xs, ys, zs, names = contact_points(well_table)
    surface_points = gp.data.SurfacePointsTable.from_arrays(
        x=xs, y=ys, z=zs, names=names, name_id_map=ID_MAP)
    orientations = plane_orientations(xs, ys, zs, names)
    model = gp.create_geomodel(
        project_name="kim", extent=EXTENT, resolution=[50, 50, 40], refinement=1,
        structural_frame=gp.data.StructuralFrame.from_data_tables(
            surface_points, orientations))
    # a float, not an int
    model.interpolation_options.kernel_options.range = float(kernel_range)
    model.interpolation_options.evaluation_options.evaluation_chunk_size = 5_000_000
    model.interpolation_options.evaluation_options.mesh_extraction = False
    return model


# %%
# The page runs in about 45 s on a CPU. It is faster on a GPU, which is used when
# PyTorch finds one.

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

# %%
# A well as a column of rock
# --------------------------
# Predicting a well means asking the model for the unit at many depths along the hole.
# A custom grid does this: it holds any list of points, and ``set_custom_grid`` takes a
# dictionary of named runs of points, here one vertical line per well. The unit ids
# come back in the same order and ``custom_grid.split`` hands them back per name.
# ``contact_elevations`` reads a contact as the first sample, going down, whose unit id
# is deeper than the surface above it, and puts the contact halfway between that sample
# and the one before. The accuracy of a contact is therefore the sampling distance:
# 2 m for the well we care about and 5 m for the other wells, which only serve to check
# how much they moved.

# %%
def well_line(x, y, step):
    z = np.arange(EXTENT[5], EXTENT[4] - 1e-6, -step)
    return np.column_stack([np.full_like(z, x), np.full_like(z, y), z])


def contact_elevations(unit_ids, line):
    """Elevation of the four contacts along a well line (NaN if a surface is missed)."""
    ids = np.rint(unit_ids).astype(int)
    z = line[:, 2]
    out = []
    # unit id 1 is above the first surface, 5 is the basement
    for surface in range(1, 5):
        deeper = np.flatnonzero(ids > surface)
        out.append(np.nan if len(deeper) == 0 or deeper[0] == 0 else 0.5 * (
            z[deeper[0]] + z[deeper[0] - 1]))
    return np.array(out)


# %%
# Which well is "new"?
# --------------------
# Here every well is real and already in the table, so we hold one back and treat it as
# the new arrival. The choice is made in code with a rule that you can re-run on your
# own data. First, a 5-fold cross-validation (the method of the cross-validation page)
# gives every well a held-out misfit at the top of the Vedder, the elevation the model
# predicted minus the elevation logged. Then the new well is the one with the largest
# held-out misfit among the wells that have another well within 5 km and are not on
# the outer edge of the data (a vertex of the convex hull of all wells). A well at the
# edge would add a one-sided change that says little about a typical update. The
# second condition matters: the well with the largest held-out misfit overall is
# printed first and is dropped by it.

# %%
rng = np.random.default_rng(7)
folds = np.array_split(rng.permutation(wells.index.to_numpy()), 5)
held_out = {}
for fold in folds:
    train = wells.drop(index=fold)
    cv_model = build_model(train)
    lines = {n: well_line(wells.at[n, "x"], wells.at[n, "y"], 2.0) for n in fold}
    # reset: only the wells, no dense grid
    gp.set_custom_grid(cv_model.grid, lines, reset=True)
    gp.compute_model(cv_model, engine_config=engine_config)
    per_well = cv_model.grid.custom_grid.split(cv_model.solutions.raw_arrays.custom)
    for name in fold:
        held_out[name] = contact_elevations(per_well[name], lines[name]) - wells.loc[
            name, FORMATIONS].to_numpy(float)
# same order as the wells
held_out = pd.DataFrame(held_out, index=LABELS).T.reindex(wells.index)
print("5-fold held-out RMS (m):", np.sqrt((held_out ** 2).mean()).round(0).to_dict())

# %%
# Now the selection rule: distance to the nearest other well and position on the
# convex hull for every well, then the largest held-out misfit among those that pass.

# %%
xy = wells[["x", "y"]].to_numpy()
nearest_other = cKDTree(xy).query(xy, k=2)[0][:, 1]
on_hull = np.zeros(len(wells), dtype=bool)
on_hull[ConvexHull(xy).vertices] = True
candidates = held_out.assign(nearest_km=nearest_other / 1e3, on_hull=on_hull)
worst = candidates["top Vedder"].abs().idxmax()
print(f"largest held-out top-Vedder misfit overall: {worst} "
      f"({candidates.at[worst, 'top Vedder']:+.0f} m), "
      f"on the hull: {candidates.at[worst, 'on_hull']}")
candidates = candidates[(candidates["nearest_km"] < 5) & ~candidates["on_hull"]]
candidates = candidates.reindex(candidates["top Vedder"].abs().sort_values(
    ascending=False).index)
candidates.head(5)

# %%
new_well = candidates.index[0]
new = wells.loc[new_well]
print(
    f"New well: {new_well}",
    f"  location x={new['x']:.0f}, y={new['y']:.0f}, ground {new['altitude']:.0f} m",
    f"  nearest other well: {candidates.loc[new_well, 'nearest_km']:.2f} km",
    "  held-out top-Vedder misfit in the cross-validation: "
    f"{candidates.loc[new_well, 'top Vedder']:+.0f} m",
    f"  logged contact elevations (m): {new[FORMATIONS].round(0).to_dict()}",
    sep="\n")

# %%
# The model without the new well
# ------------------------------
# The current model is the one built from the other wells. The custom grid carries two
# kinds of named lines: the new well, and every other well. Setting it **without**
# ``reset=True`` keeps the dense grid active, so a single compute gives both the full
# 3D model and the wells. (``reset=True``, as in the cross-validation loop above,
# would switch the dense grid off.)

# %%
known = wells.drop(index=new_well)
geo_model = build_model(known)

new_line = well_line(new["x"], new["y"], 2.0)
other_lines = {n: well_line(r["x"], r["y"], 5.0) for n, r in known.iterrows()}
gp.set_custom_grid(geo_model.grid, {new_well: new_line, **other_lines})  # no reset

# %%
gp.compute_model(geo_model, engine_config=engine_config)

# %%
# Blind test
# ----------
# The model has not seen this well, so the table is a genuine prediction. The misfit is
# predicted minus logged: positive means the model put the contact too high.

# %%
def split_custom(model):
    return model.grid.custom_grid.split(model.solutions.raw_arrays.custom)


before = split_custom(geo_model)
predicted = contact_elevations(before[new_well], new_line)
blind = pd.DataFrame({
    "logged (m)": new[FORMATIONS].to_numpy(float),
    "predicted (m)": predicted,
    "misfit (m)": predicted - new[FORMATIONS].to_numpy(float),
}, index=LABELS).round(0)
blind

# %%
# Keep the old state
# ------------------
# Adding data changes the model in place, so copy what you want to compare first: the
# scalar field, the lithology block and the value of the scalar field on each surface.
# **Compare surfaces, never raw scalar values.** The scalar field is a different
# function after the update, and the value that marks a surface changes too, so a
# difference of two scalar fields has no geological meaning. Each surface is extracted
# with its own value (the "isovalue") from its own model.

# %%
old_field = geo_model.solutions.raw_arrays.scalar_field_matrix.copy()
old_lith = geo_model.solutions.raw_arrays.lith_block.copy()
old_levels = np.array(geo_model.solutions.scalar_field_at_surface_points).ravel().copy()
old_contacts = {n: contact_elevations(before[n], other_lines[n]) for n in known.index}
print("old isovalues (one per surface):", old_levels.round(5))

# %%
# Add the contacts and recompute
# ------------------------------
# ``gp.add_surface_points`` takes the new points by element name. One thing it does not
# do is refresh the model's *input transform*, the centring and scaling GemPy fits to the
# input data when the model is created. That is harmless here because the new
# well lies inside the range of the existing data, which the next cell checks. For a
# well beyond the old data, call ``geo_model.update_transform()`` after adding the
# points; doing so changes the results slightly even for the old data, so it is a
# decision to note in your update log.
#
# The orientations stay as they were: they come from the plane through the old
# contacts. Refitting them would change the model for a second reason and blur what the
# well did.

# %%
has = new[FORMATIONS].notna().to_numpy()
add_x = np.full(has.sum(), new["x"])
add_y = np.full(has.sum(), new["y"])
add_z = new[FORMATIONS].to_numpy(float)[has]
add_names = [e for e, h in zip(ELEMENTS, has) if h]

old_points = geo_model.surface_points_copy.xyz
inside = (
    (old_points.min(axis=0) <= np.array([add_x[0], add_y[0], add_z.min()])).all()
    and (old_points.max(axis=0) >= np.array([add_x[0], add_y[0], add_z.max()])).all()
)

gp.add_surface_points(geo_model, x=add_x, y=add_y, z=add_z, elements_names=add_names)
print(f"new contacts inside the range of the old data: {inside}",
      f"points added: {len(add_names)}, to {add_names}", sep="\n")

# %%
gp.compute_model(geo_model, engine_config=engine_config)
after = split_custom(geo_model)
new_levels = np.array(geo_model.solutions.scalar_field_at_surface_points).ravel()
print("new isovalues (one per surface):", new_levels.round(5))

# %%
# After the update the model has the well's data, so its contacts at the well should
# move towards the logged ones. They do, but only part of the way: the update closes
# between a quarter and a half of the gap. This model, with these settings, is a smooth fit that
# does not pass through its own contacts, as the misfit at the other wells further down also shows.
# This page does not look for the reason; the settings to examine first are the kernel
# range and the nugget (see :ref:`sphx_glr_tutorials_first_steps_m13_interpolation_settings.py`
# and :ref:`sphx_glr_tutorials_first_steps_l12_when_the_model_looks_wrong.py`). It is
# also why the update log below records the blind misfit: that is the number that
# measures the model, not the fit after the data are in.

# %%
fit_new = contact_elevations(after[new_well], new_line)
pd.DataFrame({
    "blind misfit (m)": predicted - new[FORMATIONS].to_numpy(float),
    "misfit after update (m)": fit_new - new[FORMATIONS].to_numpy(float),
}, index=LABELS).round(0)

# %%
# The blind top-Vedder misfit here, +88 m, is smaller than the held-out misfit that
# selected this well in the 5-fold cross-validation above, +212 m: the two numbers come
# from different models. The cross-validation model lacked other wells and had
# orientations fitted to fewer points, and with a kernel range of 10 the prediction at
# a well depends on distant wells as well as near ones.

# %%
# Top of the Vedder before and after
# ----------------------------------
# To map a surface we extract its elevation from the scalar field on the dense grid. In
# each vertical column of cells we find the first place where the field crosses the
# surface's isovalue, going down, and interpolate linearly between the two cell
# centres. This assumes the field falls monotonically with depth in every column (no
# overturned limbs, no faults), which the check below confirms for this model; with
# faults the method has to be applied to each fault block separately. The same idea
# appears on the page about
# :ref:`structure-contour maps <sphx_glr_how_to_outputs_b02_structure_contour_maps.py>`
# (copy the helper from either page). Each model uses its own
# isovalue. The vertical cell is 122.5 m, so the elevation between two cell centres
# comes from the interpolation, not from the grid.

# %%
dense = geo_model.grid.dense_grid
nx, ny, nz = dense.resolution
n_dense = nx * ny * nz
cell_xyz = dense.values.reshape(nx, ny, nz, 3)
z_centres = cell_xyz[0, 0, :, 2]
dx, dy, dz = dense.dx_dy_dz


def dense_field(scalar_field_matrix):
    """The scalar field of the (only) group as [ix, iy, iz], z fastest."""
    return scalar_field_matrix[0].reshape(nx, ny, nz)


# %%
# The helper itself works on whole arrays: all columns are scanned at once, and a
# column without a crossing gives a gap in the map.

# %%
def surface_elevation(field, z, level):
    """Elevation of the first crossing of ``level`` down each column (NaN if none)."""
    f = (field - level)[..., ::-1]  # top to bottom
    zz = z[::-1]
    # from above the surface to below it
    crossing = (f[..., :-1] > 0) & (f[..., 1:] <= 0)
    first = np.argmax(crossing, axis=2)
    ix, iy = np.indices(first.shape)
    f0, f1 = f[ix, iy, first], f[ix, iy, first + 1]
    elevation = zz[first] + f0 / (f0 - f1) * (zz[first + 1] - zz[first])
    return np.where(crossing.any(axis=2), elevation, np.nan)


# %%
# Before using the helper we check its assumption on both fields: no pair of
# neighbouring cells in a column may have a field that rises with height.

# %%
old_f = dense_field(old_field)
new_f = dense_field(geo_model.solutions.raw_arrays.scalar_field_matrix)
print("share of cell pairs where the field rises with height (old, new):",
      np.mean(np.diff(old_f, axis=2) > 0), np.mean(np.diff(new_f, axis=2) > 0))

# %%
# The field rises with height in every column of both models, so the method applies.
# The map is on the pixels of the dense grid: 1 020 m by 1 000 m, one value per column
# of cells.

# %%
VEDDER = 1  # index of the top-Vedder surface in the lists above
vedder_old = surface_elevation(old_f, z_centres, old_levels[VEDDER])
vedder_new = surface_elevation(new_f, z_centres, new_levels[VEDDER])
dz_map = vedder_new - vedder_old

px, py = cell_xyz[:, :, 0, 0], cell_xyz[:, :, 0, 1]
dist_km = np.hypot(px - new["x"], py - new["y"]) / 1e3
print(f"pixels with a surface in both models: {np.isfinite(dz_map).sum()} "
      f"of {dz_map.size}")

limit = np.nanmax(np.abs(dz_map))
# grey: no crossing in a model
cmap_dz = plt.get_cmap("RdBu_r").with_extremes(bad="0.8")

# %%
# Where and by how much the surface moved
# ---------------------------------------
# Figure 1 is the map of the change, after minus before, so positive (red) means the
# surface moved **up**. The colour scale is centred on zero and grey pixels have no
# top-Vedder crossing in one of the two models (at the north-eastern edge). Open circles are the other
# wells and the star is the new one.

# %%
fig, ax = plt.subplots()
mesh = ax.pcolormesh(px / 1e3, py / 1e3, dz_map, cmap=cmap_dz, vmin=-limit, vmax=limit,
                     shading="nearest")
ax.contour(px / 1e3, py / 1e3, np.abs(dz_map), levels=[5, 10], colors="k",
           linewidths=[0.6, 1.0])
ax.scatter(known["x"] / 1e3, known["y"] / 1e3, s=12, facecolors="none", edgecolors="k",
           linewidths=0.6, label="other wells")
ax.scatter(new["x"] / 1e3, new["y"] / 1e3, marker="*", s=240, c="gold", edgecolors="k",
           label=new_well)
ax.set(aspect="equal", xlabel="x (km)", ylabel="y (km)",
       title="Change in elevation of the top of the Vedder (after - before)")
fig.colorbar(mesh, ax=ax, label="dz (m); contours at |dz| = 5 m and 10 m")
ax.legend(loc="lower right")
plt.show()

# %%
# The map has two features. A depression of a few tens of metres around the new well
# is what the well caused: the model was too high there and the surface moved down. A larger rise in the south-western corner, far from any
# well, is a far-field side effect of the global interpolation: every data point
# influences the whole field, and a corner without data has nothing to hold it. Its size
# and even its sign depend on the kernel range (in a test with range 4 instead of 10 the
# corner moved by -41 m instead of +73 m, while the change near the well stayed at about
# 34 m), so a shorter range does not remove it. The numbers below separate the two by
# labelling the connected regions where ``|dz|`` is at least 5 m and taking the region
# that contains the well.

# %%
abs_dz = np.abs(dz_map)
regions, n_regions = ndimage.label(np.nan_to_num(abs_dz) >= 5)
well_pixel = np.unravel_index(np.argmin(dist_km), dist_km.shape)
local = regions == regions[well_pixel]
pixel_area_km2 = dx * dy / 1e6

imax = np.unravel_index(np.nanargmax(abs_dz), abs_dz.shape)
imax_local = np.unravel_index(np.nanargmax(np.where(local, abs_dz, 0)), abs_dz.shape)

# %%
# With the region around the well labelled, the largest change and the changed area can
# be reported for it and for the whole map.

# %%
area_10 = (abs_dz > 10).sum() * pixel_area_km2
area_10_local = ((abs_dz > 10) & local).sum() * pixel_area_km2
area_5_outside = ((abs_dz >= 5) & ~local).sum() * pixel_area_km2
print(
    f"largest |dz| on the map: {abs_dz[imax]:.1f} m "
    f"({'up' if dz_map[imax] > 0 else 'down'}) at "
    f"x={px[imax]:.0f}, y={py[imax]:.0f}, {dist_km[imax]:.1f} km from the well",
    f"largest |dz| in the region around the well: {abs_dz[imax_local]:.1f} m "
    f"({'up' if dz_map[imax_local] > 0 else 'down'}), "
    f"{dist_km[imax_local]:.1f} km away",
    f"area with |dz| > 10 m, whole map: {area_10:.0f} km2; "
    f"around the well: {area_10_local:.0f} km2",
    f"radius of the region around the well, |dz| >= 5 m: {dist_km[local].max():.1f} km "
    f"(area {local.sum() * pixel_area_km2:.0f} km2); outside it |dz| >= 5 m on "
    f"{area_5_outside:.0f} km2 in {n_regions - 1} other region(s)", sep="\n")

# %%
# Figure 2 plots ``|dz|`` against the distance to the new well, one point per map pixel.
# The points of the local region fall off with distance. The points far from the well
# that stay high are the south-western corner. The size of the second group depends on
# the kernel range, see
# :ref:`sphx_glr_tutorials_first_steps_m13_interpolation_settings.py`.

# %%
fig, ax = plt.subplots()
valid = np.isfinite(dz_map)
ax.scatter(dist_km[valid & ~local], abs_dz[valid & ~local], s=6, alpha=0.5,
           label="elsewhere")
ax.scatter(dist_km[local], abs_dz[local], s=10, label="region around the well")
ax.axhline(5, color="k", lw=0.8, ls=":")
ax.set_xlabel("distance from the new well (km)")
ax.set_ylabel("|dz| of the top of the Vedder (m)")
ax.legend()
ax.set_title("Size of the change against distance from the new well")
plt.show()

# %%
# Rock that changed unit
# ----------------------
# The lithology block gives the unit of every cell. A cell has changed unit where the
# old and the new block differ. (The block belongs to the dense grid only; the units on
# the custom-grid lines are in ``raw_arrays.custom``.) The volume is the number of cells times
# the cell volume. It is quantised by the cell: here a cell is 1 020 m by 1 000 m by
# 122.5 m, about 0.125 km3, so small changes are over- or undercounted by whole cells.

# %%
UNITS = ["upper_fill", "olcese_freeman_jewett", "vedder", "cretaceous", "basement"]
new_lith = geo_model.solutions.raw_arrays.lith_block
assert len(old_lith) == len(new_lith) == n_dense
old_units = np.rint(old_lith).astype(int)
new_units = np.rint(new_lith).astype(int)
changed = old_units != new_units
cell_km3 = dx * dy * dz / 1e9
changed_km3 = changed.sum() * cell_km3
print(f"cells that changed unit: {changed.sum()} of {n_dense} = {changed_km3:.1f} km3 "
      f"({100 * changed.mean():.1f} % of the model volume)")

# %%
# The same split as on the map, near the well and elsewhere, and then what turned
# into what.

# %%

# The map region around the well (``local``, from the map above) repeated down each
# column (the lith block is (nx, ny, nz) with z fastest, like ``dense_field``)
local_cells = np.repeat(local[:, :, None], nz, axis=2).ravel()
changed_near_km3 = (changed & local_cells).sum() * cell_km3
changed_elsewhere_km3 = (changed & ~local_cells).sum() * cell_km3
print(f"  in the columns of the region around the well: {changed_near_km3:.1f} km3; "
      f"elsewhere: {changed_elsewhere_km3:.1f} km3")

transfers = (
    pd.DataFrame({"was": np.array(UNITS)[old_units[changed] - 1],
                  "now": np.array(UNITS)[new_units[changed] - 1]})
    .value_counts().rename("cells").reset_index()
)
transfers["volume (km3)"] = (transfers["cells"] * cell_km3).round(2)
transfers

# %%
# Each row is one kind of change, from the unit the cell was to the unit it is. In a
# conformable stack of units a surface that moves down turns the cells between the old
# and the new position into the unit **above**, and a surface that moves up does the
# opposite. The rows where a surface moved up belong mostly to the far-field change in
# the south-western corner, and the rows where a surface moved down belong to the
# depression at the well; the two volumes printed above separate the change in the same way.
#
# Figure 3 is a west-east section through the new well on the cell row that contains it.
# The colours are the units of the updated model, the red cells are the cells that
# changed unit, and the vertical line is the well. The vertical scale is exaggerated.
# The red cells west of about x = 289 km on this row belong to the far-field corner
# change (they lie outside the 5 m contour of Figure 1); only those near the well, at
# about x = 295 to 305 km, are an effect of the well.

# %%
iy = int((new["y"] - EXTENT[2]) // dy)
# 5 entries, lith id k is element k-1
colours = [e.color for e in geo_model.structural_frame.structural_elements]
section_cmap = matplotlib.colors.ListedColormap(colours)
extent_xz = [EXTENT[0] / 1e3, EXTENT[1] / 1e3, EXTENT[4] / 1e3, EXTENT[5] / 1e3]
new_section = new_units.reshape(nx, ny, nz)[:, iy, :].T
changed_section = changed.reshape(nx, ny, nz)[:, iy, :].T

# %%
# The units are drawn semi-transparent, so that the changed cells and the well stand
# out on top of them.

# %%
fig, ax = plt.subplots()
ax.imshow(new_section, origin="lower", extent=extent_xz, aspect="auto",
          cmap=section_cmap, vmin=1, vmax=5, alpha=0.55)
ax.imshow(np.where(changed_section, 1.0, np.nan), origin="lower", extent=extent_xz,
          aspect="auto", cmap="Reds", vmin=0, vmax=1.4)
ax.plot([new["x"] / 1e3] * 2, [new["altitude"] / 1e3, new[FORMATIONS].min() / 1e3],
        "k-", lw=2)
ax.set_xlabel("x (km)")
ax.set_ylabel("elevation (km)")
ax.legend(handles=[Patch(color=c, alpha=0.55, label=u) for c, u in zip(
    colours, UNITS)] + [Patch(color="tab:red", label="changed unit")], loc="upper left",
    bbox_to_anchor=(1.01, 1))
ax.set_title(f"Section at y = {new['y'] / 1e3:.1f} km: red cells changed unit")
plt.show()

# %%
# The other wells
# ---------------
# Adding one well should not damage the fit at the others. The custom grid carried
# the contacts of every other well through both computes, so we can compare them
# directly. The table gives how far each surface moved at the other wells and the
# misfit against their logged contacts, before and after. Both use 5 m sampling, so
# differences of a few metres are at the resolution of the test. These wells are all in
# the model, so the misfit is an in-sample misfit. What matters here is that it does not
# change, not that it is large.

# %%
new_contacts = {n: contact_elevations(after[n], other_lines[n]) for n in known.index}
move = pd.DataFrame(new_contacts,
                    index=LABELS).T - pd.DataFrame(old_contacts, index=LABELS).T
logged = known[FORMATIONS].set_axis(LABELS, axis=1)
misfit_before = pd.DataFrame(old_contacts, index=LABELS).T - logged
misfit_after = pd.DataFrame(new_contacts, index=LABELS).T - logged


def rms(frame):
    return np.sqrt((frame ** 2).mean())


summary = pd.DataFrame({
    "max |move| (m)": move.abs().max(),
    "RMS move (m)": rms(move),
    "RMS misfit before (m)": rms(misfit_before),
    "RMS misfit after (m)": rms(misfit_after),
}).round(1)
summary

# %%
worst_well = move.abs().max(axis=1).idxmax()
nearest_move = move.abs().max(axis=1)
dist_worst_km = np.hypot(known.at[worst_well, "x"] - new["x"],
                         known.at[worst_well, "y"] - new["y"]) / 1e3
print(f"largest move at any other well: {nearest_move.max():.0f} m at {worst_well} "
      f"({dist_worst_km:.1f} km from the new well)",
      "median over the other wells of the largest move per well: "
      f"{nearest_move.median():.0f} m", sep="\n")

# %%
# The 20 m move is at Helbling1, 2.4 km from the new well and inside the region that the
# well changed. The wells outside that region did not move, and the misfit at the other
# wells stays about the same.

# %%
# The update log
# --------------
# Every update gets one row, so that a model's history can be read afterwards: the
# well, how many points it added, the blind misfit per surface (how wrong the model was
# before it knew the well), the largest move of the Vedder surface, and the volume of
# rock that changed unit. The file is a template: it is written into a temporary folder
# here and deleted at the end of the page, and the same function appends a row to your
# own log.

# %%
update_log = pd.DataFrame([{
    "well": new_well,
    "points_added": len(add_names),
    **{f"blind_misfit_{f}_m": v for f,
       v in zip(FORMATIONS, (predicted - new[FORMATIONS].to_numpy(float)).round(0))},
    "max_abs_dz_vedder_m": round(float(np.nanmax(abs_dz)), 1),
    "max_abs_dz_near_well_m": round(float(abs_dz[imax_local]), 1),
    "changed_volume_near_well_km3": round(float(changed_near_km3), 1),
    "changed_volume_elsewhere_km3": round(float(changed_elsewhere_km3), 1),
    "max_move_other_wells_m": round(float(nearest_move.max()), 0),
}])
update_log.T

# %%
work_dir = Path(tempfile.mkdtemp(prefix="gempy_update_log_"))
log_file = (work_dir / "update_log.csv").resolve()
# with an existing log, use mode="a", header=False
update_log.to_csv(log_file, index=False)
written = pd.read_csv(log_file).shape
log_file.unlink()
work_dir.rmdir()
print(f"{written} row(s) written to a temporary file",
      f"temporary folder removed: {not work_dir.exists()}", sep="\n")

# %%
# What to take away
# -----------------
# * The blind test comes first. Once the well is in the model, the comparison is
#   in-sample and says little about the model.
# * Compare surfaces, each with its own isovalue, not the scalar fields.
# * Report the change near the well and the change elsewhere separately: here the
#   well moved the top of the Vedder by up to 35 m nearby, while a corner without data
#   moved by up to 73 m, a far-field side effect whose size and sign depend on the
#   kernel range.
# * Volumes depend on the grid. Use the same grid for every update, or the log's
#   numbers are not comparable.
# * To judge the model as a whole rather than one update, use
#   :ref:`cross-validation <sphx_glr_how_to_questions_b02_cross_validation_boreholes.py>`;
#   to see how input uncertainty spreads, see :ref:`sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py`.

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
