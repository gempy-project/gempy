"""
Structure-Contour, Depth and Isopach Maps as GeoTIFF
====================================================

Turning a computed model into the horizon maps a GIS expects: elevation, depth and thickness

A geologist who maps a horizon delivers three standard products: *structure contours*
(the elevation of the surface), a *depth map* (how far below the ground the surface lies)
and an *isopach map* (the thickness of a unit). GemPy computes a scalar field on a 3D grid, not
these maps, so this page derives them: it finds where the field crosses the value of a
surface in every map column, subtracts the elevation model (DEM) and writes each result as a
georeferenced GeoTIFF that opens in QGIS or ArcGIS in the right place.

The model is the Turner Syncline of the Hamersley region, Western Australia, built from map
contacts on a DEM (the build is explained in
:ref:`sphx_glr_how_to_data_c03_map_contacts_on_a_dem.py`). The maps show the base
and the thickness of the Brockman Iron Formation. The two methods that other pages reuse are
the surface elevation from the scalar field and writing a model array as a north-up GeoTIFF.

.. card:: Requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 75 s on a CPU, faster on a GPU`
   :bdg-secondary-line:`downloads about 200 kB (cached)`

   .. code-block:: bash

      pip install gempy pooch rasterio scipy matplotlib pandas geopandas shapely

   **Beyond core GemPy:** ``pooch`` (data download), ``rasterio`` (DEM and GeoTIFF),
   ``scipy`` (sampling grids), ``matplotlib`` (figures). ``geopandas`` and ``shapely`` are
   only used by the optional vector export at the end.
"""

# %%
# The model
# ---------
# The data come from the ``gempy_data`` repository: 588 contacts of ten formations and 36
# orientations, produced by map2loop from Geological Survey of Western Australia map data,
# plus a DEM (EPSG:28350, 238.5 m cells). They are real data, downloaded once and cached by
# ``pooch``. The data and the model setup are those of the page linked above, with two
# differences: the contacts keep the delivered nearest-cell Z (that page resamples them
# bilinearly, which moves most of them by a few metres), and the model is computed on a
# regular grid without a topography grid.
#
# The map2loop data also include faults (``faults.csv``). This model leaves them out, as the
# linked page does. The structure-contour, depth and isopach maps below are therefore maps
# of an unfaulted model, not of the real horizons; keep this in mind before loading the
# GeoTIFFs into a GIS.

# %%

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore
import shutil
import tempfile
import time
from pathlib import Path

import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import RegularGridInterpolator

# %%
# Each file is checked against its hash, so a changed download is noticed.

# %%
BASE = ("https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/"
        "data/input_data/turner_syncline/")
FILES = {
    "contacts_clean.csv":
        "sha256:19b4dfc953c58519870bc07c8061b6217761a3dc0d4f3522e1266c1e730abcc9",
    "orientations_clean.csv":
        "sha256:f887042204e5b784a2a9c626345faaff7bda86350825625bf8954033fe872e5b",
    "dtm_rp.tif":
        "sha256:41b797be1e014cfe97e831f5fb8ca5ae01a7789d30b72929965be5ba7331c2ae",
}
paths = {name: pooch.retrieve(url=BASE + name, known_hash=h, fname=name,
                              path=pooch.os_cache("gempy_turner_syncline"))
         for name, h in FILES.items()}

# %%
# The ten formations are listed youngest first, and the rows of other formations are
# dropped. The position in the list gives each formation its id.

# %%

# Stratigraphic order, youngest first.
ORDER = ["Turee_Creek_Group", "Boolgeeda_Iron_Formation", "Woongarra_Rhyolite",
         "Weeli_Wolli_Formation", "Brockman_Iron_Formation",
         "Mount_McRae_Shale_and_Mount_Sylvia_Formation", "Wittenoom_Formation",
         "Marra_Mamba_Iron_Formation", "Jeerinah_Formation", "Bunjinah_Formation"]
name_id_map = {name: i + 1 for i, name in enumerate(ORDER)}

contacts = pd.read_csv(paths["contacts_clean.csv"])
contacts = contacts[contacts.formation.isin(ORDER)]
orient = pd.read_csv(paths["orientations_clean.csv"])
orient = orient[orient.formation.isin(ORDER)].copy()
orient["azimuth"] = orient["azimuth"] % 360  # the file holds azimuths up to 716

# %%
# GemPy takes orientations as pole vectors, so dip and azimuth are converted to the
# components ``G_x``, ``G_y`` and ``G_z``.

# %%
dip, azi = np.radians(orient.dip.values), np.radians(orient.azimuth.values)
surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=contacts.X.values, y=contacts.Y.values, z=contacts.Z.values,
    names=contacts.formation.values, name_id_map=name_id_map)
orientations = gp.data.OrientationsTable.from_arrays(
    x=orient.X.values, y=orient.Y.values, z=orient.Z.values,
    G_x=np.sin(dip) * np.sin(azi), G_y=np.sin(dip) * np.cos(azi), G_z=np.cos(dip),
    names=orient.formation.values, name_id_map=name_id_map)
print(f"{len(contacts)} contacts, {len(orient)} orientations, {len(ORDER)} formations")

# %%
# The DEM is opened directly. The model has no topography grid, because the maps only need the
# ground elevation at the map pixels, which is sampled from the raster below. The last column
# of the raster holds the nodata value ``-3.4e38``, which is masked here.

# %%
dem = rasterio.open(paths["dtm_rp.tif"])
dem_z = dem.read(1).astype(float)
dem_z[dem_z == dem.nodata] = np.nan
print(f"DEM: {dem.crs}, {dem.width} x {dem.height} cells of {dem.res[0]} m, "
      f"nodata {dem.nodata}",
      f"Ground elevation {np.nanmin(dem_z):.0f} to {np.nanmax(dem_z):.0f} m, "
      f"{np.isnan(dem_z).sum()} nodata cells", sep="\n")

# %%
# Compute the model on a regular grid
# -----------------------------------
# The method needs a regular grid, so the model uses ``refinement=1`` (no octree) and no mesh
# extraction. The grid has 90 x 60 x 42 cells, so one map pixel is 500 m by 500 m, and one
# vertical cell is 100 m. Finer maps cost proportionally more computing time.
#
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.

# %%
EXTENT = [500000, 545000, 7490000, 7520000, -3000, 1200]
RESOLUTION = [90, 60, 42]

try:
    import torch  # optional: only used to find a GPU
    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.PYTORCH if use_gpu
    else gp.data.AvailableBackends.numpy,
    use_gpu=use_gpu, dtype="float64")

# %%
# All ten formations go into one group, ``Strat``. Only the scalar field is needed here,
# so mesh extraction is switched off.

# %%
geo_model = gp.create_geomodel(
    project_name="turner_maps", extent=EXTENT, resolution=RESOLUTION, refinement=1,
    structural_frame=gp.data.StructuralFrame.from_data_tables(
        surface_points, orientations))
gp.map_stack_to_surfaces(geo_model, {"Strat": tuple(ORDER)})
geo_model.interpolation_options.evaluation_options.mesh_extraction = False

# %%
# The run time is measured, since it depends strongly on the hardware.

# %%
t0 = time.time()
gp.compute_model(geo_model, engine_config=engine_config)
print(f"Engine: {'PyTorch on the GPU' if use_gpu else 'NumPy on the CPU'}",
      f"compute: {time.time() - t0:.0f} s", sep="\n")

# %%
# On the CPU used to write this page the computation took about 70 s (see the printed time
# above). It is faster on a GPU, and the cell above uses one when ``torch`` finds it.

# %%
# The surface elevation from the scalar field
# -------------------------------------------
# A surface is the set of points where the scalar field equals one value. Two things are
# needed per surface: that value, and the field on the grid.
#
# * ``solutions.scalar_field_at_surface_points`` holds one value per structural element, in
#   the order of ``structural_frame.structural_elements``. Entry ``i`` belongs to element ``i``.
# * ``solutions.raw_arrays.scalar_field_matrix[0]`` is the field of the single group, as a
#   flat array. Reshaped to the grid resolution it is indexed ``[ix, iy, iz]``, with z the
#   fastest axis. The cell-centre elevations come from the grid values.

# %%
def to_numpy(a):
    """Return a NumPy array, whether the engine returned NumPy or PyTorch data."""
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


res = tuple(geo_model.grid.dense_grid.resolution)
field = to_numpy(geo_model.solutions.raw_arrays.scalar_field_matrix[0]).reshape(res)
z_centres = geo_model.grid.dense_grid.values.reshape(*res, 3)[0, 0, :, 2]
levels = to_numpy(geo_model.solutions.scalar_field_at_surface_points).ravel()
elements = [e.name for e in geo_model.structural_frame.structural_elements]
level_of = dict(zip(elements, levels))  # entry i belongs to element i
print(f"Field {field.shape}, one level per element:", len(levels))

dx = (EXTENT[1] - EXTENT[0]) / res[0]
dy = (EXTENT[3] - EXTENT[2]) / res[1]
x_centres = EXTENT[0] + (np.arange(res[0]) + 0.5) * dx
y_centres = EXTENT[2] + (np.arange(res[1]) + 0.5) * dy

# %%
# The function below looks, in every column, for the first place where ``field - level`` changes
# sign and interpolates linearly between the two cell centres. Columns without a crossing
# get ``NaN``.

# %%
def surface_elevation(field, z, level):
    """Elevation of ``field == level`` for every (x, y) column; NaN if none."""
    d = field - level
    # sign change between cell k and k+1
    crossing = d[..., :-1] * d[..., 1:] <= 0
    k = np.where(crossing.any(axis=-1), crossing.argmax(axis=-1), 0)
    i, j = np.indices(k.shape)
    d0, d1 = d[i, j, k], d[i, j, k + 1]
    denom = np.where(d0 == d1, 1.0, d0 - d1)
    elevation = z[k] + (z[k + 1] - z[k]) * d0 / denom
    return np.where(crossing.any(axis=-1), elevation, np.nan)


share_increasing = np.mean(np.diff(field, axis=2) > 0)
print(f"Share of cell pairs where the field increases upwards: {share_increasing:.2f}")

# %%
# The method assumes that the field increases monotonically with height in every column. That
# holds when there are no overturned limbs and no faults. The printed share is 1.00 for this
# model. Where it is below 1, a column can cross a surface more than once, and this function
# returns only the first crossing.

# %%
# Check against the data
# ----------------------
# Every surface computed this way should pass close to the contacts it was built from. Each
# contact is compared with the surface of its own formation, interpolated from the grid at the
# contact's position. The right column repeats the test with the levels shifted by one element,
# which shows that entry ``i`` of the levels does belong to element ``i``.

# %%
surfaces = {name: surface_elevation(field, z_centres, level_of[name]) for name in ORDER}


def contact_misfit(name, surface_name):
    rows = contacts[contacts.formation == name]
    sampler = RegularGridInterpolator((x_centres, y_centres), surfaces[surface_name],
                                      bounds_error=False, fill_value=np.nan)
    return np.nanmedian(np.abs(sampler(rows[["X", "Y"]].values) - rows.Z.values))


table = pd.DataFrame({
    "median |dz| (m)": [contact_misfit(n, n) for n in ORDER[:-1]],
    "shifted by one element (m)": [contact_misfit(n, ORDER[i + 1]) for i,
                                   n in enumerate(ORDER[:-1])],
}, index=[n.replace("_", " ") for n in ORDER[:-1]]).round(0)
table

# %%
brockman = contacts[contacts.formation == "Brockman_Iron_Formation"]
sampler = RegularGridInterpolator((x_centres, y_centres),
                                  surfaces["Brockman_Iron_Formation"],
                                  bounds_error=False, fill_value=np.nan)
misfit = np.abs(sampler(brockman[["X", "Y"]].values) - brockman.Z.values)
print(f"Base of Brockman at {np.isfinite(misfit).sum()} of {len(brockman)} contacts: "
      f"median {np.nanmedian(misfit):.0f} m, P90 {np.nanpercentile(misfit, 90):.0f} m")

# %%
# Contacts on the model edge lie outside the range of the cell centres, so the interpolation
# returns no value for them and they are left out of this count and of the table above.

# %%
# The misfit is not zero for two reasons. A vertical cell is 100 m thick, so the surface can only
# be located within a fraction of that by interpolating the field, and the interpolated
# field does not have to pass exactly through every point (the nugget allows a small error). The pairing with the wrong
# element is far worse: tens to hundreds of metres, as the second column shows.

# %%
# Optional: against the field evaluator
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The grid-based surface has the resolution of the grid. ``gp.prepare_field_evaluator`` evaluates
# the field at any point, so a bisection on the elevation of 300 random columns gives the
# surface to a metre. It needs the numpy or PyTorch backend that computed the model, and
# float64. Columns where the base is eroded above the model top have no grid value and are left out.

# %%
def bisect_surface(evaluator, px, py, level):
    """Elevation of ``field == level`` at the points (px, py), found by bisection."""
    lo, hi = np.full(len(px), EXTENT[4], float), np.full(len(px), EXTENT[5], float)
    for _ in range(40):
        mid = (lo + hi) / 2
        values = evaluator(np.c_[px, py, mid], stacks=[0])[0]
        up = to_numpy(values).ravel() - level > 0  # True where above the surface
        hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
    return (lo + hi) / 2


# %%
# The check starts from the whole height of the model and halves the interval 40 times.
# The columns are random, 1 km away from the model edges, with a fixed seed.

# %%
try:
    t0 = time.time()
    evaluator = gp.prepare_field_evaluator(geo_model)
    level = level_of["Brockman_Iron_Formation"]
    rng = np.random.default_rng(0)
    px = rng.uniform(EXTENT[0] + 1000, EXTENT[1] - 1000, 300)
    py = rng.uniform(EXTENT[2] + 1000, EXTENT[3] - 1000, 300)
    z_exact = bisect_surface(evaluator, px, py, level)
    diff = np.abs(sampler(np.c_[px, py]) - z_exact)
    message = (f"Grid surface vs bisection at {np.isfinite(diff).sum()} columns: "
               f"median {np.nanmedian(diff):.0f} m, "
               f"P90 {np.nanpercentile(diff, 90):.0f} m ({time.time() - t0:.0f} s)")
except Exception as error:  # the evaluator has restrictions on backend and fault types
    message = f"Field evaluator check skipped: {error}"
print(message)

# %%
# Figure 1: structure contours
# ----------------------------
# The base of the Brockman Iron Formation, contoured every 250 m, with the contacts it was
# fitted to. The white areas are columns without a crossing: the surface lies above the top of
# the model (1200 m) there. The ground is at most 1125 m, so the base of the unit lies above the
# ground: the unit has been eroded at those places, and the maps below are blank there.

# %%
z_base = surfaces["Brockman_Iron_Formation"]
print(f"Base of Brockman: {np.nanmin(z_base):.0f} to {np.nanmax(z_base):.0f} m, "
      f"{np.isnan(z_base).sum()} of {z_base.size} columns without a crossing")
contour_levels = np.arange(np.floor(np.nanmin(z_base) / 250) * 250,
                           np.nanmax(z_base) + 250, 250)

# %%
# The colours show the elevation and the black lines are the contours. Compare the lines
# with the red contacts: the surface should pass through them.

# %%
fig, ax = plt.subplots()
image = ax.pcolormesh(x_centres, y_centres, z_base.T, shading="nearest", alpha=0.6)
cs = ax.contour(x_centres, y_centres, z_base.T, levels=contour_levels, colors="k",
                linewidths=0.8)
ax.clabel(cs, fmt="%d")
ax.plot(brockman.X, brockman.Y, ".", ms=3, color="red", label="Brockman contacts")
fig.colorbar(image, ax=ax, label="m above sea level")
ax.set(xlabel="Easting (m)", ylabel="Northing (m)",
       title="Base of Brockman Iron Formation")
ax.set_aspect("equal")
ax.legend(loc="upper left")
plt.show()

# %%
# Figure 2: depth map
# -------------------
# Depth is the ground elevation minus the surface elevation. The DEM is sampled at the centres
# of the map pixels. Where the surface is above the ground it has been eroded, and the depth is
# masked.

# %%
dem_x = dem.transform.c + (np.arange(dem.width) + 0.5) * dem.transform.a
dem_y = dem.transform.f + (np.arange(dem.height) + 0.5) * dem.transform.e   # decreasing
dem_sampler = RegularGridInterpolator((dem_x, dem_y[::-1]), dem_z.T[:, ::-1],
                                      bounds_error=False, fill_value=np.nan)
xx, yy = np.meshgrid(x_centres, y_centres, indexing="ij")
ground = dem_sampler(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

depth = ground - z_base
depth[depth < 0] = np.nan
print(f"Depth below ground: {np.nanmin(depth):.0f} to {np.nanmax(depth):.0f} m; "
      f"{np.sum(ground - z_base < 0)} "
      f"more pixels masked as eroded")

# %%
# The depth is small next to places where the unit crops out and grows towards where it
# is buried under younger formations.

# %%
fig, ax = plt.subplots()
image = ax.pcolormesh(x_centres, y_centres, depth.T, shading="nearest")
fig.colorbar(image, ax=ax, label="depth below ground (m)")
ax.set(xlabel="Easting (m)", ylabel="Northing (m)",
       title="Depth to base of Brockman Iron Formation")
ax.set_aspect("equal")
plt.show()

# %%
# Figure 3: isopach map
# ---------------------
# The Brockman Iron Formation lies between its own surface (its base) and the surface of the
# unit above it. In GemPy the surface of an element is the *bottom* of that element's unit, so
# the top of Brockman is the surface of ``Weeli_Wolli_Formation``. Where the top is above the
# ground, the ground is the top, so the thickness is cut at the DEM. It is clipped at 0 where
# the unit is eroded away.
#
# The result is a *vertical* thickness, the distance measured along z. The true thickness,
# measured perpendicular to the bedding, is about the vertical thickness times the cosine of
# the dip. The dip comes from the gradient of the base surface.

# %%
z_top = surfaces["Weeli_Wolli_Formation"]
vertical = np.clip(np.fmin(z_top, ground) - z_base, 0, None)
gx, gy = np.gradient(z_base, dx, dy)
cos_dip = 1 / np.sqrt(1 + gx**2 + gy**2)
true_thickness = vertical * cos_dip
print(f"Median vertical thickness {np.nanmedian(vertical[vertical > 0]):.0f} m, "
      f"median true thickness {np.nanmedian(true_thickness[vertical > 0]):.0f} m "
      f"(where the unit is present)")

# %%
# This thickness is a property of the model, not a measurement. The Brockman Iron
# Formation is reported as several hundred metres thick (roughly 600 m in the Hamersley
# Basin), and the spacing of the map contacts implies about that too, but this model is
# constrained only by map contacts and 36 dips and thins the Brockman by about a factor
# of three. A thickness map you can rely on needs section or drillhole control.

# %%
fig, ax = plt.subplots()
image = ax.pcolormesh(x_centres, y_centres, np.where(vertical > 0, vertical, np.nan).T,
                      shading="nearest")
fig.colorbar(image, ax=ax, label="vertical thickness (m)")
ax.set(xlabel="Easting (m)", ylabel="Northing (m)",
       title="Isopach of Brockman Iron Formation")
ax.set_aspect("equal")
plt.show()

# %%
# Writing GeoTIFF files
# ---------------------
# GemPy arrays are ``(nx, ny)`` with y increasing. A GeoTIFF is stored as rows from the north
# and columns from the west, so the array is transposed and flipped: ``arr.T[::-1]``. The
# transform starts at the *outer corner* of the map extent (west, north), not at the first
# cell centre. Missing values are filled with ``-9999`` before writing and declared as nodata.
# The files go to a temporary folder, deleted at the end of the page.

# %%
out_dir = Path(tempfile.mkdtemp(prefix="gempy_maps_")).resolve()
transform = from_origin(EXTENT[0], EXTENT[3], dx, dy)


def write_geotiff(path, array, description):
    data = np.nan_to_num(array, nan=-9999.0).T[::-1].astype("float32")
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0],
                       width=data.shape[1],
                       count=1, dtype="float32", crs=dem.crs, transform=transform,
                       nodata=-9999.0, compress="deflate") as dst:
        dst.write(data, 1)
        dst.set_band_description(1, description)


# %%
# Three maps are written: the elevation of the base, its depth, and the vertical
# thickness, with the columns where the unit is absent set to nodata.

# %%
maps = {
    "base_brockman_elevation.tif": (z_base, "Base of Brockman, elevation (m)"),
    "base_brockman_depth.tif": (depth, "Base of Brockman, depth below ground (m)"),
    "brockman_isopach.tif": (np.where(vertical > 0, vertical, np.nan),
                             "Brockman vertical thickness (m)"),
}
for filename, (array, description) in maps.items():
    write_geotiff(out_dir / filename, array, description)
print(sorted(p.name for p in out_dir.iterdir()))

# %%
# Reading them back
# -----------------
# Read every file back and check the georeferencing. The orientation test samples the file at the
# centre of one map pixel and compares the value with the array.

# %%
headers = {}
for filename in maps:
    with rasterio.open(out_dir / filename) as ds:
        headers[filename] = {"crs": str(ds.crs), "res": ds.res,
                             "bounds": tuple(round(b) for b in ds.bounds)}
pd.DataFrame(headers).T

# %%
# One pixel is then compared between a file and the array it was written from.

# %%
i, j = 30, 20  # an arbitrary pixel of the model grid
with rasterio.open(out_dir / "base_brockman_elevation.tif") as ds:
    from_file = next(ds.sample([(x_centres[i], y_centres[j])]))[0]
print(f"Pixel ({x_centres[i]:.0f}, {y_centres[j]:.0f}): file {from_file:.2f} m, "
      f"array {z_base[i, j]:.2f} m")

# %%
# Figure 4: the three maps from the files
# ---------------------------------------
# The same maps, drawn from the files with the file's own bounds. If the orientation were wrong
# the maps would appear mirrored against Figure 1.

# %%
fig, axes = plt.subplots(1, 3, layout="constrained")
for ax, (filename, (_, description)) in zip(axes, maps.items()):
    with rasterio.open(out_dir / filename) as ds:
        band = ds.read(1, masked=True)
        b = ds.bounds
        image = ax.imshow(band, extent=(b.left, b.right, b.bottom, b.top))
    fig.colorbar(image, ax=ax, orientation="horizontal", label=description)
    ax.set_title(filename.removesuffix(".tif"))
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()

# %%
# Optional: structure contours as vectors
# ---------------------------------------
# GIS users often want contour lines instead of a raster. The contour lines of Figure 1 can be
# converted to line features with an ``elevation_m`` attribute and saved as a GeoPackage layer.

# %%
try:
    import geopandas as gpd
    from shapely.geometry import LineString
except ImportError:
    gpd = None


def contour_features(contour_set):
    """One line and its elevation for each contour segment of at least two points."""
    lines, elevations = [], []
    for level, segments in zip(contour_set.levels, contour_set.allsegs):
        for segment in segments:
            if len(segment) > 1:
                lines.append(LineString(segment))
                elevations.append(float(level))
    return lines, elevations


# %%
# Every contour segment with at least two points becomes one line feature.

# %%
if gpd is None:
    message = "geopandas and shapely are not installed: skipping the vector export"
else:
    lines, elevations = contour_features(cs)
    contour_gdf = gpd.GeoDataFrame({"elevation_m": elevations}, geometry=lines,
                                   crs=dem.crs)
    contour_gdf.to_file(out_dir / "contours.gpkg", layer="structure_contours",
                        driver="GPKG")
    message = (f"{len(contour_gdf)} contour lines written, elevations "
               f"{min(elevations)} to {max(elevations)} m")
print(message)

# %%

# sphinx_gallery_start_ignore
dem.close()
shutil.rmtree(out_dir, ignore_errors=True)
# sphinx_gallery_end_ignore

# %%
# Limits and pitfalls
# -------------------
# * **Resolution.** A map pixel is a model cell, 500 m here. A finer map needs a finer grid and
#   proportionally more computing time. Refining with an octree does not help: the method
#   needs a regular grid.
# * **Coordinate system.** The model must be in the projected CRS of the DEM and of the files
#   you write. ``crs=dem.crs`` records it in the GeoTIFF, but does not convert anything.
# * **Faults and overturned beds.** With a fault, a column can cross a surface twice or not at
#   all, and the first-crossing rule gives a wrong or empty answer. Query each fault block
#   separately: :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`.
# * **Related pages.** Reading numbers out of a model:
#   :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py`. The DEM as a model grid:
#   :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`. Other export formats:
#   :ref:`sphx_glr_how_to_outputs_e05_export_formats.py`. Terms: :doc:`/guides/glossary`.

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


packages = ("gempy", "gempy_engine", "numpy", "pandas", "scipy", "matplotlib",
            "rasterio",
            "pooch", "geopandas", "shapely")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
