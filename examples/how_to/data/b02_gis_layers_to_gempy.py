"""
From GIS Layers to GemPy: A Geological Map, Field Measurements and a DEM
========================================================================

Turning unit polygons, a table of dip measurements and a DEM into a first model with topography

A GIS project usually holds a geological map as unit polygons, the dip measurements from
a phone app as a table in longitude and latitude, a project boundary and a DEM. GemPy
needs surface points, orientations, an extent and a topography, all in one coordinate
system. This page reads such layers with ``geopandas`` and ``rasterio``, puts them in one
projected coordinate reference system (CRS), derives contact lines from the polygon
boundaries, drapes them on the DEM and computes a model. The input files are synthetic
and made by a hidden cell, so the page needs no downloads.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 45 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer "geopandas>=1.0" pyogrio "shapely>=2.1" rasterio pyproj matplotlib

   **Beyond core GemPy:** ``geopandas`` and ``pyogrio`` (vector layers), ``shapely``
   (contact lines), ``rasterio`` (the DEM), ``pyproj`` (coordinate transformation),
   ``gempy_viewer`` (plots), ``matplotlib`` (the input map)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_how_to_data_a01_field_map.py` shows the same steps with
   hand-digitised traces.
   :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py` covers the DEM
   as topography, and :ref:`sphx_glr_tutorials_first_steps_h08_coordinates_and_extent.py`
   covers projected coordinates. Terms are collected in :doc:`/guides/glossary`.
"""

# %%
# The layers
# ----------
# The area is made up: a 3 km by 3 km square in the UTM zone 32N CRS (EPSG:25832), with a
# four-unit succession dipping gently to the south-east. A hidden cell below writes three
# files into a temporary folder: ``field_area.gpkg`` (a GeoPackage with the layers
# ``geology`` and ``project_area``), ``structure_app.csv`` (the phone-app export of dip
# measurements in longitude and latitude, with the GPS elevation) and ``dem_30m.tif``
# (a 30 m DEM). Everything after that cell reads the files the way you would read your
# own. Nothing is written into the documentation source tree.

# %%

# sphinx_gallery_start_ignore
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
warnings.filterwarnings("ignore", message=".*Unable to determine.*")

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.features
import shapely
import shapely.ops
from scipy.ndimage import gaussian_filter

OUT = Path(tempfile.mkdtemp(prefix="gempy_gis_")).resolve()
rng = np.random.default_rng(42)

# DEM: 110 x 110 cells of 30 m, a plateau cut by a south-west to north-east valley
transform = rasterio.transform.from_origin(411880, 5563120, 30, 30)
cols, rows = np.meshgrid(np.arange(110), np.arange(110))
gx = 411880 + 30 * (cols + 0.5)  # cell-centre coordinates
gy = 5563120 - 30 * (rows + 0.5)
CX, CY = 413500.0, 5561500.0
d = np.abs((gx - CX) - (gy - CY)) / np.sqrt(2)
noise = gaussian_filter(rng.normal(size=gx.shape), 6)
noise *= 2.0 / noise.std()
dem_true = (420 + 60 * np.tanh((d - 600) / 250) - 90 * np.exp(
    -((d / 350) ** 2)) + noise)

# Geology: four units, bases dipping 12 degrees towards 135, with a gentle undulation
TAN_DIP = np.tan(np.radians(12))
BASES0 = {"Sandstone": 440.0, "Marl": 380.0, "Limestone": 320.0}


def base_z(z0, x, y):
    s = ((x - CX) * np.sin(np.radians(135)) + (y - CY) * np.cos(np.radians(135)))
    t = ((x - CX) * np.sin(np.radians(45)) + (y - CY) * np.cos(np.radians(45)))
    return z0 - TAN_DIP * s + 40 * np.cos(2 * np.pi * t / 2000)


unit_id = np.full(gx.shape, 4, dtype="int32")  # 4 = Dolomite
for k, (name, z0) in reversed(list(enumerate(BASES0.items(), start=1))):
    unit_id[dem_true > base_z(z0, gx, gy)] = k
names = {1: "Sandstone", 2: "Marl", 3: "Limestone", 4: "Dolomite"}
inside = (gx > 412000) & (gx < 415000) & (gy > 5560000) & (gy < 5563000)
shapes = list(rasterio.features.shapes(
    unit_id, mask=inside.astype("uint8"), transform=transform))
polys = gpd.GeoSeries([shapely.geometry.shape(g) for g, _ in shapes])
polys = gpd.GeoSeries(shapely.coverage_simplify(polys.values, tolerance=15),
                      crs="EPSG:25832")
labels = [names[int(v)] for _, v in shapes]
# the Marl outcrop is digitised as two polygons, typed in two different ways
i_marl = labels.index("Marl")
cx, cy = polys[i_marl].centroid.coords[0]
halves = shapely.ops.split(polys[i_marl],
                           shapely.LineString([(cx, cy - 5000), (cx, cy + 5000)]))
geoms = [g for i, g in enumerate(polys) if i != i_marl] + list(halves.geoms)
labels = [lab for i, lab in enumerate(labels) if i != i_marl] + ["marl ", "MARL"]
geology_in = gpd.GeoDataFrame({"UNIT": labels}, geometry=geoms, crs="EPSG:25832")
area_in = gpd.GeoDataFrame(
    {"name": ["project"]}, geometry=[shapely.box(412000, 5560000, 415000, 5563000)],
    crs="EPSG:25832")
GPKG = OUT / "field_area.gpkg"
geology_in.to_file(GPKG, layer="geology", driver="GPKG")
area_in.to_file(GPKG, layer="project_area", driver="GPKG")

dem_out = dem_true.astype("float32")
dem_out[:, 104:] = -9999.0  # the six easternmost columns are outside the survey
DEM_PATH = OUT / "dem_30m.tif"
with rasterio.open(DEM_PATH, "w", driver="GTiff", height=110, width=110, count=1,
                   dtype="float32", crs="EPSG:25832", transform=transform,
                   nodata=-9999.0) as dst:
    dst.write(dem_out, 1)

# Dip stations: 25 inside the project area, 3 in the margin outside it
sx = np.r_[rng.uniform(412100, 414900, 25), [411930, 415050, 413000]]
sy = np.r_[rng.uniform(5560100, 5562900, 25), [5561000, 5562000, 5559950]]
col = np.clip(((sx - 411880) // 30).astype(int), 0, 109)
row = np.clip(((5563120 - sy) // 30).astype(int), 0, 109)
sz = dem_true[row, col]
# true normal of the base surfaces: (-dz/dx, -dz/dy, 1), from finite differences
eps = 1.0
f = lambda x, y: base_z(380.0, x, y)
nx = -(f(sx + eps, sy) - f(sx - eps, sy)) / (2 * eps)
ny = -(f(sx, sy + eps) - f(sx, sy - eps)) / (2 * eps)
true_dir = np.degrees(np.arctan2(nx, ny)) % 360
true_dip = np.degrees(np.arctan(np.hypot(nx, ny)))
obs_dir = (true_dir + rng.normal(0, 4, sx.size)) % 360
obs_dip = np.clip(true_dip + rng.normal(0, 2, sx.size), 1, 89)
lon, lat = pyproj.Transformer.from_crs("EPSG:25832", "EPSG:4326",
                                       always_xy=True).transform(sx, sy)
pd.DataFrame({
    "lat": lat, "lon": lon, "gps_elev": sz + rng.normal(0, 10, sx.size),
    "dip_direction": obs_dir.round(0), "dip": obs_dip.round(0),
    "feature": "bedding"}).to_csv(OUT / "structure_app.csv", index=False)
CSV_PATH = OUT / "structure_app.csv"
# sphinx_gallery_end_ignore

# %%
# Reading the layers
# ------------------
# Start with what is in the GeoPackage and in which CRS. A GeoPackage can hold many layers,
# so ``list_layers`` shows what is there before reading one by name. The DEM is opened with
# ``rasterio``; its CRS, bounds, cell size and no-data value are the first things to check.
# Every later step assumes that the polygons and the DEM share one CRS, so that is asserted.

# %%
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
import shapely
import gempy as gp
import gempy_viewer as gpv
import matplotlib.pyplot as plt

# %%
# The printout lists the layers, then the properties of the DEM and the CRS of the polygons.

# %%

# GPKG, CSV_PATH and DEM_PATH point to the three input files.
# Replace them with your own.
geology = gpd.read_file(GPKG, layer="geology")
project_area = gpd.read_file(GPKG, layer="project_area")
dem = rasterio.open(DEM_PATH)
print(gpd.list_layers(GPKG),
      f"DEM crs: {dem.crs} | cell size: {dem.res} | no-data: {dem.nodata}",
      f"DEM bounds: {tuple(dem.bounds)}", f"Geology crs: {geology.crs}", sep="\n")
assert geology.crs == dem.crs == project_area.crs

# %%
# The dip stations are a plain table. A phone app stores longitude and latitude (EPSG:4326),
# so the table must be transformed to the CRS of the map before anything else. The
# order is a classic pitfall: ``points_from_xy`` takes *x first*, and x is the longitude.
# Stations outside the project area are dropped with a spatial clip.

# %%
dips_raw = pd.read_csv(CSV_PATH)
stations = gpd.GeoDataFrame(
    dips_raw, geometry=gpd.points_from_xy(dips_raw.lon, dips_raw.lat), crs="EPSG:4326"
).to_crs(geology.crs)
in_area = stations.within(project_area.geometry.iloc[0])
print(f"{(~in_area).sum()} of {len(stations)} stations are outside the project area")
stations = stations[in_area].reset_index(drop=True)
stations.head(3)

# %%
# Cleaning the attribute table
# ----------------------------
# The ``UNIT`` field was typed by hand. Two polygons have a stray space or a different case,
# and GemPy would treat each spelling as a separate unit.

# %%
before = geology["UNIT"].value_counts().to_string()
geology["UNIT"] = geology["UNIT"].str.strip().str.title()
print(before, geology["UNIT"].value_counts().to_string(), sep="\n\n")

# %%
# The stratigraphic order is not in the polygons, so it is stated here. GemPy takes
# the youngest unit first, and ``Dolomite``, the oldest, is the basement that GemPy
# adds below the last element. One rule decides which polygon boundary belongs to which
# unit: the surface points of an element lie on the *base* of that unit (see the
# :doc:`glossary </guides/glossary>`). The boundary between Sandstone and Marl is therefore
# the base of Sandstone and belongs to the Sandstone element.

# %%
PILE = ["Sandstone", "Marl", "Limestone"]  # youngest first; Dolomite is the basement
BASEMENT = "Dolomite"
UNIT_COLORS = {"Sandstone": "#e5a03c", "Marl": "#a1c349", "Limestone": "#4aa3a2",
               "Dolomite": "#015482"}

# %%
# Contacts from polygons
# ----------------------
# Each unit is dissolved into one geometry. For each pair of neighbours in the pile, the
# shared part of the two boundaries is the contact. Two details matter. The edge of the
# project area is a boundary of every polygon but it is not a contact, so a 1 m buffer
# around the frame is removed. And the intersection of two lines can return points and
# several line pieces, so only the line parts are kept and joined with ``line_merge``.

# %%
units = geology.dissolve(by="UNIT").geometry
frame = project_area.geometry.iloc[0].boundary.buffer(1.0)


def contact_between(younger, older):
    shared = units[younger].boundary.intersection(units[older].boundary).difference(
        frame)
    parts = [p for p in shapely.get_parts(shared) if p.geom_type in (
        "LineString", "MultiLineString")]
    lines = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(
        [g for p in parts for g in shapely.get_parts(p)])))
    return lines


# %%
# The function is applied to each neighbouring pair, and the contact is named after the
# younger unit, whose base it is.

# %%
order = PILE + [BASEMENT]
contacts = {younger: contact_between(younger, older)
            for younger, older in zip(order[:-1], order[1:])}
pd.DataFrame({
    "line(s)": [len(lines) for lines in contacts.values()],
    "length (m)": [round(sum(line.length for line in lines))
                   for lines in contacts.values()],
}, index=[f"Base of {name}" for name in contacts])

# %%
# Units that are not neighbours in the pile must share no boundary.

# %%
pd.Series({
    f"{a}/{b}": round(units[a].boundary.intersection(units[b].boundary)
                      .difference(frame).length)
    for i, a in enumerate(order) for b in order[i + 2:]
}, name="shared length (m)")

# %%
# The non-neighbouring pairs share no boundary, so the map shows a conformable succession.
# A non-zero length would mean an unconformity or a fault between the two units. Both are
# out of scope here: they need their own groups and relations.
#
# Points every 100 m along each contact
# -------------------------------------
# GemPy needs points, not lines. ``line_interpolate_point`` places them at an even
# spacing along each line. (``GeoSeries.segmentize`` keeps the original vertices and only
# adds new ones, so its spacing is uneven.)

# %%
SPACING = 100.0
contact_xy = {}
for name, lines in contacts.items():
    pts = [shapely.line_interpolate_point(line, np.arange(0, line.length, SPACING))
           for line in lines]
    contact_xy[name] = shapely.get_coordinates(np.concatenate(pts))
    print(f"{name}: {len(contact_xy[name])} points")

# %%
# Elevation from the DEM
# ----------------------
# The polygons are two-dimensional. A contact on the ground has the elevation of the ground
# there, so z comes from the DEM. ``rasterio`` takes the value of the nearest cell. It does not
# interpolate: that is enough for a 30 m DEM and 100 m spacing, but coarser DEMs call for
# bilinear sampling (see
# :ref:`sphx_glr_how_to_data_c03_map_contacts_on_a_dem.py`). Cells with the
# no-data value come back masked and are dropped.

# %%
def sample_dem(xy):
    """z of the nearest DEM cell; NaN where the cell is no-data."""
    values = np.array([v[0] for v in dem.sample(map(tuple, xy), masked=True)],
                      dtype=object)
    return np.array([np.nan if np.ma.is_masked(v) else float(v) for v in values])


surface_points = {}
for name, xy in contact_xy.items():
    z = sample_dem(xy)
    keep = np.isfinite(z)
    print(f"{name}: {keep.sum()} points with elevation, {(~keep).sum()} masked")
    surface_points[name] = np.c_[xy[keep], z[keep]]

# %%
# The dip stations get their z from the DEM too. The table also has a GPS elevation. The
# difference shows why it is not used.

# %%
station_xy = shapely.get_coordinates(stations.geometry)
station_z = sample_dem(station_xy)
diff = stations["gps_elev"].to_numpy() - station_z
print(f"GPS minus DEM: mean {np.nanmean(diff):+.1f} m, "
      f"standard deviation {np.nanstd(diff):.1f} m")

# %%
# The GPS elevations of a phone differ from the DEM by a few metres on average, with a
# scatter of several metres (the printed mean and standard deviation). The contacts already sit on the DEM, so taking the stations from
# the DEM too keeps all data on one consistent ground surface.
#
# Building the model
# ------------------
# The structure is the one of the field map page: one element per unit, one group with the
# ``ERODE`` relation, and the dips attached to the youngest element. The extent comes from
# the project area. ``total_bounds`` is ``(xmin, ymin, xmax, ymax)`` and GemPy wants
# ``(xmin, xmax, ymin, ymax, zmin, zmax)``, so the columns are reordered.

# %%
xmin, ymin, xmax, ymax = project_area.total_bounds
win = rasterio.windows.from_bounds(xmin, ymin, xmax, ymax, dem.transform)
zmax_ground = float(dem.read(1, window=win, masked=True).max())
# the Limestone base falls to about -90 m under the south-east (down-dip) corner
zmin = -200.0
# highest ground in the area plus 100 m
zmax = float(np.ceil((zmax_ground + 100) / 50) * 50)
extent = [xmin, xmax, ymin, ymax, zmin, zmax]
print("Extent:", [float(v) for v in extent])

# %%
# Each element takes the points of its contact. The orientations stay empty for now.

# %%
elements = [
    gp.data.StructuralElement(
        name=name,
        color=UNIT_COLORS[name],
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], names=name),
        orientations=gp.data.OrientationsTable.initialize_empty(),
    )
    for name, xyz in surface_points.items()
]

# %%
# The elements form one group, and the frame and the extent make the model.

# %%
frame_gp = gp.data.StructuralFrame(
    structural_groups=[gp.data.StructuralGroup(
        name="Stratigraphy", elements=elements,
        structural_relation=gp.data.StackRelationType.ERODE)],
    color_gen=gp.data.ColorsGenerator(),
)
geo_model = gp.create_geomodel(
    project_name="gis_layers", extent=extent, refinement=4, structural_frame=frame_gp)

# %%
# The orientations are added from the station table. GemPy takes the dip *direction*, which
# is what the app exports, as azimuth, and a polarity of ``+1`` for upright beds. A column
# holding strike instead would have to be converted first (see
# :ref:`sphx_glr_how_to_data_d04_compass_readings.py`).

# %%
ok = np.isfinite(station_z)
gp.add_orientations(
    geo_model=geo_model,
    x=station_xy[ok, 0], y=station_xy[ok, 1], z=station_z[ok],
    elements_names=[PILE[0]] * int(ok.sum()),
    orientation=np.c_[stations["dip_direction"][ok], stations["dip"][ok],
                      np.ones(ok.sum())],
)

# %%
# The DEM becomes the topography. The crop takes the order *left, bottom, right, top*, which is
# not the order of a GemPy extent. Cropping to the project area also removes the no-data columns.

# %%
gp.set_topography_from_file(
    geo_model.grid, str(DEM_PATH), crop_to_extent=[xmin, ymin, xmax, ymax])
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False)
gp.compute_model(geo_model, engine_config=engine_config)
print("Topography points:", len(geo_model.grid.topography.values))

# %%
# The input map
# -------------
# Before looking at the result, draw the input in one picture (the white ticks point down-dip): polygons by unit, the contact
# points, the dip symbols and the project boundary. This is the place to spot a misplaced
# layer.

# %%
def draw_dip_stations(ax):
    """A white dot per dip station, with a tick 150 m long pointing down-dip."""
    for (x, y), az in zip(station_xy, stations["dip_direction"]):
        a = np.radians(az)
        ax.plot([x, x + 150 * np.sin(a)], [y, y + 150 * np.cos(a)], "-",
                color="w", lw=1.5)
        ax.plot(x, y, "o", color="w", ms=3)
    ax.plot([], [], "o-", color="0.4", mfc="0.4", mec="0.4", ms=4,
            label="Dip station and direction")


# %%
# Polygons, contact points and dip stations are drawn on the same axes.

# %%
fig, ax = plt.subplots()
geology.plot(ax=ax, color=geology["UNIT"].map(UNIT_COLORS), edgecolor="none")
for name, xyz in surface_points.items():
    ax.plot(xyz[:, 0], xyz[:, 1], ".", ms=3, color="k")
ax.plot([], [], ".", color="k", label="Contact points")
draw_dip_stations(ax)
project_area.boundary.plot(ax=ax, color="k", lw=1.5)
for name, c in UNIT_COLORS.items():
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=c, label=name))
ax.set_aspect("equal")
ax.ticklabel_format(useOffset=False, style="plain")
ax.set_xlabel("x, easting (m)")
ax.set_ylabel("y, northing (m)")
ax.set_title("Input layers")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0));

# %%
# The computed map
# ----------------
# The geological map is the model evaluated on the topography. It holds the smooth block
# values, so they are rounded to unit ids before they are compared with the polygons. The
# circles are the surface points made above, and the black dashed lines are the boundaries of
# the mapped polygons, which the computed boundaries should follow. The small markers are the
# orientations. ``show_boundaries=False`` is needed when plotting the topography section.

# %%
p2d = gpv.plot_2d(geo_model, section_names=["topography"], show_boundaries=False,
                  show=False)
ax = p2d.axes[0]
units.boundary.plot(ax=ax, color="k", lw=1.0, ls="--", zorder=110)
ax.ticklabel_format(useOffset=False, style="plain")
ax.set_title("Computed geological map and the mapped boundaries (black)")
plt.show()

# %%
# One check in numbers: the share of ground points whose computed unit equals the unit of
# the polygon underneath. The mapping from ids to names is printed first.

# %%
topo = geo_model.grid.topography.values
ids = np.rint(np.asarray(geo_model.solutions.raw_arrays.geological_map)).astype(
    int).ravel()
id_to_name = {i + 1: n for i, n in enumerate(order)}
points = gpd.GeoDataFrame({"computed": [id_to_name[int(i)] for i in ids]},
                          geometry=gpd.points_from_xy(topo[:, 0], topo[:, 1]),
                          crs=geology.crs)
joined = gpd.sjoin(points, geology[["UNIT", "geometry"]], predicate="within")
match = (joined["computed"] == joined["UNIT"]).mean()
print(f"Ids in the computed map: {np.unique(ids)}",
      f"Ground points with the mapped unit: {match:.1%}", sep="\n")

# %%
# The cells that differ lie along the contacts. A full comparison with the map (where the model
# has no data, distances in metres) is the topic of
# :ref:`sphx_glr_how_to_questions_a01_model_vs_geological_map.py`.
#
# A section and the 3D view
# -------------------------
# The section runs west to east through the middle of the area, with the data left out because
# the projected data of the whole area would cover it.

# %%
gpv.plot_2d(geo_model, direction="y", cell_number="mid", show_topography=True,
            show_data=False)

# %%
# GemPy names the unit it adds below the last element ``basement``; here that is the Dolomite.
gpv.plot_3d(geo_model, show_topography=True, show_data=False)

# %%
# What to watch for with GIS data
# -------------------------------
# - **A CRS mismatch.** Dips left in longitude and latitude, put next to projected polygons,
#   land near (0, 0). Always call ``to_crs`` on the table, and compare the CRS of every layer.
# - **The map frame is not a contact.** The edge of the polygons is a boundary of every unit.
#   Remove it, as with the buffered frame above, or the frame becomes a false contact between every pair of units.
# - **Hand-drawn polygons.** Gaps and overlaps between polygons give boundaries that are
#   not shared. Contacts from boundaries need a clean coverage: test it with
#   ``shapely.coverage_is_valid`` or a topology check in QGIS.
# - **Z values in line layers.** A line layer can carry a Z that is all zeros. Check
#   ``GeoSeries.has_z`` and take z from the DEM unless you know the values are real.
# - **Dip direction against strike.** A column named ``strike`` needs ``+90`` (right-hand-rule strike; any other convention needs another correction) before it goes into
#   GemPy (see :ref:`sphx_glr_how_to_data_a01_field_map.py`).

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with. The page uses recent GIS APIs
# (``gpd.list_layers`` needs ``geopandas>=1.0``, the coverage functions ``shapely>=2.1``).

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "geopandas", "pyogrio", "shapely",
            "rasterio", "pyproj")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 2
