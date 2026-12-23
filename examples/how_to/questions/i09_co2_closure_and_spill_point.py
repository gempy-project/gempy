"""
CO2 Storage Screening: Closure and Spill Point
==============================================

Depth to the top seal, structural closure and spill point of a saline aquifer, from horizon picks and well tops

A saline aquifer is a candidate for CO2 storage if the CO2 stays where it is injected.
Three structural questions come first: is the top seal deep enough for the CO2 to be
dense (about 800 m), is the seal thick enough, and does the reservoir top form a closure,
a dome that holds a column of CO2 up to a spill point. GemPy supplies the surfaces. Closure
and spill point are not GemPy functions: they take about forty lines of user code on a depth
map, which this page writes and checks. The page then estimates the trap volume (GRV, gross
rock volume) and a first CO2 capacity, and writes the depth map and the closure outline for GIS.
Terms such as *surface points* and *orientations* are defined in the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 20 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy scipy pandas rasterio geopandas shapely

   **Beyond core GemPy:** ``scipy`` (gridding, region labelling), ``pandas`` (tables),
   ``rasterio`` (GeoTIFF), ``geopandas`` and ``shapely`` (GeoPackage outline)
"""

# %%
# The data: synthetic horizon picks and well tops
# -----------------------------------------------
# The page reads two CSV files the way you would read your own export from an
# interpretation package: ``horizon_picks.csv`` (``X``, ``Y``, ``Z``, ``formation``) and
# ``dips.csv`` (``X``, ``Y``, ``Z``, ``azimuth``, ``dip``, ``polarity``, ``formation``).
# The hidden cell below writes them into a temporary folder.

# %%

# sphinx_gallery_start_ignore
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

WORK = Path(tempfile.mkdtemp(prefix="co2_closure_")).resolve()
EXTENT = [430000, 440000, 6180000, 6188000, -2600, -600]
CX, CY, SX, SY, TILT = 434500.0, 6184000.0, 2200.0, 1400.0, 0.04


def _gauss(x, y):
    return np.exp(-0.5 * (((x - CX) / SX) ** 2 + ((y - CY) / SY) ** 2))


def true_top_reservoir(x, y):
    return -1800 + 260 * _gauss(x, y) + TILT * (x - CX)


def true_top_seal(x, y):
    return true_top_reservoir(x, y) + 140 - 20 * _gauss(x, y)


def true_base_reservoir(x, y):
    return true_top_reservoir(x, y) - 85


def _gradient(x, y, with_seal_term):
    g = _gauss(x, y)
    k = 260 - (20 if with_seal_term else 0)
    return (k * g * (-(x - CX) / SX**2) + TILT, k * g * (-(y - CY) / SY**2))


rng = np.random.default_rng(7)
_names = {"seal": "Overburden", "res": "Caprock", "base": "Reservoir"}
_funcs = {"seal": true_top_seal, "res": true_top_reservoir, "base": true_base_reservoir}
_ys = np.arange(6180000, 6188001, 400)
_well_x = CX + rng.uniform(-900, 900, 8)
_well_y = CY + rng.uniform(-600, 600, 8)
_rows = []
for key, f in _funcs.items():
    for xl in np.arange(431000, 439001, 1600):
        X, Y = np.full(_ys.shape, float(xl)), _ys.astype(float)
        _rows.append(pd.DataFrame(dict(X=X, Y=Y, Z=f(X, Y) + rng.normal(0, 4, X.size),
                                       formation=_names[key])))
    _rows.append(pd.DataFrame(
        dict(X=_well_x, Y=_well_y, Z=f(_well_x, _well_y) + rng.normal(0, 4, 8),
                                   formation=_names[key])))
pd.concat(_rows, ignore_index=True).to_csv(WORK / "horizon_picks.csv", index=False)

_rows = []
for key, f in _funcs.items():
    gx, gy = _gradient(_well_x, _well_y, key == "seal")
    _rows.append(pd.DataFrame(dict(
        X=_well_x, Y=_well_y, Z=f(_well_x, _well_y),
        azimuth=np.degrees(np.arctan2(-gx, -gy)) % 360,
        dip=np.degrees(np.arctan(np.hypot(gx, gy))), polarity=1,
        formation=_names[key])))
pd.concat(_rows, ignore_index=True).to_csv(WORK / "dips.csv", index=False)
pd.DataFrame(dict(X=_well_x, Y=_well_y)).to_csv(WORK / "wells.csv", index=False)
# sphinx_gallery_end_ignore

# %%
# .. note::
#
#    **The data are synthetic.** A domal reservoir top
#    ``z = -1800 + 260 exp(-0.5 [((x-434500)/2200)^2 + ((y-6184000)/1400)^2]) + 0.04 (x-434500)``
#    with elevation z in metres (negative below sea level; depth TVDSS, true vertical depth
#    subsea, is -z), in EPSG:32631 coordinates, with a regional rise towards the east (the
#    surface dips west). The top seal lies 120 to 140 m above it and the base of the
#    reservoir 85 m below it. Picks (noise 4 m, standard deviation) come from six north-south
#    seismic lines and from eight wells near the crest. The eight orientations per horizon
#    come from the analytic dip at the wells. The files are in a temporary folder
#    that is deleted at the end.

# %%
# Reading the files and building the model
# ----------------------------------------
# One naming rule matters here. The surface points of a GemPy element mark the **base**
# of that unit. So the picks of the interpreter's "Top Caprock" belong to the element
# ``Overburden`` (its base is the top of the caprock), "Top Reservoir" belongs to
# ``Caprock`` and "Base Reservoir" belongs to ``Reservoir``. The rock below the lowest
# surface is the basement, here the underburden. The ``formation`` column of the CSV
# was filled with this mapping:

# %%
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# xmin, xmax, ymin, ymax, zmin, zmax (m, EPSG:32631)
EXTENT = [430000, 440000, 6180000, 6188000, -2600, -600]

horizon_to_element = {
    "Top Caprock": "Overburden",
    "Top Reservoir": "Caprock",
    "Base Reservoir": "Reservoir",
}
pd.Series(horizon_to_element, name="element that owns the picks")

# %%
# ``create_geomodel`` reads both files. ``map_stack_to_surfaces`` puts the three
# elements into one group (*stack* is an older name for a group), youngest first. Refinement 2 keeps the run short. GemPy ``z`` is
# elevation: negative below sea level. The maps below show depth as ``-z``.

# %%
geo_model = gp.create_geomodel(
    project_name="co2_closure",
    extent=EXTENT,
    refinement=2,
    importer_helper=gp.data.ImporterHelper(
        path_to_surface_points=str(WORK / "horizon_picks.csv"),
        path_to_orientations=str(WORK / "dips.csv"),
    ),
)
gp.map_stack_to_surfaces(geo_model,
                         {"Strat_Series": ("Overburden", "Caprock", "Reservoir")})
geo_model.structural_frame

# %%
import time

engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
t0 = time.time()
gp.compute_model(geo_model, engine_config=engine_config)
print(f"compute_model took {time.time() - t0:.1f} s on the CPU")

# %%
# Depth maps from the surface meshes
# ----------------------------------
# After the computation each element has a triangle mesh of its surface in world coordinates
# (``element.vertices``). Each mesh is a function z(x, y) here, because nothing overturns, so
# interpolating the vertices on a regular grid gives a depth map. The grid is 100 m;
# ``LinearNDInterpolator`` triangulates the vertices and interpolates linearly. Outside the
# convex hull of the vertices it returns NaN.
#
# At refinement 2 the surfaces have only a few hundred vertices each, so they are coarse
# and the corners deviate from the truth by tens of metres. The crest and the flanks are
# resolved well. For a dense grid sampled directly from the scalar field, see
# :ref:`sphx_glr_how_to_outputs_b02_structure_contour_maps.py`.

# %%
from scipy.interpolate import LinearNDInterpolator

elements = {e.name: e for e in geo_model.structural_frame.structural_elements}
DX = DY = 100.0
gx = np.arange(EXTENT[0], EXTENT[1] + 1, DX)
gy = np.arange(EXTENT[2], EXTENT[3] + 1, DY)
GX, GY = np.meshgrid(gx, gy, indexing="ij")          # arrays indexed [ix, iy]


def to_map(element_name):
    v = np.asarray(elements[element_name].vertices)
    return LinearNDInterpolator(v[:, :2], v[:, 2])(GX, GY)


# %%
# Three maps follow, one per surface. The vertex counts and the NaN cells show how well
# the meshes cover the grid.

# %%
z_top_seal = to_map("Overburden")         # base of Overburden = top of Caprock
z_top_res = to_map("Caprock")             # base of Caprock = top of Reservoir
z_base_res = to_map("Reservoir")          # base of Reservoir
vertex_counts = {n: len(elements[n].vertices)
                 for n in ("Overburden", "Caprock", "Reservoir")}
print(f"mesh vertices: {vertex_counts}",
      f"NaN cells on the top-reservoir map: {int(np.isnan(z_top_res).sum())}",
      sep="\n")

# %%
# A check against the picks: the top-reservoir map is read at the top-reservoir picks. The picks
# carry 4 m noise, so a mean misfit of a few metres is the expected level.

# %%
picks = pd.read_csv(WORK / "horizon_picks.csv")
wells = pd.read_csv(WORK / "wells.csv")
pk = picks[picks.formation == "Caprock"]
v = np.asarray(elements["Caprock"].vertices)
misfit = LinearNDInterpolator(v[:, :2], v[:, 2])(pk.X.values, pk.Y.values) - pk.Z.values
abs_misfit = np.abs(misfit)
print(f"misfit at {len(pk)} top-reservoir picks: "
      f"mean |misfit| {np.nanmean(abs_misfit):.1f} m, "
      f"max |misfit| {np.nanmax(abs_misfit):.1f} m")

# %%
# Crest, spill point and closure
# ------------------------------
# GemPy has no function for closure. The definition is: the **crest** is the highest point of
# the top reservoir. The **spill point** is the lowest point on the closing contour, the
# elevation at which CO2 would leave the structure. The **closure** is the area inside that contour.
#
# The spill is found by a priority flood from the crest. Start at the highest cell. Repeatedly
# take the highest cell not yet visited among the neighbours of the visited region (4-connected,
# kept in a heap) and track the running minimum of the elevations taken. The region grows
# downhill along the highest available ground, so the running minimum falls only when the region has
# to cross lower ground to go on. The first time a cell on the map edge, or next to a NaN
# cell, is taken, the region has reached ground that is open: the running minimum
# is the spill elevation, and the cell where it was reached is the spill point. The trap is then the
# set of cells strictly above that elevation that connect to the crest (``scipy.ndimage.label``).
# With ``>=`` the saddle cell itself would join the ground beyond it, which rises again
# towards the east edge of this model, and the trap would leak out of the map.

# %%
import heapq
from scipy import ndimage

NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))
NEIGHBOURS_8 = NEIGHBOURS + ((1, 1), (1, -1), (-1, 1), (-1, -1))


# %%
# The flood stops at open ground: a neighbour outside the map, or one without an elevation.
# Otherwise the neighbours that are new join the front of the flood.

# %%
def is_open(z, cells):
    """True if one of the cells is off the map or NaN."""
    nx, ny = z.shape
    inside = [(a, b) for a, b in cells if 0 <= a < nx and 0 <= b < ny]
    return len(inside) < len(cells) or any(np.isnan(z[a, b]) for a, b in inside)


def visit(z, cells, seen, heap):
    """Push the cells not seen yet, the highest elevation on top."""
    for a, b in cells:
        if not seen[a, b]:
            seen[a, b] = True
            heapq.heappush(heap, (-z[a, b], (a, b)))


# %%
# The flood itself keeps the visited cells in ``seen`` and the candidates in a heap, ordered
# from the highest elevation down.

# %%
def find_spill(z, steps=NEIGHBOURS):
    """Return (spill elevation, spill cell, crest cell, reached_open_ground)."""
    crest = np.unravel_index(np.nanargmax(z), z.shape)
    seen = np.zeros(z.shape, bool)
    seen[crest] = True
    heap, level, level_cell = [(-z[crest], crest)], np.inf, crest
    while heap:
        neg_z, (i, j) = heapq.heappop(heap)
        if -neg_z < level:
            level, level_cell = -neg_z, (i, j)
        neighbours = [(i + di, j + dj) for di, dj in steps]
        if is_open(z, neighbours):
            return level, level_cell, crest, True
        visit(z, neighbours, seen, heap)
    return level, level_cell, crest, False


# %%
# The trap is cut out of the depth map at the spill elevation.

# %%
def find_trap(z, level, crest):
    # strictly above the saddle; 4-connected
    labels, _ = ndimage.label(z > level)
    return labels == labels[crest]


# %%
# Applied to the top reservoir. The flood is run a second time with 8 neighbours, to see
# whether a diagonal path would give a different spill level.

# %%
spill_z, spill_cell, crest_cell, open_ground = find_spill(z_top_res)
trap = find_trap(z_top_res, spill_z, crest_cell)
crest_xy = (float(gx[crest_cell[0]]), float(gy[crest_cell[1]]))
spill_xy = (float(gx[spill_cell[0]]), float(gy[spill_cell[1]]))
spill_z8 = find_spill(z_top_res, NEIGHBOURS_8)[0]
print(f"crest  z = {z_top_res[crest_cell]:.1f} m at {crest_xy}",
      f"spill  z = {spill_z:.1f} m at {spill_xy}",
      f"spill  z with 8-connected flooding = {spill_z8:.1f} m "
      f"(4-connected: {spill_z:.1f} m)",
      sep="\n")

# %%
# A closure that touches the map edge would be false: the structure would continue outside the
# model. The test is explicit, and the distance of the spill point to the edge is printed. The
# map has no NaN rim here, so the edge rule is the only guard.

# %%
edge_distance = min(spill_xy[0] - EXTENT[0], EXTENT[1] - spill_xy[0],
                    spill_xy[1] - EXTENT[2], EXTENT[3] - spill_xy[1])
print(f"spill point is {edge_distance:.0f} m from the nearest edge of the model")
assert not trap[0].any() and not trap[-1].any() and not trap[:, 0].any() and not trap[
    :, -1].any(), \
    "closure touches the model edge: the closure is open"

# %%
# Depth to the top seal and seal thickness
# ----------------------------------------
# Depth is ``-z`` in metres TVDSS. The first map is the top seal in 25 m contours with the wells.

# %%
depth_seal = -z_top_seal
fig, ax = plt.subplots()
levels = np.arange(np.floor(np.nanmin(depth_seal) / 25) * 25,
                   np.nanmax(depth_seal) + 25, 25)
cf = ax.contourf(GX, GY, depth_seal, levels=levels)
ax.plot(wells.X, wells.Y, "^", color="tab:red", markeredgecolor="k", label="wells")
ax.contour(GX, GY, trap.astype(float), levels=[0.5], colors="k", linewidths=1)
ax.set_aspect("equal")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.ticklabel_format(useOffset=False, style="plain")
ax.set_title("Depth to top seal (m TVDSS), closure outline in black")
fig.colorbar(cf, label="depth (m)")
ax.legend(loc="upper right", frameon=True)
plt.show()

# %%
# The seal thickness is the vertical distance between the top seal and the top reservoir.
# The two numbers that matter are the shallowest seal depth inside the closure and the thinnest seal.

# %%
thickness = z_top_seal - z_top_res
fig, ax = plt.subplots()
cf = ax.contourf(GX, GY, thickness, levels=12)
ax.contour(GX, GY, trap.astype(float), levels=[0.5], colors="k", linewidths=1)
ax.set_aspect("equal")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.ticklabel_format(useOffset=False, style="plain")
ax.set_title("Caprock thickness (m), closure outline in black")
fig.colorbar(cf, label="thickness (m)")
plt.show()

# %%
# For storage, the shallowest seal inside the closure decides whether the CO2 stays dense.
# The thinnest caprock there is the weakest place of the seal.

# %%

# rule of thumb: CO2 is dense (supercritical) below about 800 m
MIN_DENSE_DEPTH = 800.0
shallowest = depth_seal[trap].min()
verdict = "deeper" if shallowest > MIN_DENSE_DEPTH else "SHALLOWER"
print(f"shallowest top seal inside the closure: {shallowest:.0f} m "
      f"({verdict} than {MIN_DENSE_DEPTH:.0f} m)\n"
      f"minimum caprock thickness inside the closure: {thickness[trap].min():.0f} m")

# %%
# Top reservoir, trap, crest and spill point
# ------------------------------------------

# %%
def mark_crest_and_spill(ax):
    """Star at the crest and triangle at the spill point, labelled with their depth."""
    ax.plot(*crest_xy, "*", color="k", markersize=14, markeredgecolor="w",
            label=f"crest {-z_top_res[crest_cell]:.0f} m")
    ax.plot(*spill_xy, "rv", markersize=10, markeredgecolor="k",
            label=f"spill point {-spill_z:.0f} m")


# %%
# The map shows the depth of the top reservoir with the trap on it.

# %%
depth_res = -z_top_res
fig, ax = plt.subplots()
cf = ax.contourf(GX, GY, depth_res, levels=np.arange(1500, 2025, 25), extend="both")
ax.contourf(GX, GY, trap.astype(float), levels=[0.5, 1.5], colors=["tab:red"],
            alpha=0.35)
ax.contour(GX, GY, trap.astype(float), levels=[0.5], colors="k", linewidths=2)
mark_crest_and_spill(ax)
ax.set_aspect("equal")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.ticklabel_format(useOffset=False, style="plain")
ax.set_title("Depth to top reservoir (m TVDSS) with the trap shaded")
fig.colorbar(cf, label="depth (m)")
ax.legend(loc="upper left")
plt.show()

# %%
# A section through crest and spill
# ---------------------------------
# The section samples the three depth maps along the straight line from the crest to the
# spill point, and a little beyond. Inside the closure, the part of the reservoir above the
# spill level can hold CO2. Beyond the saddle the top reservoir rises again, but that ground is
# outside the closure and is not filled. The closure is sampled from the trap mask along the line.

# %%
from scipy.interpolate import RegularGridInterpolator

line = np.linspace(0, 1.4, 200)
sx = crest_xy[0] + line * (spill_xy[0] - crest_xy[0])
sy = crest_xy[1] + line * (spill_xy[1] - crest_xy[1])
dist = line * np.hypot(spill_xy[0] - crest_xy[0], spill_xy[1] - crest_xy[1])


def along(zmap, **kwargs):
    interpolator = RegularGridInterpolator((gx, gy), zmap, bounds_error=False, **kwargs)
    return interpolator(np.column_stack([sx, sy]))


s_seal, s_top, s_base = (along(z) for z in (z_top_seal, z_top_res, z_base_res))
in_trap = along(trap.astype(float), method="nearest", fill_value=0) > 0.5

# %%
# The shaded area is what the trap can hold along this line: inside the closure, between
# the top reservoir and the deeper of the spill level and the reservoir base.

# %%
fig, ax = plt.subplots()
ax.plot(dist, s_seal, label="top seal")
ax.plot(dist, s_top, label="top reservoir")
ax.plot(dist, s_base, label="base reservoir")
ax.axhline(spill_z, color="k", linestyle="--", label=f"spill level {-spill_z:.0f} m")
ax.fill_between(dist, np.maximum(s_base, spill_z), s_top,
                where=in_trap & (s_top > spill_z),
                alpha=0.4, label="CO2-filled")
ax.set_xlabel("Distance from the crest (m)")
ax.set_ylabel("Elevation (m, negative below sea level)")
ax.set_title("Section from the crest through the spill point")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
plt.show()

# %%
# Numbers: closure, GRV and a first capacity
# ------------------------------------------
# For each trap cell the CO2 column is the part of the reservoir above the spill level:
# the smaller of (top reservoir minus spill level) and (the reservoir thickness). GRV
# is the sum of these columns times the cell area. A reservoir column is therefore
# never counted below the base of the reservoir. The capacity is a *screening number*: it assumes the
# whole trap fills to the spill point, and it ignores dissolution, residual trapping
# outside the trap, pressure limits and the uncertainty of the surfaces.

# %%
assumptions = pd.Series(
    {"net-to-gross": 0.8, "porosity": 0.22, "irreducible water saturation": 0.25,
     "CO2 density (kg/m3)": 650.0}, name="assumption")
assumptions

# %%
cell_area = DX * DY
column = np.clip(np.minimum(z_top_res - spill_z, z_top_res - z_base_res), 0, None)
grv = np.nansum(column[trap]) * cell_area                        # m3
pore_volume = grv * assumptions["net-to-gross"] * assumptions["porosity"]
capacity_mt = (pore_volume * (1 - assumptions["irreducible water saturation"])
               * assumptions["CO2 density (kg/m3)"] / 1e9)

# %%
# One table collects the geometry of the trap and the volumes.

# %%
results = pd.Series({
    "crest depth (m TVDSS)": -z_top_res[crest_cell],
    "crest easting (m)": crest_xy[0], "crest northing (m)": crest_xy[1],
    "spill depth (m TVDSS)": -spill_z,
    "spill easting (m)": spill_xy[0], "spill northing (m)": spill_xy[1],
    "closure height (m)": z_top_res[crest_cell] - spill_z,
    "closure area (km2)": trap.sum() * cell_area / 1e6,
    "GRV (million m3)": grv / 1e6,
    "pore volume (million m3)": pore_volume / 1e6,
    "CO2 capacity (Mt)": capacity_mt,
}, name="value")
results.round(1).to_frame()

# %%
# How accurate is this? A check against the truth
# -----------------------------------------------
# The data are synthetic, so the analytic top reservoir is known. The same function, on the same
# 100 m grid, gives the answer GemPy should reproduce. With real data there is no such reference:
# this comparison shows what the method itself costs.

# %%
z_true = true_top_reservoir(GX, GY)
t_spill, t_cell, t_crest, _ = find_spill(z_true)
t_trap = find_trap(z_true, t_spill, t_crest)
t_xy = (float(gx[t_cell[0]]), float(gy[t_cell[1]]))
comparison = pd.DataFrame(
    {"GemPy map": [-spill_z, trap.sum() * cell_area / 1e6, *spill_xy],
     "analytic": [-t_spill, t_trap.sum() * cell_area / 1e6, *t_xy]},
    index=["spill depth (m TVDSS)", "closure area (km2)", "spill easting (m)",
           "spill northing (m)"])
comparison.round(1)

# %%
apart = np.hypot(spill_xy[0] - t_xy[0], spill_xy[1] - t_xy[1])
print(f"spill points are {apart:.0f} m apart; "
      f"spill depths differ by {abs(spill_z - t_spill):.1f} m")

# %%
# The spill **depth** agrees to a fraction of a metre, although the spill point sits a few
# hundred metres from the true one: along the flat saddle east of the dome, a small
# change in height moves the spill point a long way. The closure **area** differs
# by about half a square kilometre. The next cell shows how sensitive the area is to
# the spill level itself, by recomputing the trap a few metres above the spill level.

# %%
sensitivity = pd.Series(
    {f"spill level + {dz} m": find_trap(
        z_top_res, spill_z + dz, crest_cell).sum() * cell_area / 1e6
     for dz in (0, 2, 5, 10)}, name="closure area (km2)")
sensitivity.round(2).to_frame()

# %%
# Raising the level by 10 m, 2.5 times the noise of the picks, takes a quarter off the closure area
# (7.6 to 5.7 km2 in the run that produced this page). On real data the depth
# conversion of a top-reservoir map is often uncertain by tens of metres, so a shift of 10 m in
# the spill level is realistic. Treat the spill depth as the robust
# result and the closure area as the sensitive one. Report the area as a range, not as
# a single number.

# %%
# Hand-off: GeoTIFF and closure outline
# -------------------------------------
# The depth map goes to a GeoTIFF with ``rasterio``. The grid has cell *centres* at
# ``gx`` and ``gy``, so the raster origin is half a cell outside them. GeoTIFF rows run
# from north to south, so the array is flipped: row 0 is the northernmost row. The closure
# goes to a GeoPackage as a polygon, traced from the trap mask with ``rasterio.features.shapes``.

# %%
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import shape

CRS = "EPSG:32631"
transform = from_origin(gx[0] - DX / 2, gy[-1] + DY / 2, DX, DY)
# [row north->south, col west->east]
raster = (-z_top_res).T[::-1].astype("float32")
tif = WORK / "top_reservoir_depth.tif"
with rasterio.open(tif, "w", driver="GTiff", height=raster.shape[0],
                   width=raster.shape[1],
                   count=1, dtype="float32", crs=CRS, transform=transform,
                   nodata=np.nan) as dst:
    dst.write(raster, 1)

# %%
# The outline is made from the same trap mask and written with the same CRS.

# %%
mask_img = trap.T[::-1].astype("uint8")
traced = shapes(mask_img, mask=mask_img.astype(bool), transform=transform)
polygons = [shape(g) for g, value in traced if value == 1]
gpkg = WORK / "closure.gpkg"
gpd.GeoDataFrame({"name": ["closure"] * len(polygons)}, geometry=polygons,
                 crs=CRS).to_file(gpkg, driver="GPKG")

# %%
# Both files are read back and compared with the arrays in memory.

# %%
with rasterio.open(tif) as src:
    back = src.read(1)
    header = (f"CRS: {src.crs} | size: {src.width} x {src.height} "
              f"| nodata: {src.nodata}")
    cx_f, cy_f = (float(c) for c in src.xy(*src.index(*crest_xy)))
outline = gpd.read_file(gpkg)
print(header,
      f"cell centre of the crest in the file: ({cx_f:.0f}, {cy_f:.0f}) "
      f"| crest: ({crest_xy[0]:.0f}, {crest_xy[1]:.0f})",
      f"max difference to the array (m): {float(np.nanmax(np.abs(back - raster)))}",
      f"polygons: {len(outline)} | outline area: {outline.area.sum() / 1e6:.2f} km2 "
      f"| closure area: {trap.sum() * cell_area / 1e6:.2f} km2",
      sep="\n")
assert abs(outline.area.sum() - trap.sum() * cell_area) <= cell_area

# %%
# The outline polygon follows cell edges, so its area equals the cell count times the cell area.

# %%

# sphinx_gallery_start_ignore
import shutil

shutil.rmtree(WORK, ignore_errors=True)
# sphinx_gallery_end_ignore

# %%
# Built with
# -----------
# The GeoTIFF and GeoPackage output depends on the versions of ``rasterio``, GDAL and
# ``geopandas``. Compare these versions against your own environment.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "numpy", "scipy", "pandas", "rasterio",
            "geopandas", "shapely")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# %%
# Pitfalls
# --------
# * **The closure must be inside the model.** A spill point on the edge means the structure
#   continues beyond the data. The page checks this; do the same with your own extent.
# * **Spill depends on grid spacing and on the surface.** A finer grid, a different
#   refinement or another set of picks moves the saddle. To see by how much, repeat the
#   spill calculation over realisations of the surface, as in
#   :ref:`sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py`.
# * **Faults.** A closure bounded by a fault needs a decision on fault seal (juxtaposition,
#   shale smear), which this page does not take.
# * **Connectivity.** 8-connected flooding treats two cells that touch only at a corner as
#   connected, so it can find a leak path that the 4-connected rule misses. It gives a spill that
#   is shallower or equal and a smaller closure, the conservative choice for containment. The
#   4-connected rule used here can overstate the closure. The page prints both spill levels (they agree on this map);
#   running both and reporting the shallower one is the cautious approach.
# * **Volumes of a unit** between meshed surfaces are covered by
#   :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py`. The same hand-off with
#   other formats is in :ref:`sphx_glr_how_to_outputs_e05_export_formats.py`, and
#   the surfaces are explained in :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`.
#   A well-based view of the same inputs: :ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py`.

# sphinx_gallery_thumbnail_number = 3
