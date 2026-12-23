"""
Ground Conditions Along a Tunnel Alignment
==========================================

Unit at tunnel level, depth to rockhead, rock cover and the fault crossing, by chainage

A tunnel route is a line in a GIS layer, and the questions about it are asked by chainage:
what rock is the tunnel in, how deep is the rockhead, how much rock lies above the crown,
and where does the route cross a fault. This page reads an alignment (GeoPackage), a ground
model (GeoTIFF) and four site-investigation tables (CSV), models superficial deposits over
faulted bedrock, and answers those questions with one computation. It ends with a long
section, an interval table and a GeoPackage of route segments by unit.

The site is **synthetic**, written by the hidden cell below, so that the answer is known.
Terms such as *surface points* and *orientations* are defined in the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 30 s`

   .. code-block:: bash

      pip install geopandas shapely rasterio scipy

   **Beyond core GemPy:** ``geopandas`` and ``shapely`` (alignment layer, route
   segments), ``rasterio`` (DEM GeoTIFF), ``scipy`` (nearest cell of the fault block),
   ``matplotlib`` and ``pandas`` (figures and tables)
"""

# %%
import shutil
import tempfile
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.ops import substring

import gempy as gp

# %%
# The site data
# -------------
# A tunnel designer receives six files: ``alignment.gpkg`` (layer ``centreline``),
# ``dem.tif``, ``boreholes_collars.csv``, ``boreholes_logs.csv``, ``bedding.csv`` and
# ``fault.csv``. They sit in a temporary folder that the next, hidden, cell fills. Nothing is
# written into the documentation source tree, and the folder is small. All coordinates are in
# metres, in EPSG:25832.
#
# The hidden cell defines one function, ``true_unit(x, y, z)``, the "real ground":
# 40 m of throw on a fault that strikes 020 and dips 70 degrees to the ESE, three bedrock
# units dipping 18 degrees to the SE above a basement, and superficial deposits with a buried
# valley. The DEM, the borehole logs, the bedding measurements and the fault trace are all
# derived from it, with noise. The model never sees the function.

# %%

# sphinx_gallery_start_ignore
from scipy.ndimage import gaussian_filter
from rasterio.transform import from_origin
from shapely.geometry import LineString

data_dir = Path(tempfile.mkdtemp(prefix="gempy_tunnel_"))
rng = np.random.default_rng(42)

# ground: 10 m DEM, 260 x 100 cells
cx = 512000 + 10 * (np.arange(260) + 0.5)
cy = 5403000 - 10 * (np.arange(100) + 0.5)
gx, gy = np.meshgrid(cx, cy)
dem_values = (400 + 110 * np.exp(-((gx - 512900) / 450) ** 2) - 35 * np.exp(
    -((gx - 513800) / 120) ** 2)
              + 0.02 * (gy - 5402500)
              + gaussian_filter(rng.normal(size=gx.shape), 3) * 1.5).astype("float32")
with rasterio.open(data_dir / "dem.tif", "w", driver="GTiff", height=100, width=260,
                   count=1,
                   dtype="float32", crs="EPSG:25832",
                   transform=from_origin(512000, 5403000, 10, 10)) as dst:
    dst.write(dem_values, 1)


def ground(x, y):
    col = np.clip(((np.asarray(x) - 512000) / 10).astype(int), 0, 259)
    row = np.clip(((5403000 - np.asarray(y)) / 10).astype(int), 0, 99)
    return dem_values[row, col].astype(float)


# superficial deposits: thickness (rockhead depth) in metres, with a buried valley near x = 513800
thickness_noise = rng.normal(size=60)


def rockhead_depth(x):
    return (3 + 4 * (1 + np.sin((x - 512000) / 180)) + 25 * np.exp(
        -((x - 513800) / 150) ** 2)
            + np.interp(x, np.linspace(512000, 514600, 60), thickness_noise))


# bedrock: three units dipping 18 deg towards 135, normal fault F1 (strike 020, dip 70 ESE, 40 m throw)
dip_f, dipdir_f = np.radians(70), np.radians(110)
n_fault = np.array([np.sin(dip_f) * np.sin(dipdir_f), np.sin(dip_f) * np.cos(dipdir_f),
                    np.cos(dip_f)])
fault_origin = np.array([513494.0, 5402622.0, 395.0])
THROW = 40.0
dip_b, dipdir_b = np.radians(18), np.radians(135)
n_bed = np.array([np.sin(dip_b) * np.sin(dipdir_b), np.sin(dip_b) * np.cos(dipdir_b),
                  np.cos(dip_b)])
# at (513000, 5402500)
bottoms = {"sandstone": 460.0, "mudstone": 425.0, "limestone": 345.0}


def fault_side(x, y, z):
    """Positive on the hanging wall (east) of F1."""
    return n_fault[0] * (x - fault_origin[0]) + n_fault[1] * (y - fault_origin[
        1]) + n_fault[2] * (z - fault_origin[2])


def bedrock_unit(x, y, z):
    # the hanging wall is 40 m lower
    z_ref = np.where(fault_side(x, y, z) > 0, z + THROW, z)
    height = z_ref + (n_bed[0] * (x - 513000) + n_bed[1] * (y - 5402500)) / n_bed[2]
    unit = np.full(np.shape(x), "basement", dtype=object)
    for name in ("limestone", "mudstone", "sandstone"):
        unit = np.where(height > bottoms[name], name, unit)
    return unit


def true_unit(x, y, z):
    """The unit at x, y, z: 'air', 'superficial_deposits', a bedrock unit or 'basement'."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    unit = np.where(z > ground(x, y) - rockhead_depth(x), "superficial_deposits",
                    bedrock_unit(x, y, z))
    return np.where(z > ground(x, y), "air", unit)


# alignment: three vertices, invert falls from 345 m to 330 m
route = LineString([(512200, 5402300), (513300, 5402650), (514350, 5402500)])
gpd.GeoDataFrame({"name": ["Tunnel A"]}, geometry=[route], crs="EPSG:25832").to_file(
    data_dir / "alignment.gpkg", layer="centreline", driver="GPKG")


def invert_level(ch):
    return 345.0 - 15.0 * ch / route.length


# 14 vertical boreholes every ~160 m, up to 30 m off the line, to 40 m below the invert
collar_rows, log_rows = [], []
for k, ch in enumerate(np.linspace(80, route.length - 80, 14)):
    here, ahead = route.interpolate(ch), route.interpolate(ch + 1)
    tangent = np.array([ahead.x - here.x, ahead.y - here.y])
    tangent /= np.hypot(*tangent)
    offset = rng.uniform(-30, 30)
    x, y = here.x - offset * tangent[1], here.y + offset * tangent[0]
    z, name = float(ground(x, y)), f"BH{k + 1:02d}"
    collar_rows.append((name, round(x, 1), round(y, 1), round(z, 1)))
    z_end = invert_level(ch) - 40
    zz = np.arange(z, z_end, -0.1)
    units = true_unit(np.full(zz.shape, x), np.full(zz.shape, y), zz - 0.05)
    first = np.r_[0, np.nonzero(units[1:] != units[:-1])[0] + 1]
    bottoms_m = np.r_[z - zz[first[1:]], z - z_end]
    # logging error on each contact
    bottoms_m[:-1] += rng.normal(0, 0.3, len(bottoms_m) - 1)
    top_m = 0.0
    for i, bottom_m in zip(first, bottoms_m):
        log_rows.append((name, round(top_m, 2), round(bottom_m, 2), units[i]))
        top_m = round(bottom_m, 2)
pd.DataFrame(collar_rows, columns=["hole_id", "x", "y", "z"]).to_csv(
    data_dir / "boreholes_collars.csv", index=False)
pd.DataFrame(log_rows, columns=["hole_id", "from_m", "to_m", "unit"]).to_csv(
    data_dir / "boreholes_logs.csv", index=False)

# 10 bedding measurements on bedrock outcrops, 135/18 with 4 degrees of scatter
bedding_rows = []
while len(bedding_rows) < 10:
    ch, offset = rng.uniform(100, route.length - 100), rng.uniform(-200, 200)
    here = route.interpolate(ch)
    x, y = here.x + 0.3 * offset, here.y + 0.9 * offset
    z = float(ground(x, y))
    unit = str(bedrock_unit(x, y, z - 0.5))
    if unit != "basement":
        bedding_rows.append((
            round(x, 1), round(y, 1), round(z, 1), round(135 + rng.normal(0, 4), 1),
                             round(18 + rng.normal(0, 4), 1), unit))
pd.DataFrame(bedding_rows,
             columns=["x", "y", "z", "dip_direction", "dip", "unit"]).to_csv(
    data_dir / "bedding.csv", index=False)

# fault F1: six mapped trace points on the ground, two dip measurements (110/70)
strike = np.array([np.sin(np.radians(20)), np.cos(np.radians(20))])
trace = []
for t in np.linspace(-380, 380, 6):
    xy, z = fault_origin[:2] + t * strike, fault_origin[2]
    # find where the plane meets the ground
    for _ in range(30):
        xy = fault_origin[:2] + t * strike - n_fault[2] * (z - fault_origin[
            2]) * n_fault[:2] / (n_fault[:2] @ n_fault[:2])
        z = float(ground(*xy))
    trace.append((round(xy[0], 1), round(xy[1], 1), round(z, 1)))
fault_rows = [(*p, np.nan, np.nan, "trace") for p in trace]
fault_rows += [(*trace[1], 110.0, 70.0, "measurement"),
               (*trace[4], 110.0, 70.0, "measurement")]
pd.DataFrame(fault_rows,
             columns=["x", "y", "z", "dip_direction", "dip", "kind"]).to_csv(
    data_dir / "fault.csv", index=False)
# sphinx_gallery_end_ignore

# %%
# Reading the files
# -----------------
# The files are read the way you would read your own: the alignment with ``geopandas``,
# the DEM with ``rasterio``, the tables with ``pandas``.

# %%
centreline = gpd.read_file(data_dir / "alignment.gpkg", layer="centreline")
route_line = centreline.geometry.iloc[0]
route_table = centreline[["name"]].assign(
    length_m=round(route_line.length, 1), crs=str(centreline.crs))

with rasterio.open(data_dir / "dem.tif") as dem:
    dem_elevation = dem.read(1)
    dem_info = (f"DEM cells: {dem.shape} cell size: {dem.res} "
                f"bounds: {tuple(dem.bounds)}")
print(route_table.to_string(index=False), dem_info,
      f"ground elevation: {dem_elevation.min():.1f} to "
      f"{dem_elevation.max():.1f} m", sep="\n")

# %%
# The four site-investigation tables are plain CSV. The first rows of the logs show
# their layout: one row per interval, with its depths below the collar.

# %%
collars = pd.read_csv(data_dir / "boreholes_collars.csv")
logs = pd.read_csv(data_dir / "boreholes_logs.csv")
bedding = pd.read_csv(data_dir / "bedding.csv")
fault = pd.read_csv(data_dir / "fault.csv")
logs.head(8)

# %%
# The alignment is 2.2 km long. The tunnel itself is not in any of the files: its invert is
# set here at 345 m at chainage 0 and 330 m at the end, and the crown is 9 m above the
# invert (a 9 m high bore).

# %%
tunnel_height = 9.0


def invert_at(chainage):
    return 345.0 - 15.0 * chainage / route_line.length


# %%
# Logs to surface points
# ----------------------
# This is the method of :ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py`, applied
# to a model with two kinds of contact. A GemPy surface point marks the **bottom** of a unit.
#
# * **Rockhead** is the bottom of ``superficial_deposits``: collar elevation minus the
#   ``to_m`` of that interval. Every hole has one.
# * The **bottom of each bedrock unit** is the ``to_m`` of its interval, but only where
#   another unit follows in the same hole. The last interval ends where drilling stopped,
#   which is not a contact.

# %%
logs = logs.sort_values(["hole_id", "from_m"]).merge(collars, on="hole_id")
logs["next_unit"] = logs.groupby("hole_id")["unit"].shift(-1)
logs["z_bottom"] = logs["z"] - logs["to_m"]

is_rockhead = logs["unit"] == "superficial_deposits"
is_bedrock_contact = ~is_rockhead & logs["next_unit"].notna()
contacts = logs[is_rockhead | is_bedrock_contact][[
    "hole_id", "x", "y", "z_bottom", "unit"]]
contacts = contacts.rename(columns={"z_bottom": "z"})
contacts.groupby("unit").size().rename("surface points")

# %%
# There is no point for ``basement``: it is the rock below the lowest surface and GemPy
# adds it. Not every unit is seen on both sides of the fault, which matters later. To say
# which holes give a contact of each bedrock unit east (hanging wall) or west (footwall) of
# the fault, each *contact* (not the collar) is classified against the fault plane: the plane
# through a mapped trace point with the measured 110/70 attitude. The plane's pole vector
# comes from the formula given in the next section; a positive signed distance means the
# hanging wall.

# %%
def pole_vector(dip_direction, dip):
    alpha, delta = np.radians(dip_direction), np.radians(dip)
    return np.column_stack([
        np.sin(delta) * np.sin(alpha), np.sin(delta) * np.cos(alpha), np.cos(delta)])


fault_pole = pole_vector(110.0, 70.0)[0]
fault_point = fault.loc[fault["kind"] == "measurement",
                        ["x", "y", "z"]].iloc[0].to_numpy(float)
bedrock_contacts = contacts[contacts["unit"] != "superficial_deposits"].copy()
bedrock_contacts["signed_distance_m"] = (
    (bedrock_contacts[["x", "y", "z"]].to_numpy() - fault_point) @ fault_pole).round(0)
bedrock_contacts["side"] = np.where(bedrock_contacts["signed_distance_m"] > 0, "east",
                                    "west")
bedrock_contacts.groupby(["unit", "side"])["hole_id"].apply(lambda s: ", ".join(s))

# %%
# Bedding and fault data
# ----------------------
# ``bedding.csv`` gives dip direction and dip of the bedding at ten outcrops, and the unit
# mapped there. GemPy takes an orientation as the pole of the surface, a vector pointing up
# and normal to the bed: for a dip direction :math:`\alpha` and a dip :math:`\delta`,
#
# * :math:`G_x = \sin\delta \, \sin\alpha`
# * :math:`G_y = \sin\delta \, \cos\alpha`
# * :math:`G_z = \cos\delta`
#
# (a horizontal bed gives :math:`(0, 0, 1)`). The same formula serves the two fault
# measurements, 110/70. The superficial deposits get one horizontal orientation, because
# their base is constrained by the fourteen rockhead points and not by any dip we can
# measure. It is placed at chainage 2000 m, on the flat plateau, where "horizontal" is
# true. Placed on the flank of the hill, the holes are still fitted, but past the last one
# (BH14) the extrapolated rockhead rises above the ground by several metres.

# %%
fault_trace = fault[fault["kind"] == "trace"]
fault_dips = fault[fault["kind"] == "measurement"]
flat = route_line.interpolate(2000)          # chainage 2000 m, on the flat plateau
flat_ground = float(dem_elevation[
    int((5403000 - flat.y) // 10), int((flat.x - 512000) // 10)])

orientation_rows = pd.concat([
    bedding[["x", "y", "z", "dip_direction", "dip", "unit"]],
    fault_dips[["x", "y", "z", "dip_direction", "dip"]].assign(unit="fault_F1"),
    pd.DataFrame({"x": [flat.x], "y": [flat.y], "z": [flat_ground - 10],
                  "dip_direction": [0.0],
                  "dip": [0.0], "unit": ["superficial_deposits"]}),
], ignore_index=True)
G = pole_vector(orientation_rows["dip_direction"], orientation_rows["dip"])
orientation_rows.assign(G_x=G[:, 0].round(3), G_y=G[:, 1].round(3),
                        G_z=G[:, 2].round(3)).tail(4)

# %%
# Building the model
# ------------------
# The surface points of the fault are its mapped trace. All tables go into one structural
# frame, and ``map_stack_to_surfaces`` (*stack* is an older name for a group) sorts the
# elements into three groups, **youngest first**:
#
# 1. ``Superficial``: ``superficial_deposits``, whose base is the rockhead. Its relation is
#    ``ERODE``, so it cuts whatever lies below.
# 2. ``Fault``: ``fault_F1``.
# 3. ``Bedrock``: sandstone, mudstone and limestone, over the automatic basement.

# %%
unit_ids = {"superficial_deposits": 1, "fault_F1": 2, "sandstone": 3, "mudstone": 4,
            "limestone": 5}
fault_points = fault_trace[["x", "y", "z"]].assign(unit="fault_F1")
all_points = pd.concat([contacts[["x", "y", "z", "unit"]], fault_points],
                       ignore_index=True)

surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=all_points["x"].to_numpy(), y=all_points["y"].to_numpy(),
    z=all_points["z"].to_numpy(),
    names=all_points["unit"].to_numpy(), name_id_map=unit_ids)
orientations = gp.data.OrientationsTable.from_arrays(
    x=orientation_rows["x"].to_numpy(), y=orientation_rows["y"].to_numpy(),
    z=orientation_rows["z"].to_numpy(),
    G_x=G[:, 0], G_y=G[:, 1], G_z=G[:, 2],
    names=orientation_rows["unit"].to_numpy(), name_id_map=unit_ids)
frame = gp.data.StructuralFrame.from_data_tables(surface_points, orientations)

# %%
# The model covers 2600 m by 1000 m around the route, from 250 to 560 m elevation,
# with a dense grid of cells 20 m wide and 5 m high.

# %%
geo_model = gp.create_geomodel(
    project_name="tunnel_alignment",
    extent=[512000, 514600, 5402000, 5403000, 250, 560],
    resolution=[130, 50, 62],
    refinement=1,
    structural_frame=frame)
gp.map_stack_to_surfaces(
    geo_model,
    {"Superficial": "superficial_deposits",
     "Fault": "fault_F1",
     "Bedrock": ("sandstone", "mudstone", "limestone")})

# %%
# The fault must offset the bedrock and not the superficial deposits, which are younger
# than the fault and lie over it. ``set_is_fault`` marks the group, and the relation matrix
# is then set explicitly, as in :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py`.
# A ``True`` in row *i*, column *j* means that the fault in group *i* offsets group *j*.
# (The matrix is printed only after it has been set; see the
# :doc:`/guides/geological_relations` guide for the rules.)

# %%
gp.set_is_fault(geo_model, ["Fault"])
gp.set_fault_relation(geo_model.structural_frame, np.array([[0, 0, 0],
                                                            [0, 0, 1],
                                                            [0, 0, 0]]))
group_names = [group.name for group in geo_model.structural_frame.structural_groups]
pd.DataFrame(geo_model.structural_frame.fault_relations, index=group_names,
             columns=group_names)

# %%
# Stations and one computation
# ----------------------------
# The questions are answered along a line, so we ask the model there and only there.
# **Stations** are points every 5 m along the alignment (``shapely``'s ``interpolate``).
# From them we build five named runs of points, a *custom grid* with named segments:
#
# * ``long_section``: every station at every 2 m of elevation from 250 to 540 m, about
#   65 000 points, for the long section.
# * ``axis``, ``crown`` and ``invert``: one point per station at the middle, top and bottom
#   of the tunnel.
# * ``holes``: a vertical column every 0.5 m at each of the fourteen collars, to compare the
#   model with the logs exactly where they were drilled.
#
# All five go into **one** ``set_custom_grid`` call. With ``reset=False``, the default, the
# dense grid stays active, which the fault crossing needs. Calling
# ``compute_model_at`` instead would replace the active grids with the custom grid, as
# :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` explains.

# %%
step = 5.0
chainage = np.arange(0, route_line.length, step)
stations = [route_line.interpolate(d) for d in chainage]
sx = np.array([p.x for p in stations])
sy = np.array([p.y for p in stations])
station_ground = np.array([
    dem_elevation[int((5403000 - y) // 10), int((x - 512000) // 10)] for x,
    y in zip(sx, sy)])
invert = invert_at(chainage)
crown = invert + tunnel_height

# %%
# The runs of points follow from the stations and two sets of elevations, one for the
# section and a finer one for the boreholes.

# %%
z_levels = np.arange(250, 540.1, 2.0)
z_hole = np.arange(250, 540.1, 0.5)

long_xyz = [np.repeat(sx, len(z_levels)), np.repeat(sy, len(z_levels)),
            np.tile(z_levels, len(chainage))]
hole_xyz = [np.repeat(collars["x"], len(z_hole)), np.repeat(collars["y"], len(z_hole)),
            np.tile(z_hole, len(collars))]
segments = {
    "long_section": np.column_stack(long_xyz),
    "axis": np.column_stack([sx, sy, invert + tunnel_height / 2]),
    "crown": np.column_stack([sx, sy, crown]),
    "invert": np.column_stack([sx, sy, invert]),
    "holes": np.column_stack(hole_xyz),
}

# %%
# One call registers all the runs; the printout gives the number of points of each.

# %%
gp.set_custom_grid(geo_model.grid, segments)
print({name: len(xyz) for name, xyz in segments.items()},
      f"active grids: {geo_model.grid.active_grids!s}", sep="\n")

# %%
# The computation is the slow part of the page: about 20 s on a CPU, mostly for the dense
# grid and the 65 000 points of the long section.

# %%
solutions = gp.compute_model(geo_model)

# %%
# The result for the custom grid is one array of lithology ids, in the order of the
# segments. ``custom_grid.split`` cuts it back into the named runs. The ids are floats, so
# we round them. The id *k* is the element ``structural_elements_filtered[k - 1]``; the list
# includes the fault element, which never appears in the lithology, and ends with the
# basement.

# %%
custom_ids = geo_model.grid.custom_grid.split(np.rint(
    solutions.raw_arrays.custom).astype(int))
long_section = custom_ids["long_section"].reshape(len(chainage), len(z_levels))
axis_id, crown_id = custom_ids["axis"], custom_ids["crown"]
holes_ids = custom_ids["holes"].reshape(len(collars), len(z_hole))

elements = geo_model.structural_frame.structural_elements_filtered
id_names = {k + 1: e.name for k, e in enumerate(elements)}
id_colors = {k + 1: e.color for k, e in enumerate(elements)}
print(id_names)

# %%
# Rockhead is the elevation at which a column changes from bedrock to superficial deposits.
# The superficial deposits erode everything above their base, so everything above it up to
# the top of the section is id 1. On a grid the contact lies somewhere between the highest
# node in rock and the node above it, so we take the **midpoint**; the result is good to
# half the vertical step, 1 m for the 2 m long section.

# %%
def rockhead_elevation(ids, levels):
    """Rockhead of each column of ids (last axis: ascending levels)."""
    # ids 1 and 2 are superficial deposits and the fault
    in_rock = ids >= 3
    top = in_rock.shape[-1] - 1 - np.argmax(in_rock[..., ::-1], axis=-1)
    half_step = (levels[1] - levels[0]) / 2
    return np.where(in_rock.any(axis=-1), levels[top] + half_step, np.nan)


rockhead = rockhead_elevation(long_section, z_levels)
rockhead_depth_modelled = station_ground - rockhead
print(f"depth to rockhead along the route: {np.nanmin(rockhead_depth_modelled):.1f} to "
      f"{np.nanmax(rockhead_depth_modelled):.1f} m")

# %%
# Where the route crosses the fault
# ---------------------------------
# GemPy computes the fault on the dense grid as a block with two values, one on each
# side. Where it changes along the axis is the crossing. The dense cells here are 20 m
# wide, so the chainage is good to about 10 to 20 m.

# %%
dense_xyz = geo_model.grid.dense_grid.values
_, nearest_cell = cKDTree(dense_xyz).query(segments["axis"])
fault_block = solutions.raw_arrays.fault_block[nearest_cell]
crossings = np.nonzero(fault_block[1:] != fault_block[:-1])[0]
fault_chainage = float(np.mean([chainage[i] + step / 2 for i in crossings]))
print(f"crossings: {len(crossings)}, mean chainage {fault_chainage:.0f} m")

# %%
# Figure 1: the long section
# --------------------------
# The section is chainage against elevation. Units are filled with their model colours,
# and the part above the ground is left blank. Boreholes within 50 m of the line are
# drawn as logs at their projected chainage, the tunnel outline is the hatched band between
# invert and crown, and the dashed vertical line marks where the axis meets the fault. F1 dips
# 70 degrees to the east-south-east, so above and below the tunnel level the fault trace in the
# section is displaced from that line; the offset of the units in the fill shows it.

# %%
ids_present = sorted(id_colors)
cmap = ListedColormap([id_colors[k] for k in ids_present])
norm = BoundaryNorm(np.array(ids_present + [ids_present[-1] + 1]) - 0.5, cmap.N)

below_ground = z_levels[None, :] <= station_ground[:, None]
section = np.ma.masked_where(~below_ground, long_section)

near = collars.assign(
    ch=[route_line.project(Point(x, y)) for x, y in zip(collars["x"], collars["y"])],
    dist=[route_line.distance(Point(x, y))
          for x, y in zip(collars["x"], collars["y"])],
).query("dist <= 50")
name_to_color = {name: id_colors[k] for k, name in id_names.items()}

# %%
# A borehole log is a stack of thick lines, one for each logged interval, in the
# colour of its unit and with a black outline.

# %%
def draw_boreholes(ax):
    for hole in near.itertuples():
        for row in logs[logs["hole_id"] == hole.hole_id].itertuples():
            top, bottom = hole.z - row.from_m, hole.z - row.to_m
            ax.vlines(hole.ch, bottom, top, colors="black", linewidth=9)
            ax.vlines(hole.ch, bottom, top, colors=name_to_color[row.unit], linewidth=6)
        ax.text(hole.ch, hole.z + 6, hole.hole_id, rotation=90,
                ha="center", va="bottom")


# %%
# The layers of the figure go from back to front: unit fill, ground, rockhead, tunnel,
# boreholes and the fault.

# %%
fig, ax = plt.subplots()
ax.pcolormesh(chainage, z_levels, section.T, cmap=cmap, norm=norm, shading="nearest")
ax.plot(chainage, station_ground, color="black", linewidth=1.2, label="ground (DEM)")
ax.plot(chainage, rockhead, color="white", linewidth=1.5, linestyle="-",
        label="rockhead (model)",
        path_effects=[pe.withStroke(linewidth=3, foreground="black")])
ax.fill_between(chainage, invert, crown, facecolor="none", edgecolor="black",
                linewidth=1.5, hatch="///", label="tunnel")
draw_boreholes(ax)
# where the axis meets F1
ax.axvline(fault_chainage, color="black", linestyle="--", linewidth=1)
ax.text(fault_chainage - 15, 536, f"fault F1, ch {fault_chainage:.0f} m", va="top",
        ha="right")
# sphinx_gallery_start_ignore
ax.set_xlabel("chainage (m)")
ax.set_ylabel("elevation (m)")
ax.set_ylim(250, 540)
ax.set_xlim(0, route_line.length)
legend_units = [plt.Rectangle((0, 0), 1, 1, facecolor=id_colors[k], edgecolor="black")
                for k in ids_present if k != 2]
unit_legend = ax.legend(legend_units, [id_names[k] for k in ids_present if k != 2],
                        loc="upper right", title="unit", ncol=2)
ax.add_artist(unit_legend)
ax.legend(loc="upper left")
ax.set_title("Long section along Tunnel A (vertical scale exaggerated)")
# sphinx_gallery_end_ignore
plt.show()

# %%
# Reading the section: the tunnel starts in basement, passes into limestone and then a
# short stretch of mudstone, and crosses the fault into sandstone. The units dip to the
# south-east, so along this east-trending route their apparent dip is down-chainage and the tunnel meets younger units as it
# goes. Near chainage 1650 m the route goes under a buried valley, where the rockhead
# falls to about the level of the crown (the check against the truth below shows how much
# the model can be trusted there). The holes show the units only at fourteen places; the
# model gives where *between* the holes the tunnel changes unit, and where the fault
# throws the units 40 m.

# %%
# The interval table
# ------------------
# From the ``axis`` run we list the stretches in which the tunnel centre stays in one unit
# and in one cover class (runs of equal id and equal flag). For each stretch the table gives
# the minimum rock cover, that is rockhead minus crown elevation, and the length with the
# crown inside superficial deposits. The rock cover is only as exact as the 2 m grid
# (rockhead to about 1 m, see above), so a cover below 2 m is flagged as a possible *mixed
# face*: the model cannot say whether the crown is in rock or in soft ground.
# GemPy models a fault as a surface, not a zone, so the fault zone is added as a separate
# row, 20 m either side of the crossing; that width is an assumption of this page, not a
# model result. The 9 m threshold for rock cover is set here to one bore height; use your
# project's criterion.

# %%
rock_cover = rockhead - crown
crown_in_superficial = crown_id == 1
thin_cover_station = rock_cover < 9
run_key = axis_id * 2 + thin_cover_station
change = np.r_[0, np.nonzero(run_key[1:] != run_key[:-1])[0] + 1, len(run_key)]

# %%
# ``change`` holds the first station of every run, so each pair of neighbouring
# entries is one row of the table.

# %%
rows = []
for start, stop in zip(change[:-1], change[1:]):
    sel = slice(start, stop)
    rows.append({
        "from_ch": chainage[start],
        "to_ch": min(chainage[stop - 1] + step, route_line.length),
        "unit": id_names[axis_id[start]],
        "min_cover_m": np.nanmin(rock_cover[sel]),
        "crown_in_superficial_m": crown_in_superficial[sel].sum() * step,
    })
intervals = pd.DataFrame(rows)
intervals["length_m"] = intervals["to_ch"] - intervals["from_ch"]

# %%
# Each run gets the most serious flag that applies to it.

# %%
cover = intervals["min_cover_m"]
intervals["flag"] = np.where(
    intervals["crown_in_superficial_m"] > 0, "crown in superficial deposits",
    np.where(cover < 2, "crown within 2 m of rockhead (possible mixed face)",
             np.where(cover < 9, "rock cover < 9 m", "")))

# %%
# The fault zone row is added last and the table is sorted by chainage.

# %%
zone = pd.DataFrame([{
    "from_ch": fault_chainage - 20, "to_ch": fault_chainage + 20,
    "unit": "fault zone (F1 +/- 20 m)", "min_cover_m": np.nan,
    "crown_in_superficial_m": np.nan, "length_m": 40.0, "flag": "fault crossing"}])
interval_table = pd.concat([intervals, zone]).sort_values("from_ch").reset_index(
    drop=True)
interval_table.round(1)

# %%
# The total length in each unit, from the same stations. The fault zone row is left out of
# the sum, so that the lengths add up to the alignment:

# %%
intervals.groupby("unit")["length_m"].sum().sort_values(ascending=False).round(
    0).rename("length in unit (m)")

# %%
# The flagged lengths, counted station by station. Rock cover is rockhead minus the crown
# elevation, so a negative value means that the crown is at or above the rockhead:

# %%
flagged_super = crown_in_superficial.sum() * step
flagged_mixed = ((rock_cover < 2) & ~crown_in_superficial).sum() * step
flagged_cover = ((rock_cover < 9) & ~crown_in_superficial).sum() * step
print(f"crown in superficial deposits: {flagged_super:.0f} m",
      "crown in rock within 2 m of rockhead (possible mixed face): "
      f"{flagged_mixed:.0f} m",
      "crown in rock with less than 9 m of rock cover (including the above): "
      f"{flagged_cover:.0f} m", sep="\n")

# %%
# Check against the truth
# -----------------------
# Because the site is synthetic we can compare the model with the unit that the hidden
# function gives along the tunnel axis. A real project has no such check.

# %%
truth_at_axis = true_unit(sx, sy, invert + tunnel_height / 2)
model_at_axis = np.array([id_names[k] for k in axis_id])
agree = (truth_at_axis == model_at_axis).mean()
lines = [f"modelled unit equals the true unit at {agree:.0%} "
         f"of the {len(chainage)} stations"]
wrong = chainage[truth_at_axis != model_at_axis]
if len(wrong):
    lines.append(f"disagreement between chainage {wrong.min():.0f} and "
                 f"{wrong.max():.0f} m, {len(wrong) * step:.0f} m in all")
print(*lines, sep="\n")

# %%
# The truth also gives rock cover and the fault crossing. The true rockhead at each station
# is the ground minus the hidden thickness function; the true crown is in superficial deposits
# where ``true_unit`` says so.

# %%
true_cover = station_ground - rockhead_depth(sx) - crown
true_crown_super = true_unit(sx, sy, crown) == "superficial_deposits"
true_side = fault_side(sx, sy, invert + tunnel_height / 2)
true_fault_chainage = chainage[np.nonzero(np.diff(np.sign(true_side)))[0]] + step / 2
print(pd.DataFrame({
    "model": [flagged_super, flagged_cover + flagged_super, np.nanmin(rock_cover),
              fault_chainage],
    "truth": [true_crown_super.sum() * step, (true_cover < 9).sum() * step,
              true_cover.min(), true_fault_chainage[0]]},
    index=["crown in superficial deposits (m)", "rock cover < 9 m, all (m)",
           "minimum rock cover (m)",
           "fault crossing (ch, m)"]).round(1).to_string())

# %%
# **The model misses the soft ground.** It has the right unit along the whole axis and finds
# the fault to within a few metres, but it reports no superficial deposits at the crown,
# where the real ground has about 60 m of them, under the buried valley. For a tunnel this is
# the dangerous direction to be wrong in.
#
# The reason is the data. One hole, BH11, sees the valley, and it stands 12 m off the line. At
# its collar the model does put the crown in soft ground; on the axis the modelled rockhead
# is about 3 m higher, just above the crown. The sign to act on is in the table above: a
# minimum rock cover of 0.1 m, flagged as a possible mixed face. Read that flag as "drill
# here", not as "there is rock here".

# %%
# Figure 2: depth to rockhead
# ---------------------------
# Depth to rockhead is ground minus rockhead. The boreholes' own logged depth to rockhead is
# drawn as points. These holes are model *input*, so the model should pass close to them;
# the table below the figure gives the misfit. A match shows that the data were
# honoured, not that the model is right between the holes. The shaded bands are the
# stretches where the tunnel has less than 9 m of rock above the crown.

# %%
logged_rockhead = logs[logs["unit"] == "superficial_deposits"].merge(
    near[["hole_id", "ch"]], on="hole_id")
thin_cover = rock_cover < 9

# %%
# The depth axis points downwards, as in a borehole log.

# %%
fig, ax = plt.subplots()
ax.plot(chainage, rockhead_depth_modelled, label="rockhead depth (model)")
ax.scatter(logged_rockhead["ch"], logged_rockhead["to_m"], color="black", zorder=3,
           label="logged in boreholes")
ax.fill_between(chainage, 0, 1, where=thin_cover, transform=ax.get_xaxis_transform(),
                color="tab:red",
                alpha=0.25, label="rock cover < 9 m")
ax.set_ylim(45, -5)
ax.set_xlim(0, route_line.length)
ax.set_xlabel("chainage (m)")
ax.set_ylabel("depth below ground (m)")
ax.legend(loc="lower left", ncol=3)
plt.show()

# %%
# The modelled line and the logged points disagree by 2 to 4 m between chainage 900 and 1700
# (clearest at BH07, BH08, BH09 and BH11). Ground at the collar differs from the DEM at the nearest station by
# little (under 1.3 m, 2.4 m at BH07), so that is not the main cause. The main cause is
# that the rockhead is constrained only by holes about 9 to 25 m north of the line, and the
# modelled rockhead rises southwards across the line: on the line it sits 2 to 4 m higher than at
# those holes. The jagged look of the curve is the 2 m grid step, not geology. The honest
# misfit is taken at the collars. The ``holes`` segment
# of the custom grid gives the model in a column at each collar; the misfit is the modelled
# minus the logged rockhead *elevation*.

# %%
modelled_rockhead_at_holes = rockhead_elevation(holes_ids, z_hole)
logged_rockhead_z = (logs[logs["unit"] == "superficial_deposits"]
                     .drop_duplicates("hole_id").set_index("hole_id").pipe(lambda d: d[
                         "z"] - d["to_m"]))
misfit = pd.Series(modelled_rockhead_at_holes,
                   index=collars["hole_id"]) - logged_rockhead_z
misfit = misfit.rename("model - log (m)")
print(f"largest misfit {misfit.abs().max():.1f} m, "
      f"mean absolute misfit {misfit.abs().mean():.1f} m")
misfit.round(1).to_frame().T

# %%
# At the collars the model passes within about half a metre of the logs on average. Taking
# the midpoint on a 0.5 m vertical step accounts for up to 0.25 m of that; the rest is the
# interpolation not passing exactly through each logged point. It is largest at BH10 (-1.4 m)
# and BH11 (+1.45 m), where the rockhead changes fastest. The valley at chainage 1650 m is caught by a single hole,
# BH11, 12 m off the line. A narrow valley constrained by one hole is smoothed by the
# interpolation: depth and width are poorly known, which is a limit of the survey and not
# only of the model.

# %%
# Outputs
# -------
# Two files leave the page: the interval table as CSV and the route split by unit as a
# GeoPackage layer, each segment cut from the alignment with ``shapely.ops.substring``.
# Both are written to a temporary folder and read back.

# %%
out_dir = Path(tempfile.mkdtemp(prefix="gempy_tunnel_out_"))
interval_table.to_csv(out_dir / "tunnel_intervals.csv", index=False)

segments_gdf = gpd.GeoDataFrame(
    intervals[["unit", "from_ch", "to_ch"]],
    geometry=[substring(route_line, a, b) for a,
              b in zip(intervals["from_ch"], intervals["to_ch"])],
    crs=centreline.crs)
segments_gdf.to_file(out_dir / "route_by_unit.gpkg", layer="route_by_unit",
                     driver="GPKG")

# %%
# Reading both files back shows what the next person receives: the first rows of the
# table, then every route segment with the length of its geometry.

# %%
table_back = pd.read_csv(out_dir / "tunnel_intervals.csv").head(3)
back = gpd.read_file(out_dir / "route_by_unit.gpkg", layer="route_by_unit")
route_back = back.assign(length_m=back.geometry.length.round(0))
route_back = route_back.drop(columns="geometry")
print(table_back.to_string(index=False), route_back.to_string(index=False), sep="\n")

shutil.rmtree(out_dir)
shutil.rmtree(data_dir)

# %%
# Limits
# ------
# * The rockhead is constrained only along the corridor, by fourteen holes on one line. Use
#   this model for the route and not for a map of the whole site: a few tens of metres to
#   the side the rockhead is extrapolated, and in places it rises above the ground.
# * Weathering, groundwater and rock-mass quality are not in the model. The units here
#   are lithology only; rock cover is geometric.
# * The boreholes are honoured only to the nugget of the interpolation: the model
#   passes through them to within about 1.5 m here (mean 0.4 m) and not exactly, and the logging error
#   (0.3 m here) is not propagated.
# * The throw of the fault follows from the contacts seen on both sides of it. Here only one
#   bedrock contact (the base of the sandstone) is logged east of the fault. The crossing
#   is well constrained by the mapped trace and its dips; the throw rests on that one hole.
# * The rock cover is good to about the 2 m step of the section, so treat covers below 2 m as
#   a mixed-face warning.
# * The fault is a surface, so the 40 m wide fault zone in the table is an assumption.
# * One computation gives one answer. To see how far the chainage of a unit contact moves
#   when the data change, see :ref:`sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py`.
#
# See also: :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py` for building a
# fault, and :ref:`sphx_glr_how_to_outputs_c03_depth_slices_and_fences.py`
# for sections along a line with bends.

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


packages = ("gempy", "gempy_engine", "geopandas", "pandas", "rasterio", "scipy",
            "shapely")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
