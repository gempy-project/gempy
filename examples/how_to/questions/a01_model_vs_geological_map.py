r"""
Check the Model Against the Geological Map
==========================================

Where the 3D model and a mapped geology layer disagree, by how much, and in which direction

A model built from contacts in part of an area makes a prediction for the rest. If you
have a geology polygon layer and a DEM, you can test it: GemPy computes the geological
map (the unit at the ground surface) and you compare it with the mapped units, cell by
cell and contact by contact. This page builds a model from the northern part (60 %) of a
synthetic map only, so the southern part is a blind test, and measures agreement in
percent and km\ :sup:`2`, draws a misfit map that says whether the model is too old or too
young, and gives the distance in metres from each mapped contact to the modelled one.

:ref:`sphx_glr_how_to_data_a01_field_map.py` scores a model against an analytic
truth. This page works with what a survey project has: GIS polygons that carry their own
interpretation error, a Quaternary cover that the model does not represent, and an area
without data.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 20 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer subsurface-terra geopandas rasterio shapely scipy pandas matplotlib

   **Beyond core GemPy:** ``subsurface-terra`` (reading the DEM as topography),
   ``geopandas``, ``shapely`` and ``rasterio`` (the polygon layer and the raster grid),
   ``scipy`` (distance to the contacts), ``pandas`` (tables), ``matplotlib`` (figures)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_how_to_data_a01_field_map.py` turns contacts and strike/dip into a
   model, and :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py` explains
   the geological map. :ref:`sphx_glr_how_to_data_b02_gis_layers_to_gempy.py`
   shows how to bring GIS layers into GemPy.
   Terms are collected in :doc:`/guides/glossary`.
"""

# %%
# The data
# --------
# The data are synthetic, so the page needs no downloads. The next cell, hidden in the
# rendered page, writes four files into a temporary folder: a DEM (``dem.tif``), a mapped
# geology layer (``mapped_geology.gpkg``, layer ``units``, column ``unit``), the contacts
# digitised from that layer (``contacts.csv``) and bedding readings (``structure.csv``).
# Nothing is written into the source tree, and the folder is deleted at the end.
#
# The synthetic area is 4 km by 3 km in EPSG:25832 (UTM 32N), with 20 m DEM cells and an
# elevation between about 155 m and 320 m. The truth is an open anticline plunging 8
# degrees to the north-east, with four mapped units: ``upper_sandstone``, ``marl``,
# ``limestone`` and the ``basement`` below them. The mapped layer is the truth plus an
# error, standing in for the interpretation error of a real map: every surface was moved up
# or down by a smooth random field with a standard deviation of 12 m. On these gentle dips
# that moves the contacts sideways on the map by about 20 m (median), and by 60 to 90 m at
# the worst tenth of the places. A strip of ``alluvium`` along the valley covers the bedrock and is not
# in the model. The basement is exposed in the south-west. Contacts were digitised only in
# the north (y above 5611200 m); the bedding readings are in the north too.

# %%

# sphinx_gallery_start_ignore
import sys
import tempfile
import shutil
import warnings
from pathlib import Path

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
warnings.filterwarnings("ignore", message=".*Dataset has no geotransform.*")

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import rasterio.features
import shapely
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from shapely.geometry import shape

DATA_DIR = Path(tempfile.mkdtemp(prefix="gempy_map_check_"))
rng = np.random.default_rng(3)
X0, Y0, NX, NY, CELL = 430000.0, 5610000.0, 200, 150, 20.0
UNITS = ["upper_sandstone", "marl", "limestone", "basement"]  # youngest first
ALLUVIUM = 9

xc = X0 + CELL / 2 + CELL * np.arange(NX)  # cell centres, x ascending
yc = Y0 + CELL / 2 + CELL * np.arange(NY)  # cell centres, y ascending
gx, gy = np.meshgrid(xc, yc, indexing="ij")  # (nx, ny)

# the ground: hills, a valley along a line, and 1 m of roughness
dist_valley = (gy - Y0 - 0.6 * (gx - X0) - 300) / np.hypot(0.6, 1.0)
noise = gaussian_filter(rng.normal(size=(NX, NY)), 3)
ground = (250 + 70 * np.sin(2 * np.pi * (gx - X0) / 3200) * np.cos(
    2 * np.pi * (gy - Y0) / 4200)
          - 45 * np.exp(-(dist_valley / 150) ** 2) + noise / noise.std())


def truth_surface(c, x, y, shift=0.0):
    """Elevation of a surface of the open anticline: axis 045, plunge 8 degrees NE."""
    dx, dy = x - 432000.0, y - 5611500.0
    across = (dx - dy) * np.sqrt(0.5)
    along = (dx + dy) * np.sqrt(0.5)
    return c + 120 * np.cos(2 * np.pi * across / 2600) - np.tan(np.radians(
        8)) * along + shift


BASES = [200, 120, 80]  # bottom of upper_sandstone, marl, limestone

# mapped layer: every contact shifted by its own smooth random field (sigma 12 m)
shifts = []
for _ in BASES:
    field = gaussian_filter(rng.normal(size=(NX, NY)), 10)
    shifts.append(12 * field / field.std())
surfaces = [truth_surface(c, gx, gy, s) for c, s in zip(BASES, shifts)]
mapped = np.select([ground > surfaces[0], ground > surfaces[1], ground > surfaces[2]],
                   [1, 2, 3], default=4).astype("int16")
mapped[np.exp(-(dist_valley / 150) ** 2) > 0.6] = ALLUVIUM

# the DEM: rasterio wants rows from north to south
transform = from_origin(X0, Y0 + NY * CELL, CELL, CELL)
with rasterio.open(DATA_DIR / "dem.tif", "w", driver="GTiff", height=NY, width=NX,
                   count=1,
                   dtype="float32", crs="EPSG:25832", transform=transform) as dst:
    dst.write(ground.T[::-1].astype("float32"), 1)

# polygonise, dissolve per unit, simplify without opening gaps, drop tiny polygons
label_raster = np.ascontiguousarray(mapped.T[::-1])  # rows from north to south
records = [(shape(g), int(v)) for g, v in rasterio.features.shapes(
    label_raster, mask=label_raster > 0, transform=transform) if v != ALLUVIUM]
bedrock = [shapely.union_all([g for g, v in records if v == k]) for k in range(1, 5)]
bedrock = list(shapely.coverage_simplify(bedrock, 10.0))
bedrock = [shapely.MultiPolygon([p for p in (g.geoms if hasattr(g, "geoms") else [g])
                                 if p.area >= 2 * CELL ** 2]).buffer(0)
                                 for g in bedrock]
alluvium = shapely.union_all([shape(g) for g, v in rasterio.features.shapes(
    label_raster, mask=label_raster == ALLUVIUM, transform=transform)]).simplify(10.0)

# contacts before the alluvium is cut out: lines shared by two bedrock units
contact_lines = []
for i in range(4):
    for j in range(i + 1, 4):
        shared = bedrock[i].boundary.intersection(bedrock[j].boundary)
        shared = shapely.line_merge(shapely.union_all(
            [g for g in getattr(shared, "geoms", [shared]) if g.geom_type.endswith(
                "LineString")]))
        if not shared.is_empty:
            contact_lines.append((UNITS[i], shared.difference(alluvium)))

layer = gpd.GeoDataFrame(
    {"unit": UNITS + ["alluvium"]},
    geometry=[g.difference(alluvium) for g in bedrock] + [alluvium], crs="EPSG:25832")
layer.to_file(DATA_DIR / "mapped_geology.gpkg", layer="units", driver="GPKG")


def dem_at(x, y):
    """Bilinear ground elevation at points (x, y)."""
    from scipy.interpolate import RegularGridInterpolator
    return RegularGridInterpolator((xc, yc), ground, bounds_error=False,
                                   fill_value=None)((x, y))


rows = []
# every 50 m, north only, formation = unit above the contact
for unit, line in contact_lines:
    for part in getattr(line, "geoms", [line]):
        for d in np.arange(0, part.length, 50.0):
            p = part.interpolate(d)
            if p.y > 5611200:
                rows.append((p.x, p.y, float(dem_at(p.x, p.y)), unit))
pd.DataFrame(rows, columns=["X", "Y", "Z", "formation"]).round(1).to_csv(
    DATA_DIR / "contacts.csv", index=False)

# 14 bedding readings in the north: true dip and dip direction, plus 4 degrees of noise
n_read = 0
readings = []
while n_read < 14:
    i, j = rng.integers(0, NX), rng.integers(NY // 2 + 10, NY)
    if mapped[i, j] in (0, ALLUVIUM):
        continue
    h = 1.0
    gxs = (truth_surface(0, xc[i] + h, yc[j]) - truth_surface(0, xc[i] - h, yc[j])) / (
        2 * h)
    gys = (truth_surface(0, xc[i], yc[j] + h) - truth_surface(0, xc[i], yc[j] - h)) / (
        2 * h)
    azimuth = np.degrees(np.arctan2(-gxs, -gys)) % 360  # steepest descent
    dip = np.degrees(np.arctan(np.hypot(gxs, gys)))
    readings.append((xc[i], yc[j], ground[i, j], (azimuth + rng.normal(0, 4)) % 360,
                     abs(dip + rng.normal(0, 4)), 1, UNITS[mapped[i, j] - 1]))
    n_read += 1
pd.DataFrame(readings,
             columns=["X", "Y", "Z", "azimuth", "dip", "polarity", "formation"]
             ).round(1).to_csv(DATA_DIR / "structure.csv", index=False)
# sphinx_gallery_end_ignore

# %%
# Read the files
# --------------
# The visible code starts here, as it would with your own files. The polygon layer and
# the DEM must be in the same coordinate reference system: the check is the first thing to
# do, because a mismatch shifts every polygon against the model without any error.

# %%
import shutil

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import scipy.ndimage as ndi
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import gempy as gp
import gempy_viewer as gpv

# %%
# Four files come in: the DEM, the mapped polygons, the contacts and the bedding
# readings. The printed lines compare the two coordinate reference systems.

# %%

# DATA_DIR is the folder with your files; here it is the temporary folder made above
dem = rasterio.open(DATA_DIR / "dem.tif")
gdf = gpd.read_file(DATA_DIR / "mapped_geology.gpkg", layer="units")
contacts = pd.read_csv(DATA_DIR / "contacts.csv")
structure = pd.read_csv(DATA_DIR / "structure.csv")

print(f"DEM CRS:      {dem.crs}", f"Polygons CRS: {gdf.crs}",
      f"Same CRS: {gdf.crs == dem.crs}",
      f"DEM cells: {dem.shape} of {dem.res[0]} m; polygons: {len(gdf)}", sep="\n")

# %%
contacts["formation"].value_counts()

# %%
# Bedding readings: dip direction (``azimuth``), dip and polarity, as in the field map page.

# %%
structure.head(4)

# %%
# Build the model from the northern data
# --------------------------------------
# All four units are conformable, so one group holds ``upper_sandstone``, ``marl`` and
# ``limestone``, youngest first; GemPy adds the ``basement`` below. A contact point belongs
# to the element whose *base* it lies on, which is the unit above the contact: that is why
# ``contacts.csv`` names the unit above. One ``name_id_map`` is shared by both tables so
# that the names mean the same ids in each.
#
# GemPy takes an orientation as the gradient :math:`G` of the scalar field, a vector
# normal to the bedding that points to younger rock. From the dip direction :math:`\alpha`
# and dip :math:`\delta`:
#
# .. math::
#
#    G = p\,(\sin\delta\,\sin\alpha,\; \sin\delta\,\cos\alpha,\; \cos\delta)
#
# where :math:`p` is the polarity.

# %%
name_id_map = {"upper_sandstone": 1, "marl": 2, "limestone": 3}

alpha, delta = np.radians(structure["azimuth"]), np.radians(structure["dip"])
polarity = structure["polarity"]
grads = np.c_[np.sin(delta) * np.sin(alpha), np.sin(delta) * np.cos(alpha),
              np.cos(delta)]
grads = grads * polarity.to_numpy()[:, None]

orientations = gp.data.OrientationsTable.from_arrays(
    x=structure["X"].to_numpy(), y=structure["Y"].to_numpy(),
    z=structure["Z"].to_numpy(),
    G_x=grads[:, 0], G_y=grads[:, 1], G_z=grads[:, 2],
    names=structure["formation"].to_numpy(), name_id_map=name_id_map)

# %%
# Each element takes its own rows of the contact table.

# %%
def element(name, color, orientations):
    """One structural element: the contact points that lie on the base of ``name``."""
    rows = contacts[contacts["formation"] == name]
    return gp.data.StructuralElement(
        name=name, color=color, orientations=orientations,
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=rows["X"].to_numpy(), y=rows["Y"].to_numpy(), z=rows["Z"].to_numpy(),
            names=rows["formation"].to_numpy(), name_id_map=name_id_map))


# %%
# The orientations of a group share one scalar field, so they can be attached to any of
# its elements; they go to the youngest here, as on the field map page.

# %%
# The model extent is the DEM footprint in x and y and 0 to 450 m in z. Octree refinement
# is 3; the geological map comes from the topography grid, whose resolution is the DEM's,
# not from the octree, so the refinement does not change the map.
# ``set_topography_from_file`` reads the GeoTIFF; ``mesh_extraction`` is off because only
# the map is needed here.

# %%
frame = gp.data.StructuralFrame(
    structural_groups=[gp.data.StructuralGroup(
        name="stratigraphy",
        elements=[
            element("upper_sandstone", "#e5a03c", orientations),
            element("marl", "#a1c349", gp.data.OrientationsTable.initialize_empty()),
            element("limestone", "#6e9fc9",
                    gp.data.OrientationsTable.initialize_empty()),
        ],
        structural_relation=gp.data.StackRelationType.ERODE)],
    color_gen=gp.data.ColorsGenerator())

# %%
# The frame goes into a model with the extent of the DEM, which is then computed.

# %%
left, bottom, right, top = dem.bounds
geo_model = gp.create_geomodel(
    project_name="model_vs_map",
    extent=[left, right, bottom, top, 0, 450],
    refinement=3,
    structural_frame=frame)
geo_model.interpolation_options.mesh_extraction = False
gp.set_topography_from_file(geo_model.grid, str(DATA_DIR / "dem.tif"))

CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False)
gp.compute_model(geo_model, CONFIG)

# %%
# GemPy's own geological map, with the input contact points and orientations, before any
# comparison. Its y labels are in millions of metres (5.6120 x 1e6 is 5 612 000 m).

# %%
gpv.plot_2d(geo_model, section_names=["topography"], show_boundaries=False)

# %%
# The model's map on the DEM grid
# -------------------------------
# The geological map is stored as one flat array of unit ids, one per topography cell.
# Reshaping it with the shape of the topography gives an ``(nx, ny)`` array with x and y
# both ascending. A raster read with rasterio is ``(rows, columns)`` with the first row
# in the *north*, so the two differ by a transpose and a flip of y. The check below
# confirms the DEM elevations line up with the model's ground, which is what makes the
# comparison valid. The opposite direction, writing a modelled map to a GeoTIFF, is in
# :ref:`sphx_glr_how_to_outputs_b02_structure_contour_maps.py`.

# %%
topo = geo_model.grid.topography.values_2d  # (nx, ny, 3): x, y, z of each cell centre
elevation = dem.read(1)
model_ids = np.rint(geo_model.solutions.raw_arrays.geological_map).astype(int)
model_ids = model_ids.reshape(topo.shape[:2])
names = [e.name for e in geo_model.structural_frame.structural_elements_filtered]
aligned = np.allclose(topo[..., 2], elevation.T[:, ::-1], atol=1e-3)
print(f"Model topography grid: {topo.shape[:2]}  "
      f"DEM raster (rows, cols): {elevation.shape}",
      f"Elevations agree after .T[:, ::-1]: {aligned}",
      f"Units in the model, id 1 upwards: {names}", sep="\n")

# %%
# The mapped units on the same grid
# ---------------------------------
# The mapped polygons are rasterised on the DEM's own transform, so every polygon cell
# lines up with a topography cell, and then put in the model's ``(nx, ny)`` order. Cell
# value 0 stays for cells that no polygon covers; the code for alluvium is 9. Unit ids
# are the ones of the model.

# %%
unit_codes = {name: i + 1 for i, name in enumerate(names)}
unit_codes["alluvium"] = 9
shapes = [(geom, unit_codes[unit]) for geom, unit in zip(gdf.geometry, gdf["unit"])]
mapped_raster = rasterio.features.rasterize(
    shapes, out_shape=dem.shape, transform=dem.transform, fill=0, dtype="int16")
mapped_ids = mapped_raster.T[:, ::-1]
print("Cells with no polygon:", int((mapped_ids == 0).sum()))

# %%
# Both maps are drawn by the same function, with the model's unit colours. Alluvium and
# uncovered cells are left blank.

# %%
extent_xy = [left, right, bottom, top]
unit_colors = [e.color for e in geo_model.structural_frame.structural_elements_filtered]
cmap = ListedColormap(unit_colors)


def show_map(ax, ids, title):
    shown = np.ma.masked_where((ids < 1) | (ids > 4), ids)
    ax.imshow(shown.T, origin="lower", extent=extent_xy, cmap=cmap, vmin=0.5, vmax=4.5)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")


# %%
# Side by side, the mapped geology and the model:

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
show_map(axes[0], mapped_ids, "Mapped geology (alluvium blank)")
show_map(axes[1], model_ids, "Model geological map")
axes[0].set_ylabel("y (m)")
for ax in axes:
    ax.axhline(5611200, color="k", ls="--", lw=1)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(axis="x", rotation=30)
axes[1].legend(handles=[Patch(facecolor=c, edgecolor="k", label=n) for c,
                        n in zip(unit_colors, names)],
               loc="center left", bbox_to_anchor=(1.02, 0.5))

# %%
# Both maps have the same extent and the same orientation, and the contacts run in the
# same places. If one of them were transposed or flipped the pair would look unrelated,
# so this check on the figure is worth keeping in your own workflow. The dashed line is
# the northern limit of the contact data.

# %%
# Agreement, per area
# -------------------
# The mapped ``alluvium`` is a Quaternary cover that the model does not have, so it is
# masked from the comparison; its share is printed so it is not forgotten. Agreement is the
# share of mapped bedrock cells where the modelled unit is the mapped one. It is reported
# separately for the north, where the contacts were used, and the south, which is a blind
# test.

# %%
yy = topo[..., 1]
bedrock_mask = (mapped_ids >= 1) & (mapped_ids <= 4)
north = yy > 5611200


def agreement(label, area):
    """Share and area of the mapped bedrock cells in ``area`` where the units agree."""
    sel = bedrock_mask & area
    agree = np.mean(model_ids[sel] == mapped_ids[sel])
    km2 = sel.sum() * dem.res[0] * dem.res[1] / 1e6
    return (f"Agreement, {label}: {agree:.1%} of {sel.sum()} bedrock cells "
            f"({agree * km2:.2f} of {km2:.2f} km2)")


# %%
# Compare the two halves: only the south says something about prediction.

# %%
sel = bedrock_mask
whole = np.mean(model_ids[sel] == mapped_ids[sel])
print(f"Alluvium: {np.mean(mapped_ids == 9):.1%} of the map, "
      "left out of the comparison",
      agreement("north (contacts used)", north),
      agreement("south (blind test)", ~north),
      f"Agreement, whole map: {whole:.1%}", sep="\n")

# %%
# The confusion table below lists, for each mapped unit (rows) and modelled unit
# (columns), the area in km\ :sup:`2`: a cell is 20 m by 20 m, which is 400 m\ :sup:`2`.
# Units are listed youngest first, so entries next to the diagonal are the units the model
# puts too young (below the diagonal) or too old (above it).

# %%
cell_area_km2 = dem.res[0] * dem.res[1] / 1e6
id_names = dict(enumerate(names, start=1))
confusion = pd.crosstab(
    pd.Series(mapped_ids[sel], name="mapped").map(id_names),
    pd.Series(model_ids[sel], name="modelled").map(id_names),
    margins=True) * cell_area_km2
order = names + ["All"]
confusion.reindex(index=order, columns=order).round(3)

# %%
# Misfit map
# ----------
# The misfit is 0 where the units agree. Elsewhere it is the stratigraphic index of the
# modelled unit minus that of the mapped unit, with ``upper_sandstone`` as 1 and
# ``basement`` as 4. A **negative** value means the model shows a younger unit than the map
# at the ground, which happens where the modelled contact lies lower than the
# mapped one: the model is too young there. A positive value is the opposite. The mapped
# contacts are drawn on top.

# %%
misfit = np.where(bedrock_mask, model_ids - mapped_ids, np.nan)
mapped_contacts = []  # shared boundaries between mapped bedrock units
for i in range(len(gdf)):
    for j in range(i + 1, len(gdf)):
        if "alluvium" in (gdf["unit"][i], gdf["unit"][j]):
            continue
        line = gdf.geometry[i].boundary.intersection(gdf.geometry[j].buffer(0.5))
        if not line.is_empty:
            mapped_contacts.append(((gdf["unit"][i], gdf["unit"][j]), line))

# %%
# The colour scale has one step per index difference, centred on zero (agreement).

# %%
fig, ax = plt.subplots()
ax.set_facecolor("#c8c8c8")  # alluvium and uncovered cells
steps = BoundaryNorm(np.arange(-3.5, 4.5), 7)
image = ax.imshow(misfit.T, origin="lower", extent=extent_xy,
                  cmap=plt.get_cmap("RdBu", 7), norm=steps)
for _, line in mapped_contacts:
    for part in getattr(line, "geoms", [line]):
        if part.geom_type == "LineString":
            ax.plot(*part.xy, color="k", lw=0.6)
ax.axhline(5611200, color="k", ls="--", lw=1.2)
ax.ticklabel_format(style="plain", useOffset=False)
ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal",
       title="Misfit: modelled minus mapped stratigraphic index (grey: alluvium)")
fig.colorbar(image, ax=ax, ticks=range(-3, 4), shrink=0.8,
             label="index difference (negative: model too young)");

# %%
# Distance from each mapped contact to the modelled one
# -----------------------------------------------------
# Cell agreement depends on how much of the map lies near contacts. A distance in metres
# is easier to judge. For each pair of units, say ``marl`` over ``limestone``, the
# modelled contact is where cells of the one unit touch cells of the other in the model
# map. ``distance_transform_edt`` gives, for every cell, the distance to the nearest such
# cell, so each pair has its own distance raster. Sampling the mapped contact of that pair
# every 20 m and looking up its raster gives one number per sample. If the model has no
# contact between the two units at all, the distance is infinite and is reported as such.
# The result has the resolution of the grid: distances below about 20 m are not resolved.

# %%
unit_id = {name: i for i, name in id_names.items()}


def modelled_contact_distance(unit_a, unit_b):
    """Distance (m) from every cell to the nearest modelled contact of two units."""
    a, b = model_ids == unit_id[unit_a], model_ids == unit_id[unit_b]
    touch = np.zeros(model_ids.shape, dtype=bool)
    for one, other in ((a, b), (b, a)):
        touch[1:, :] |= one[1:, :] & other[:-1, :]
        touch[:-1, :] |= one[:-1, :] & other[1:, :]
        touch[:, 1:] |= one[:, 1:] & other[:, :-1]
        touch[:, :-1] |= one[:, :-1] & other[:, 1:]
    if not touch.any():
        return np.full(model_ids.shape, np.inf)
    return ndi.distance_transform_edt(~touch, sampling=dem.res[0])


# %%
# The mapped contacts are now sampled. Points outside the grid are skipped, and each
# sample is labelled north or south.

# %%
distances = {pair: modelled_contact_distance(*pair) for pair, _ in mapped_contacts}
samples = []
for pair, line in mapped_contacts:
    for part in getattr(line, "geoms", [line]):
        if part.geom_type != "LineString":
            continue
        for d in np.arange(0, part.length, 20.0):
            p = part.interpolate(d)
            i, j = int((p.x - left) // dem.res[0]), int((p.y - bottom) // dem.res[1])
            if 0 <= i < model_ids.shape[0] and 0 <= j < model_ids.shape[1]:
                samples.append((
                    " / ".join(sorted(pair)), p.x, p.y, distances[pair][i, j]))
samples = pd.DataFrame(samples, columns=["contact", "x", "y", "distance"])
samples["area"] = np.where(samples["y"] > 5611200, "north", "south")

# %%
# A sample with an infinite distance belongs to a pair of units that never touch in the
# model map.

# %%
print(f"Mapped contact samples: {len(samples)}",
      "Samples whose contact pair is absent from the model: "
      f"{int(np.isinf(samples['distance']).sum())}", sep="\n")

# %%
summary = samples.groupby(["area", "contact"])["distance"].agg(
    samples="count", median="median", P90=lambda s: s.quantile(0.9)).round(1)
summary

# %%
by_area = samples.groupby("area")["distance"].agg(
    median="median", P90=lambda s: s.quantile(0.9)).round(1)
by_area

# %%
# The figure shows how the distances are spread in the two areas, and where along the
# contacts the large ones are.

# %%
finite = samples["distance"][np.isfinite(samples["distance"])]
clip = finite.quantile(0.99)  # the largest 1 % of the values are left off the histogram
bins = np.arange(0, clip + 20, 20)


def distance_histogram(ax):
    """Histogram of the contact distances, north and south overlaid."""
    for area, color in [("north", "C0"), ("south", "C1")]:
        ax.hist(samples.loc[samples["area"] == area, "distance"], bins=bins, alpha=0.6,
                color=color, label=area)
    ax.set_xlabel("distance to modelled contact (m)")
    ax.set_ylabel("samples")
    ax.legend()
    ax.set_title("Distance by area")


# %%
fig, axes = plt.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.3]})
distance_histogram(axes[0])
points = axes[1].scatter(samples["x"], samples["y"],
                         c=samples["distance"].replace(np.inf, np.nan), s=8,
                         cmap="viridis")
axes[1].axhline(5611200, color="k", ls="--", lw=1)
axes[1].set_aspect("equal")
axes[1].ticklabel_format(style="plain", useOffset=False)
axes[1].tick_params(axis="x", rotation=30)
axes[1].set_title("Distance along the contacts")
fig.colorbar(points, ax=axes[1], shrink=0.8, label="distance to modelled contact (m)");

# %%
# Reading the result
# ------------------
# - **This run.** In the north 99.7 % of the bedrock cells agree and every mapped contact
#   is on a modelled one to within one 20 m cell (median 0 m, P90 0 m). In the south 62.6 % agree, and the distance from
#   a mapped contact to the modelled contact of the same two units has a median of 100 to
#   200 m and a P90 of 460 to 600 m, depending on the contact. Where the south disagrees,
#   the misfit is negative: the model is too young there and its contacts sit too low,
#   because with no southern data it does not raise the older units enough: the fold
#   plunges 8 degrees to the north-east, so its axis rises towards the south-west. The confusion table shows the same: the largest
#   off-diagonal area is mapped ``basement`` modelled as ``marl``.
# - **The north is a fit, the south a prediction.** Cells and contacts in the north
#   were data, so agreement there says the model reproduces its input, which is a weak
#   test. The south is where the model has to extrapolate the fold, and the drop in
#   agreement and the larger distances there are the measure of how far it can be trusted.
# - **A perfect match is not the goal.** The mapped polygons are themselves an
#   interpretation: here every surface was moved up or down by about 12 m, which moves its
#   contact on the map by about 20 m and in places by 60 to 90 m, and the polygons were
#   simplified to 10 m. A model that matches them to the metre has learned the map's
#   errors. Distances of that size (one to four cells) are as good as the comparison can
#   show.
# - **Read the sign.** A strip of one sign along a contact says the modelled surface is
#   consistently too high or too low there, which points to a dip or a data problem
#   rather than noise. Scattered values of both signs are the noise.
# - **Cover and gaps.** The alluvium is masked, so nothing is said about the contacts
#   beneath it, and a model unit that appears only under the cover is not tested.
#
# The same test with boreholes instead of a map is in
# :ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`.
#
# The temporary files are deleted now.

# %%
dem.close()
shutil.rmtree(DATA_DIR, ignore_errors=True)

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with. The polygon simplification and the
# raster conversion depend on the shapely, geopandas and rasterio versions.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "subsurface-terra", "geopandas",
            "rasterio", "shapely", "scipy", "pandas", "numpy")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 3
