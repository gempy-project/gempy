"""
Map Contacts on a Real DEM: The Turner Syncline
===============================================

Give digitised map contacts an elevation from a coarse DEM, measure what that choice costs, and check a first model against the map

Map contacts are digitised in two dimensions, but GemPy needs a z for every surface point.
The usual source is a digital elevation model (DEM), and a regional DEM is coarse: the one
on this page has cells of 238.5 m. This page takes the contacts and orientations that
`map2loop <https://doi.org/10.5194/gmd-14-5063-2021>`_ produced for the Turner Syncline
(Hamersley Basin, Western Australia), puts their elevation aside, and re-samples it
from the DEM in two ways. It measures how far the two differ, cleans the orientations and
stratigraphy, builds a first model with the DEM as topography, and counts how many of the
mapped contacts the computed geological map reproduces.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 45 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas scipy rasterio pooch

   **Beyond core GemPy:** ``rasterio`` (reading the DEM), ``pooch`` (downloading the
   input files), ``scipy`` (bilinear interpolation and nearest-point search),
   ``gempy_viewer`` and ``matplotlib`` (figures), ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py` shows how a DEM
   becomes the topography of a model. Terms are collected in :doc:`/guides/glossary`.
"""

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.patches import Patch
import pooch
import rasterio
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

import gempy as gp
import gempy_viewer as gpv

# %%
# The input files
# ---------------
# The four files are the map2loop output for the Turner Syncline example that is shipped
# with the ``gempy_data`` repository. The contacts and orientations were extracted by
# map2loop from map data of the Geological Survey of Western Australia; this page does not
# trace them further back than that. ``pooch.retrieve`` downloads each file and checks its
# SHA-256 hash, so a changed upstream file stops the page instead of silently changing the
# result. The files are stored in a temporary folder.

# %%
BASE_URL = ("https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/"
            "data/input_data/turner_syncline/")
SHA256 = {
    "contacts_clean.csv":
        "19b4dfc953c58519870bc07c8061b6217761a3dc0d4f3522e1266c1e730abcc9",
    "orientations_clean.csv":
        "f887042204e5b784a2a9c626345faaff7bda86350825625bf8954033fe872e5b",
    "all_sorts_clean.csv":
        "27eb6d99d7edd679d1b7cb41386f528592961af6fd144a28e68a1e85cc281fe1",
    "dtm_rp.tif":
        "41b797be1e014cfe97e831f5fb8ca5ae01a7789d30b72929965be5ba7331c2ae",
}

# %%
# The download goes into the temporary folder. The orientations and contacts are read
# straight away; the DEM and the stratigraphic order are opened further down.

# %%
data_dir = Path(tempfile.mkdtemp(prefix="turner_")).resolve()
paths = {name: pooch.retrieve(BASE_URL + name, known_hash=f"sha256:{digest}",
                              fname=name, path=data_dir)
         for name, digest in SHA256.items()}

contacts = pd.read_csv(paths["contacts_clean.csv"], index_col=0)
orientations = pd.read_csv(paths["orientations_clean.csv"])
print(len(contacts), "contacts of", contacts["formation"].nunique(), "formations;",
      len(orientations), "orientations")
contacts.head()

# %%
# Check the DEM before using it
# -----------------------------
# Read the coordinate reference system (CRS), the extent, the cell size and the no-data
# value first. The no-data value of this file is about -3.4e38. Read the band with
# ``masked=True``: an unmasked ``min()`` then reports that value instead of the lowest
# ground.

# %%
dem = rasterio.open(paths["dtm_rp.tif"])
pd.Series({
    "CRS": str(dem.crs),
    "bounds": tuple(round(b, 1) for b in dem.bounds),
    "cell size": dem.res,
    "shape (rows, columns)": dem.shape,
    "nodata": str(dem.nodata),
}, name="DEM file")

# %%
# Then the values themselves, with and without the mask.

# %%
band = dem.read(1, masked=True)
print(f"no-data cells: {int(band.mask.sum())} "
      f"| columns containing them: {np.unique(np.where(band.mask)[1])}",
      f"valid elevation range: {band.min():.0f} to {band.max():.0f} m",
      f"unmasked minimum would be: {dem.read(1).min()!s}",
      sep="\n")

# %%
# The DEM is in EPSG:28350 (GDA94 / MGA zone 50), the same system as the contacts, so no
# reprojection is needed. Only the 25 cells of the last column are empty. The ground
# elevation ranges from 406 m to 1125 m.
#
# The figure below shows a hillshade of the DEM with the contacts on it, coloured by
# formation.

# %%
x_min, y_min, x_max, y_max = dem.bounds
extent_2d = (x_min, x_max, y_min, y_max)
hillshade = LightSource(azdeg=315, altdeg=40).hillshade(
    band.filled(np.nan), vert_exag=5, dx=dem.res[0], dy=dem.res[1])

order = [
    "Turee_Creek_Group", "Boolgeeda_Iron_Formation", "Woongarra_Rhyolite",
    "Weeli_Wolli_Formation", "Brockman_Iron_Formation",
    "Mount_McRae_Shale_and_Mount_Sylvia_Formation", "Wittenoom_Formation",
    "Marra_Mamba_Iron_Formation", "Jeerinah_Formation", "Bunjinah_Formation",
]

# %%
# ``order`` lists the formations from youngest to oldest. Each gets a colour and a
# shorter legend label.

# %%
def short(name):
    """Legend label: underscores to spaces, long names abbreviated."""
    return (name.replace("_and_Mount_Sylvia_Formation", "").replace("_Formation", " Fm")
            .replace("_", " "))


colour_of = {name: plt.get_cmap("tab10")(i) for i, name in enumerate(order)}

# %%
# The hillshade goes underneath and each formation is drawn as its own set of dots.

# %%
fig, ax = plt.subplots()
ax.imshow(hillshade, extent=extent_2d, cmap="gray", origin="upper")
for name in order:
    sel = contacts["formation"] == name
    ax.scatter(contacts.loc[sel, "X"], contacts.loc[sel, "Y"], s=5,
               color=colour_of[name])
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("Hillshade of the DEM with the 588 map2loop contacts")
ax.legend(handles=[Patch(color=colour_of[n], label=short(n)) for n in order],
          loc="upper left", bbox_to_anchor=(1.01, 1))
plt.show()

# %%
# Two ways to read a z from the DEM
# ---------------------------------
# To act as if the contacts had been digitised on paper, keep only ``X``, ``Y`` and the
# formation, and put the delivered ``Z`` aside to compare with.
#
# *Nearest cell* takes the value of the cell that contains the point.
# ``dem.sample`` does that, and ``masked=True`` returns masked values for no-data cells.

# %%
xy = contacts[["X", "Y"]].to_numpy()
z_delivered = contacts["Z"].to_numpy()

z_nearest = np.array([v[0] for v in dem.sample(xy, masked=True)], dtype=float)
print(f"points on no-data cells: {int(np.isnan(z_nearest).sum())}\n"
      f"max |nearest cell - delivered Z|: {np.abs(z_nearest - z_delivered).max()} m")

# %%
# The difference is 0 m: map2loop sampled this same DEM by nearest cell, so the delivered
# ``Z`` is the nearest-cell value.
#
# *Bilinear interpolation* weights the four surrounding cell centres by distance, so the
# elevation changes smoothly across the cell. ``dem.transform`` gives the cell centres.
# ``RegularGridInterpolator`` needs ascending coordinates, so the rows (stored north to
# south) are flipped.

# %%
tf = dem.transform
cols = tf.c + (np.arange(dem.width) + 0.5) * tf.a            # cell-centre x, ascending
rows = tf.f + (np.arange(dem.height) + 0.5) * tf.e           # cell-centre y, descending
dem_filled = band.filled(np.nan)
interp = RegularGridInterpolator((rows[::-1], cols), dem_filled[::-1, :],
                                 bounds_error=False, fill_value=np.nan)


def bilinear(points_xy: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Bilinear elevation at (x, y); where it is undefined, use ``fallback``."""
    z = interp(np.column_stack([points_xy[:, 1], points_xy[:, 0]]))
    return np.where(np.isnan(z), fallback, z)


# %%
# Both readings are now compared at every contact.

# %%
z_bilinear = bilinear(xy, z_nearest)
undefined = np.isnan(interp(np.column_stack([xy[:, 1], xy[:, 0]])))
diff = np.abs(z_bilinear - z_nearest)
print("points outside the cell-centre grid or next to no-data (kept nearest): "
      f"{int(undefined.sum())}\n"
      f"|bilinear - nearest|: median {np.median(diff):.1f} m, "
      f"P90 {np.percentile(diff, 90):.1f} m, max {diff.max():.1f} m")

# %%
fig, ax = plt.subplots()
ax.hist(z_bilinear - z_nearest, bins=40)
ax.set_xlabel("bilinear minus nearest-cell elevation (m)")
ax.set_ylabel("number of contacts")
ax.set_title("What the choice of interpolation changes")
plt.show()

# %%
# Half the contacts move by less than a few metres, but a tenth move by more than 10 m
# and the largest by more than 50 m. A nearest-cell value is the elevation of a cell 238.5 m
# wide, which can be tens of metres away from the ground at the contact when the slope is
# steep. A contact on a ridge or cliff gets the largest differences.
#
# Which one to use? Bilinear interpolation follows smooth ground better, so use it
# unless the DEM has sharp breaks that the cell size hides. Either way, on a coarse DEM
# the cell size times the local slope is a fair estimate of the elevation uncertainty of
# a contact, for example about 24 m on a 10 % slope with these cells. GemPy lets you give
# each surface point its own ``nugget`` (``gp.add_surface_points(..., nugget=...)``
# or ``SurfacePointsTable.from_arrays(..., nugget=...)``), which is the place to
# put such a per-point uncertainty. How a nugget acts on the interpolation is explained in
# :ref:`sphx_glr_tutorials_first_steps_m13_interpolation_settings.py`; this page does not
# tune it. The rest of the page uses the bilinear value.

# %%
contacts["Z"] = z_bilinear

# %%
# Clean the orientations
# ----------------------
# The orientation table has an azimuth (dip direction) and a dip per orientation, and also
# a ``polarity`` column that is 1 everywhere: the pole points upward, that is, there are no
# overturned beds.

# %%
print(f"azimuth range: {orientations['azimuth'].min()} to "
      f"{orientations['azimuth'].max()}\n"
      f"dip range: {orientations['dip'].min()} to {orientations['dip'].max()}")
orientations.head()

# %%
# Azimuths run up to 716, which is a map2loop artefact (716 = 356 + 360). The conversion from
# azimuth and dip to a pole vector (done below, and by ``gp.add_orientations``) uses sine and
# cosine, so it does not matter to the model. Wrap them to 0-360 with ``% 360`` anyway,
# because stereonet programs and GIS layers expect that range. The elevation of each orientation is taken from the DEM as for
# the contacts.
#
# Dip directions that differ by about 180 degrees about 1.5 km apart in the Turee Creek
# Group are not errors. They are the two limbs of the syncline. The pairs have exactly
# opposite azimuths and equal dips (printed below), which suggests that map2loop derived
# them and that they are not field measurements.

# %%
orientations["azimuth"] = orientations["azimuth"] % 360
o_xy = orientations[["X", "Y"]].to_numpy()
o_nearest = np.array([v[0] for v in dem.sample(o_xy, masked=True)], dtype=float)
orientations["Z"] = bilinear(o_xy, o_nearest)
print("azimuth range after % 360:", orientations["azimuth"].min(), "to",
      orientations["azimuth"].max())
orientations[orientations["formation"] == "Turee_Creek_Group"][[
    "X", "Y", "azimuth", "dip"]]

# %%
# The stratigraphy
# ----------------
# ``all_sorts_clean.csv`` lists the stratigraphic order, youngest first, and the group of
# each formation.

# %%
all_sorts = pd.read_csv(paths["all_sorts_clean.csv"], index_col=0)
all_sorts[["code", "group", "uctype"]]

# %%
no_contacts = [n for n in all_sorts["code"] if n not in set(contacts["formation"])]
print("listed but without a contact in the map area:", no_contacts)
assert list(all_sorts["code"][~all_sorts["code"].isin(no_contacts)]) == order

# %%
# The ten formations that have contacts fall into three groups: the Turee Creek Group, the
# Hamersley Group and the Fortescue Group. This page puts all ten into **one** structural
# group, youngest first. No unconformity is evidenced inside the map area, and a single group
# looks the same as three and runs faster.
#
# Contacts and orientations share one ``name_id_map``, so a formation has the same id in both
# tables. ``from_data_tables`` then matches the two tables by name, and warns about
# orientations of a formation that has no contacts.

# %%
name_id_map = {name: i + 1 for i, name in enumerate(order)}

surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=contacts["X"].to_numpy(), y=contacts["Y"].to_numpy(), z=contacts["Z"].to_numpy(),
    names=contacts["formation"].to_numpy(), name_id_map=name_id_map)

dip, azimuth = np.radians(orientations["dip"]), np.radians(orientations["azimuth"])
orientations_table = gp.data.OrientationsTable.from_arrays(
    x=orientations["X"].to_numpy(), y=orientations["Y"].to_numpy(),
    z=orientations["Z"].to_numpy(),
    G_x=(np.sin(dip) * np.sin(azimuth)).to_numpy(),
    G_y=(np.sin(dip) * np.cos(azimuth)).to_numpy(),
    G_z=np.cos(dip).to_numpy(),
    names=orientations["formation"].to_numpy(), name_id_map=name_id_map)

frame = gp.data.StructuralFrame.from_data_tables(surface_points, orientations_table)

# %%
# The model
# ---------
# The extent covers the data in x and y and reaches from -3000 m to 1200 m in z.
# ``set_topography_from_file`` reads the DEM and crops it to the extent, given as
# ``[left, bottom, right, top]``.
#
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.
#
# .. warning::
#    The map2loop data contain 17 faults (``faults.csv``), which this page leaves out.
#    The model is a first look at the contacts and the topography and not a model of the
#    area. Faults are covered in :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py`
#    and :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py`.

# %%
geo_model = gp.create_geomodel(
    project_name="turner_syncline",
    extent=[500000, 545000, 7490000, 7520000, -3000, 1200],
    refinement=2,
    structural_frame=frame,
)
gp.map_stack_to_surfaces(geo_model, {"Turee_Creek_to_Bunjinah": tuple(order)})
gp.set_topography_from_file(geo_model.grid, paths["dtm_rp.tif"],
                            crop_to_extent=[500000, 7490000, 545000, 7520000])
gp.set_section_grid(geo_model.grid,
                    {"N-S": ([522500, 7490000], [522500, 7520000], [200, 60])})

# %%
# ``set_section_grid`` adds a north-south section at x = 522500 m, 200 by 60 cells. Only the
# geological map and this section are needed, so the mesh extraction is switched off.
# Both the topography and the section grid are evaluated at their own points, so neither
# depends on ``refinement``, and the low value of 2 is enough here.
#
# The compute is the slow step of this page: about 30 s on a busy CPU without the
# optional KeOps library, and faster on a GPU. The next cell uses a GPU if PyTorch can find
# one and the CPU otherwise.

# %%
geo_model.interpolation_options.evaluation_options.mesh_extraction = False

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
gp.compute_model(geo_model, engine_config=engine_config)

# %%
# The computed geological map
# ---------------------------
# The geological map is the model evaluated at the topography points, so it does not depend
# on ``refinement``; the refinement only changes the 3D blocks and meshes. The plot below
# uses a small manual legend because the default legend would cover part of the map. The
# unit below the oldest formation is the basement that GemPy adds to every model.

# %%
elements = geo_model.structural_frame.structural_elements
legend_handles = [Patch(color=e.color, label=short(e.name)) for e in elements]

p = gpv.plot_2d(geo_model, section_names=["topography"], show_boundaries=False,
                show_data=False, legend=False, show=False)
ax = p.axes[0]
ax.scatter(contacts["X"], contacts["Y"], s=3, color="k", label="map contacts")
ax.legend(handles=legend_handles + [plt.Line2D([], [], marker="o", ls="", color="k",
                                                markersize=3, label="map contacts")],
          loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_title("Computed geological map (no faults) with the digitised contacts")
plt.show()

# %%
# A section through the model
# ---------------------------
# The north-south section at x = 522500 m, with a vertical exaggeration of 5. Like the map,
# the section is evaluated at its own points, so its resolution does not depend on the
# octree. The ground line is the DEM along the section; the model reaches up to 1200 m, so
# without ``show_topography`` the colours above the ground would be the model extended
# into the air. With it, the air above the ground line is drawn black. The section shows the synclinal fold closing downwards.

# %%
p = gpv.plot_2d(geo_model, section_names=["N-S"], ve=5, show_boundaries=True,
                show_topography=True, show_data=False, legend=False, show=False)
p.axes[0].set_title("North-south section at x = 522500 m (vertical exaggeration 5)")
plt.show()

# %%
# How well does the map match the contacts?
# -----------------------------------------
# A contact is reproduced if the computed map changes unit within 2 DEM cells (480 m) of it.
# The test finds all topography points within 480 m of each contact and checks that they
# do not all belong to one unit.

# %%
topo_xy = geo_model.grid.topography.values[:, :2]
map_units = np.round(geo_model.solutions.raw_arrays.geological_map).astype(int)
tree = cKDTree(topo_xy)
neighbours = tree.query_ball_point(xy, r=480.0)
changes = np.array([len(np.unique(map_units[idx])) > 1 for idx in neighbours])
print(f"contacts with a modelled unit change within 480 m: {changes.mean():.0%} "
      f"({changes.sum()} of {len(changes)})")

# %%
# The same share, formation by formation.

# %%
by_formation = pd.Series(changes,
                         index=contacts["formation"].values).groupby(level=0).mean()
by_formation.reindex(order).round(2).to_frame("share reproduced")

# %%
# Most of the contacts are reproduced. The check is lenient on purpose: it only asks for
# some unit change near the contact, not for the right pair of units. Where it fails, the
# probable cause is the 17 faults that are not in this model, because a model without a fault
# cannot reproduce the offset of a contact across it (this page does not map the failures
# against the fault traces). The next step for this model is to add those faults.
#
# This model is also the base of the maps on
# :ref:`sphx_glr_how_to_outputs_b02_structure_contour_maps.py`.
# Other ways of getting GIS layers into GemPy are on
# :ref:`sphx_glr_how_to_data_b02_gis_layers_to_gempy.py`.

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


packages = ("gempy", "gempy_engine", "gempy_viewer", "pandas", "pooch", "rasterio",
            "scipy")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 3
