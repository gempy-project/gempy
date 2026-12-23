"""
Volumes per Unit and Fault Block
================================

Report rock volumes split by fault compartment and limited to below the ground

A reservoir, an aquifer or an ore host is rarely reported as one number: it is reported per
fault block, and only the part below the ground counts. This page builds the Ales model (three
faults, a real DEM), finds which of the seven fault blocks is which, counts the cells of each
unit in each block below the topography, and turns the counts into a table of volumes with an
error bound on every entry. It uses core GemPy and the cells of the model grid, so there is no
mesh and no extra package for the volumes.

Related pages: :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py` counts the cells of a
unit in a model without faults and compares them with an exact volume;
:ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py` computes volumes from meshes and
converts them to tonnage with ``gempy_plugins``. This page adds fault blocks, the topography and
error bounds to the cell-count method.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 25 s`

   .. code-block:: bash

      pip install gempy rasterio scipy pandas matplotlib

   **Beyond core GemPy:** ``rasterio`` (reads the DEM), ``scipy`` (samples the DEM at the cell
   centres), ``pandas`` (the tables), ``matplotlib`` (the two figures). ``gempy_viewer`` is not
   needed for this page.
"""

# %%
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Patch
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

import gempy as gp

# %%
# The model
# ---------
# The model is the one of :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`: three
# faults, a Trias and Lias group, a Carboniferous group and the basement GemPy adds below. The
# input files ship with the GemPy repository and are read with a path relative to this page's
# folder, as the documentation build runs it. Replace ``data_dir`` for your own files.
#
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.
#
# The page does **not** attach the topography to the model. A topography grid would add about
# 2500 evaluation points, which is cheap, but the volumes need the ground elevation at every
# *cell*, so the DEM is sampled directly below. The model is computed on the regular grid only.
# The resolution of 88 x 41 x 21 cells gives cells of 250 m x 251 m x 124 m. That is coarse; the
# error bounds below say how coarse.

# %%
data_dir = os.path.abspath("../../data/input_data/AlesModel")
path_dem = os.path.join(data_dir, "_cropped_DEM_coarse.tif")
extent = [729500.0, 751500.0, 1913400.0, 1923700.0, -1800.0, 800.0]
resolution = [88, 41, 21]

geo_model = gp.create_geomodel(
    project_name="ales_volumes",
    extent=extent,
    resolution=resolution,
    refinement=1,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=os.path.join(data_dir, "2018_orient_clust_n_init5_0.csv"),
        path_to_surface_points=os.path.join(data_dir, "2018_interf.csv"),
    ),
)

# %%
# The importer puts every surface in one group. The mapping splits them into the three
# faults and the two series of units.

# %%
_ = gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "fault_left": "fault_left",
        "fault_right": "fault_right",
        "fault_lr": "fault_lr",
        "Trias_Series": ("TRIAS", "LIAS"),
        "Carbon_Series": "CARBO",
    },
    remove_unused_series=True,
)

# %%
# A group only offsets the others once it is declared a fault. The colours set here
# are the ones the figures use for the units.

# %%
fault_names = ["fault_left", "fault_right", "fault_lr"]
gp.set_is_fault(
    geo_model,
    [geo_model.structural_frame.get_group_by_name(name) for name in fault_names],
)
geo_model.structural_frame.get_element_by_name("LIAS").color = "#015482"
geo_model.structural_frame.get_element_by_name("TRIAS").color = "#9f0052"
geo_model.structural_frame.get_element_by_name("CARBO").color = "#ffbe00"

# %%
# This is the slowest cell of the page. Mesh extraction is switched off because the volumes use
# the cells of the grid, not meshes.

# %%
geo_model.interpolation_options.mesh_extraction = False
gp.compute_model(geo_model)

# %%
# Unit ids
# --------
# ``lith_block`` holds one integer id per cell, ordered with z changing fastest, then y, then x.
# Id ``k`` is element ``k - 1`` of ``structural_elements_filtered``. The three faults are
# elements too and take the ids 1 to 3, but a fault never appears in ``lith_block``: the ids
# present are the units and the basement.

# %%
raw = geo_model.solutions.raw_arrays
grid = geo_model.grid.regular_grid
shape = tuple(grid.resolution)
unit_block = np.rint(raw.lith_block).astype(int).reshape(shape)
elements = geo_model.structural_frame.structural_elements_filtered
id_to_name = {i + 1: e.name for i, e in enumerate(elements)}
id_to_color = {i + 1: e.color for i, e in enumerate(elements)}
unit_ids = [int(i) for i in np.unique(unit_block)]
print("ids in lith_block:", {i: id_to_name[i] for i in unit_ids})

# %%
# Fault blocks
# ------------
# ``raw_arrays.fault_block`` holds one integer per cell too, in the same order as the dense
# grid. It labels the compartments the faults cut the model into: three faults can make up to
# eight, and this model has seven (one combination of sides does not occur).

# %%
fault_block = np.rint(raw.fault_block).astype(int).reshape(-1)[: np.prod(
    shape)].reshape(shape)
print("fault block ids:", np.unique(fault_block))

# %%
# The ids are labels, not codes. To say which side of each fault a block lies on, use the scalar
# field of each fault. ``scalar_field_matrix`` has one row per group (the three faults first,
# then the two unit groups), and the fault surface is where the field equals the value at the
# fault's surface points. The sign of ``field - level`` is the side of that fault.

# %%
n_cells = int(np.prod(shape))
levels = [float(np.ravel(raw.scalar_field_at_surface_points[f])[0]) for f in range(3)]
side = np.stack(
    [np.sign(raw.scalar_field_matrix[f][:n_cells] - levels[f]).reshape(
        shape) for f in range(3)],
    axis=-1,
).astype(int)

code = ((side > 0) * np.array([4, 2, 1])).sum(axis=-1)
sides_vs_block = pd.crosstab(
    pd.Series(code.ravel(),
              name="sides (bits: fault_left, fault_right, fault_lr; 1 = positive)"),
    pd.Series(fault_block.ravel(), name="fault_block"),
)
sides_vs_block

# %%
# Each row has exactly one non-zero entry and so does each column: the ids and the side
# combinations are the same partition under two names. One of the eight combinations does not
# occur. Beyond this model the ids are an implementation detail; always check them against the
# sign table before naming a block.
#
# To give a block a name a reader understands, find the compass direction of each fault's
# positive side. The scalar field of a fault increases towards its positive side, so the
# horizontal part of the gradient of the field, averaged over the cells closest to the fault
# surface, points to that side. The page maps its azimuth to the eight compass points. (The
# centres of the cells on each side are not used: in a box of 22 km x 10 km they would lean
# east-west whatever the strike of the fault.)

# %%
cell_xyz = grid.values.reshape(*shape, 3)
dx, dy, dz = grid.dx_dy_dz
compass = ["east", "north-east", "north", "north-west", "west", "south-west", "south",
           "south-east"]
positive_side, azimuths = [], []
for f, name in enumerate(fault_names):
    field = raw.scalar_field_matrix[f][:n_cells].reshape(shape)
    gx_f, gy_f, _ = np.gradient(field, dx, dy, dz)
    near = np.abs(field - levels[f]) <= np.quantile(np.abs(field - levels[f]), 0.02)
    # from east, anticlockwise
    angle = np.degrees(np.arctan2(gy_f[near].mean(), gx_f[near].mean())) % 360
    positive_side.append(compass[int(np.round(angle / 45)) % 8])
    azimuths.append((90 - angle) % 360)  # from north, clockwise
pd.DataFrame({"positive side": positive_side,
              "azimuth (deg)": np.round(azimuths).astype(int)}, index=fault_names)

# %%
# Now each block gets a name from its sides. The names are coarse: they use the eight compass
# points, and a fault that strikes obliquely to them divides the blocks only roughly along them.
# The plan view below is the reference.

# %%
opposite = {"east": "west", "north-east": "south-west", "north": "south",
            "north-west": "south-east",
            "west": "east", "south-west": "north-east", "south": "north",
            "south-east": "north-west"}
block_ids = [int(b) for b in np.unique(fault_block)]
block_names = {}
for b in block_ids:
    bits = np.unique(code[fault_block == b])
    assert bits.size == 1
    signs = [(int(bits[0]) >> k) & 1 for k in (2, 1, 0)]
    block_names[f"block {b}"] = ", ".join(
        f"{positive_side[f] if s else opposite[positive_side[f]]} of {fault_names[f]}"
        for f, s in enumerate(signs))
pd.DataFrame({"position relative to the faults": block_names})

# %%
# Where the blocks are
# --------------------
# The plan view below shows the block ids on the layer of cells nearest to -500 m, with the trace
# of each fault (the contour where its field equals the fault level) and the block number at the
# centre of each block's cells on that layer. Use it as the key to the table that follows. Block
# 6 lies above about -250 m, so it does not appear on this layer and has no label here.

# %%
z_centres = cell_xyz[0, 0, :, 2]
k500 = int(np.argmin(np.abs(z_centres + 500.0)))
xs = cell_xyz[:, 0, 0, 0]
ys = cell_xyz[0, :, 0, 1]
palette = plt.get_cmap("tab10")
block_color = {b: palette(i) for i, b in enumerate(block_ids)}


def draw_blocks(ax):
    layer = fault_block[:, :, k500].T
    rgb = np.zeros(layer.shape + (4,))
    for b in block_ids:
        rgb[layer == b] = block_color[b]
    ax.imshow(rgb, origin="lower", extent=extent[:4], interpolation="nearest",
              alpha=0.6)


# %%
# On top of the colours go the fault traces, each with its own line style, and the
# block numbers.

# %%
def draw_traces_and_numbers(ax):
    for f, style in enumerate(["solid", "dashed", "dotted"]):
        field = raw.scalar_field_matrix[f][:n_cells].reshape(shape)[:, :, k500].T
        ax.contour(xs, ys, field, levels=[levels[f]], colors="k", linewidths=1.2,
                   linestyles=style)
    for b in block_ids:
        ix, iy = np.nonzero(fault_block[:, :, k500] == b)
        if ix.size:
            ax.text(xs[ix].mean(), ys[iy].mean(), str(b), ha="center", va="center",
                    fontweight="bold",
                    bbox=dict(boxstyle="round", fc="white", ec="none", alpha=0.8))


# %%
fig, ax = plt.subplots()
draw_blocks(ax)
draw_traces_and_numbers(ax)
ax.legend(
    handles=[plt.Line2D([], [], color="k", linestyle=ls, label=n)
             for n, ls in zip(fault_names, ["-", "--", ":"])],
    loc="upper left", bbox_to_anchor=(1.01, 1.0), title="fault traces",
)
ax.ticklabel_format(useOffset=False, style="plain")
ax.set(xlabel="x (m)", ylabel="y (m)",
       title=f"Fault blocks at z = {z_centres[k500]:.0f} m")
plt.show()

# %%
# Below the ground
# ----------------
# A volume "within the model" includes rock that the topography has already removed. To keep the
# rock below ground, sample the DEM at the centre of every cell column and keep the cells whose
# centre is lower than the ground. ``Topography.topography_mask`` is not used here: it shifts the
# topography down by two cell heights, which on 124 m cells would remove 250 m of rock.
#
# The DEM covers a little less than the model extent, so the cell centres outside it take the
# elevation of the nearest DEM cell centre.

# %%
with rasterio.open(path_dem) as dem:
    elevation = dem.read(1).astype(float)
    res_x, res_y = dem.res
    left, bottom, right, top = dem.bounds
dem_x = left + res_x * (np.arange(elevation.shape[1]) + 0.5)
dem_y = top - res_y * (np.arange(elevation.shape[0]) + 0.5)
sampler = RegularGridInterpolator((dem_x, dem_y[::-1]), elevation[::-1].T)
gx, gy = np.meshgrid(xs, ys, indexing="ij")
ground = sampler(np.column_stack([
    np.clip(gx.ravel(), dem_x[0], dem_x[-1]), np.clip(gy.ravel(), dem_y[-1], dem_y[0])
])).reshape(gx.shape)
below_ground = cell_xyz[..., 2] < ground[:, :, None]
print(f"ground elevation {ground.min():.0f} to {ground.max():.0f} m",
      f"{below_ground.mean():.1%} of the cells are below ground", sep="\n")

# %%
# The table
# ---------
# Every cell has the same volume, ``dx * dy * dz``. The table counts the cells below ground for
# each unit and block, and multiplies by the cell volume. Units are the rows, blocks the
# columns, volumes in cubic kilometres.

# %%
cell_volume = dx * dy * dz
cells = pd.DataFrame({
    "unit": [id_to_name[i] for i in unit_block[below_ground]],
    "block": fault_block[below_ground],
})
counts = pd.pivot_table(cells, index="unit", columns="block", aggfunc=len,
                        fill_value=0, margins=True, margins_name="total")
order = [id_to_name[i] for i in unit_ids] + ["total"]
counts = counts.reindex(order)
volume_km3 = counts * cell_volume / 1e9
volume_km3.round(2)

# %%
# Closure check: the total must equal the part of the model box that lies below the ground.
# Both sides are counted from the same cells, so this tests the bookkeeping, not the geology.

# %%
box_below_ground = below_ground.sum() * cell_volume / 1e9
print(f"table total {volume_km3.loc['total', 'total']:.3f} km3, "
      f"box below ground {box_below_ground:.3f} km3")
assert np.isclose(volume_km3.loc["total", "total"], box_below_ground)

# %%
# How precise are these volumes?
# ------------------------------
# A volume from cell counts is a staircase: a cell is assigned wholly to one unit and block
# although the contact may cut it. Only cells on a boundary can be wrong. A cell is a *boundary
# cell* when one of its six neighbours is a different unit, a different block, or air (above the
# ground). Where a contact is flat at the scale of a cell, the side that holds the cell centre
# fills at least half of the cell, so a boundary cell is wrong by at most half a cell volume. That
# gives a bound for the volume of one entry:
#
# ``V +/- (boundary cells x cell volume / 2)``
#
# This needs no second computation. It is a rule of thumb, not a confidence interval: it covers
# the staircase of the grid, and does not cover the uncertainty of the model itself.

# %%
label = np.where(below_ground, unit_block * 10 + fault_block, -1)
boundary = np.zeros(shape, dtype=bool)
for axis in range(3):
    for shift in (1, -1):
        neighbour = np.roll(label, shift, axis=axis)
        edge = [slice(None)] * 3
        edge[axis] = slice(0, 1) if shift == 1 else slice(-1, None)
        different = label != neighbour
        different[tuple(edge)] = False  # the outer faces of the box are not contacts
        boundary |= different
boundary &= below_ground

# %%
# The boundary cells are counted per unit and block, like the volumes, and each count
# is turned into a bound.

# %%
bcells = pd.DataFrame({
    "unit": [id_to_name[i] for i in unit_block[boundary]],
    "block": fault_block[boundary],
})
boundary_counts = (pd.pivot_table(bcells, index="unit", columns="block", aggfunc=len,
                                  fill_value=0)
                   .reindex(index=order[:-1], columns=block_ids, fill_value=0))
bound_km3 = boundary_counts * cell_volume / 2 / 1e9

entries = volume_km3.loc[order[:-1], block_ids]
relative = (100 * bound_km3 / entries.where(entries > 0)).round(0)
relative

# %%
# The table is the bound as a percentage of each volume. A value of 50 % is the largest
# it can take: every cell of the entry is a boundary cell. ``TRIAS`` is at 50 % in every
# block (it is nowhere thicker than about two cells, 250 m). ``LIAS`` is mostly at 37 to
# 50 %, as are the small ``CARBO`` slivers in blocks 0, 1, 3 and 6. Treat these as
# indications, and raise the resolution before reporting them. The basement has the best
# bounds (5 to 20 %). Of the cover units, ``CARBO`` in block 2 (24 %) has the best one;
# ``CARBO`` in blocks 4 and 5 (38 % and 28 %) and ``LIAS`` in block 2 (29 %) are
# borderline. To report one entry, quote it with its bound, for example:

# %%
unit_name, block_id = entries.stack().idxmax()
print(f"{unit_name} in block {block_id}: {entries.loc[unit_name, block_id]:.2f} "
      f"+/- {bound_km3.loc[unit_name, block_id]:.2f} km3")

# %%
# Volume per block, coloured by unit
# ----------------------------------

# %%
fig, ax = plt.subplots()
bottom = np.zeros(len(block_ids))
for uid in unit_ids:
    values = entries.loc[id_to_name[uid]].to_numpy()
    ax.bar([str(b) for b in block_ids], values, bottom=bottom, color=id_to_color[uid],
           label=id_to_name[uid])
    bottom += values
ax.set_xlabel("fault block (key in the plan view above)")
ax.set_ylabel("volume below ground (km$^3$)")
ax.set_title("Volume per fault block and unit")
ax.legend(handles=[
    Patch(color=id_to_color[u], label=id_to_name[u]) for u in unit_ids[::-1]],
          loc="upper left", bbox_to_anchor=(1.01, 1.0), title="unit")

# %%
# Export the table
# ----------------
# The page writes under a temporary folder, reads the file back, and deletes it. Replace the
# folder with your own to keep the file. The CSV holds the volumes and their bounds, one row per
# unit and block. The Ales files carry no coordinate reference system: the coordinates are metres
# in a projected system, and the volumes are in km3 of that system.

# %%
long = (entries.stack().rename("volume_km3").to_frame()
        .join(bound_km3.stack().rename("bound_km3")).reset_index())
long.columns = ["unit", "block", "volume_km3", "bound_km3"]
out_path = (Path(tempfile.mkdtemp()) / "volumes_per_block.csv").resolve()
long.to_csv(out_path, index=False)
print(pd.read_csv(out_path).head())
out_path.unlink()
out_path.parent.rmdir()

# %%
# Limits to keep in mind
# ----------------------
# * **Within the model only.** The model base is at -1800 m. The deepest units and the basement
#   are cut there, so their volumes are volumes down to -1800 m, not total volumes.
# * **Faults have no thickness.** A fault is a surface; no volume belongs to a fault zone.
# * **Finite faults.** The sign method works per fault, so it also applies to the finite faults of
#   :ref:`sphx_glr_tutorials_c_advanced_f06_finite_faults.py`. This page did not run it on a
#   finite-fault model, so check the block ids against the sign table there before naming
#   blocks.
# * **Coarse cells.** For tighter bounds raise the resolution, and read the bounds again; or move
#   to mesh volumes, :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py`.
# * **Depth slices.** For maps and sections of the same kind of model see
#   :ref:`sphx_glr_how_to_outputs_c03_depth_slices_and_fences.py`.
# * **Export formats.** For other file formats see
#   :ref:`sphx_glr_how_to_outputs_e05_export_formats.py`.

# %%
# Built with
# ----------

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ["gempy", "gempy_engine", "rasterio", "scipy", "pandas", "matplotlib"]
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 2
