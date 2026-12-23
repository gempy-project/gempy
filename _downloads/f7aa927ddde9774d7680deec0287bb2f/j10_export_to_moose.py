"""
Exporting a Model to MOOSE
==========================

Writing the lithology block of a computed model as a MOOSE mesh input file

A MOOSE simulation (for example with the PorousFlow module) needs to know which rock
every element of its mesh belongs to. This page computes a faulted model on a regular
grid and writes a MOOSE input file that builds a hexahedral mesh of the same size and
assigns each element the id of its unit. The page does not run MOOSE.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in a few seconds`

   .. code-block:: bash

      pip install gempy gempy_viewer

   Writing the file needs no package beyond these. To use the file you need a compiled
   MOOSE application, for example the PorousFlow module; this page never calls it.

.. note::
   This page replaces the GemPy 2 example ``gempy_export_MOOSE.py``. That example called
   ``export_moose_input`` from the old export module. GemPy 3 has no such function, so
   the writer is a few lines of Python defined below.
"""

# %%
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))
# sphinx_gallery_end_ignore

# %%
# The model
# ---------
# The model is the simple fault model of the GemPy data repository, the same one the
# GemPy 2 example used: one normal fault and five units (four layers on a basement), in
# a cube of 2000 m. The resolution is ``[25, 25, 40]``, so the regular grid has 25 000
# cells of 80 m x 80 m x 50 m. Passing ``resolution`` makes GemPy build a dense regular
# grid, which is the lithology we export.
#
# The fault is the first structural group (a *group* is a set of units that share one
# scalar field; older pages and API names such as ``map_stack_to_surfaces`` call it a
# "series" or a "stack").

# %%
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
input_dir = data_path + "/data/input_data/getting_started/"

importer = gp.data.ImporterHelper(
    path_to_orientations=input_dir + "simple_fault_model_orientations.csv",
    path_to_surface_points=input_dir + "simple_fault_model_points.csv",
    hash_surface_points=(
        "4cdd54cd510cf345a583610585f2206a2936a05faaae05595b61febfc0191563"
    ),
    hash_orientations=(
        "7ba1de060fc8df668d411d0207a326bc94a6cdca9f5fe2ed511fd4db6b3f3526"
    ),
)

# %%
# The data come without groups. ``Main_Fault`` gets a group of its own, listed first
# and flagged as a fault; the four layers share the second group.

# %%
geo_model = gp.create_geomodel(
    project_name='tutorial_moose_export',
    extent=[0, 2000, 0, 2000, 0, 2000],
    resolution=[25, 25, 40],
    importer_helper=importer,
)
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Fault_Series": 'Main_Fault',
        "Strat_Series": ('Sandstone_2', 'Siltstone', 'Shale', 'Sandstone_1'),
    },
)
gp.set_is_fault(geo_model, ["Fault_Series"])

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, show_data=True, cell_number="mid", direction='y')
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The unit ids
# ------------
# The lithology on the regular grid is ``raw_arrays.lith_block``: one integer per cell.
# The id of a unit is its position in the structural frame, counted from 1 (the fault
# is 1 and the basement is the last). A fault is a surface, not a rock, so no cell
# carries its id; the numbering still counts ``Main_Fault`` so that it is the same as
# in the GemPy 2 example. The file written below leaves the fault out.

# %%
unit_names = [element.name
              for element in geo_model.structural_frame.structural_elements]
lith_block = geo_model.solutions.raw_arrays.lith_block
unit_ids = {name: i + 1 for i, name in enumerate(unit_names)}
print(f"unit ids: {unit_ids}",
      f"ids present in lith_block: {np.unique(lith_block)}", sep="\n")

# %%
# Cell order
# ----------
# ``lith_block`` is flat. GemPy fills the regular grid with **z changing fastest**, then
# y, then x. MOOSE's ``GeneratedMeshGenerator`` numbers its elements with **x changing
# fastest**, then y, then z; the ``subdomain_ids`` list of the mesh generator is applied
# in that element order. So the flat array has to be reshaped to ``(nx, ny, nz)``
# and flattened again in Fortran order (``'F'``), which reverses the axis order.

# %%
nx, ny, nz = geo_model.grid.regular_grid.resolution
xmin, xmax, ymin, ymax, zmin, zmax = geo_model.grid.regular_grid.extent

units_moose = lith_block.reshape((nx, ny, nz)).flatten('F')

# %%
# The check below picks one cell by its index ``(i, j, k)`` and compares the two
# orderings. In the GemPy array the cell is at ``k + nz * (j + ny * i)``; in the MOOSE
# array it is at ``i + nx * (j + ny * k)``.

# %%
i, j, k = 3, 20, 31
assert lith_block[k + nz * (j + ny * i)] == units_moose[i + nx * (j + ny * k)]
print("cell", (i, j, k), "has unit id", units_moose[i + nx * (j + ny * k)])

# %%
# Writing the input file
# ----------------------
# The file follows current MOOSE syntax: mesh generators are sub-blocks of ``[Mesh]``.
# ``GeneratedMeshGenerator`` creates the hexahedral mesh with the extent and the number
# of cells of the GemPy grid, and takes one entry of ``subdomain_ids`` per element.
# ``RenameBlockGenerator`` then gives the numeric blocks the names of the units. The
# fault id is not renamed, because no cell carries it.
#
# The GemPy 2 example wrote a different file: a top-level ``[MeshGenerators]`` block with
# ``block_id`` and ``block_name`` on ``GeneratedMeshGenerator``, an
# ``ElementSubdomainIDGenerator`` and ``type = MeshGeneratorMesh``. Current MOOSE does
# not accept that layout: the top-level block is no longer syntax, ``block_id`` and
# ``block_name`` are not parameters of ``GeneratedMeshGenerator``, and
# ``ElementSubdomainIDGenerator`` was renamed ``SubdomainPerElementGenerator`` (the old
# name remains only as a deprecated alias). The ids and their order are the same as in
# the old file; only the syntax around them changed.

# %%
def generated_mesh_block(units, resolution, extent):
    """The ``[gmg]`` sub-block: a hexahedral mesh with one subdomain id per element."""
    keys = ("nx", "ny", "nz", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
    sizes = "".join(f"    {key} = {value}\n"
                    for key, value in zip(keys, (*resolution, *extent)))
    subdomain_ids = " ".join(str(int(u)) for u in units)
    return ("  [gmg]\n"
            "    type = GeneratedMeshGenerator\n"
            "    dim = 3\n"
            f"{sizes}"
            f"    subdomain_ids = '{subdomain_ids}'\n"
            "  []\n")


# %%
# The second sub-block renames the ids that occur.

# %%
def rename_block(names, units):
    """The ``[names]`` sub-block. ``names[n]`` belongs to the unit with id ``n + 1``."""
    present = sorted(set(int(u) for u in units))
    old_block = " ".join(str(u) for u in present)
    new_block = " ".join(names[u - 1] for u in present)
    return ("  [names]\n"
            "    type = RenameBlockGenerator\n"
            "    input = gmg\n"
            f"    old_block = '{old_block}'\n"
            f"    new_block = '{new_block}'\n"
            "  []\n")


# %%
# The file is these two sub-blocks inside ``[Mesh]``.

# %%
def write_moose_mesh_input(path, names, units, resolution, extent):
    """Write the input file. ``units`` must be in MOOSE order (x fastest)."""
    Path(path).write_text("[Mesh]\n"
                          + generated_mesh_block(units, resolution, extent)
                          + rename_block(names, units)
                          + "[]\n")


# %%
# The file goes to a folder next to the page; use any path you like.

# %%
out_dir = Path("moose_export")
out_dir.mkdir(exist_ok=True)
moose_file = out_dir / "geo_model_units_moose_input.i"

write_moose_mesh_input(
    moose_file, unit_names, units_moose, (nx, ny, nz),
    (xmin, xmax, ymin, ymax, zmin, zmax)
)
text = moose_file.read_text()
print(re.sub(r"(subdomain_ids = '[^']{40})[^']*'", r"\1 ...'", text))

# %%
# Reading the file back
# ---------------------
# To check the file without MOOSE, we read the ids back from the text and rebuild the
# mesh order ourselves. Element ``e`` of MOOSE sits at ``i = e % nx``,
# ``j = (e // nx) % ny`` and ``k = e // (nx * ny)``. The section at the middle row of y
# should look like the GemPy section above, and every cell must agree with the
# GemPy array.

# %%
ids_read = np.array(re.search(r"subdomain_ids = '([^']*)'", text).group(1).split(),
                    dtype=int)
e = np.arange(ids_read.size)
i_, j_, k_ = e % nx, (e // nx) % ny, e // (nx * ny)
gempy_index = k_ + nz * (j_ + ny * i_)
print("cells:", ids_read.size, "| all equal to the GemPy block:",
      bool(np.all(ids_read == lith_block[gempy_index])))

# %%
section = np.zeros((nx, nz), dtype=int)
mid = ny // 2
mask = j_ == mid
section[i_[mask], k_[mask]] = ids_read[mask]

# The colours are GemPy's own, so the two figures can be compared directly. The fault
# (id 1) has no cell, so the colours start at id 2.
unit_colors = [element.color
               for element in geo_model.structural_frame.structural_elements]
cmap = ListedColormap(unit_colors[1:])
norm = BoundaryNorm(np.arange(1.5, 7.5), cmap.N)

# %%
# Now draw the section from the file, with the same axes as the GemPy figure.

# %%
fig, ax = plt.subplots()
image = ax.imshow(section.T, origin='lower', extent=(xmin, xmax, zmin, zmax),
                  cmap=cmap, norm=norm, interpolation='nearest')
ax.set_xlabel('x (m)')
ax.set_ylabel('z (m)')
ax.set_title('Unit ids read back from the MOOSE file (middle row of y)')
colorbar = fig.colorbar(image, ax=ax, label='unit', ticks=range(2, 7))
colorbar.ax.set_yticklabels(unit_names[1:])

# %%
# Using the file
# --------------
# The file can be extended with the physics, or used only to make the mesh. In the
# second case, run the compiled MOOSE application with ``--mesh-only``, for example
# with PorousFlow:
#
# .. code-block:: bash
#
#    $path_to_moose/moose/modules/porous_flow/porous_flow-opt -i geo_model_units_moose_input.i --mesh-only
#
# This writes ``geo_model_units_moose_input_in.e``, which a simulation input file loads
# with
#
# .. code-block:: text
#
#    [Mesh]
#      file = geo_model_units_moose_input_in.e
#    []
#
# Material properties are then assigned per block, using the names
# ``Sandstone_2``, ``Siltstone``, ``Shale``, ``Sandstone_1`` and ``basement``. How to
# compile MOOSE is described in its
# `documentation <https://mooseframework.inl.gov/getting_started/index.html>`_.
#
# Limits of this export
# ---------------------
# - The mesh is as coarse as the regular grid. Each element is one unit; a unit
#   boundary is a staircase, not the smooth surface of the computed meshes.
# - The grid has to be a regular grid (``resolution`` passed to ``create_geomodel``).
#   The octree levels are not exported.
# - The ``.i`` file was not run through MOOSE for this page. It follows the current MOOSE
#   syntax (mesh generators under ``[Mesh]``) as documented, and the cell order was
#   checked above only against the GemPy array.

# sphinx_gallery_start_ignore
import shutil

shutil.rmtree(out_dir)
# sphinx_gallery_end_ignore

# sphinx_gallery_thumbnail_number = 1
