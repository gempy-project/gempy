"""
Grids: Where GemPy Evaluates a Model
====================================

Reference for the grid container: dense, octree, custom, section, topography and centered grids

GemPy builds a continuous scalar field from your data, but it can only read that field
at a finite set of points. That set of points is the *grid*. A model holds several grids
side by side. This page shows how to see which are active, switch them, name groups of
query points, read each grid's result array (including a vertical section as a 2D
array), cut an exact horizontal slice, and avoid the side effect of
:func:`gp.compute_model_at <gempy.compute_model_at>`.

The model is the simple fault model used elsewhere in the documentation (data from
``gempy_data``).
"""

# %%
import numpy as np
import matplotlib.pyplot as plt

import gempy as gp
import gempy_viewer as gpv

np.random.seed(1234)

CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64"
)

# %%
# Model setup
# -----------
# The model below is the same simple fault model used throughout these tutorials. This
# section demonstrates several different grid configurations, so building it is wrapped
# in a small helper to avoid repeating the same setup for each one. The helper comes in
# three pieces; the first fetches the model's CSV files (real example data from
# ``gempy_data``, checked by hash):

# %%
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
input_dir = data_path + "/data/input_data/getting_started/"


def simple_fault_importer():
    """The CSV files of the simple fault model, fetched and verified by hash."""
    return gp.data.ImporterHelper(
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
# A second helper puts the elements into a fault group and a stratigraphic group.
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.

# %%
def set_up_groups(geo_model):
    """Map the elements to a fault group and a stratigraphic group."""
    gp.map_stack_to_surfaces(
        gempy_model=geo_model,
        mapping_object={
            "Fault_Series": 'Main_Fault',
            "Strat_Series": ('Sandstone_2', 'Siltstone', 'Shale', 'Sandstone_1'),
        },
    )
    gp.set_is_fault(geo_model, ["Fault_Series"])


# %%
# The model builder then creates the model with the requested grid settings:

# %%
def build_model(project_name, resolution, refinement):
    """Build the simple fault model with a given resolution/refinement, so the
    difference between grid configurations further down is the only thing that varies.
    """
    geo_model = gp.create_geomodel(
        project_name=project_name,
        extent=[0, 2000, 0, 2000, 0, 750],
        resolution=resolution,
        refinement=refinement,
        importer_helper=simple_fault_importer(),
    )
    set_up_groups(geo_model)
    return geo_model


# %%
geo_model = build_model('grids_dense', resolution=[20, 20, 20], refinement=4)
gp.compute_model(geo_model, engine_config=CONFIG)

# %%
# The grid container
# ------------------
# ``geo_model.grid`` holds several grids. Which of them contribute points to the
# interpolation is the flag ``grid.active_grids``, a combination of
# ``gp.data.Grid.GridTypes`` members: ``OCTREE``, ``DENSE``, ``CUSTOM``,
# ``TOPOGRAPHY``, ``SECTIONS`` and ``CENTERED``. The printed flag may also show
# ``|NONE``; it carries no meaning.

# %%
geo_model.grid.active_grids

# %%
# ``grid.values`` is the points of all active grids, concatenated in the order of the
# list above. Passing ``resolution=[nx, ny, nz]`` to ``create_geomodel``, as the first
# model does, activates the **dense** grid: a fixed voxel grid over the extent. The
# lithology block from ``compute_model`` has exactly that shape:

# %%
geo_model.grid.regular_grid.resolution

# %%
geo_model.solutions.raw_arrays.lith_block.shape

# %%
# Leaving ``resolution=None`` activates the **octree** grid instead. It refines only
# near surface contacts, controlled by ``refinement`` (the number of octree levels):

# %%
geo_model_octree = build_model('grids_octree', resolution=None, refinement=4)
geo_model_octree.grid.active_grids

# %%
# Its effective resolution is derived: GemPy chooses a coarse base resolution from the
# extent's aspect ratio and doubles it per axis for each level after the first. For this
# extent and ``refinement=4``:

# %%
geo_model_octree.grid.regular_grid.resolution

# %%
# If both the dense and octree grids are active, GemPy warns, and the raw arrays refer
# to the dense grid. See :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py` for how the
# octree is built and used.
#
# What ``refinement`` does with a dense grid
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# With an explicit ``resolution`` the lithology block is fixed by that resolution.
# ``refinement`` then only sets how many octree levels GemPy builds internally to
# extract the surface meshes shown by ``plot_3d`` (dual contouring). A higher value
# gives smoother surfaces from the same lithology block, at the cost of more
# computation:

# %%
geo_model_coarse = build_model(
    'grids_coarse_mesh', resolution=[20, 20, 20], refinement=2
)
gp.compute_model(geo_model_coarse, engine_config=CONFIG)
gpv.plot_3d(geo_model_coarse, show_data=False)

# %%
geo_model_fine = build_model('grids_fine_mesh', resolution=[20, 20, 20], refinement=6)
gp.compute_model(geo_model_fine, engine_config=CONFIG)
gpv.plot_3d(geo_model_fine, show_data=False)

# %%
# Both models have the same 20x20x20 lithology block; only the surface mesh differs.
# A ``refinement`` below 2 cannot be used for surface extraction, so GemPy replaces it
# with 4 levels. The default of 1 therefore gives four levels, not one. A model built
# with ``refinement=1`` shows it without any computation:

# %%
default_refinement_model = build_model(
    'grids_default_refinement', resolution=[20, 20, 20], refinement=1
)
default_refinement_model.interpolation_options.evaluation_options.number_octree_levels

# %%
# Switching grids on and off
# --------------------------
# ``gp.set_active_grid(grid, grid_type=[...], reset=False)`` adds grids to the active
# flag. With ``reset=True`` only the listed grids stay active. Every ``set_*`` function
# (custom, section, topography, centered) also switches its own grid on, additively.
# A grid that is switched off keeps its object and its points, so it can be switched on
# again.
#
# The next sections use this on the dense model. The custom grid comes first.

# %%
# Custom grid with named segments
# -------------------------------
# A custom grid is any set of XYZ points: borehole positions, a map lattice, the
# vertices of a mesh. Give each group of points a name by passing a dict. The synthetic
# boreholes below are two vertical lines of 30 points each, from z = 0 to 750 m:

# %%
z = np.linspace(0, 750, 30)
bh1 = np.column_stack([np.full(30, 500.0), np.full(30, 500.0), z])
bh2 = np.column_stack([np.full(30, 1500.0), np.full(30, 1500.0), z])

gp.set_custom_grid(geo_model.grid, {'BH-1': bh1, 'BH-2': bh2})

# %%
# More segments can be appended with ``gp.add_custom_grid_segment``. Here a map
# lattice at 300 m elevation, 80 x 80 points. ``add_custom_grid_segment`` raises
# ``ValueError`` if the custom grid was set from a plain array (no names) or if the
# name is already used.

# %%
x = np.linspace(0, 2000, 80)
y = np.linspace(0, 2000, 80)
xx, yy = np.meshgrid(x, y, indexing='ij')
lattice_z300 = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 300.0)])

gp.add_custom_grid_segment(geo_model.grid, 'map_z300', lattice_z300)

# %%
# After the next computation, ``raw_arrays.custom`` holds one value per custom point,
# in order. ``grid.custom_grid.split`` returns them by name:

# %%
gp.compute_model(geo_model, engine_config=CONFIG)
custom = geo_model.grid.custom_grid.split(geo_model.solutions.raw_arrays.custom)
{name: values.shape for name, values in custom.items()}

# %%
# The values are lithology ids stored as floats (they are within rounding error of
# integers, also on contacts), so round them with ``np.rint`` and cast to ``int``
# before using them as indices. Id ``k`` is
# ``structural_frame.structural_elements[k - 1]``, faults included, so unit ids start
# after the fault ids:

# %%
elements = geo_model.structural_frame.structural_elements
{k + 1: el.name for k, el in enumerate(elements)}

# %%
# The two boreholes as unit columns, with ids mapped to names and colours:

# %%
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

colors = [el.color for el in elements]
cmap = ListedColormap(colors)

dz = z[1] - z[0]  # each sample is drawn as one cell of this height

# %%
# Each borehole is one narrow image: the ids from the top down, coloured like the units.

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, name in zip(axes, ['BH-1', 'BH-2']):
    ids = np.rint(custom[name]).astype(int)
    ax.imshow(ids[::-1, None], cmap=cmap, vmin=0.5, vmax=len(colors) + 0.5,
              extent=(0, 1, z[0] - dz / 2, z[-1] + dz / 2), aspect='auto',
              interpolation='nearest')
    ax.set_title(name)
    ax.set_xticks([])
axes[0].set_ylabel('Z (m)')
axes[1].legend(handles=[Patch(color=el.color, label=el.name) for el in elements],
               loc='center left', bbox_to_anchor=(1.02, 0.5))
plt.show()

# %%
# With ``reset=True``, ``set_custom_grid`` activates only the custom grid. This is the
# fast way to query many points, because no dense or octree volume is computed.
#
# To drop the custom points from the next computation, keep only the volume grid with
# ``set_active_grid(..., reset=True)``. The custom points stay in the model, but the
# next computation leaves ``raw_arrays.custom`` empty (shape ``(0,)``); the dense
# block returns:

# %%
gp.set_active_grid(geo_model.grid, [gp.data.Grid.GridTypes.DENSE], reset=True)
gp.compute_model(geo_model, engine_config=CONFIG)
geo_model.solutions.raw_arrays.custom.shape

# %%
# Horizontal slice at a fixed elevation
# -------------------------------------
# Two ways to map the units at z = 300 m:
#
# (a) ``gpv.plot_2d(geo_model, direction='z', position=300)`` cuts the dense (or
# octree) block at one cell layer. The panel title shows a cell number, not the
# elevation. The viewer picks the layer by rounding ``(position - z_min) / dz``, so
# for 300 m it shows layer 8, centred at 318.75 m, which is 18.75 m above the
# requested level. In general the slice can be up to one cell height (37.5 m here)
# from the requested elevation.

# %%
p2d = gpv.plot_2d(geo_model, direction='z', position=300, show_data=False)

# %%
# (b) Exactly z = 300 m: the x-y lattice defined above was already evaluated as the
# custom segment ``map_z300``. Reshape its result to 80 x 80 and show it. GemPy has no grid type for horizontal sections;
# ``set_section_grid`` sections are always vertical.

# %%
map_ids = np.rint(custom['map_z300']).astype(int).reshape(80, 80)

fig, ax = plt.subplots()
ax.imshow(
    map_ids.T, origin='lower', extent=(0, 2000, 0, 2000), cmap=cmap,
    vmin=0.5, vmax=len(colors) + 0.5, interpolation='nearest'
)
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_title('Units at z = 300 m')
plt.show()

# %%
# Sections
# --------
# ``gp.set_section_grid(grid, {name: ([x0, y0], [x1, y1], [n_along, n_z])})`` adds
# vertical sections. The first two entries are the end points on the map, the third the
# number of points along the section and in depth. Results are in
# ``raw_arrays.sections`` as one flat array: consecutive blocks, one per section.

# %%
gp.set_active_grid(geo_model.grid, [gp.data.Grid.GridTypes.DENSE], reset=True)
gp.set_section_grid(geo_model.grid, {
    'diagonal': ([0, 0], [2000, 2000], [100, 50]),
    'west_east': ([0, 1000], [2000, 1000], [100, 50]),
})
gp.compute_model(geo_model, engine_config=CONFIG)
geo_model.solutions.raw_arrays.sections.shape

# %%
# To read one section as an image, find its slice and resolution, then reshape. The
# horizontal axis runs from 0 to the section length, ``df.loc[name, 'dist']``:

# %%
name = 'diagonal'
l0, l1 = geo_model.grid.sections.get_section_args(name)
res = geo_model.grid.sections.df.loc[name, 'resolution']
dist = geo_model.grid.sections.df.loc[name, 'dist']
img = np.rint(geo_model.solutions.raw_arrays.sections[l0:l1]).reshape(res[0], res[1]).T

fig, ax = plt.subplots()
ax.imshow(
    img, origin='lower', extent=(0, dist, 0, 750), cmap=cmap,
    vmin=0.5, vmax=len(colors) + 0.5, interpolation='nearest', aspect='auto'
)
ax.set_xlabel('Distance along section (m)')
ax.set_ylabel('Z (m)')
ax.set_title(name)
plt.show()

# %%
# To plot sections with the viewer, use ``section_names`` and ``plot_section_traces``.
# Pass ``show_data=False`` for custom sections: the viewer measures the distance of
# data points to the section from a line through the origin, so data are projected
# wrongly for sections that do not pass through it. The ``Cell Number: -1`` in the
# panel titles of the trace plot below can be ignored. More plotting options are in
# :ref:`sphx_glr_tutorials_first_steps_i09_looking_at_results.py` and
# :ref:`sphx_glr_tutorials_b_fundamentals_d04_2d_visualization.py`.

# %%
gpv.plot_2d(geo_model, section_names=['diagonal', 'west_east'], show_data=False)

# %%
gpv.plot_section_traces(geo_model)

# %%
# Pitfall: ``compute_model_at`` replaces the grids
# ------------------------------------------------
# ``gp.compute_model_at(model, xyz)`` is a convenient way to ask for lithology at a few
# points, but it calls ``set_custom_grid(..., reset=True)``. It replaces the custom
# grid and switches off every other grid. It returns ids as floats. Afterwards the next
# ``gp.compute_model`` returns an empty ``lith_block`` (shape ``(0,)``), and
# ``gpv.plot_2d`` raises ``AttributeError``, until you reactivate a volume grid and
# recompute:

# %%
query_xyz = np.array([[500.0, 500.0, 100.0], [1500.0, 1500.0, 600.0]])
ids = gp.compute_model_at(geo_model, query_xyz, engine_config=CONFIG)
ids

# %%
gp.compute_model(geo_model, engine_config=CONFIG)
geo_model.solutions.raw_arrays.lith_block.shape

# %%
# Restore the dense grid before plotting:

# %%
gp.set_active_grid(geo_model.grid, [gp.data.Grid.GridTypes.DENSE], reset=True)
gp.compute_model(geo_model, engine_config=CONFIG)
geo_model.solutions.raw_arrays.lith_block.shape

# %%
# Use ``set_custom_grid`` without ``reset`` to add query points next to the volume. To
# query a model at points without touching its grids at all, see
# :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`
# (``gp.evaluate_fields`` and ``gp.prepare_field_evaluator``).

# %%
# Topography
# ----------
# Topography is a grid too: ``gp.set_topography_from_file`` or
# ``gp.set_topography_from_arrays`` switch it on. After a computation the geological map
# is ``raw_arrays.geological_map``, which you reshape to
# ``geo_model.grid.topography.values_2d.shape[:2]``. The worked example is
# :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`.
#
# Centered grid
# -------------
# A centered grid concentrates points around one or more centres and coarsens with
# distance. It suits forward physics where a source's influence decays, such as
# gravity. The worked example is
# :ref:`sphx_glr_tutorials_c_advanced_a01_centered_grids.py`. The call is:

# %%
gp.set_centered_grid(
    geo_model.grid,
    centers=np.array([[1000, 1000, 750]]),
    resolution=[10, 10, 20],
    radius=np.array([1000, 1000, 1000])
)
geo_model.grid.centered_grid.values.shape

# %%
# Summary
# -------
# .. list-table::
#    :header-rows: 1
#    :widths: 14 30 26 30
#
#    * - Grid
#      - How to set it
#      - Result array
#      - How to plot it
#    * - Dense
#      - ``resolution=`` in ``create_geomodel``
#      - ``raw_arrays.lith_block``
#      - ``gpv.plot_2d``, ``gpv.plot_3d``
#    * - Octree
#      - no ``resolution``; ``refinement=``
#      - ``raw_arrays.lith_block`` at the finest octree level's resolution
#        (``regular_grid.resolution``)
#      - ``gpv.plot_2d``, ``gpv.plot_3d``
#    * - Custom
#      - ``gp.set_custom_grid``, ``gp.add_custom_grid_segment``
#      - ``raw_arrays.custom``; ``custom_grid.split``
#      - ``imshow`` or a column plot of your own
#    * - Sections
#      - ``gp.set_section_grid``
#      - ``raw_arrays.sections``; ``get_section_args``
#      - ``gpv.plot_2d(section_names=...)``
#    * - Topography
#      - ``gp.set_topography_from_file`` / ``_from_arrays``
#      - ``raw_arrays.geological_map``
#      - ``gpv.plot_2d`` with topography, ``gpv.plot_3d``
#    * - Centered
#      - ``gp.set_centered_grid``
#      - ``geo_model.solutions.gravity`` (needs ``geophysics_input``)
#      - see the gravity and centered-grid pages
#
# Worked examples that use these mechanics: depth slices and fences
# (:ref:`sphx_glr_how_to_outputs_c03_depth_slices_and_fences.py`) and a
# tunnel alignment
# (:ref:`sphx_glr_how_to_questions_h08_tunnel_alignment.py`).
#
# To choose the extent, see
# :ref:`sphx_glr_tutorials_first_steps_h08_coordinates_and_extent.py`; to turn a grid
# into depths and volumes, see :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py`.
# Where the grids sit in a model is described in :doc:`/guides/data_model`, and terms
# are defined in :doc:`/guides/glossary`.

# sphinx_gallery_thumbnail_number = 5
