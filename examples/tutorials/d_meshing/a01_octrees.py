"""
Octrees: how GemPy evaluates a model
====================================

Before any mesh exists, GemPy evaluates the model on an octree. Coarse cells cover the
whole extent, and only cells that touch a contact or a fault are split into eight. This
page builds the octree of a small faulted model level by level. It shows which cells
refine and why, what each level costs, and how the result compares with a regular grid.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install gempy pyvista matplotlib``
   :Beyond core GemPy: ``pyvista`` (3D views), ``matplotlib`` (figures)
   :Maturity: stable
   :Maintained in: core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the regular and
   octree grids. :doc:`/meshing_and_field_queries` is the reference for every option.
"""

# %%
# A small faulted model
# ---------------------
# Two horizons dip gently west and a normal fault, dipping 60 degrees east, drops them
# 80 m. The model is built in the page, so it needs no downloads.

# %%
import sys
import time

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

CHOICES = dict(extent_m=[0, 1000, 0, 1000, 0, 500], fault_dip_deg=60., throw_m=80.,
               number_octree_levels=5, number_octree_levels_surface=4, y_section_m=510.)
print(*(f"{name:<30} {value}" for name, value in CHOICES.items()), sep='\n')
DIP = np.radians(CHOICES['fault_dip_deg'])
Y_SECTION_M = CHOICES['y_section_m']        # the 2D sections; inside a cell at every level
CONFIG = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False)


def timed(geo_model, **kwargs):
    """Compute the model; return the run time in seconds."""
    start = time.perf_counter()
    gp.compute_model(geo_model, CONFIG, **kwargs)
    return time.perf_counter() - start


def element(name, color, x, y, z, at, pole):
    at, pole = np.array([at]).T, np.array([pole]).T                  # one orientation
    return gp.data.StructuralElement(name=name, color=color, orientations=gp.data.OrientationsTable.from_arrays(
        *at, G_x=pole[0], G_y=pole[1], G_z=pole[2], names=name),
        surface_points=gp.data.SurfacePointsTable.from_arrays(x=x, y=y, z=z, names=name))


def fault_x(z):
    """x (m) of the fault plane at depth z: it passes through x = 500 m at z = 250 m."""
    return 500. + (250. - z) / np.tan(DIP)


def build(resolution=None):
    """The model, with the octree (``resolution=None``) or a regular grid as its grid."""
    fy, fz = (a.ravel() for a in np.meshgrid([200., 500., 800.], [100., 250., 400.]))
    fault = element('fault', '#527682', fault_x(fz), fy, fz, (500., 500., 250.), (np.sin(DIP), 0., np.cos(DIP)))
    hx, hy = (a.ravel() for a in np.meshgrid([100., 300., 700., 900.], [200., 800.]))
    horizons = []
    for name, z0, color in (('upper', 320., '#e5a03c'), ('lower', 200., '#a1c349')):
        hz = z0 + .1 * (hx - 500.)                                   # 5.7 degrees up to the east
        hz = np.where(hx > fault_x(hz), hz - CHOICES['throw_m'], hz)  # hanging wall (east) down
        horizons.append(element(name, color, hx, hy, hz, (200., 500., z0 - 30.), (-.1, 0., 1.)))
    frame = gp.data.StructuralFrame(
        structural_groups=[gp.data.StructuralGroup(name='faults', elements=[fault],
                                                   structural_relation=gp.data.StackRelationType.FAULT),
                           gp.data.StructuralGroup(name='strata', elements=horizons,
                                                   structural_relation=gp.data.StackRelationType.ERODE)],
        color_gen=gp.data.ColorsGenerator())
    frame.fault_relations = np.array([[0, 1], [0, 0]])               # the fault offsets the strata
    return gp.create_geomodel(project_name='octrees', extent=CHOICES['extent_m'], resolution=resolution,
                              refinement=CHOICES['number_octree_levels'], structural_frame=frame)


model = build()
frame = model.structural_frame
fault = frame.get_element_by_name('fault')
UNITS = {i + 1: e for i, e in enumerate(frame.structural_elements) if e.name != 'fault'}   # lith id -> element

# %%
# ``resolution=None`` makes the octree the model's grid. Level 0 has cells about as
# deep as they are wide: the extent is 1000 x 1000 x 500 m, so 4 x 4 x 2 cells.
# Each level halves the cells. ``refinement=5`` gives levels 0 to 4.

# %%
options = model.interpolation_options.evaluation_options
options.number_octree_levels_surface = CHOICES['number_octree_levels_surface']
print('level-0 cells:', model.grid.octree_grid.base_resolution, '| finest grid:', model.grid.octree_grid.resolution,
      '| octree_min_level:', options.octree_min_level, '| mode:', options.octree_refinement_mode.name)

# %%
# ``on_octree_level``, a callback GemPy calls as each level is finished, times the levels.
stamps = [time.perf_counter()]
total_seconds = timed(model, on_octree_level=lambda level, octrees: stamps.append(time.perf_counter()))
levels = model.solutions.octrees_output
level_seconds = np.diff(stamps)
meshes = {e.name: pv.PolyData(e.vertices, np.insert(e.edges, 0, 3, axis=1).ravel())
          for e in frame.structural_elements if e.vertices is not None}
lith = model.solutions.raw_arrays.lith_block.reshape(model.grid.octree_grid.resolution)
print(f"computed in {total_seconds:.2f} s ({level_seconds.sum():.2f} s in the levels); lithology on the "
      f"finest grid: {lith.shape}; mesh vertices: {({n: m.n_points for n, m in meshes.items()})}")

# %%
# The lithology in a section, on the finest grid: each leaf fills the fine cells it
# covers. The model does not vary in y, so all surface points are drawn.

# %%
j = int(Y_SECTION_M / CHOICES['extent_m'][3] * lith.shape[1])
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.imshow(lith[:, j, :].T, origin='lower', extent=CHOICES['extent_m'][:2] + CHOICES['extent_m'][4:], vmin=1.5,
          vmax=4.5, cmap=ListedColormap([UNITS[i].color for i in sorted(UNITS)]), interpolation='nearest')
for e in frame.structural_elements:
    ax.scatter(e.surface_points.data['X'], e.surface_points.data['Z'], c=e.color, edgecolors='k', s=40, zorder=3)
ax.plot(fault_x(np.array([0., 500.])), [0., 500.], color=fault.color, lw=2)
ax.legend(handles=[Patch(color=e.color, label=f'{e.name} (id {i})') for i, e in UNITS.items()] +
          [plt.Line2D([], [], color=fault.color, lw=2, marker='o', mec='k', label='fault')],
          loc='upper left', title='units and inputs (dots)')
ax.set(xlabel='x (m)', ylabel='z (m)', aspect='equal',
       title=f'Lithology at y = {Y_SECTION_M:g} m on the finest octree level (15.6 m cells)')

# %%
# Which cells refine, and why
# ---------------------------
# Every level evaluates the model at its cell centers and at the eight corners of each
# cell. A cell refines when its corners disagree: they hold different units or lie in
# different fault blocks. Below ``octree_min_level`` (2) every cell refines, so levels
# 1 and 2 are complete. The figure after the table shows why each cell refines, level
# by level, with the contacts and the fault cut from the meshes.

# %%
def cells(level):
    """Cell centers (m) and cell size (m) of one octree level."""
    return (model.input_transform.apply_inverse(np.asarray(level.grid.octree_grid.values)),
            np.asarray(level.dxdydz) / model.input_transform.scale)


def n_corners(level):
    return 0 if level.grid.corners_grid is None else len(level.grid.corners_grid.values)


def at_corners(values, level):
    """A per-point array of the stratigraphic output, as (cells, 8 corners)."""
    return np.rint(np.asarray(values)[level.outputs[-1].grid.corners_grid_slice]).reshape(-1, 8)


REASONS = {'unit only': '#e9c46a', 'fault block': '#d1495b', 'minimum level only': '#8ab17d',
           'not refined (leaf)': '#cfd8dc', 'support (refinement mode)': '#5e60ce'}


def refinement_reasons(levels):
    """Per level, one code per cell: the index in REASONS of why it was (not) refined."""
    reasons = []
    for i, level in enumerate(levels):
        out = level.outputs[-1]
        code = np.full(len(cells(level)[0]), 3)                     # leaf by default
        if i < len(levels) - 1:
            units, blocks = at_corners(out.block, level), at_corners(out.faults_block, level)
            refined = np.asarray(levels[i + 1].grid.octree_grid.active_cells)
            code[refined] = 2 if i < options.octree_min_level else 4
            code[refined & (units != units[:, :1]).any(axis=1)] = 0
            code[refined & (blocks != blocks[:, :1]).any(axis=1)] = 1
        reasons.append(code)
    return reasons


reason = refinement_reasons(levels)
print(f"{'level':>5}{'cell (m)':>10}{'cells':>8}{'of full':>10}{'corners':>9}{'refined':>9}{'unit':>6}"
      f"{'fault':>7}{'min lvl':>9}{'time (s)':>10}")
for i, level in enumerate(levels):
    centers, size = cells(level)
    dense = np.prod(model.grid.octree_grid.base_resolution * 2 ** i)
    counts = np.bincount(reason[i], minlength=5)
    print(f"{i:>5}{size[0]:>10.1f}{len(centers):>8}{len(centers) / dense:>10.1%}{n_corners(level):>9}"
          f"{counts[:3].sum():>9}{counts[0]:>6}{counts[1]:>7}{counts[2]:>9}{level_seconds[i]:>10.2f}")

# %%
fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), layout='constrained', sharex=True, sharey=True)
for i, ax in enumerate(axes.flat[:len(levels)]):
    centers, size = cells(levels[i])
    near = np.abs(centers[:, 1] - Y_SECTION_M) < size[1] / 2
    ax.add_collection(PatchCollection(
        [Rectangle((x - size[0] / 2, z - size[2] / 2), size[0], size[2]) for x, z in centers[near][:, [0, 2]]],
        facecolors=[list(REASONS.values())[c] for c in reason[i][near]], edgecolors='w', linewidths=.4))
    for name, mesh in meshes.items():
        cut = mesh.slice(normal='y', origin=(0., Y_SECTION_M, 0.))
        ax.add_collection(LineCollection(cut.points[cut.lines.reshape(-1, 3)[:, 1:]][:, :, [0, 2]],
                                         colors='k' if name == 'fault' else '#3d405b', linewidths=1.2))
    ax.set(xlim=(0, 1000), ylim=(0, 500), aspect='equal',
           title=f'level {i}: {near.sum()} cells of {size[0]:g} m cross the section')
axes.flat[-1].axis('off')
axes.flat[-1].legend(handles=[Patch(color=c, label=r) for r, c in list(REASONS.items())[:4]] +
                     [plt.Line2D([], [], color='#3d405b', label='contacts (from the meshes)'),
                      plt.Line2D([], [], color='k', label='fault')],
                     loc='center', title='why a cell refines', fontsize=11)
fig.supxlabel('x (m)')
fig.supylabel('z (m)')
axes[1, 1].xaxis.set_tick_params(labelbottom=True)
fig.suptitle(f'Octree cells crossing y = {Y_SECTION_M:g} m, level by level')

# %%
# One octree, many cell sizes
# ---------------------------
# Level 0 refines everywhere: each 250 m cell reaches a contact or the fault. From
# level 3 on, only cells at contacts are evaluated. Corners cost points: a level
# evaluates them only when a next level or a mesh needs them, so level 4 has none.
# A cell that is not refined is a leaf: its value stands for its whole volume. The
# leaves of all levels tile the extent once; levels 0 and 1 have none. In 3D, with the
# south-east quarter cut away, the smallest leaves trace the fault and the contacts.

# %%
def box_and_axes(plotter, box=True):            # the model box and an x-y-z orientation marker
    if box:
        plotter.add_mesh(pv.Box(CHOICES['extent_m']).outline(), color='grey')
    plotter.add_axes(xlabel='x', ylabel='y', zlabel='z', line_width=3)


def voxels(centers, size, **cell_data):
    """An UnstructuredGrid of axis-aligned cells (m), with the given cell arrays."""
    corner = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)]) * size
    points = (centers[:, None, :] + corner).reshape(-1, 3)
    grid = pv.UnstructuredGrid({pv.CellType.VOXEL: np.arange(len(points)).reshape(-1, 8)}, points)
    grid.cell_data.update(cell_data)
    return grid


leaves = pv.merge([voxels(cells(lv)[0][reason[i] == 3], cells(lv)[1], level=np.full((reason[i] == 3).sum(), i))
                   for i, lv in enumerate(levels)])
print(f"{leaves.n_cells} leaf cells; their volume {leaves.volume:.4g} m3, the extent's "
      f"{np.prod(np.diff(CHOICES['extent_m'])[::2]):.4g} m3")

centers = leaves.cell_centers().points
cut = leaves.extract_cells(np.flatnonzero(~((centers[:, 0] > 500.) & (centers[:, 1] < 500.))))
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(cut, scalars='level', cmap=['#cfe2f3', '#f2b705', '#d1495b'],     # levels 2, 3 and 4
                 clim=(1.5, len(levels) - .5), show_edges=True, edge_color='#444444', line_width=.3, lighting=False,
                 annotations={i: f'{cells(lv)[1][0]:.4g} m' for i, lv in enumerate(levels) if (reason[i] == 3).any()},
                 scalar_bar_args=dict(title='leaf cell size', n_labels=0, vertical=True, label_font_size=11,
                                      position_x=.88, position_y=.2, width=.05))
box_and_axes(plotter)
plotter.add_text('Octree leaves (levels 2 to 4), south-east quarter cut away\n'
                 'box: 1000 x 1000 x 500 m', font_size=11)
plotter.camera_position = [(2300., -1500., 1500.), (500., 500., 220.), (0., 0., 1.)]
plotter.camera.zoom(.9)
plotter.show()

# %%
# The cells a surface is built from
# ---------------------------------
# ``number_octree_levels_surface`` names the level the meshes come from, counted from
# 1: here 4, so level 3. Dual contouring places the vertices of a contact in the cells of that level
# whose corners hold both sides of it. The ``lower`` contact separates ids 3 and 4.
# The two counts interact: with meshes on, ``number_octree_levels`` below 2 becomes the
# surface level, and the surface level never exceeds the total.

# %%
probe = type(options)(mesh_extraction=True)                     # a fresh EvaluationOptions
for set_levels, set_surface in ((1, 4), (5, 4), (3, 5)):
    probe.number_octree_levels, probe.number_octree_levels_surface = set_levels, set_surface
    print(f"set levels {set_levels}, surface {set_surface} -> used levels {probe.number_octree_levels}, "
          f"surface {probe.number_octree_levels_surface}")
surface_level = levels[options.number_octree_levels_surface - 1]
units = at_corners(surface_level.outputs[-1].block, surface_level)
crossed = (units == 3).any(axis=1) & (units == 4).any(axis=1)
centers, size = cells(surface_level)
print(f"level {options.number_octree_levels_surface - 1}: {crossed.sum()} cells hold both ids 3 and 4; "
      f"the lower mesh has {meshes['lower'].n_points} vertices")
offset = np.abs(meshes['lower'].points[:, None, :] - centers[crossed][None])       # vertex to cell center (m)
inside = np.all(offset <= size / 2 + 1e-6, axis=2).any(axis=1)
print(f"mesh vertices inside or on one of those cells: {inside.mean():.1%} "
      f"({meshes['lower'].n_points / crossed.sum():.2f} vertices per cell)")

# %%
out = surface_level.outputs[-1]
crossed_cells = voxels(centers[crossed], size,
                       fault_block=np.rint(np.asarray(out.faults_block)[out.grid.octree_grid_slice])[crossed])
front = crossed_cells.extract_cells(np.flatnonzero(crossed_cells.cell_centers().points[:, 1] < Y_SECTION_M))
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(front, scalars='fault_block', cmap=['#1b6ca8', '#d1495b'], clim=(-.5, 1.5), style='wireframe',
                 line_width=1.2, lighting=False, annotations={0: 'west (0)', 1: 'east (1)'},
                 scalar_bar_args=dict(title='fault block at the cell center', n_labels=0, label_font_size=12))
plotter.add_mesh(meshes['lower'].clip('y', origin=(0., Y_SECTION_M, 0.)), color=UNITS[3].color,
                 show_edges=True, edge_color='#3d405b', line_width=.5)
box_and_axes(plotter, box=False)
plotter.add_text(f'Level-3 cells (31 m) crossed by the lower contact, y < {Y_SECTION_M:g} m,\n'
                 'and the lower mesh built in them', font_size=11)
plotter.camera_position = [(800., -1150., 850.), (500., 250., 170.), (0., 0., 1.)]
plotter.show()

# %%
# Refinement modes
# ----------------
# ``octree_refinement_mode`` also refines the neighbors of each refined cell, so that
# dual contouring finds every cell around a crossed edge. ``FAST`` adds none,
# ``BALANCED`` the six face neighbors, ``PRECISE`` all 26. Support cells are added only
# below the surface level and with meshes on. Here that is the step to level 3, so
# level 4 has the same cells in all three modes.
# With ``BALANCED``, level 3 holds the children of the cells ``FAST`` refines plus the
# children of the support cells: a halo around every contact.

# %%
by_mode, mode_seconds = {'FAST': levels}, {'FAST': total_seconds}
for mode in ('BALANCED', 'PRECISE'):
    options.octree_refinement_mode = gp.data.OctreeRefinementMode[mode]
    mode_seconds[mode], by_mode[mode] = timed(model), model.solutions.octrees_output
options.octree_refinement_mode = gp.data.OctreeRefinementMode.FAST
for mode, lv in by_mode.items():
    print(f"{mode:<9}{mode_seconds[mode]:5.2f} s  cells per level {[len(cells(l)[0]) for l in lv]}  "
          f"support cells at level 2: {(refinement_reasons(lv)[2] == 4).sum()}")

# %%
balanced = by_mode['BALANCED']
parents = np.flatnonzero(np.asarray(balanced[3].grid.octree_grid.active_cells))    # level-2 cells, in order
support = np.repeat(refinement_reasons(balanced)[2][parents] == 4, 8)               # eight children each
c3, s3 = cells(balanced[3])
front = c3[:, 1] < Y_SECTION_M
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(voxels(c3[front], s3, origin=support[front].astype(int)), scalars='origin',
                 cmap=['#cfd8dc', REASONS['support (refinement mode)']], clim=(-.5, 1.5), show_edges=True,
                 edge_color='#444444', line_width=.3, lighting=False,
                 annotations={0: 'refined by FAST too', 1: 'support cells'},
                 scalar_bar_args=dict(title='level-3 cells', n_labels=0, label_font_size=12))
box_and_axes(plotter)
plotter.add_text(f'BALANCED: level-3 cells (31 m) with y < {Y_SECTION_M:g} m\nbox: 1000 x 1000 x 500 m', font_size=11)
plotter.camera_position = [(1900., -1400., 1300.), (500., 300., 230.), (0., 0., 1.)]
plotter.camera.zoom(.85)
plotter.show()

# %%
# Cost against the number of levels
# ---------------------------------
# A regular grid with the same finest cells is a second model with ``resolution`` set.
# The sweep turns meshes off, so it times evaluation only.

# %%
options.mesh_extraction = False
sweep = {}
for n in range(1, 6):
    options.number_octree_levels = n
    seconds = timed(model)
    lv = model.solutions.octrees_output
    sweep[n] = dict(octree_s=seconds, octree_points=sum(len(cells(l)[0]) + n_corners(l) for l in lv),
                    shape=tuple(int(v) for v in lv[-1].grid.octree_grid_shape))
for n in range(2, 6):
    dense = build(resolution=list(sweep[n]['shape']))
    dense.interpolation_options.evaluation_options.mesh_extraction = False
    dense.interpolation_options.evaluation_options.number_octree_levels = 1   # the regular grid only
    sweep[n] |= dict(dense_s=timed(dense), dense_points=int(np.prod(sweep[n]['shape'])))
print(f"{'levels':>6}{'finest grid':>16}{'octree points':>15}{'octree s':>10}{'grid points':>13}{'grid s':>8}")
for n, row in sweep.items():
    grid = f"{row['dense_points']:>13}{row['dense_s']:>8.2f}" if 'dense_s' in row else f"{'-':>13}{'-':>8}"
    print(f"{n:>6}{str(row['shape']):>16}{row['octree_points']:>15}{row['octree_s']:>10.2f}{grid}")
same = (dense.solutions.raw_arrays.lith_block.reshape(lith.shape) == lith).mean()
print(f"lithology of the 5-level octree equal to the {sweep[5]['shape']} grid in {same:.2%} of cells; "
      f"cells from level 3 to 4 grew x{len(cells(levels[4])[0]) / len(cells(levels[3])[0]):.1f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
n = np.array(list(sweep))
for key, label, color in (('octree', 'octree (centers + corners)', '#1b6ca8'),
                          ('dense', 'regular grid, same finest cell', '#d1495b')):
    have = [k for k in n if f'{key}_s' in sweep[k]]
    axes[0].plot(have, [sweep[k][f'{key}_points'] for k in have], 'o-', color=color, label=label)
    axes[1].plot(have, [sweep[k][f'{key}_s'] for k in have], 'o-', color=color, label=label)
axes[0].set(yscale='log', xlabel='number_octree_levels', ylabel='points evaluated', title='Points evaluated')
axes[1].set(yscale='log', xlabel='number_octree_levels', ylabel='run time (s)', title='Run time (meshes off)')
for ax in axes:
    ax.set_xticks(n)
    ax.legend(loc='upper left')
fig.suptitle('Cost of the octree and of a regular grid with the same finest cells')

# %%
# On this small model the octree saves little: nine points per cell offset its fewer
# cells, and up to 4 levels it evaluates more points than the grid. The growth rate is
# the point. Each level multiplies the regular grid by eight. From level 3 to 4 the
# octree grew about four times, as a surface's area in cells does. Both give the same
# lithology.

# %%
# Choices made here
# -----------------
# * One normal fault and two horizons in a 1000 x 1000 x 500 m box, built in the page.
# * 5 octree levels (15.6 m finest cells), meshes from level 3 (surface level 4),
#   ``FAST`` refinement and the default ``octree_min_level`` of 2.
# * The sweep stops at 5 levels to keep the page's run time short.

# %%
# With real data
# --------------
# * Larger models have more volume away from contacts, so the octree saves more there.
# * A unit thinner than a level-2 cell can hide between corners and never refine.
#   Raise ``octree_min_level`` for thin units, or check the lithology on a regular grid.
# * Curvature refinement (``octree_curvature_threshold``, between 0 and 1) is off by
#   default and also needs ``compute_scalar_gradient``.
# * The next page builds surface meshes on the octree:
#   :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`.

# %%
# Exercises
# ---------
# * Set ``octree_min_level = 3``. How many cells does level 3 evaluate, and how much
#   longer does the run take?
# * Set ``deduplicate_octree_corners = True`` and rerun the sweep. How much of the run
#   time did the repeated corners cost?

# %%
# Built with
# ----------
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment. Each
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for package in ("gempy", "gempy_engine", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
