"""
Surface meshes by dual contouring
=================================

GemPy turns every scalar field into a triangle mesh by dual contouring on an octree.
This page builds those meshes step by step on a small folded, faulted model. It covers
octree levels, the refinement, triangulation and masking options, triangle quality, and
marching cubes for comparison. Contact meshes bound the resource domains, so their
accuracy reaches every domain volume.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]" scikit-image``
   :Beyond core GemPy: ``gempy_plugins`` (the folded example model and the domain
                       colours of the resource series), ``gempy_viewer`` (the GemPy
                       section), ``pyvista`` (3D views and mesh sections),
                       ``scikit-image`` (marching cubes), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py` shows the octree this page meshes, and
   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the regular and
   octree grids. The model is the folded, faulted geometry of the resource series
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`).
   :doc:`/meshing_and_field_queries` is the reference for every option used here.
"""

# %%
# A folded, faulted model with an unconformity
# --------------------------------------------
# The resource series uses two folded horizons cut by a vertical fault without throw.
# Here the east side drops 12 m and a flat unconformity erodes the fold crest. Meshes
# therefore meet a fault and an erosion surface.

# %%
import sys
import time

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy as gp
import gempy_viewer as gpv      # sets its own matplotlib style on import; restored after its figure
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from gempy.core.data.grid_modules import RegularGrid
from gempy.modules.mesh_extranction.marching_cubes import set_meshes_with_marching_cubes
from gempy_engine.core.data.raw_arrays_solution import RawArraysSolution
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle

from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.resource_reporting.examples.tutorial_project import DOMAIN_COLORS, EAST, WEST

FAULT_X_M, THROW_M, UNCONFORMITY_Z_M = 55., 12., 72.   # chosen for this synthetic example
Y_SECTION_M = 21.                                       # the 2D sections; not on an octree cell face

model = make_geological_model('faulted', resolution=(50, 10, 50), compute_gradients=False)
for element in model.structural_frame.structural_elements:
    for data in (element.surface_points.data, element.orientations.data):
        if element.name == 'fault':
            data['X'] = FAULT_X_M                           # off x = 50 m, where the octree splits the box
        elif element.name in ('upper', 'lower'):
            data['Z'][data['X'] > FAULT_X_M] -= THROW_M     # drop the east side
x, y = (a.ravel() for a in np.meshgrid([10., 50., 90.], [8., 32.], indexing='ij'))
cover = gp.data.StructuralElement(
    name='unconformity', color='#9bbf85',
    surface_points=gp.data.SurfacePointsTable.from_arrays(x=x, y=y, z=np.full(6, UNCONFORMITY_Z_M),
                                                          names='unconformity'),
    orientations=gp.data.OrientationsTable.from_arrays(
        x=np.array([30.]), y=np.array([20.]), z=np.array([UNCONFORMITY_Z_M]),
        G_x=np.zeros(1), G_y=np.zeros(1), G_z=np.ones(1), names='unconformity'))
model.structural_frame.insert_group(0, gp.data.StructuralGroup(
    name='cover', elements=[cover], structural_relation=gp.data.StackRelationType.ERODE))
COLORS = {e.name: e.color for e in model.structural_frame.structural_elements if e.name != 'basement'}
print('groups, youngest first:', [(g.name, g.structural_relation.name) for g in model.structural_frame.structural_groups])
print(f"fault at x = {FAULT_X_M:g} m, throw {THROW_M:g} m (east down), unconformity at z = {UNCONFORMITY_Z_M:g} m; "
      f"the fault offsets the cover: {bool(model.structural_frame.fault_relations[1, 0])}")

# %%
# Each comparison changes one evaluation option from this baseline and computes again.
# Overlap handling is off; page 2 covers it. Small helpers turn the meshes into
# ``pyvista`` objects, print their sizes and draw them in a section.

# %%
BASE = dict(mesh_extraction=True, number_octree_levels=1, number_octree_levels_surface=4,
            octree_refinement_mode=gp.data.OctreeRefinementMode.FAST,
            triangulation_method=gp.data.TriangulationMethod.LEGACY,
            mesh_extraction_masking_options=gp.data.MeshExtractionMaskingOptions.INTERSECT,
            mesh_extraction_overlap=gp.data.DualContouringOverlap.none)
CONFIG = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False)

def surfaces():
    """One PolyData per surface of the last computation, in world coordinates (m)."""
    return {e.name: pv.PolyData(e.vertices, np.insert(e.edges, 0, 3, axis=1).ravel())
            for e in model.structural_frame.structural_elements if e.vertices is not None and len(e.edges)}

def compute(**changes):
    """Compute with BASE plus ``changes``; return the seconds taken and the surface meshes."""
    for key, value in {**BASE, **changes}.items():
        setattr(model.interpolation_options.evaluation_options, key, value)
    start = time.perf_counter()
    gp.compute_model(model, CONFIG)
    return time.perf_counter() - start, surfaces()

def table(label, seconds, meshes):
    print(f"{label:<24}{seconds:>6.2f} s  " + "  ".join(f"{n} {m.n_points}/{m.n_cells}" for n, m in meshes.items()))

def section(ax, meshes, **style):
    """Draw where each mesh crosses the plane y = Y_SECTION_M."""
    for name, mesh in meshes.items():
        cut = mesh.slice(normal='y', origin=(0., Y_SECTION_M, 0.))
        if cut.n_cells:
            ax.add_collection(LineCollection(cut.points[cut.lines.reshape(-1, 3)[:, 1:]][:, :, [0, 2]],
                                             colors=COLORS[name], **style))

def handles(names=COLORS, **style):
    return [plt.Line2D([], [], color=COLORS[n], lw=2, label=n, **style) for n in names]

def legend(plotter, entries, **options):
    """A legend with colour swatches and bold labels, so pale colours stay readable."""
    plotter.add_legend(entries, bcolor='w', face='rectangle', **options).GetEntryTextProperty().BoldOn()

def show_panels(panels, camera, entries=None, window=(1500, 540), zoom=1.):
    """One 3D subplot per (title, [(mesh, add_mesh options), ...]), all seen from ``camera``."""
    plotter = pv.Plotter(shape=(1, len(panels)), window_size=window, border=False)
    for col, (title, layers) in enumerate(panels):
        plotter.subplot(0, col)
        for mesh, options in layers:
            plotter.add_mesh(mesh, **options)
        plotter.add_text(title, font_size=11)
        plotter.camera_position = camera
        plotter.camera.zoom(zoom)
    legend(plotter, entries or [[n, c] for n, c in COLORS.items()], size=(.2, .25), loc='lower right')
    plotter.show()

def styled(meshes, **options):
    return [(mesh, dict(color=COLORS[n], show_edges=True, edge_color='k', line_width=.5) | options)
            for n, mesh in meshes.items()]

seconds, meshes = {}, {}
seconds[4], meshes[4] = compute()
print('                       vertices/triangles per surface')
table('baseline, 4 levels', seconds[4], meshes[4])

# %%
# GemPy draws the inputs and the lithology of its regular grid (2 m cells) in a section.
# The fault offsets the horizons and stops at the unconformity.

# %%
plot = gpv.plot_2d(model, direction='y', cell_number=5, show_boundaries=False, show=False)
plot.axes[0].set(xlabel='x (m)', ylabel='z (m)', title='GemPy section y = 22 m: inputs and lithology (2 m cells)')
plt.style.use('default')    # back to matplotlib's style for the figures below

# %%
# The octree
# ----------
# Dual contouring does not use the regular grid. GemPy evaluates the fields on an octree:
# 2 x 2 x 2 cells over the extent, each split into eight at the next level. Below
# ``octree_min_level`` it splits every cell; above it only cells whose corners hold
# different units or fault blocks.

# %%
levels = model.solutions.octrees_output

def cells(level):
    """Centres (m) and size (m) of the cells of one octree level."""
    return (model.input_transform.apply_inverse(level.grid.octree_grid.values),
            np.array(level.dxdydz) / model.input_transform.scale)

def in_section(centres, size, **style):
    """The cells that cross y = Y_SECTION_M, as rectangles in the xz plane."""
    near = centres[np.abs(centres[:, 1] - Y_SECTION_M) < size[1] / 2]
    return PatchCollection([Rectangle((cx - size[0] / 2, cz - size[2] / 2), size[0], size[2])
                            for cx, cz in near[:, [0, 2]]], **style)


print('octree_min_level =', model.interpolation_options.evaluation_options.octree_min_level)
print(f"{'level':>5}{'cells evaluated':>17}{'cells if dense':>16}   cell size (m)")
for i, level in enumerate(levels):
    print(f"{i:>5}{len(cells(level)[0]):>17}{(2 ** (i + 1)) ** 3:>16}   {cells(level)[1].round(2)}")

# %%
# The cells in 3D, cut away at y = 20 m. Levels 1 and 2 cover the whole model. Level 3
# keeps only cells near a contact or the fault. Each mesh vertex sits in one of them.

def boxes(level):
    centres, size = cells(level)
    return pv.PolyData(centres[centres[:, 1] < 20.]).glyph(
        geom=pv.Cube(x_length=size[0], y_length=size[1], z_length=size[2]), scale=False, orient=False)

CAMERA = [(-95., -150., 175.), (50., 20., 45.), (0., 0., 1.)]
clipped = {n: m.clip('y', origin=(0., 20., 0.)) for n, m in meshes[4].items()}
show_panels([(f'level {i}: {len(cells(levels[i])[0])} cells of {cells(levels[i])[1][0]:g} m in x and z',
              [(boxes(levels[i]), dict(style='wireframe', color='#4d7c0f', line_width=1))] +
              styled(clipped, show_edges=False, opacity=.85)) for i in (1, 2, 3)], CAMERA)

# %%
# Octree levels for the surfaces
# ------------------------------
# ``number_octree_levels_surface`` sets the level the meshes come from. Each extra level
# halves the cell size and roughly quadruples the triangles. ``number_octree_levels`` is
# the depth of the whole octree; with 5 levels and surfaces at 4 the meshes do not change.

# %%
def octree_points():
    """Points evaluated on the octree: cell centres plus eight corners per cell."""
    return sum(len(lv.grid.octree_grid.values) + len(lv.grid.corners_grid.values) for lv in model.solutions.octrees_output)

points = {4: octree_points()}
for n in (3, 5):
    seconds[n], meshes[n] = compute(number_octree_levels_surface=n)
    points[n] = octree_points()
deeper_seconds, deeper = compute(number_octree_levels=5)       # 5 levels, meshes from level 4
for n in (3, 4, 5):
    table(f'surfaces from {n} levels', seconds[n], meshes[n])
table('5 levels, surfaces at 4', deeper_seconds, deeper)
print('octree points evaluated:', dict(sorted(points.items())), '| last row identical to 4 levels:',
      all(np.array_equal(deeper[n].points, meshes[4][n].points) for n in meshes[4]))

# %%
show_panels([(f'number_octree_levels_surface = {n}\n{sum(m.n_cells for m in meshes[n].values())} triangles, '
              f'{seconds[n]:.1f} s', styled(meshes[n])) for n in (3, 4, 5)], CAMERA)

# %%
# Refinement modes
# ----------------
# ``octree_refinement_mode`` chooses which neighbours of a refined cell are refined
# too. ``FAST`` adds none, ``BALANCED`` the six face neighbours, ``PRECISE`` all 26.
# Dual contouring needs the four cells around each crossed edge. ``mesh.support_report``
# counts crossed edges without them; with ``FAST`` it needs ``interpolation_options.debug``.

# %%
model.interpolation_options.debug = True
leaves, unsupported = {}, {}
print(f"{'mode':<10}{'time':>7}{'last-level cells':>18}{'same mesh':>11}   crossed edges without support")
for mode in gp.data.OctreeRefinementMode:
    mode_seconds, mode_meshes = compute(octree_refinement_mode=mode)
    leaves[mode] = cells(model.solutions.octrees_output[-1])[0]
    unsupported[mode] = {e.name: e.mesh.support_report['internal_refinement_boundary_edge_count']
                         for e in model.structural_frame.structural_elements if e.mesh is not None}
    same = all(np.array_equal(mode_meshes[n].faces, meshes[4][n].faces) and
               np.allclose(mode_meshes[n].points, meshes[4][n].points) for n in meshes[4])
    print(f"{mode.name:<10}{mode_seconds:>6.2f}s{len(leaves[mode]):>18}{str(same):>11}   {unsupported[mode]}")
model.interpolation_options.debug = False

# %%
# ``FAST`` leaves 36 crossed edges of ``upper`` without support, yet all three meshes
# are the same as the baseline. On this model the support cells only nearly double the
# last level; the figure shows where they go.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout='constrained', sharey=True)
size = cells(levels[-1])[1]
fast = {tuple(c) for c in leaves[gp.data.OctreeRefinementMode.FAST].round(3)}
for ax, (mode, centres) in zip(axes, leaves.items()):
    added = np.array([tuple(c) not in fast for c in centres.round(3)])
    for keep, color in ((~added, '#9aa5b1'), (added, '#d1495b')):
        ax.add_collection(in_section(centres[keep], size, fc=color, ec='w', lw=.4))
    section(ax, meshes[4], lw=1.8)
    ax.set(xlim=(0, 100), ylim=(0, 100), aspect='equal', xlabel='x (m)', title=f'{mode.name}: {len(centres)} cells')
axes[0].set_ylabel('z (m)')
fig.legend(handles=[Rectangle((0, 0), 1, 1, color='#9aa5b1', label='cells FAST refines'),
                    Rectangle((0, 0), 1, 1, color='#d1495b', label='support cells added')] + handles(),
           loc='outside lower center', ncol=6, title='last-level (level 3) cells and meshes')
fig.suptitle(f'Last-level octree cells crossing y = {Y_SECTION_M:g} m for the three refinement modes')

# %%
# Triangulation
# -------------
# Dual contouring puts one vertex in each crossed cell. The four cells around each
# crossed edge form a quad of two triangles. ``LEGACY`` builds triangles from each
# cell's neighbours; ``QUADS`` emits complete quads only. At 4 levels they agree
# triangle for triangle, so we compare them at 5 levels.

# %%
seconds['quads'], quads = compute(number_octree_levels_surface=5,
                                  triangulation_method=gp.data.TriangulationMethod.QUADS)

def edges_of(mesh, kind):
    """Border edges (one triangle) or non-manifold edges (three or more triangles)."""
    return mesh.extract_feature_edges(boundary_edges=kind == 'border', non_manifold_edges=kind == 'non-manifold',
                                      feature_edges=False, manifold_edges=False)

def key(mesh):
    """Each triangle as its sorted vertex coordinates, so equal triangles compare equal."""
    return [tuple(np.sort(mesh.points[f].round(3), axis=0).ravel()) for f in mesh.faces.reshape(-1, 4)[:, 1:]]

def only_in(a, b):
    """Triangles of mesh ``a`` missing from mesh ``b``, compared by vertex coordinates."""
    other = set(key(b))
    return a.extract_cells(np.array([i for i, k in enumerate(key(a)) if k not in other], dtype=int))

print(f"{'5 levels':<9}{'surface':<8}{'triangles':>10}{'repeated':>9}{'border edges':>14}{'non-manifold':>14}"
      f"{'more than other':>17}{'not in other':>14}")
for label, mesh_set, other in (('LEGACY', meshes[5], quads), ('QUADS', quads, meshes[5])):
    for n in ('upper', 'lower'):
        m = mesh_set[n]
        print(f"{label:<9}{n:<8}{m.n_cells:>10}{m.n_cells - len(set(key(m))):>9}{edges_of(m, 'border').n_cells:>14}"
              f"{edges_of(m, 'non-manifold').n_cells:>14}{m.n_cells - other[n].n_cells:>17}"
              f"{only_in(m, other[n]).n_cells:>14}")

# %%
# ``LEGACY`` has two triangles per horizon that ``QUADS`` lacks. They sit on complete
# quads, so their edges are shared by three triangles (non-manifold edges). On ``upper``
# ``LEGACY`` also repeats two more triangles than ``QUADS`` does: 4 more in all. Some
# non-manifold edges remain in both; page 2 counts edges of every kind.

# %%
extra = only_in(meshes[5]['lower'], quads['lower'])
spot = extra.extract_cells([0]).points.mean(axis=0)
lifted = extra.translate((0., 0., .05))                     # drawn just above the triangles it overlaps
show_panels([(f'{label}, lower horizon: {extra.n_cells if label == "LEGACY" else 0} extra triangles\n'
              f'cells 3.125 x 1.25 x 3.125 m',
              styled({'lower': mesh_set['lower']}, line_width=1, opacity=.7) +
              [(edges_of(mesh_set['lower'], 'non-manifold'), dict(color='#f2b705', line_width=5))] +
              ([(lifted, dict(color='#d1495b', show_edges=True, edge_color='k', line_width=2))] if label == 'LEGACY' else []))
             for label, mesh_set in (('LEGACY', meshes[5]), ('QUADS', quads))],
            [spot + np.array([-6., -12., 14.]), spot, (0., 0., 1.)],
            [['lower', COLORS['lower']], ['extra LEGACY triangle', '#d1495b'], ['non-manifold edge', '#f2b705']],
            window=(1400, 560))

# %%
# Masking between stacks
# ----------------------
# ``mesh_extraction_masking_options`` chooses the cells that may hold a mesh of each
# stack. ``INTERSECT`` keeps cells where the stack's rock is present at any corner.
# ``DISJOINT`` also drops cells a younger stack has already used. ``RAW`` keeps every
# cell. Masking acts between stacks: the fault plane is cropped under the cover.

# %%
masked = {'INTERSECT': meshes[4]}
for option in ('DISJOINT', 'RAW'):
    mask_seconds, masked[option] = compute(mesh_extraction_masking_options=gp.data.MeshExtractionMaskingOptions[option])
    table(option, mask_seconds, masked[option])
show_panels([(f'{option}: upper {m["upper"].n_cells}, fault {m["fault"].n_cells} triangles\ncells 6.25 x 2.5 x 6.25 m',
              styled(m)) for option, m in masked.items()], [(-20., -75., 115.), (42., 20., 68.), (0., 0., 1.)], zoom=.75)

# %%
# In section, ``INTERSECT`` lets ``upper`` run up to one cell past the unconformity.
# ``DISJOINT`` drops the cells the unconformity uses, so ``upper`` stops short of it.
# ``RAW`` also lets the fault through the cover. Horizons appear only where the octree
# was refined.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), layout='constrained', sharey=True)
for ax, (option, mesh_set) in zip(axes, masked.items()):
    section(ax, mesh_set, lw=2)
    ax.set(xlim=(10, 90), ylim=(55, 90), aspect='equal', xlabel='x (m)', title=option)
axes[0].set_ylabel('z (m)')
fig.legend(handles=handles(['unconformity', 'fault', 'upper']), loc='outside right center')
fig.suptitle(f'Meshes at y = {Y_SECTION_M:g} m for the three masking options (4 octree levels)')

# %%
# Marching cubes on a dense grid
# ------------------------------
# Marching cubes contours a field sampled on a regular grid. GemPy's
# ``set_meshes_with_marching_cubes`` needs dense-grid solutions. A 32 x 32 x 32 grid has
# the cell size of the level-4 octree cells, where 5 levels put the meshes.

# %%
model.grid.dense_grid = RegularGrid(extent=model.grid.extent, resolution=np.array([32, 32, 32]))
model.interpolation_options.block_solutions_type = RawArraysSolution.BlockSolutionType.DENSE_GRID
dense_seconds, _ = compute(mesh_extraction=False)
start = time.perf_counter()
set_meshes_with_marching_cubes(model)
dense_seconds += time.perf_counter() - start
grid = model.grid.regular_grid
half_cell = np.array([grid.dx, grid.dy, grid.dz]) / 2
z_mean = model.structural_frame.get_element_by_name('unconformity').vertices[:, 2].mean()
low = np.isclose(UNCONFORMITY_Z_M - z_mean, half_cell[2], atol=.1 * half_cell[2])   # the offset of this GemPy version
print(f"unconformity vertices at z = {z_mean:.2f} m (input {UNCONFORMITY_Z_M:g} m); half a cell is {half_cell.round(3)} m; "
      f"shift by half a cell: {low}")
cubes = {name: mesh.translate(half_cell if low else 0 * half_cell) for name, mesh in surfaces().items()}
table('marching cubes, 32^3', dense_seconds, cubes)
table('dual contouring, 5 lv', seconds[5], meshes[5])
print(f"points evaluated: dense grid {32 ** 3}, octree at 5 levels {points[5]}")

# %%
# This GemPy version's ``set_meshes_with_marching_cubes`` puts vertices half a cell low;
# the code above measures and undoes that. Marching cubes is faster here. The octree evaluates eight
# corners per cell, so on this small model it evaluates more points than the dense grid.
# Its points grow about x4 per level, a dense grid's x8.

# %%
fig, ax = plt.subplots(figsize=(7, 6.5), layout='constrained')
for mesh_set, ls in ((meshes[5], '-'), (cubes, '--')):
    section(ax, {'lower': mesh_set['lower'], 'fault': mesh_set['fault']}, lw=2.5, linestyles=ls)
for axis in (ax.xaxis, ax.yaxis):
    axis.set_ticks(np.arange(0, 101, 3.125), minor=True)
ax.grid(which='minor', color='.7', lw=.6)
ax.set(xlim=(43, 67), ylim=(29, 51), aspect='equal', xlabel='x (m)', ylabel='z (m)',
       title=f'The lower horizon at the fault, y = {Y_SECTION_M:g} m')
ax.legend(handles=[plt.Line2D([], [], color=COLORS['lower'], lw=2.5, ls=ls, label=f'lower, {label}')
                   for ls, label in (('-', 'dual contouring, 5 levels'), ('--', 'marching cubes, 32^3'))] +
                  [plt.Line2D([], [], color='.7', lw=.6, label='3.125 m cells')] + handles(['fault']),
          loc='upper right')

# %%
# Neither method draws a staircase; both give smooth surfaces, unlike the cell contacts
# of a block model. The stratigraphic field jumps across the fault. Both methods
# interpolate between samples on either side of it, so the horizon becomes a ramp
# across the cells that straddle the fault. Page 2 cuts horizons at the fault.

# %%
show_panels([(f'{label}: {sum(m.n_cells for m in mesh_set.values())} triangles\ncells 3.125 x 1.25 x 3.125 m',
              styled({n: m.clip('y', origin=(0., 20., 0.)) for n, m in mesh_set.items()}))
             for label, mesh_set in (('dual contouring, 5 levels', meshes[5]), ('marching cubes, 32^3', cubes))],
            [(15., -45., 110.), (52., 20., 62.), (0., 0., 1.)], window=(1400, 560), zoom=.6)

# %%
# Away from the unconformity the two meshes look alike. Dual contouring lets ``upper``
# and the fault reach up to a cell through it (``INTERSECT``). Marching cubes stops
# ``upper`` at the lithology of the samples but does not mask faults: the fault crosses
# the whole cover.

# %%
# Triangle quality
# ----------------
# Dual contouring may put a vertex anywhere in its cell, marching cubes only on lines
# between samples. On this smooth model that shows in the triangle shapes more than in
# the positions. Thin triangles hurt the volume meshes of page 3. Two measures: the
# smallest angle (60 degrees is equilateral) and the aspect ratio (1 is equilateral).
# Both methods use cells of 3.125 x 1.25 x 3.125 m, shortest in y, so triangles are long
# in x and z. A flat quad spans one cell in x and y; its triangles have a smallest angle
# of atan(1.25 / 3.125) = 21.8 degrees, the dashed line below. Both histograms peak there:
# the peak comes from the cell shape, not from the method.

def quality(mesh_set):
    """Smallest angle (degrees) and aspect ratio of every horizon triangle."""
    tri = np.vstack([m.points[m.faces.reshape(-1, 4)[:, 1:]] for n, m in mesh_set.items() if n in ('upper', 'lower')])
    a, b, c = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).T          # opposite vertices 2, 0, 1
    cosines = np.stack([(b ** 2 + c ** 2 - a ** 2) / (2 * b * c), (a ** 2 + c ** 2 - b ** 2) / (2 * a * c),
                        (a ** 2 + b ** 2 - c ** 2) / (2 * a * b)])
    area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    longest, perimeter = np.max([a, b, c], axis=0), a + b + c
    return np.degrees(np.arccos(np.clip(cosines, -1, 1))).min(axis=0), longest * perimeter / (4 * np.sqrt(3) * area)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
for label, mesh_set, color in (('dual contouring, 5 levels', meshes[5], '#1b6ca8'),
                               ('marching cubes, 32^3', cubes, '#d1495b')):
    min_angle, aspect = quality(mesh_set)
    print(f"{label:<27} median smallest angle {np.median(min_angle):4.1f} deg, under 10 deg {np.mean(min_angle < 10):5.1%}; "
          f"median aspect ratio {np.median(aspect):.2f}, over 5 {np.mean(aspect > 5):5.1%}")
    axes[0].hist(min_angle, bins=np.linspace(0, 60, 31), histtype='step', lw=2, color=color, label=label)
    axes[1].hist(np.clip(aspect, 1, 10), bins=np.linspace(1, 10, 37), histtype='step', lw=2, color=color, label=label)
CELL_ANGLE = np.degrees(np.arctan(1.25 / 3.125))
print(f"smallest angle of the triangles of a flat quad: {CELL_ANGLE:.1f} deg")
axes[0].axvline(CELL_ANGLE, color='k', ls='--', lw=1, label=f'flat quad, {CELL_ANGLE:.1f} deg')
axes[0].set(xlabel='smallest angle of the triangle (degrees)', ylabel='triangles', title='Smallest angle')
axes[1].set(xlabel='aspect ratio (-, values over 10 drawn at 10)', ylabel='triangles', yscale='log', title='Aspect ratio')
axes[0].legend(loc='upper right')
fig.suptitle('Triangle quality of the upper and lower horizons')

# %%
# The contacts bound the resource domains
# ---------------------------------------
# In the resource series copper sits in the ``lower`` unit. In this page's variant its
# top is ``upper`` or, at the eroded crest, the unconformity. The fault splits it into a
# west and an east domain
# (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`).
# Every error in these meshes is an error in a domain boundary.

# %%
plotter = pv.Plotter(window_size=(900, 600))
for name in ('upper', 'lower'):
    for side, invert in ((WEST, True), (EAST, False)):          # split each horizon at the fault plane
        plotter.add_mesh(meshes[5][name].clip('x', origin=(FAULT_X_M, 0., 0.), invert=invert),
                         color=DOMAIN_COLORS[side], show_edges=True, edge_color='k', line_width=.3)
plotter.add_mesh(meshes[5]['fault'], color=COLORS['fault'], opacity=.6)
plotter.add_mesh(meshes[5]['unconformity'], color=COLORS['unconformity'], opacity=.35)
plotter.add_bounding_box(color='grey')
legend(plotter, [['west domain', DOMAIN_COLORS[WEST]], ['east domain', DOMAIN_COLORS[EAST]],
                 ['fault', COLORS['fault']], ['unconformity', COLORS['unconformity']]], size=(.22, .15), loc='lower right')
plotter.add_text('Contacts of the lower unit, by fault block (5 levels)\nbox: 100 x 40 x 100 m', font_size=11)
plotter.camera_position = CAMERA
plotter.show()

# %%
# Choices made here
# -----------------
# * The series' fold with a 12 m throw at x = 55 m and an unconformity at z = 72 m,
#   so that meshes meet a fault and an erosion surface.
# * Baseline: surfaces from 4 octree levels, ``FAST``, ``LEGACY``, ``INTERSECT``, no
#   overlap handling. Close-ups and marching cubes use 5 levels.
# * Marching cubes on a 32 x 32 x 32 grid, the cell size of 5 octree levels.

# %%
# With real data
# --------------
# * In larger models contacts fill less of the volume, which is where the octree saves
#   points over a dense grid. Time both on your model.
# * Choose the surface level from the cell size the contacts need. Check
#   ``support_report`` with ``BALANCED`` before using a mesh for volumes.
# * Inputs on round coordinates can put a plane exactly on octree cell faces (x = 50 m
#   here). The fault mesh then gains triangles and area; under ``BALANCED`` its area
#   about doubles while ``support_report`` stays clean. Compare mesh areas there.

# %%
# Exercises
# ---------
# * Set ``FAULT_X_M = 50.`` and compare ``FAST`` and ``BALANCED``. How do the triangle
#   count and ``.area`` of the fault mesh compare with one 40 x 72 m plane?
# * Rerun the masking comparison with ``number_octree_levels_surface=5``. Does the gap
#   of ``DISJOINT`` shrink with the cells?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "gempy_viewer", "pyvista", "skimage", "numpy", "matplotlib"):
    try:
        installed = version("scikit-image" if package == "skimage" else package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
