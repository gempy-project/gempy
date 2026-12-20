"""
The geological metric
=====================

Grades stay similar along a bed and change quickly across it. This page turns the
gradient of a GemPy scalar field into a *metric*. The metric says how long a step is,
given its direction relative to the bedding. Shortest paths in that metric give a
*geological distance* that follows folds and stops at faults. The resource series
sets its covariance, and so its kriging weights, in an approximation of this distance
(:ref:`sphx_glr_tutorials_e_geological_space_c03_embeddings_and_tetrahedra.py`).

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the example models, ``GeologicalMetricField``
                       and ``AnisotropicGraph``, the series choices), ``scipy`` (graph
                       shortest paths), ``pyvista`` (3D figures), ``matplotlib``
                       (2D figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   You should know how GemPy computes a scalar field and lithology on a regular grid.
   The resource pages
   :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py` and
   :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` use the metric
   built here; this page explains what is inside it.
"""


# %%
# A folded layer with gradients
# -----------------------------
# The example model is a small anticline computed by GemPy: two horizons over a
# basement, 100 m by 40 m by 100 m. We study the ``lower`` unit, 30 m thick.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap
from matplotlib.patches import Ellipse

from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.property_estimation.geological_coordinates import AnisotropicGraph, GeologicalMetricField
from gempy_plugins.resource_reporting.examples.tutorial_project import CHOICES

RESOLUTION = (50, 12, 50)     # cells of 2 m x 3.3 m x 2 m
UNIT = 'lower'
RATIO = 5                     # anisotropy ratio of the first sections
CONTINUITY_SCALE = 1.         # s: distances in metres across bedding
STENCIL_RADIUS = 3            # graph neighbours up to 3 cells away (compared below)
SOURCE = np.array([30., 21.7, 58.])   # figure choice: mid-layer on the west limb
model = make_geological_model('folded', resolution=RESOLUTION, compute_gradients=True)
for name in ('RESOLUTION', 'UNIT', 'RATIO', 'CONTINUITY_SCALE', 'STENCIL_RADIUS', 'SOURCE'):
    print(f"{name:<15} {globals()[name]}")
print('compute_scalar_gradient', model.interpolation_options.evaluation_options.compute_scalar_gradient)

# %%
# ``make_geological_model`` switches on ``compute_scalar_gradient`` before it calls
# ``gp.compute_model``. For your own model, set
# ``model.interpolation_options.evaluation_options.compute_scalar_gradient = True``
# and compute on a dense regular grid. Small helpers draw sections and 3D views.

# %%
grid = model.grid.dense_grid
shape, extent = tuple(int(n) for n in grid.resolution), np.asarray(grid.extent)
spacing = (extent[1::2] - extent[::2]) / shape
J = int(SOURCE[1] // spacing[1])                       # the section through the source
y_section = extent[2] + (J + .5) * spacing[1]
XZ = extent[[0, 1, 4, 5]]
unit_color = {e.name: e.color for e in model.structural_frame.structural_elements}[UNIT]


def section(values):
    """The x-z section at y_section of a flat C-order array, ready for imshow."""
    return np.asarray(values, float).reshape(shape)[:, J, :].T


def show_section(ax, values, title, label=None, mask=None, source=SOURCE, levels=(5, 10), **image_kw):
    """Unit cells in grey (``mask``, default: the active cells), a field, contours and the source."""
    inside = section(metric.active_mask if mask is None else mask)
    ax.imshow(np.where(inside, 1., np.nan), origin='lower', extent=XZ, cmap=ListedColormap(['#c8c8c8']))
    ax.contour(inside, levels=[.5], origin='lower', extent=XZ, colors='k', linewidths=.8)
    image = None
    if values is not None:
        image = ax.imshow(section(values), origin='lower', extent=XZ, **({'cmap': 'magma_r'} | image_kw))
        if levels:
            ax.clabel(ax.contour(section(values), levels=levels, origin='lower', extent=XZ, colors='w',
                                 linewidths=1.2), fmt='%.0f', fontsize=8)
    if source is not None:
        ax.plot(*source[[0, 2]], 'c*', ms=13, mec='k', label='source cell')
    ax.set(xlabel='x (m)', ylabel='z (m)', title=title, ylim=(20, 100), aspect='equal')
    if label:
        ax.figure.colorbar(image, ax=ax, shrink=.75, label=label)
    return image


def cell_grid(values, name):
    """PyVista image whose cells are the model cells, holding one array."""
    image = pv.ImageData(dimensions=np.array(shape) + 1, spacing=spacing, origin=extent[::2])
    image.cell_data[name] = np.asarray(values, float).reshape(shape).ravel(order='F')
    return image


def bar(title):
    """Scalar-bar settings: right of the legend, whole-number labels."""
    return dict(title=title, position_x=.4, width=.55, fmt='%.0f')


def finish(plotter, title, camera, zoom=1., focus=(50, 20, 52), ylabels=True):
    """Title, labelled axes and an explicit camera, then show."""
    plotter.add_title(title, font_size=10)
    plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=8, n_ylabels=2,
                        show_ylabels=ylabels, fmt='%.0f', location='outer')
    plotter.camera_position = [camera, focus, (0, 0, 1)]
    plotter.camera.zoom(zoom)
    plotter.show()


# %%
# The scalar-field gradient
# -------------------------
# The gradient of the scalar field points across the layering. Normalised, it is the
# bedding normal ``n`` of every cell. ``GeologicalMetricField.from_gempy`` reads the
# gradients of the unit's structural group and keeps the normals.

# %%
metric = GeologicalMetricField.from_gempy(model, UNIT, anisotropy_ratio=RATIO,
                                          continuity_scale=CONTINUITY_SCALE)
active = metric.active_mask.ravel()
dip = np.where(active, np.degrees(np.arccos(np.clip(np.abs(metric.normals[:, 2]), 0, 1))), np.nan)
print(f"{active.sum()} active cells in '{UNIT}', {metric.invalid_gradient_count} with an unusable gradient")
print(f"bedding dip {np.nanmin(dip):.1f} to {np.nanmax(dip):.1f} degrees")
pick = np.zeros(shape, bool)
pick[1::3, J, 1::3] = True
pick = pick.ravel() & active
fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
show_section(ax, dip, f'Bedding normals from the GemPy gradient, y = {y_section:.1f} m',
             'Bedding dip (degrees)', source=None, levels=None, cmap='viridis')
ax.quiver(*metric.positions[pick][:, [0, 2]].T, *metric.normals[pick][:, [0, 2]].T, scale=25, width=.004,
          label='bedding normal n')
_ = ax.legend(loc='upper right', fontsize=8)

# %%
# The metric tensor in one cell
# -----------------------------
# The metric ``M`` measures a step ``d`` as ``sqrt(d^T M d)``. With the anisotropy
# ``ratio`` and the ``continuity_scale`` ``s`` it is
#
# ``M = ((I - n n^T) / ratio^2 + n n^T) / s^2``.
#
# A metre across the bedding (along ``n``) costs ``1 / s``. A metre along it costs
# ``1 / (ratio * s)``. With ``s = 1`` (the default) distances are in metres across
# bedding. We rebuild ``M`` by hand in the source cell and compare.

# %%
cell = int(np.argmin(np.where(active, np.linalg.norm(metric.positions - SOURCE, axis=1), np.inf)))
n = metric.normals[cell]
by_hand = ((np.eye(3) - np.outer(n, n)) / RATIO ** 2 + np.outer(n, n)) / CONTINUITY_SCALE ** 2
along = np.cross(n, [0., 1., 0.])                  # a unit step along the bedding, in the section
with np.printoptions(precision=4, suppress=True):
    print(f"cell at {metric.positions[cell]}, n = {n}")
    print("M by hand:\n", by_hand)
    print("matches metric.tensors():", np.allclose(by_hand, metric.tensors(np.array([cell]))[0]))
    print(f"eigenvalues {np.linalg.eigvalsh(by_hand)}  (1/(ratio s)^2 twice, then 1/s^2)")
for label, step in (('1 m across bedding (along n)', n), ('1 m along bedding', along),
                    ('1 m vertical', np.array([0., 0., 1.]))):
    print(f"{label:<30} costs {np.sqrt(step @ by_hand @ step):.3f}")

# %%
# The metric as ellipsoids
# ------------------------
# The steps that cost exactly 1 form an ellipsoid: semi-axis ``s`` across the bedding
# and ``ratio * s`` along it. It is ``M^(-1/2)`` applied to a unit sphere, computed
# here from each tensor's eigenvectors. The ellipses lie flat in the beds and bend
# with the fold. They are drawn at 0.9 of their size so that they do not overlap.

# %%
GLYPH = 0.9     # figure choice: drawn size of the unit-cost ellipsoids
subset = np.zeros(shape, bool)
subset[2::5, J, 1::4] = True
subset = np.flatnonzero(subset.ravel() & active)
values, vectors = np.linalg.eigh(metric.tensors(subset))
inverse_root = np.einsum('cij,cj,ckj->cik', vectors, values ** -.5, vectors)   # M^(-1/2)
unit_cells = cell_grid(dip, 'dip (degrees)').threshold(-1.)
fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
show_section(ax, None, f'Unit-cost ellipses (ratio {RATIO}, drawn at {GLYPH:g} of size), y = {y_section:.1f} m')
for c in subset:
    tangent = np.cross(metric.normals[c], [0., 1., 0.])
    semi = GLYPH * CONTINUITY_SCALE
    ax.add_patch(Ellipse(metric.positions[c, [0, 2]], 2 * semi * RATIO, 2 * semi,
                         angle=np.degrees(np.arctan2(tangent[2], tangent[0])), fc='tab:orange', ec='k', lw=.5))
ax.add_patch(Ellipse((0, 0), 0, 0, fc='tab:orange', ec='k', lw=.5, label='steps that cost 1 (scaled)'))
_ = ax.legend(loc='upper right', fontsize=8)

# %%
# In 3D each ellipsoid is a flat disc parallel to the bedding. A geological metre
# reaches five times farther along the beds than across them.

# %%
sphere = pv.Sphere(radius=1., theta_resolution=16, phi_resolution=10)
discs = []
for c, transform in zip(subset, inverse_root):
    disc = sphere.copy()
    disc.points = metric.positions[c] + GLYPH * sphere.points @ transform.T
    disc['dip (degrees)'] = np.full(disc.n_points, dip[c])
    discs.append(disc)
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(pv.merge(discs), cmap='viridis', smooth_shading=True,
                 scalar_bar_args=bar('Bedding dip (degrees)'))
plotter.add_mesh(unit_cells.clip(normal='y', origin=(0, y_section + 4, 0), invert=False), color=unit_color,
                 opacity=.25)
plotter.add_mesh(unit_cells.outline(), color='k')
finish(plotter, f"Unit-cost ellipsoids of the metric, ratio {RATIO}, at y = {y_section:.1f} m",
       (-20, -150, 85), 1.05, focus=(50, 20, 46), ylabels=False)

# %%
# Geological distance from one point
# ----------------------------------
# ``AnisotropicGraph.from_metric`` joins each active cell to its neighbours in the
# same unit and fault block. Each edge costs ``sqrt(d^T M d)``, with ``M`` averaged
# over its two ends. Dijkstra's shortest paths give the geological distance from a
# source cell. Graph nodes count active cells only, so results go back to the grid.

# %%
def geological_distance(metric, source=SOURCE, radius=STENCIL_RADIUS):
    """Shortest-path distance from the active cell nearest ``source``, on the full grid."""
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=radius)
    node = int(np.argmin(np.linalg.norm(graph.positions - source, axis=1)))
    full = np.full(metric.active_mask.size, np.nan)
    full[graph.node_indices] = graph.shortest_paths(node)[0]
    full[np.isinf(full)] = np.nan          # unreachable cells
    return full, graph


def metric_at(geomodel, ratio, **kwargs):
    """The metric of UNIT for one anisotropy ratio, with this page's continuity scale."""
    return GeologicalMetricField.from_gempy(geomodel, UNIT, anisotropy_ratio=ratio,
                                           continuity_scale=CONTINUITY_SCALE, **kwargs)


geo, graph = geological_distance(metric)
euclid = np.where(active, np.linalg.norm(metric.positions - metric.positions[cell], axis=1), np.nan)
print(f"{len(graph.node_indices)} nodes, {graph.adjacency.nnz // 2} edges, "
      f"{len(np.unique(graph.component_ids))} connected component(s)")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
show_section(axes[0], euclid, 'Euclidean distance', 'Euclidean distance (m)', levels=(5, 10, 15))
show_section(axes[1], geo, f'Geological distance, ratio {RATIO}', 'Geological distance (m across bedding)',
             levels=(5, 10, 15))
axes[0].legend(loc='lower left', fontsize=8)
_ = fig.suptitle(f'Distance from one cell, section y = {y_section:.1f} m (white: 5, 10, 15 m contours)')

# %%
# The colour scales differ: a geological metre is a metre across bedding, and a metre
# along bedding counts one fifth. The 10 m geological contour runs far along the beds
# and only 10 m across them. In 3D, the red surface is the 12 m isosurface, cut open
# at the source; the cut face carries 4 and 8 m contours. It runs the full 40 m in y:
# that direction lies in the beds, so it is cheap.

# %%
REACH_3D = 12.    # figure choice: geological metres
points = pv.ImageData(dimensions=shape, spacing=spacing, origin=extent[::2] + spacing / 2)
points['distance'] = np.nan_to_num(geo, nan=1e3).reshape(shape).ravel(order='F')
face = points.slice(normal='y', origin=SOURCE).threshold(REACH_3D, scalars='distance', invert=True)
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(face, scalars='distance', cmap='magma_r', clim=(0, REACH_3D),
                 scalar_bar_args=bar('Geological distance (m across bedding)'))
plotter.add_mesh(face.contour([4., 8.], scalars='distance'), color='white', line_width=3)
plotter.add_mesh(points.contour([REACH_3D], scalars='distance').clip(normal='y', origin=SOURCE, invert=False),
                 color='#d9534f', smooth_shading=True, label=f'{REACH_3D:g} m isosurface')
plotter.add_mesh(unit_cells.clip(normal='y', origin=SOURCE, invert=False), color=unit_color, opacity=.12,
                 label=f"rest of '{UNIT}'")
plotter.add_mesh(pv.Sphere(radius=1.2, center=metric.positions[cell]), color='cyan', label='source cell')
plotter.add_legend(bcolor='white', size=(.22, .15), loc='lower left', face='rectangle')
finish(plotter, f'Cells within {REACH_3D:g} m geological distance (ratio {RATIO}), cut at the source',
       (-60, -160, 130), 1.2, focus=(50, 20, 46), ylabels=False)

# %%
# How good is the graph?
# ----------------------
# Graph paths zig-zag along lattice directions, so they overestimate the shortest
# distance. With ratio 1 the metric is Euclidean: on one limb the graph distance
# should match the straight line. Other ratios have no exact answer here, so each
# stencil is compared with radius 4. That checks convergence, not true error.

# %%
RATIOS = (1, 5, 20)
near = (euclid > 0) & (np.abs(metric.positions[:, 0] - SOURCE[0]) < 15)    # same limb: straight lines stay inside
fields = {}


def spread(quotient):
    """Median and P90 of a distance quotient minus one, as text."""
    return f"{np.median(quotient - 1):+.1%}/{np.percentile(quotient - 1, 90):+.1%}"


for r in RATIOS:
    by_radius = {radius: geological_distance(metric_at(model, r), radius=radius)[0] for radius in (1, 2, 3, 4)}
    fields[r], ok = by_radius[STENCIL_RADIUS], by_radius[4] > 0
    if r == 1:
        print('ratio  1 against the straight line (median/P90):',
              ', '.join(f"radius {k} {spread(by_radius[k][near] / euclid[near])}" for k in (1, 2, 3)))
    print(f"ratio {r:>2} against radius 4 (median/P90):        ",
          ', '.join(f"radius {k} {spread(by_radius[k][ok] / by_radius[4][ok])}" for k in (1, 2, 3)))

# %%
# The anisotropy ratio
# --------------------
# The ratio sets how much cheaper a step along bedding is. Ratio 1 is isotropic, but
# paths still stay inside the unit. At ratio 20 the whole layer is close along its
# length: distance then measures mostly the position across the layer. The check
# above matters most here: at ratio 20 radius 1 is far off, radius 3 within a few %.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout='constrained')
for ax, r in zip(axes, RATIOS):
    image = show_section(ax, fields[r], f'ratio {r}', vmin=0, vmax=30)
    ax.set_ylabel('z (m)' if r == RATIOS[0] else '')
fig.colorbar(image, ax=axes, shrink=.8, label='Geological distance (m across bedding)', extend='max')
_ = fig.suptitle(f'Geological distance for three anisotropy ratios, y = {y_section:.1f} m '
                 '(white: 5 and 10 m contours; star: source)')

# %%
# Faults as barriers
# ------------------
# The faulted variant has a vertical fault at x = 50 m. It has no vertical offset in
# this model, but it splits each unit into two fault blocks. The metric labels each
# (unit, fault block) pair, and the graph never joins different labels. So the fault
# is a barrier even with ``fault_block=None``; ``fault_block=0`` or ``1`` picks a side.

# %%
faulted = make_geological_model('faulted', resolution=RESOLUTION, compute_gradients=True)
both = metric_at(faulted, RATIO)
FAULT_SOURCE = np.array([44., 21.7, 70.])    # figure choice: just west of the fault
barrier, fault_graph = geological_distance(both, source=FAULT_SOURCE)
f_active = both.active_mask.ravel()
f_cell = int(np.argmin(np.where(f_active, np.linalg.norm(both.positions - FAULT_SOURCE, axis=1), np.inf)))
f_euclid = np.where(f_active, np.linalg.norm(both.positions - both.positions[f_cell], axis=1), np.nan)
print("domain keys (lith id, fault block):", both.metadata['domain_keys'])
print(f"fault_block=None: {f_active.sum()} cells, components of "
      f"{np.unique(fault_graph.component_ids, return_counts=True)[1].tolist()} cells")
print(f"fault_block=0:    {metric_at(faulted, RATIO, fault_block=0).active_mask.sum()} cells")
print(f"{np.sum(f_euclid <= 15)} cells lie within 15 m Euclidean of the source, "
      f"{np.sum((f_euclid <= 15) & np.isnan(barrier))} of them across the fault; "
      f"the graph reaches {np.sum(np.isfinite(barrier))} cells, the farthest at "
      f"x = {both.positions[np.isfinite(barrier), 0].max():.0f} m")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
for ax, values, title, label in ((axes[0], f_euclid, 'Euclidean distance', 'Euclidean distance (m)'),
                                 (axes[1], barrier, f'Geological distance, ratio {RATIO}',
                                  'Geological distance (m across bedding)')):
    show_section(ax, values, title, label, mask=both.active_mask, source=FAULT_SOURCE, levels=None)
    ax.axvline(50., color='k', ls='--', lw=1, label='fault-block boundary')
    ax.legend(loc='lower left', fontsize=8)
_ = fig.suptitle(f'Distance across a fault, y = {y_section:.1f} m (grey: unreachable cells of the unit)')

# %%
# In 3D the east fault block of the unit stays grey: no path reaches it.

# %%
f_cells = cell_grid(np.where(f_active, np.nan_to_num(barrier, nan=-1.), np.nan), 'distance').threshold(-2.)
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(f_cells.threshold(0.).clip(normal='y', origin=(0, y_section, 0), invert=False),
                 cmap='magma_r', scalar_bar_args=bar('Geological distance (m across bedding)'))
plotter.add_mesh(f_cells.threshold((-2., -.5)), color='#c8c8c8', label='unreachable')
plotter.add_mesh(pv.Plane(center=(50, 20, 55), direction=(1, 0, 0), i_size=90, j_size=40), color='k',
                 opacity=.25, label='fault')
plotter.add_mesh(pv.Sphere(radius=1.5, center=both.positions[f_cell]), color='cyan', label='source cell')
plotter.add_legend(bcolor='white', size=(.2, .15), loc='lower left', face='rectangle')
finish(plotter, 'Faulted variant: the fault stops the geological distance', (-80, -170, 150), .8,
       focus=(58, 20, 62))

# %%
# What this means for an estimate
# -------------------------------
# An estimate weights the samples by their covariance with a cell. In
# :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` that covariance
# decays with this distance, so it sets the kriging weights. Every composite of a
# domain still informs every cell. The series uses ``CHOICES['anisotropy_ratio']`` per
# fault block, from
# :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py` on. We
# count the cells of the folded unit within 10 geological metres of the source.

# %%
REACH = 10.    # figure choice: geological metres
print(f"resource series anisotropy_ratio: {CHOICES['anisotropy_ratio']:g}")
fields[CHOICES['anisotropy_ratio']] = geological_distance(metric_at(model, CHOICES['anisotropy_ratio']))[0]
print(f"Euclidean:  {np.sum(euclid <= REACH):>5} cells within {REACH:g} m, "
      f"spanning {np.ptp(metric.positions[euclid <= REACH, 0]):5.1f} m in x")
for r, d in sorted(fields.items()):
    print(f"ratio {r:>4g}: {np.sum(d <= REACH):>5} cells within {REACH:g} m, "
          f"spanning {np.ptp(metric.positions[d <= REACH, 0]):5.1f} m in x")

# %%
# At the series ratio of 2, one sample reaches nearly twice as far along the beds as
# in Euclidean distance (36 m against 20 m in x). It never reaches across a fault.
# The series computes the distance through an embedding:
# :ref:`sphx_glr_tutorials_e_geological_space_c03_embeddings_and_tetrahedra.py`
# measures that approximation.
# :ref:`sphx_glr_tutorials_g_resource_estimation_p16_anisotropy_and_the_estimate.py`
# follows the ratio down to tonnes and metal.

# %%
# Choices made here
# -----------------
# * The ``lower`` unit of the example fold, on a 50 x 12 x 50 grid.
# * ``continuity_scale`` 1, so distances are metres across bedding.
# * Anisotropy ratios 1, 5 and 20 for teaching; the resource series uses 2.
# * Graph edges in all directions up to 3 cells away (``stencil_radius`` 3), from the
#   error check above.
# * Source points and the 10 m and 12 m reaches are figure choices.

# %%
# With real data
# --------------
# * The metric is only as good as the GemPy gradients. Compare the normals with
#   measured dips before trusting distances.
# * The barrier follows the fault-block label of each cell, so its position is only
#   as accurate as the grid. Refine the grid near faults that matter.
# * The ratio is the CP's modelling choice. Directional variograms along and across
#   bedding inform it.
#   :ref:`sphx_glr_tutorials_e_geological_space_b02_local_anisotropy_maps.py` shows
#   them and lets the ratio vary in space.

# %%
# Exercises
# ---------
# * Set ``CONTINUITY_SCALE = 2``. How do the printed costs and the
#   distance contours change?
# * Move ``SOURCE`` to the fold crest at x = 50 m. Is the ratio-20 field symmetric?
# * Build the faulted graph with ``fault_block=1`` and a source in the east. How
#   many cells does it hold?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "pyvista", "matplotlib"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
