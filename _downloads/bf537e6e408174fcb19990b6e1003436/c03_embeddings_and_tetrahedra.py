"""
Embeddings and tetrahedra
=========================

The estimate and the simulations of the resource series do not use the geological
metric directly. They use coordinates computed from it, an embedding, and a finite
spectral basis for the Gaussian field. This page tests each numerical setting of that
chain, runs the same field model on a tetrahedral mesh and measures that mesh's
distance bias. Then it measures how far each setting moves a resource estimate.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 30 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[geological-simulation,geological-simulation-viz,volume-mesh,resource-reporting]"

   **Beyond core GemPy:** ``gempy_plugins`` (geological coordinates, Gaussian fields,
   volume mesh and the tutorial project), ``torch`` (the spectral engine), ``scipy``
   (graphs and nearest-cell search), ``pyvista`` (3D figures), ``matplotlib`` (2D
   figures), ``pandas`` (the result tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py` and
   :ref:`sphx_glr_tutorials_e_geological_space_b02_local_anisotropy_maps.py` build the
   metric and the graph used here. The mesh comes from
   :ref:`sphx_glr_tutorials_d_meshing_d04_tetrahedral_volume_meshes.py`. The estimate
   of :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` uses the
   settings tested on this page.
"""

# %%
# The model and the settings under test
# -------------------------------------
# We reuse the copper project of the resource series and its ``lower`` unit. Its
# ``CHOICES`` hold the embedding and basis settings of the estimate; we vary them here.

# %%
import time
import warnings

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree

# %%
# The plugin pieces: the coordinates, the Gaussian fields, the mesh and the tutorial
# project.

# %%
from gempy_plugins.property_estimation.block_model import scatter_active_nodes
from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.examples.geological_models import (
    make_geological_model,
)
from gempy_plugins.property_estimation.gaussian_fields import (
    FiniteBasisWarning, GaussianCovariance, GaussianFieldSimulator,
)
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField,
)

# %%
# The diagnostics and the tetrahedral graph builders.

# %%
from gempy_plugins.property_estimation.geological_coordinates.diagnostics import (
    embedding_quality, graph_refinement_quality,
)
from gempy_plugins.property_estimation.geological_coordinates.tetrahedral import (
    evaluate_tetrahedral_fields, graph_from_tetrahedral_mesh,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, WEST, copper_project,
)
from gempy_plugins.resource_reporting.plotting import to_pyvista_grid
from gempy_plugins.volume_mesh import to_pyvista, volume_mesh_from_evaluator

# %%
# Load the project and read the settings of the estimate. The table lists them.

# %%
project = copper_project(upto='block_model')
geo_model, bm = project.geo_model, project.block_model
E, LENGTH = CHOICES['embedding'], CHOICES['length_scale_m']
RATIO = CHOICES['anisotropy_ratio']
names = ('anisotropy_ratio', 'length_scale_m', 'embedding', 'n_frequencies',
         'basis_seed')
pd.Series({name: CHOICES[name] for name in names}, name='value',
          dtype=object).to_frame()

# %%
# The values compared on this page are CP-defined for this synthetic example.
# ``voxels`` (hidden, kept in the downloaded script) puts per-cell values of the lower
# unit on a PyVista grid, and ``frame`` sets the camera, title and axes of the 3D views.

# %%
STRONG_RATIO = 6.     # a stronger anisotropy, where the settings matter more
LANDMARKS, DIMENSIONS = (4, 8, 16, 32, 64), (1, 2, 3, 4, 6, 8)
FREQUENCIES = (16, 64, 256, 1024, 4096)
# the plugin's provisional targets: overlap, P90 distance and covariance error
GATES = (.9, .15, .05)


# sphinx_gallery_start_ignore
BAR = dict(vertical=True, position_x=0.86, position_y=0.2, height=0.6, width=0.05,
           title_font_size=14, label_font_size=12, n_labels=3)


def voxels(values):
    """Lower-unit cells of the block model as a PyVista grid with one cell array."""
    full = scatter_active_nodes(values, embedding.node_indices, bm.n_cells)
    grid = to_pyvista_grid(bm, {'value': full})
    return grid.extract_cells(np.flatnonzero(np.isfinite(grid.cell_data['value'])))


def frame(plotter, title, elevation=20, azimuth=-25, zoom=1.1, legend=False):
    """Camera, title, axes and optional legend of the 3D views."""
    if legend:
        plotter.add_legend(bcolor='white', face='rectangle', size=(.16, .14),
                           loc='lower right')
    plotter.add_text(title, font_size=11)
    plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=9,
                        location='outer', fmt='%.0f', n_ylabels=2)
    plotter.camera_position = 'xz'
    plotter.camera.elevation, plotter.camera.azimuth = elevation, azimuth
    plotter.camera.zoom(zoom)
    for bar in plotter.scalar_bars.values():
        bar.SetVerticalTitleSeparation(8)      # keep the bar title clear of its labels
# sphinx_gallery_end_ignore


# %%
# From the graph to coordinates
# -----------------------------
# ``GeologicalEmbedding.from_graph`` picks ``landmarks`` cells far apart and computes
# graph distances from each. Multidimensional scaling (MDS) then places every cell in
# ``dimensions`` coordinates. Each fault block is a separate component.

# %%
metric = GeologicalMetricField.from_gempy(geo_model, 'lower', anisotropy_ratio=RATIO)
graph = AnisotropicGraph.from_metric(metric, stencil_radius=E['stencil_radius'])
embedding = GeologicalEmbedding.from_graph(
    graph, landmarks=E['landmarks'], dimensions=E['dimensions'],
)

# %%
# The cells of each fault block and the share of the MDS spectrum the coordinates
# retain.

# %%
retained = [d['retained_positive_fraction'] for d in embedding.diagnostics]
pd.DataFrame({
    'cells': np.bincount(graph.component_ids),
    'retained share of the MDS spectrum': np.round(retained, 2),
}, index=['west', 'east']).rename_axis('fault block')

# %%
# The correlation of each coordinate with x, y, z and the scalar field of the layer
# stack, block by block.

# %%
scalar = np.asarray(geo_model.solutions.raw_arrays.scalar_field_matrix)[-1]
scalar = scalar[graph.node_indices]   # layer stack
correlations = {}
for block, name in enumerate(('west', 'east')):
    mask = graph.component_ids == block
    columns = [embedding.coordinates[mask], graph.positions[mask], scalar[mask]]
    corr = np.corrcoef(np.column_stack(columns).T)[:3, 3:]
    for k in range(3):
        correlations[name, f'coordinate {k + 1}'] = corr[k]
pd.DataFrame(correlations, index=['x', 'y', 'z', 'scalar field']).T.round(2)

# %%
# What are the coordinates? In both blocks coordinate 1 follows elevation (r of -0.97
# and +1.00 with z), coordinate 2 mostly x and coordinate 3 y. None follows the scalar
# field alone. At ratio 2, crossing the layer costs only twice as much as moving along
# it. So MDS keeps the folded shape instead of unfolding the layer. Each fault block
# has its own coordinates and signs: in the figure, coordinate 1 grows downwards in
# the west block and upwards in the east block. Black spheres mark the landmarks.

# %%
landmarks = np.concatenate(
    [graph.positions[p.landmark_indices] for p in embedding.projections]
)
spheres = pv.PolyData(landmarks).glyph(
    geom=pv.Sphere(radius=1.6), scale=False, orient=False,
)

# %%
plotter = pv.Plotter()
plotter.enable_depth_peeling()
plotter.add_mesh(
    voxels(embedding.coordinates[:, 0]), scalars='value', cmap='RdBu_r', opacity=.45,
    scalar_bar_args=dict(BAR, title='embedding coordinate 1 (m)', fmt='%.0f'),
)
plotter.add_mesh(spheres, color='black')
frame(plotter, 'Lower unit: first embedding coordinate and the 2 x 32 landmarks',
      elevation=25, azimuth=-30, zoom=1.)
plotter.show()

# %%
# Landmarks and dimensions
# ------------------------
# ``embedding_quality`` compares embedding and graph distances from 32 held-out cells,
# up to three length scales. It reports the neighbour overlap and the 90th percentiles
# (P90) of the distance and covariance errors. We sweep both settings at two ratios.
# ``quality`` returns these three numbers for one graph and embedding.

# %%
def quality(g, emb):
    """Neighbour overlap, P90 distance error and P90 covariance error."""
    q = embedding_quality(g, emb, length_scale=LENGTH)
    return [q['neighbor_overlap'], q['distance_relative_p90'],
            q['covariance_absolute_p90']]


# %%
# For each ratio, vary one setting at a time and keep the other at its ``CHOICES``
# value.

# %%
sweeps = {}
for ratio in (RATIO, STRONG_RATIO):
    metric_ratio = GeologicalMetricField.from_gempy(
        geo_model, 'lower', anisotropy_ratio=ratio,
    )
    g = AnisotropicGraph.from_metric(metric_ratio, stencil_radius=E['stencil_radius'])
    for setting, values in (('landmarks', LANDMARKS), ('dimensions', DIMENSIONS)):
        base = {'landmarks': E['landmarks'], 'dimensions': E['dimensions']}
        rows = [quality(g, GeologicalEmbedding.from_graph(g, **(base | {setting: v})))
                for v in values]
        sweeps[ratio, setting] = np.array(rows)

# %%
# Neighbour overlap and the two P90 errors, against the number of landmarks (top row)
# and of dimensions (bottom row).

# %%
fig, axes = plt.subplots(2, 3)
labels = ('neighbour overlap (-)', 'P90 relative distance error (-)',
          'P90 covariance error (-)')
for row, (setting, values) in enumerate((('landmarks', LANDMARKS),
                                         ('dimensions', DIMENSIONS))):
    for col, ax in enumerate(axes[row]):
        for ratio, color in ((RATIO, '0.2'), (STRONG_RATIO, '#c44343')):
            ax.plot(values, sweeps[ratio, setting][:, col], 'o-', color=color,
                    label=f'anisotropy ratio {ratio:g}')
        ax.axhline(GATES[col], color='0.5', linestyle='--', label='provisional target')
        ax.axvline(E[setting], color='0.5', linestyle=':', label='value used (CHOICES)')
        ax.set(xlabel=f'{setting} (-)', ylabel=labels[col],
               xscale='log' if row == 0 else 'linear')
axes[1, 0].legend(loc='lower right')   # the empty corner
_ = fig.suptitle('Embedding quality against landmarks (top) and dimensions (bottom)')
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 6.5)
for row, values in enumerate((LANDMARKS, DIMENSIONS)):
    for ax in axes[row]:
        ax.set_xticks(values, [str(v) for v in values])
        ax.minorticks_off()
# sphinx_gallery_end_ignore

# %%
# The layer has two directions along the bedding and one across it, so it needs three
# coordinates: with one or two the overlap collapses. More than three changes little.
# At ratio 2, eight landmarks pass the targets; at ratio 6 it takes 16. Each landmark
# costs one shortest-path search. Differences of 0.02 are sampling noise.
#
# Is the graph fine enough?
# -------------------------
# The embedding can only be as good as its graph. ``graph_refinement_quality``
# compares the graph with one on a grid three times finer, at the shared cell centres.
# ``connectivity`` sets the neighbours (6 faces, 18 with edges, 26 with corners);
# ``stencil_radius`` adds longer edges in more directions. The fine model is the same
# GemPy model, solved again at 75 x 30 x 75 cells.

# %%
fine_model = make_geological_model(
    'faulted', resolution=(75, 30, 75), compute_gradients=True,
)
# (connectivity, stencil radius) compared
CONFIGS = ((6, 1), (18, 1), (26, 1), (26, 2), (26, 3))

# %%
# ``refine`` builds one coarse graph, times it and compares it with the fine reference.

# %%
def refine(coarse, reference, connectivity, radius):
    """Refinement quality, then errors, edge count and build time of one graph."""
    start = time.perf_counter()
    g = AnisotropicGraph.from_metric(
        coarse, connectivity=connectivity, stencil_radius=radius,
    )
    ms = 1e3 * (time.perf_counter() - start)
    q = graph_refinement_quality(g, reference, length_scale=LENGTH, samples=8)
    return q, (q['distance_relative_p90'], q['covariance_absolute_p90'],
               g.adjacency.nnz // 2, ms)


# %%
# For each ratio and configuration, compare with the fine reference graph (radius 3).

# %%
refinement = {}
for ratio, configs in ((RATIO, ((26, E['stencil_radius']),)), (STRONG_RATIO, CONFIGS)):
    reference = AnisotropicGraph.from_metric(
        GeologicalMetricField.from_gempy(fine_model, 'lower', anisotropy_ratio=ratio),
        stencil_radius=3,
    )
    coarse = GeologicalMetricField.from_gempy(
        geo_model, 'lower', anisotropy_ratio=ratio,
    )
    for connectivity, radius in configs:
        q, row = refine(coarse, reference, connectivity, radius)
        refinement[ratio, connectivity, radius] = row

# %%
# The errors against the fine graph, with the size and build time of each graph. The
# first row is the ``CHOICES`` ratio; the others use the stronger ratio.

# %%
print(f"normals of the two solves differ by {q['normal_difference_p90_degrees']:.0e} "
      "degrees (P90): same geology")
pd.DataFrame(
    {
        (ratio, f'{c}-connected, radius {r}'): dict(zip(
            ('P90 distance error', 'P90 covariance error', 'edges', 'build time (ms)'),
            values))
        for (ratio, c, r), values in refinement.items()
    }
).T.rename_axis(['ratio', 'graph']).round(3)

# %%
# The 6-connected graph has the same number of edges at radius 1 and radius 3.

# %%
face_edges = [
    AnisotropicGraph.from_metric(coarse, connectivity=6, stencil_radius=r)
    .adjacency.nnz // 2
    for r in (1, 3)
]
print(f"6-connected graph edges at radius 1 and 3: {face_edges}")

# %%
# The P90 errors at the stronger ratio for each graph (bars). The star marks the
# ``CHOICES`` ratio with its own graph.

# %%
strong = np.array([refinement[STRONG_RATIO, c, r] for c, r in CONFIGS])
fig, ax = plt.subplots()
ax.bar(np.arange(5) - .2, strong[:, 0], .4, color='#c44343',
       label=f'distance, ratio {STRONG_RATIO:g}')
ax.bar(np.arange(5) + .2, strong[:, 1], .4, color='#e8a0a0',
       label=f'covariance, ratio {STRONG_RATIO:g}')
ax.plot([2.8, 3.2], refinement[RATIO, 26, E['stencil_radius']][:2], 'k*',
        markersize=12, label=f'ratio {RATIO:g} (CHOICES)')
ax.set_xticks(range(5), [f'{c}-connected, radius {r}\n{n / 1e3:.0f}k edges, {ms:.0f} ms'
                         for (c, r), (_, _, n, ms) in zip(CONFIGS, strong)])
ax.set(yscale='log', ylabel='P90 error against the fine graph (-)',
       title='Graph refinement: error against a 3x finer graph')
ax.legend()
# sphinx_gallery_start_ignore
ax.tick_params(axis='x', labelsize=7)
# sphinx_gallery_end_ignore

# %%
# Short edges measure staircase paths: at ratio 6, errors of 0.8 to 2.3. Radius 2 brings
# the error to 0.12 (0.045 at the ``CHOICES`` ratio), radius 3 to 0.04. That costs 3 and
# 8 times the edges of radius 1. Connectivity 6 ignores the radius: it has no longer
# face directions. The fine graph also uses radius 3 and shares its directions. So the
# small radius-3 error is partly a shared bias, not proof of convergence.
#
# The finite feature basis
# ------------------------
# ``GaussianFieldSimulator`` draws a field as a sum of ``n_frequencies`` (F) random
# sine and cosine pairs. Its covariance only approximates the Gaussian target. We plot
# the target, the basis's exact covariance (``finite_covariance``) and that of 256 draws.
# First the pairs of cells, from the west block, and the distance bins.

# %%
covariance = GaussianCovariance(LENGTH, 1.)
west = np.flatnonzero(graph.component_ids == 0)   # active nodes of the west fault block
pick = west[::6]
diff = embedding.coordinates[pick, None] - embedding.coordinates[None, pick]
distance = np.linalg.norm(diff, axis=-1)
bins = np.linspace(0, 3 * LENGTH, 16)
which = np.digitize(distance.ravel(), bins) - 1
centres = (bins[1:] + bins[:-1]) / 2


def binned(c):
    """Mean of a covariance matrix over the distance bins."""
    return np.array([c.ravel()[which == k].mean() for k in range(len(centres))])


# %%
# For each F, build the simulator, draw 256 fields and keep the binned covariances, the
# run time and the P90 error of the finite covariance.

# %%
basis = {}
for F in FREQUENCIES:
    start = time.perf_counter()
    simulator = GaussianFieldSimulator(
        embedding, covariance, dtype='float64', n_frequencies=F,
        basis_seed=CHOICES['basis_seed'],
    )
    draws = simulator.simulate(realizations=256, seed=1).values.numpy()[:, pick]
    seconds, exact = time.perf_counter() - start, simulator.finite_covariance(pick)
    exact = exact.numpy()
    basis[F] = dict(
        exact=binned(exact), empirical=binned(draws.T @ draws / len(draws)),
        seconds=seconds, p90=np.percentile(np.abs(exact - covariance(distance)), 90),
    )

# %%
pd.DataFrame({
    'P90 |finite - target|': [basis[F]['p90'] for F in FREQUENCIES],
    '256 draws (s)': [basis[F]['seconds'] for F in FREQUENCIES],
}, index=pd.Index(FREQUENCIES, name='n_frequencies')).round(3)

# %%
# The binned covariance of the finite basis and of the draws for F = 64 and for the
# ``CHOICES`` value, against the Gaussian target.

# %%
fig, ax = plt.subplots()
h = np.linspace(0, 3 * LENGTH, 100)
ax.plot(h, covariance(h), 'k', linewidth=2, label='target (Gaussian)')
for F, color in ((64, '#c44343'), (CHOICES['n_frequencies'], DOMAIN_COLORS[WEST])):
    ax.plot(centres, basis[F]['exact'], 'o-', color=color,
            label=f'finite basis, F = {F}')
    ax.plot(centres, basis[F]['empirical'], 'x--', color=color,
            label=f'256 draws, F = {F}')
ax.set(xlabel='embedding distance (m)', ylabel='covariance (unit variance)',
       title='Covariance (binned)')
_ = ax.legend()

# %%
# The P90 covariance error against F (left axis, with a 1 / sqrt(F) slope) and the time
# for 256 draws (right axis).

# %%
fig, ax = plt.subplots()
p90 = [basis[F]['p90'] for F in FREQUENCIES]
ax.loglog(FREQUENCIES, p90, 'o-', color='k', label='P90 covariance error')
ax.loglog(FREQUENCIES, p90[0] * np.sqrt(16 / np.array(FREQUENCIES)), ':',
          color='0.5', label='1 / sqrt(F) slope')
ax.axvline(CHOICES['n_frequencies'], color='0.5', linestyle='--',
           label='value used (CHOICES)')
ax.set(xlabel='n_frequencies F (-)', ylabel='P90 |finite - target| (-)',
       title='Basis error and cost')
right = ax.twinx()
right.loglog(FREQUENCIES, [basis[F]['seconds'] for F in FREQUENCIES], 's--',
             color='#c44343', label='run time')
right.set_ylabel('time for 256 draws (s)', color='#c44343')
# sphinx_gallery_start_ignore
for axis, ticks in ((ax, (.01, .02, .05, .1, .2, .5)), (right, (.003, .01, .03, .1, .3, 1.))):
    axis.minorticks_off()
    axis.set_yticks(ticks, [f'{t:g}' for t in ticks])
handles = ax.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
ax.legend(handles=handles, loc='center left')
# sphinx_gallery_end_ignore

# %%
# With F = 64 the basis covariance departs from the target, and the draws add sampling
# noise. With 1024 the binned curves lie on the target. Pair by pair, the P90 error
# is still 0.047, close to the provisional 0.05 target. The error falls like one over
# the square root of F, while the cost grows with F.
#
# When FiniteBasisWarning is raised
# ---------------------------------
# Conditioning uses the finite covariance too, and each nearly exact datum fixes part
# of the 2F basis. If the data fix too much, the conditional variance is too small.
# ``condition`` then raises ``FiniteBasisWarning``: the effective observations per
# frequency exceed ``basis_warning_ratio`` (0.2, a numerical-health knob).
#
# We condition one west-block draw with three data designs. We compare the mean
# conditional variance with the exact (infinite-basis) kriging variance.

# %%
composites = np.unique(cKDTree(graph.positions).query(project.by_domain[WEST].xyz)[1])
n_comp, nugget = len(composites), CHOICES['nugget_fraction']
DESIGNS = {
    f"{n_comp} composite cells, nugget {nugget:g} (like the estimate)":
        (composites, nugget),
    f"{n_comp} composite cells, exact": (composites, 0.),
    f"{len(west[::4])} cells (every 4th), noise 0.01": (west[::4], .01),
}

# %%
# ``exact_variance`` is the mean kriging variance of the west block with an infinite
# basis, the reference of the comparison.

# %%
def exact_variance(nodes, noise):
    """Mean exact kriging variance (unit sill) over the west block."""
    x = embedding.coordinates[west].astype(float)
    data = embedding.coordinates[nodes].astype(float)
    c_oo = covariance(np.linalg.norm(data[:, None] - data[None], axis=-1))
    c_oo = c_oo + noise * np.eye(len(nodes))
    c_xo = covariance(np.linalg.norm(x[:, None] - data[None], axis=-1))
    return np.mean(1. - np.einsum('ij,ji->i', c_xo, np.linalg.solve(c_oo, c_xo.T)))


# %%
# ``condition_design`` conditions a simulator on one design and returns the effective
# observations per frequency, the variance share, whether the warning fired and its
# message.

# %%
def condition_design(simulator, truth, nodes, noise):
    """Basis load, variance / exact, warning flag and message for one design."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        field = simulator.condition(nodes, truth[nodes], noise_variance=noise)
    warned = [w for w in caught if issubclass(w.category, FiniteBasisWarning)]
    variance = field.moments().variance.numpy()[west].mean()
    effective = field.diagnostics[0]['effective_observations_per_frequency']
    message = str(warned[0].message) if warned else ''
    return effective, variance / exact_variance(nodes, noise), bool(warned), message


# %%
load = {name: [] for name in DESIGNS}
for F in FREQUENCIES[1:]:
    simulator = GaussianFieldSimulator(
        embedding, covariance, dtype='float64', n_frequencies=F,
        basis_seed=CHOICES['basis_seed'],
    )
    truth = simulator.simulate(seed=99).values.numpy()[0]   # a synthetic field
    for name, (nodes, noise) in DESIGNS.items():
        load[name].append(condition_design(simulator, truth, nodes, noise))

# %%
# The warning message at F = 256, for the designs that raised it.

# %%
warned = {name: rows[1][3] for name, rows in load.items() if rows[1][2]}
print('\n'.join(f"{name}:\n  {message}" for name, message in warned.items()))

# %%
# The mean conditional variance of the west block divided by the exact value, for each
# design (rows) and F (columns).

# %%
pd.DataFrame(
    {name: {f'F {F}': round(r[1], 2) for F, r in zip(FREQUENCIES[1:], rows)}
     for name, rows in load.items()}
).T.rename_axis('variance / exact')

# %%
# The basis load (effective observations per frequency) against F. A filled dot marks
# a warning.

# %%
F_LOAD = np.array(FREQUENCIES[1:])
curves = {name: np.array([r[:3] for r in rows], dtype=float)
          for name, rows in load.items()}
design_colors = (DOMAIN_COLORS[WEST], '0.2', '#c44343')
fig, ax = plt.subplots()
for (name, rows), color in zip(curves.items(), design_colors):
    flagged = rows[:, 2] > 0
    ax.plot(F_LOAD, rows[:, 0], '-', color=color, label=name)
    ax.scatter(F_LOAD[flagged], rows[flagged, 0], s=60, color=color, edgecolors='k',
               zorder=3)
ax.axhline(.2, color='0.5', linestyle='--', label='basis_warning_ratio 0.2')
ax.set(xscale='log', yscale='log', xlabel='n_frequencies F (-)',
       ylabel='effective observations / F (-)',
       title='Basis load (filled dot: warning raised)')
_ = ax.legend()

# %%
# The conditional variance of the west block against the exact one.

# %%
fig, ax = plt.subplots()
for (name, rows), color in zip(curves.items(), design_colors):
    flagged = rows[:, 2] > 0
    ax.plot(F_LOAD, rows[:, 1], '-', color=color, label=name)
    ax.scatter(F_LOAD[flagged], rows[flagged, 1], s=60, color=color, edgecolors='k',
               zorder=3)
ax.axhline(1., color='0.5', linestyle='--', label='infinite basis')
ax.set(xscale='log', xlabel='n_frequencies F (-)',
       ylabel='conditional variance / exact (-)',
       title='Mean conditional variance of the west block')
_ = ax.legend(loc='lower right')

# %%
# Where the warning fires, the variance is 17 to 75 % of the exact value. The design
# with a nugget of 0.3 loads the basis little: 98 % at the ``CHOICES`` F. It is this
# page's design (unit sill plus noise, known mean), not the estimate's exact setup.
# The warning is a rule of thumb, though. Exact composites are 49 % low at F = 256
# without a warning, while a warned design sits at 75 %. The remedy is a larger F,
# or a noise variance that matches the data.
#
# The field model on a tetrahedral mesh
# -------------------------------------
# A tetrahedral mesh from ``gempy_plugins.volume_mesh`` follows the surfaces instead of
# a regular grid. We mesh the model from its prepared field evaluator, without another
# solve, and without the optional MMG remeshing. The same covariance on this mesh
# does not give the same field: its graph distances are biased, as measured below.

# %%
evaluator = gp.prepare_field_evaluator(geo_model)
start = time.perf_counter()
mesh = volume_mesh_from_evaluator(
    evaluator, np.asarray(geo_model.grid.regular_grid.extent, dtype=float),
    cells=2000, remesh=False,
    unit_values=np.asarray(geo_model.taped_interpolation_input.unit_values),
    number_of_surfaces_per_stack=(
        geo_model.input_data_descriptor.stack_structure.number_of_surfaces_per_stack
    ),
)
units = [geo_model.structural_frame.elements_names[i - 1] for i in mesh.unit_ids]
active = mesh.tet_units == units.index('lower')
print(f"{len(mesh.tetrahedra)} tetrahedra in {time.perf_counter() - start:.1f} s, "
      f"{active.sum()} in the lower unit")

# %%
# The mesh as a PyVista grid, the unit colors and the mesh clipped at y = 20 m.

# %%
tets, _ = to_pyvista(mesh)
colors = {e.name: e.color for e in geo_model.structural_frame.structural_elements}
cut = tets.clip(normal='y', origin=(50, 20, 50), invert=False)

# %%
# The lower unit shows its tetrahedra; the other units only the edges of their outer
# faces, so the lower unit stays visible.

# %%
plotter = pv.Plotter()
for k, unit in enumerate(units):
    part = cut.threshold((k - .5, k + .5), scalars='unit')
    if unit == 'lower':
        plotter.add_mesh(part, label=unit, color=colors[unit], show_edges=True,
                         line_width=.5, edge_color='#4d4d4d', ambient=.4)
    else:
        outer = part.extract_surface(algorithm='dataset_surface').extract_all_edges()
        plotter.add_mesh(outer, label=unit, color=colors[unit], line_width=.8)
title = f'Tetrahedral mesh, {len(mesh.tetrahedra)} tetrahedra, clipped at y = 20 m'
frame(plotter, title, zoom=1., legend=True)
plotter.show()

# %%
# ``evaluate_tetrahedral_fields`` evaluates the scalar field and its gradient at each
# centroid, on the correct side of the fault. ``graph_from_tetrahedral_mesh`` joins
# tetrahedra that share a face, inside one unit and fault block. The rest is unchanged.
# We build the tetrahedral graph and embedding.

# %%
_, gradients = evaluate_tetrahedral_fields(mesh, evaluator, mask=active)
tet_graph = graph_from_tetrahedral_mesh(
    mesh, gradients, mask=active, anisotropy_ratio=RATIO,
)
tet_embedding = GeologicalEmbedding.from_graph(
    tet_graph, landmarks=E['landmarks'], dimensions=E['dimensions'],
)

# %%
# Then we draw 64 fields on each support and score its embedding.

# %%
pairs = {'grid': (embedding, graph), 'tetrahedra': (tet_embedding, tet_graph)}
fields, support_quality = {}, {}
for name, (emb, g) in pairs.items():
    simulator = GaussianFieldSimulator(
        emb, covariance, dtype='float64', n_frequencies=CHOICES['n_frequencies'],
        basis_seed=CHOICES['basis_seed'],
    )
    fields[name] = simulator.simulate(realizations=64, seed=3).values.numpy()
    support_quality[name] = quality(g, emb)

# %%
# The nodes of each support, the variance of the 64 draws and the embedding quality of
# its graph. The last line gives the correlation of the two first draws.

# %%
nearest = cKDTree(tet_graph.positions).query(graph.positions)[1]
first = np.corrcoef(fields['grid'][0], fields['tetrahedra'][0][nearest])[0, 1]
print(f"correlation of the two first draws: {first:+.2f}")
pd.DataFrame({
    name: {
        'nodes': len(pairs[name][1].node_indices),
        'variance of 64 draws': fields[name].var(),
        'overlap': support_quality[name][0],
        'P90 distance': support_quality[name][1],
        'P90 covariance': support_quality[name][2],
    }
    for name in fields
}).T.round(3)

# %%
# ``embedding_quality`` compares the embedding with its own graph, so it cannot see a
# bias of the graph itself. So, as in
# :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py`, we also build
# both graphs at ratio 1. The metric is then Euclidean, so on one limb graph paths
# should match straight lines. We compare pairs 5 to 15 m apart, within 10 m in x.
# ``straight_line_factor`` returns the P10, median and P90 of graph distance over
# straight-line distance from 16 source cells.

# %%
def straight_line_factor(g, sources=16):
    """P10, median and P90 of graph distance / straight-line distance on one limb."""
    quotients = []
    rng = np.random.default_rng(0)
    for s in rng.choice(len(g.node_indices), sources, replace=False):
        d = g.shortest_paths([s])[0]
        e = np.linalg.norm(g.positions - g.positions[s], axis=1)
        near = np.abs(g.positions[:, 0] - g.positions[s, 0]) < 10
        ok = np.isfinite(d) & (e > 5) & (e < 15) & near
        quotients.extend(d[ok] / e[ok])
    return np.percentile(quotients, (10, 50, 90))


# %%
# The two graphs at ratio 1.

# %%
isotropic_metric = GeologicalMetricField.from_gempy(
    geo_model, 'lower', anisotropy_ratio=1.,
)
isotropic = {
    'grid': AnisotropicGraph.from_metric(
        isotropic_metric, stencil_radius=E['stencil_radius'],
    ),
    'tetrahedra': graph_from_tetrahedral_mesh(
        mesh, gradients, mask=active, anisotropy_ratio=1.,
    ),
}

# %%
factors = pd.DataFrame(
    {name: straight_line_factor(g) for name, g in isotropic.items()},
    index=['P10', 'median', 'P90'],
).T.rename_axis('graph / straight line, ratio 1')
median = factors.loc['tetrahedra', 'median']
print(f"so the tetrahedral field has about {1 / median:.0%} of the intended range")
factors.round(2)

# %%
# The grid graph matches the straight line. The face-connected tetrahedral graph is
# about 1.7 times too long: its paths bend at every face. So at ratio 1 the same
# covariance gives the mesh field only about 60 % of the intended range. The draws
# below use ratio 2, where no straight-line reference exists. That bias is a known,
# open problem. The draws below are also not the same realization: the embeddings are
# oriented differently, so equal seeds give loosely related values (correlation above).
# Expect smaller patterns on the right, not the same ones cell by cell.

# %%
tets.cell_data['value'] = scatter_active_nodes(
    fields['tetrahedra'][0], tet_embedding.node_indices, tets.n_cells,
)
supports = (
    ('Regular grid, 4 m cells', voxels(fields['grid'][0])),
    ('Tetrahedral mesh', tets.extract_cells(tet_embedding.node_indices)),
)

# %%
# One draw on each support, clipped at y = 20 m, with a shared color scale.

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(1200, 520))
for col, (title, support) in enumerate(supports):
    plotter.subplot(0, col)
    plotter.add_mesh(
        support.clip(normal='y', origin=(50, 20, 50), invert=False),
        scalars='value', cmap='viridis', clim=(-2.5, 2.5), show_edges=col == 1,
        edge_color='#666666', line_width=.3,
        scalar_bar_args=dict(BAR, title='value (-)'),
    )
    frame(plotter, f'{title}: one unconditional draw', zoom=1.)
plotter.link_views()
plotter.show()

# %%
# What a resource estimate depends on
# -----------------------------------
# We repeat the west-block estimate of
# :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` with one setting
# changed at a time. How far do the estimate and its kriging variance move? First the
# samples of the west block and its metric.

# %%
subset = project.by_domain[WEST]
cells = cKDTree(bm.cell_centers).query(subset.xyz)[1]
mean = declustered_mean(subset.values, subset.weights)
sill = float(np.cov(subset.values, aweights=subset.weights))
west_metric = GeologicalMetricField.from_gempy(
    geo_model, 'lower', fault_block=0, anisotropy_ratio=RATIO,
)

# %%
# ``west_simulator`` rebuilds the graph, the embedding and the simulator of the west
# block with the given settings.

# %%
def west_simulator(stencil_radius=E['stencil_radius'], landmarks=E['landmarks'],
                   dimensions=E['dimensions'], n_frequencies=CHOICES['n_frequencies'],
                   basis_seed=CHOICES['basis_seed']):
    """Gaussian-field simulator of the west block for one set of settings."""
    west_graph = AnisotropicGraph.from_metric(
        west_metric, stencil_radius=stencil_radius,
    )
    emb = GeologicalEmbedding.from_graph(
        west_graph, landmarks=landmarks, dimensions=dimensions,
    )
    covariance_west = GaussianCovariance(LENGTH, (1 - nugget) * sill)
    return GaussianFieldSimulator(
        emb, covariance_west, dtype='float64', n_frequencies=n_frequencies,
        basis_seed=basis_seed,
    )


# %%
# ``west_estimate`` conditions that simulator on the west samples and returns the
# kriging mean and variance.

# %%
def west_estimate(**settings):
    """Kriging mean and variance of the west block for one set of settings."""
    simulator = west_simulator(**settings)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FiniteBasisWarning)
        moments = simulator.condition(
            np.searchsorted(simulator.embedding.node_indices, cells), subset.values,
            mean=mean, noise_variance=nugget * sill,
            unknown_mean_variance=CHOICES['unknown_mean_factor'] * sill,
        ).moments()
    return moments.mean.numpy(), moments.variance.numpy()


# %%
# Run the base case and the five variants, and compare each with the base case.

# %%
base_mean, base_variance = west_estimate()
VARIANTS = {
    'stencil_radius 1': dict(stencil_radius=1), 'dimensions 2': dict(dimensions=2),
    'landmarks 8': dict(landmarks=8), 'n_frequencies 64': dict(n_frequencies=64),
    'basis_seed + 1': dict(basis_seed=CHOICES['basis_seed'] + 1),
}
change = {}
for name, kwargs in VARIANTS.items():
    est, var = west_estimate(**kwargs)
    change[name] = (np.mean(np.abs(est - base_mean)),
                    100 * np.median(np.abs(var - base_variance) / base_variance))
pd.DataFrame(
    change, index=['mean |change| of the estimate (% Cu)',
                   'median change of the kriging variance (%)'],
).T.round(3).rename_axis('setting changed')

# %%
# The same changes as bars: the estimate (left) and its kriging variance (right).

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for col, (ax, color) in enumerate(zip(axes, (DOMAIN_COLORS[WEST], '0.5'))):
    ax.barh(list(change), [c[col] for c in change.values()], color=color)
axes[0].set(xlabel='mean |change| of the estimate (% Cu)',
            title=f'Estimate, west block (mean {mean:.2f} % Cu)')
axes[1].set(xlabel='median |change| of the kriging variance (%)',
            title='Kriging variance, west block')
_ = fig.suptitle('One setting changed at a time, against the CHOICES run')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4)
# sphinx_gallery_end_ignore

# %%
# Every setting moves the numbers, so each belongs in the run record (``T1-4.2(iv)``):
# ``CHOICES['embedding']``, ``n_frequencies`` and ``basis_seed``. Two dimensions or a
# radius-1 graph distort the distances: 0.18 and 0.06 % Cu on average. A small basis
# changes the estimate and its kriging variance, and so the confidence indicators.
# Even another ``basis_seed`` moves the estimate by 0.02 % Cu: the basis error at F = 1024.
#
# The ``BlockModel`` of the resource series is a regular grid. The tetrahedral path
# above does not feed the estimate yet; it is an experiment on another support.

# %%
# Choices made here
# -----------------
# * Copper project, lower unit, with the ``CHOICES`` ratio, length scale and settings.
# * A stronger ratio of 6 to show where the settings start to matter.
# * A 3x finer GemPy solve, with a radius-3 graph, as the refinement reference.
# * A mesh of about 2000 background cubes, without MMG remeshing (an optional dependency).
# * The straight-line check: 16 sources, pairs 5 to 15 m apart and within 10 m in x.

# %%
# With real data
# --------------
# * Run both quality checks on each domain; the provisional targets are not a guarantee.
# * Thin or tightly folded units fail these checks at coarse resolution; refine the grid.
# * Condition on the actual data design and watch for ``FiniteBasisWarning``.
# * Treat the tetrahedral path as an experiment until its graph bias is resolved.

# %%
# Exercises
# ---------
# * Set ``STRONG_RATIO = 12.`` and re-run the sweeps. Which setting fails first?
# * Mesh with ``cells=5000``. Does the graph / straight-line factor at ratio 1 improve?

# %%
# Built with
# ----------
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment. Each
# row shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def package_row(package):
    """Installed metadata and imported module of one package."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = 'not installed'
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = 'not imported' if module is None else getattr(module, '__version__', '?')
    folder = str(Path(source).parent) if source else 'no file'
    return {'installed metadata': installed, 'imported': imported, 'folder': folder}


# %%
# One row per package.

# %%
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'torch', 'scipy', 'numpy',
            'pandas', 'matplotlib', 'pyvista')
pd.DataFrame({package: package_row(package) for package in packages}).T
