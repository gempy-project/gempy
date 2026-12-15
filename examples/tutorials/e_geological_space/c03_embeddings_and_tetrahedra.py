"""
Embeddings and tetrahedra
=========================

The estimate and the simulations of the resource series do not use the geological
metric directly. They use coordinates computed from it, an embedding, and a finite
spectral basis for the Gaussian field. This page tests each numerical setting of that
chain, runs the same field model on a tetrahedral mesh and measures that mesh's
distance bias. Then it measures how far each setting moves a resource estimate.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[geological-simulation,geological-simulation-viz,volume-mesh,resource-reporting]"``
   :Beyond core GemPy: ``gempy_plugins`` (geological coordinates, Gaussian fields, volume
                       mesh and the tutorial project), ``torch`` (the spectral engine),
                       ``scipy`` (graphs and nearest-cell search), ``pyvista`` (3D
                       figures), ``matplotlib`` (2D figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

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
import sys
import time
import warnings

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.block_model import scatter_active_nodes
from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.property_estimation.gaussian_fields import (
    FiniteBasisWarning, GaussianCovariance, GaussianFieldSimulator)
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
from gempy_plugins.property_estimation.geological_coordinates.diagnostics import (
    embedding_quality, graph_refinement_quality)
from gempy_plugins.property_estimation.geological_coordinates.tetrahedral import (
    evaluate_tetrahedral_fields, graph_from_tetrahedral_mesh)
from gempy_plugins.resource_reporting.examples.tutorial_project import CHOICES, DOMAIN_COLORS, WEST, copper_project
from gempy_plugins.resource_reporting.plotting import to_pyvista_grid
from gempy_plugins.volume_mesh import to_pyvista, volume_mesh_from_evaluator

project = copper_project(upto='block_model')
geo_model, bm = project.geo_model, project.block_model
E, LENGTH, RATIO = CHOICES['embedding'], CHOICES['length_scale_m'], CHOICES['anisotropy_ratio']
for name in ('anisotropy_ratio', 'length_scale_m', 'embedding', 'n_frequencies', 'basis_seed'):
    print(f"{name:<18} {CHOICES[name]}")
# CP-defined for this synthetic example (the values compared on this page):
STRONG_RATIO = 6.                      # a stronger anisotropy, where the settings matter more
LANDMARKS, DIMENSIONS = (4, 8, 16, 32, 64), (1, 2, 3, 4, 6, 8)
FREQUENCIES = (16, 64, 256, 1024, 4096)
GATES = (.9, .15, .05)   # the plugin's provisional targets: overlap, P90 distance and covariance error


def voxels(values):
    """Lower-unit cells of the block model as a PyVista grid with one cell array."""
    grid = to_pyvista_grid(bm, {'value': scatter_active_nodes(values, embedding.node_indices, bm.n_cells)})
    return grid.extract_cells(np.flatnonzero(np.isfinite(grid.cell_data['value'])))


def frame(plotter, elevation=20, azimuth=-25, zoom=1.1):
    plotter.camera_position = 'xz'
    plotter.camera.elevation, plotter.camera.azimuth = elevation, azimuth
    plotter.camera.zoom(zoom)


# %%
# From the graph to coordinates
# -----------------------------
# ``GeologicalEmbedding.from_graph`` picks ``landmarks`` cells far apart and computes
# graph distances from each. Multidimensional scaling (MDS) then places every cell in
# ``dimensions`` coordinates. Each fault block is a separate component.

# %%
metric = GeologicalMetricField.from_gempy(geo_model, 'lower', anisotropy_ratio=RATIO)
graph = AnisotropicGraph.from_metric(metric, stencil_radius=E['stencil_radius'])
embedding = GeologicalEmbedding.from_graph(graph, landmarks=E['landmarks'], dimensions=E['dimensions'])
print(f"{len(graph.node_indices)} cells, components {np.bincount(graph.component_ids)}, retained share of "
      f"the MDS spectrum {[round(d['retained_positive_fraction'], 2) for d in embedding.diagnostics]}")
scalar = np.asarray(geo_model.solutions.raw_arrays.scalar_field_matrix)[-1][graph.node_indices]   # layer stack
for block, name in enumerate(('west', 'east')):
    m = graph.component_ids == block
    r = np.corrcoef(np.column_stack([embedding.coordinates[m], graph.positions[m], scalar[m]]).T)[:3, 3:]
    for k in range(3):
        print(f"{name} block, coordinate {k + 1}: r with x, y, z, scalar field " + ' '.join(f'{v:+.2f}' for v in r[k]))

# %%
# What are the coordinates? In both blocks coordinate 1 follows elevation (r of -0.97
# and +1.00 with z), coordinate 2 mostly x and coordinate 3 y. None follows the scalar
# field alone. At ratio 2, crossing the layer costs only twice as much as moving along
# it. So MDS keeps the folded shape instead of unfolding the layer. Each fault block
# has its own coordinates and signs: in the figure, coordinate 1 grows downwards in
# the west block and upwards in the east block. Black spheres mark the landmarks.

# %%
plotter = pv.Plotter(window_size=(900, 600))
plotter.enable_depth_peeling()
plotter.add_mesh(voxels(embedding.coordinates[:, 0]), scalars='value', cmap='RdBu_r', opacity=.45,
                 scalar_bar_args=dict(title='embedding coordinate 1 (m)', fmt='%.0f', n_labels=5))
landmarks = np.concatenate([graph.positions[p.landmark_indices] for p in embedding.projections])
plotter.add_mesh(pv.PolyData(landmarks).glyph(geom=pv.Sphere(radius=1.6), scale=False, orient=False), color='black')
plotter.add_text('Lower unit: first embedding coordinate and the 2 x 32 landmarks', font_size=11)
plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=9, location='outer', fmt='%.0f',
                    n_ylabels=2)
frame(plotter, elevation=25, azimuth=-30, zoom=1.)
plotter.show()

# %%
# Landmarks and dimensions
# ------------------------
# ``embedding_quality`` compares embedding and graph distances from 32 held-out cells,
# up to three length scales. It reports the neighbour overlap and the 90th percentiles
# (P90) of the distance and covariance errors. We sweep both settings at two ratios.

# %%
def quality(g, emb):
    q = embedding_quality(g, emb, length_scale=LENGTH)
    return [q['neighbor_overlap'], q['distance_relative_p90'], q['covariance_absolute_p90']]


sweeps = {}
for ratio in (RATIO, STRONG_RATIO):
    g = AnisotropicGraph.from_metric(GeologicalMetricField.from_gempy(geo_model, 'lower', anisotropy_ratio=ratio),
                                     stencil_radius=E['stencil_radius'])
    for setting, values in (('landmarks', LANDMARKS), ('dimensions', DIMENSIONS)):
        rows = []
        for value in values:
            emb = GeologicalEmbedding.from_graph(g, **({'landmarks': E['landmarks'], 'dimensions': E['dimensions']}
                                                       | {setting: value}))
            rows.append(quality(g, emb))
        sweeps[ratio, setting] = np.array(rows)

fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout='constrained')
labels = ('neighbour overlap (-)', 'P90 relative distance error (-)', 'P90 covariance error (-)')
for row, (setting, values) in enumerate((('landmarks', LANDMARKS), ('dimensions', DIMENSIONS))):
    for col, ax in enumerate(axes[row]):
        for ratio, color in ((RATIO, '0.2'), (STRONG_RATIO, '#c44343')):
            ax.plot(values, sweeps[ratio, setting][:, col], 'o-', color=color, label=f'anisotropy ratio {ratio:g}')
        ax.axhline(GATES[col], color='0.5', linestyle='--', label='provisional target')
        ax.axvline(E[setting], color='0.5', linestyle=':', label='value used (CHOICES)')
        ax.set(xlabel=f'{setting} (-)', ylabel=labels[col], xscale='log' if row == 0 else 'linear')
        ax.set_xticks(values, [str(v) for v in values])
        ax.minorticks_off()
axes[0, 0].legend(fontsize=8)
fig.suptitle('Embedding quality against the number of landmarks (top) and of dimensions (bottom)')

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
fine_model = make_geological_model('faulted', resolution=(75, 30, 75), compute_gradients=True)
CONFIGS = ((6, 1), (18, 1), (26, 1), (26, 2), (26, 3))   # (connectivity, stencil radius) compared
refinement = {}
for ratio, configs in ((RATIO, ((26, E['stencil_radius']),)), (STRONG_RATIO, CONFIGS)):
    reference = AnisotropicGraph.from_metric(
        GeologicalMetricField.from_gempy(fine_model, 'lower', anisotropy_ratio=ratio), stencil_radius=3)
    coarse = GeologicalMetricField.from_gempy(geo_model, 'lower', anisotropy_ratio=ratio)
    for connectivity, radius in configs:
        start = time.perf_counter()
        g = AnisotropicGraph.from_metric(coarse, connectivity=connectivity, stencil_radius=radius)
        ms = 1e3 * (time.perf_counter() - start)
        q = graph_refinement_quality(g, reference, length_scale=LENGTH, samples=8)
        refinement[ratio, connectivity, radius] = (q['distance_relative_p90'], q['covariance_absolute_p90'],
                                                   g.adjacency.nnz // 2, ms)
print(f"normals of the two solves differ by {q['normal_difference_p90_degrees']:.0e} degrees (P90): same geology")
face_edges = [AnisotropicGraph.from_metric(coarse, connectivity=6, stencil_radius=r).adjacency.nnz // 2 for r in (1, 3)]
print(f"6-connected graph edges at radius 1 and 3: {face_edges}")

strong = np.array([refinement[STRONG_RATIO, c, r] for c, r in CONFIGS])
fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
ax.bar(np.arange(5) - .2, strong[:, 0], .4, color='#c44343', label=f'distance, ratio {STRONG_RATIO:g}')
ax.bar(np.arange(5) + .2, strong[:, 1], .4, color='#e8a0a0', label=f'covariance, ratio {STRONG_RATIO:g}')
ax.plot([2.8, 3.2], refinement[RATIO, 26, E['stencil_radius']][:2], 'k*', markersize=12, label=f'ratio {RATIO:g} (CHOICES)')
ax.set_xticks(range(5), [f'{c}-connected, radius {r}\n{n / 1e3:.0f}k edges, {ms:.0f} ms'
                         for (c, r), (_, _, n, ms) in zip(CONFIGS, strong)], fontsize=8)
ax.set(yscale='log', ylabel='P90 error against the fine graph (-)',
       title='Graph refinement check: error against a 3x finer graph, size and build time')
ax.legend(fontsize=8)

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

# %%
covariance = GaussianCovariance(LENGTH, 1.)
west = np.flatnonzero(graph.component_ids == 0)   # active nodes of the west fault block
pick = west[::6]
distance = np.linalg.norm(embedding.coordinates[pick, None] - embedding.coordinates[None, pick], axis=-1)
bins = np.linspace(0, 3 * LENGTH, 16)
which, centres = np.digitize(distance.ravel(), bins) - 1, (bins[1:] + bins[:-1]) / 2


def binned(c):
    return np.array([c.ravel()[which == k].mean() for k in range(len(centres))])


basis = {}
for F in FREQUENCIES:
    start = time.perf_counter()
    simulator = GaussianFieldSimulator(embedding, covariance, dtype='float64', n_frequencies=F,
                                       basis_seed=CHOICES['basis_seed'])
    draws = simulator.simulate(realizations=256, seed=1).values.numpy()[:, pick]
    seconds, exact = time.perf_counter() - start, simulator.finite_covariance(pick).numpy()
    basis[F] = dict(exact=binned(exact), empirical=binned(draws.T @ draws / len(draws)), seconds=seconds,
                    p90=np.percentile(np.abs(exact - covariance(distance)), 90))
    print(f"n_frequencies {F:>5}: P90 |finite - target| {basis[F]['p90']:.3f}, 256 draws in {seconds:.2f} s")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout='constrained')
h = np.linspace(0, 3 * LENGTH, 100)
axes[0].plot(h, covariance(h), 'k', linewidth=2, label='target (Gaussian)')
for F, color in ((64, '#c44343'), (CHOICES['n_frequencies'], DOMAIN_COLORS[WEST])):
    axes[0].plot(centres, basis[F]['exact'], 'o-', color=color, label=f'finite basis, F = {F}')
    axes[0].plot(centres, basis[F]['empirical'], 'x--', color=color, label=f'256 draws, F = {F}')
axes[0].set(xlabel='embedding distance (m)', ylabel='covariance (unit variance)', title='Covariance (binned)')
axes[0].legend(fontsize=8)
axes[1].loglog(FREQUENCIES, [basis[F]['p90'] for F in FREQUENCIES], 'o-', color='k', label='P90 covariance error')
axes[1].loglog(FREQUENCIES, basis[16]['p90'] * np.sqrt(16 / np.array(FREQUENCIES)), ':', color='0.5',
               label='1 / sqrt(F) slope')
axes[1].axvline(CHOICES['n_frequencies'], color='0.5', linestyle='--', label='value used (CHOICES)')
axes[1].set(xlabel='n_frequencies F (-)', ylabel='P90 |finite - target| (-)', title='Basis error and cost')
right = axes[1].twinx()
right.loglog(FREQUENCIES, [basis[F]['seconds'] for F in FREQUENCIES], 's--', color='#c44343', label='run time')
right.set_ylabel('time for 256 draws (s)', color='#c44343')
axes[1].legend(handles=axes[1].get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0],
               fontsize=8, loc='center left')
for ax, ticks in ((axes[1], (.01, .02, .05, .1, .2, .5)), (right, (.003, .01, .03, .1, .3, 1.))):
    ax.minorticks_off()
    ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
fig.suptitle('The finite feature basis of GaussianFieldSimulator')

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
DESIGNS = {f"{len(composites)} composite cells, nugget {CHOICES['nugget_fraction']:g} (like the estimate)":
           (composites, CHOICES['nugget_fraction']),
           f"{len(composites)} composite cells, exact": (composites, 0.),
           f"{len(west[::4])} cells (every 4th), noise 0.01": (west[::4], .01)}


def exact_variance(nodes, noise):
    x, data = embedding.coordinates[west].astype(float), embedding.coordinates[nodes].astype(float)
    c_oo = covariance(np.linalg.norm(data[:, None] - data[None], axis=-1)) + noise * np.eye(len(nodes))
    c_xo = covariance(np.linalg.norm(x[:, None] - data[None], axis=-1))
    return np.mean(1. - np.einsum('ij,ji->i', c_xo, np.linalg.solve(c_oo, c_xo.T)))


load = {name: [] for name in DESIGNS}
for F in FREQUENCIES[1:]:
    simulator = GaussianFieldSimulator(embedding, covariance, dtype='float64', n_frequencies=F,
                                       basis_seed=CHOICES['basis_seed'])
    truth = simulator.simulate(seed=99).values.numpy()[0]   # a synthetic field to condition on
    for name, (nodes, noise) in DESIGNS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            field = simulator.condition(nodes, truth[nodes], noise_variance=noise)
        warned = [w for w in caught if issubclass(w.category, FiniteBasisWarning)]
        share = field.moments().variance.numpy()[west].mean() / exact_variance(nodes, noise)
        load[name].append((field.diagnostics[0]['effective_observations_per_frequency'], share, bool(warned)))
        if warned and F == 256:
            print(f"F = {F}, {name}:\n  {warned[0].message}")
for name, rows in load.items():
    print(f"{name}: variance / exact " + ', '.join(f"F {F}: {r[1]:.2f}" for F, r in zip(FREQUENCIES[1:], rows)))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout='constrained')
for (name, rows), color in zip(load.items(), (DOMAIN_COLORS[WEST], '0.2', '#c44343')):
    rows, warned = np.array(rows), np.array([r[2] for r in rows])
    for col, ax in enumerate(axes):
        ax.plot(FREQUENCIES[1:], rows[:, col], '-', color=color, label=name)
        ax.scatter(np.array(FREQUENCIES[1:])[warned], rows[warned, col], s=60, color=color, edgecolors='k', zorder=3)
axes[0].axhline(.2, color='0.5', linestyle='--', label='basis_warning_ratio 0.2')
axes[0].set(xscale='log', yscale='log', xlabel='n_frequencies F (-)', ylabel='effective observations / F (-)',
            title='Basis load (filled dot: warning raised)')
axes[1].axhline(1., color='0.5', linestyle='--', label='infinite basis')
axes[1].set(xscale='log', xlabel='n_frequencies F (-)', ylabel='conditional variance / exact (-)',
            title='Mean conditional variance of the west block')
axes[0].legend(fontsize=8)
axes[1].legend(fontsize=8, loc='lower right')
fig.suptitle('FiniteBasisWarning: when the data load the finite basis')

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
    evaluator, np.asarray(geo_model.grid.regular_grid.extent, dtype=float), cells=2000, remesh=False,
    unit_values=np.asarray(geo_model.taped_interpolation_input.unit_values),
    number_of_surfaces_per_stack=geo_model.input_data_descriptor.stack_structure.number_of_surfaces_per_stack)
units = [geo_model.structural_frame.elements_names[i - 1] for i in mesh.unit_ids]
active = mesh.tet_units == units.index('lower')
print(f"{len(mesh.tetrahedra)} tetrahedra in {time.perf_counter() - start:.1f} s, {active.sum()} in the lower unit")

tets, _ = to_pyvista(mesh)
colors = {element.name: element.color for element in geo_model.structural_frame.structural_elements}
cut = tets.clip(normal='y', origin=(50, 20, 50), invert=False)
plotter = pv.Plotter(window_size=(900, 600))
for k, unit in enumerate(units):
    part = cut.threshold((k - .5, k + .5), scalars='unit')
    if unit == 'lower':
        plotter.add_mesh(part, label=unit, color=colors[unit], show_edges=True, line_width=.5, edge_color='#4d4d4d',
                         ambient=.4)
    else:   # the other units as the wireframe of their outer faces, so the lower unit stays visible
        plotter.add_mesh(part.extract_surface(algorithm='dataset_surface').extract_all_edges(), label=unit, color=colors[unit], line_width=.8)
plotter.add_legend(bcolor='white', face='rectangle', size=(.16, .14), loc='lower right')
plotter.add_text(f'Tetrahedral mesh, {len(mesh.tetrahedra)} tetrahedra, clipped at y = 20 m', font_size=11)
plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=9, location='outer', fmt='%.0f',
                    n_ylabels=2)
frame(plotter, zoom=1.)
plotter.show()

# %%
# ``evaluate_tetrahedral_fields`` evaluates the scalar field and its gradient at each
# centroid, on the correct side of the fault. ``graph_from_tetrahedral_mesh`` joins
# tetrahedra that share a face, inside one unit and fault block. The rest is unchanged.
#
# ``embedding_quality`` compares the embedding with its own graph, so it cannot see a
# bias of the graph itself. So, as in
# :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py`, we also build
# both graphs at ratio 1. The metric is then Euclidean, so on one limb graph paths
# should match straight lines. We compare pairs 5 to 15 m apart, within 10 m in x.

# %%
_, gradients = evaluate_tetrahedral_fields(mesh, evaluator, mask=active)
tet_graph = graph_from_tetrahedral_mesh(mesh, gradients, mask=active, anisotropy_ratio=RATIO)
tet_embedding = GeologicalEmbedding.from_graph(tet_graph, landmarks=E['landmarks'], dimensions=E['dimensions'])
fields, support_quality = {}, {}
for name, emb, g in (('grid', embedding, graph), ('tetrahedra', tet_embedding, tet_graph)):
    simulator = GaussianFieldSimulator(emb, covariance, dtype='float64', n_frequencies=CHOICES['n_frequencies'],
                                       basis_seed=CHOICES['basis_seed'])
    fields[name] = simulator.simulate(realizations=64, seed=3).values.numpy()
    support_quality[name] = quality(g, emb)
    print(f"{name:<10}: {len(g.node_indices)} nodes, variance of 64 draws {fields[name].var():.2f}, overlap "
          f"{support_quality[name][0]:.2f}, P90 distance {support_quality[name][1]:.2f}, "
          f"P90 covariance {support_quality[name][2]:.3f}")
nearest = cKDTree(tet_graph.positions).query(graph.positions)[1]
print(f"correlation of the two first draws: {np.corrcoef(fields['grid'][0], fields['tetrahedra'][0][nearest])[0, 1]:+.2f}")


def straight_line_factor(g, sources=16):
    """P10, median and P90 of graph distance / straight-line distance on one limb."""
    quotients = []
    for s in np.random.default_rng(0).choice(len(g.node_indices), sources, replace=False):
        d, e = g.shortest_paths([s])[0], np.linalg.norm(g.positions - g.positions[s], axis=1)
        ok = np.isfinite(d) & (e > 5) & (e < 15) & (np.abs(g.positions[:, 0] - g.positions[s, 0]) < 10)
        quotients.extend(d[ok] / e[ok])
    return np.percentile(quotients, (10, 50, 90))


isotropic_metric = GeologicalMetricField.from_gempy(geo_model, 'lower', anisotropy_ratio=1.)
for name, g in (('grid', AnisotropicGraph.from_metric(isotropic_metric, stencil_radius=E['stencil_radius'])),
                ('tetrahedra', graph_from_tetrahedral_mesh(mesh, gradients, mask=active, anisotropy_ratio=1.))):
    p10, median, p90 = straight_line_factor(g)
    print(f"ratio 1, {name:<10}: graph / straight line, median {median:.2f} (P10 {p10:.2f}, P90 {p90:.2f})")
print(f"so the tetrahedral field has about {1 / median:.0%} of the intended range")

# %%
# The grid graph matches the straight line. The face-connected tetrahedral graph is
# about 1.7 times too long: its paths bend at every face. So at ratio 1 the same
# covariance gives the mesh field only about 60 % of the intended range. The draws
# below use ratio 2, where no straight-line reference exists. That bias is a known,
# open problem. The draws below are also not the same realization: the embeddings are
# oriented differently, so equal seeds give loosely related values (correlation above).
# Expect smaller patterns on the right, not the same ones cell by cell.

# %%
tets.cell_data['value'] = scatter_active_nodes(fields['tetrahedra'][0], tet_embedding.node_indices, tets.n_cells)
plotter = pv.Plotter(shape=(1, 2), window_size=(1200, 520))
for col, (title, support) in enumerate((('Regular grid, 4 m cells', voxels(fields['grid'][0])),
                                        ('Tetrahedral mesh', tets.extract_cells(tet_embedding.node_indices)))):
    plotter.subplot(0, col)
    plotter.add_mesh(support.clip(normal='y', origin=(50, 20, 50), invert=False), scalars='value', cmap='viridis',
                     clim=(-2.5, 2.5), show_edges=col == 1, edge_color='#666666', line_width=.3,
                     scalar_bar_args=dict(title=f'{title.split(",")[0].lower()} value (-)', title_font_size=14))
    plotter.add_text(f'{title}: one unconditional draw', font_size=11)
    frame(plotter, zoom=1.15)
plotter.link_views()
plotter.show()

# %%
# What a resource estimate depends on
# -----------------------------------
# We repeat the west-block estimate of
# :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` with one setting
# changed at a time. How far do the estimate and its kriging variance move?

# %%
subset = project.by_domain[WEST]
cells = cKDTree(bm.cell_centers).query(subset.xyz)[1]
mean, sill = declustered_mean(subset.values, subset.weights), float(np.cov(subset.values, aweights=subset.weights))
west_metric = GeologicalMetricField.from_gempy(geo_model, 'lower', fault_block=0, anisotropy_ratio=RATIO)


def west_estimate(stencil_radius=E['stencil_radius'], landmarks=E['landmarks'], dimensions=E['dimensions'],
                  n_frequencies=CHOICES['n_frequencies'], basis_seed=CHOICES['basis_seed']):
    emb = GeologicalEmbedding.from_graph(AnisotropicGraph.from_metric(west_metric, stencil_radius=stencil_radius),
                                         landmarks=landmarks, dimensions=dimensions)
    simulator = GaussianFieldSimulator(emb, GaussianCovariance(LENGTH, (1 - CHOICES['nugget_fraction']) * sill),
                                       dtype='float64', n_frequencies=n_frequencies, basis_seed=basis_seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FiniteBasisWarning)
        moments = simulator.condition(np.searchsorted(emb.node_indices, cells), subset.values, mean=mean,
                                      noise_variance=CHOICES['nugget_fraction'] * sill,
                                      unknown_mean_variance=CHOICES['unknown_mean_factor'] * sill).moments()
    return moments.mean.numpy(), moments.variance.numpy()


base_mean, base_variance = west_estimate()
VARIANTS = {'stencil_radius 1': dict(stencil_radius=1), 'dimensions 2': dict(dimensions=2),
            'landmarks 8': dict(landmarks=8), 'n_frequencies 64': dict(n_frequencies=64),
            'basis_seed + 1': dict(basis_seed=CHOICES['basis_seed'] + 1)}
change = {}
for name, kwargs in VARIANTS.items():
    est, var = west_estimate(**kwargs)
    change[name] = (np.mean(np.abs(est - base_mean)), 100 * np.median(np.abs(var - base_variance) / base_variance))
    print(f"{name:<18} mean |change| of the estimate {change[name][0]:.3f} % Cu, "
          f"median change of the kriging variance {change[name][1]:.1f} %")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout='constrained')
for col, (ax, color) in enumerate(zip(axes, (DOMAIN_COLORS[WEST], '0.5'))):
    ax.barh(list(change), [c[col] for c in change.values()], color=color)
axes[0].set(xlabel='mean |change| of the estimate (% Cu)', title=f'Estimate, west block (mean {mean:.2f} % Cu)')
axes[1].set(xlabel='median |change| of the kriging variance (%)', title='Kriging variance, west block')
fig.suptitle('One setting changed at a time, against the CHOICES run of the estimation page')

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
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "pyvista", "matplotlib"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
