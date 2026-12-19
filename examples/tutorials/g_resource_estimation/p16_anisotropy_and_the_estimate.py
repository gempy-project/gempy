"""
16. Anisotropy and the estimate
===============================

The same composites, covariance and estimator give different grades when the distance
between them changes. This page re-runs the copper estimate with three geometries:
isotropic, the project's single anisotropy ratio, and a local ratio map near the fault.
It follows each one down to tonnes and metal above the cut-off, and records the
chosen ratio with its sensitivity.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 3 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (block model, geological coordinates, the
   Gaussian-field engine, tonnage and the run record), ``torch`` (the spectral
   engine), ``scipy`` (graph paths and nearest-cell search), ``matplotlib``
   (figures), ``pyvista`` (3D views)

.. admonition:: Before this page
   :class: tip

   The metric and its ratio maps:
   :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py` and
   :ref:`sphx_glr_tutorials_e_geological_space_b02_local_anisotropy_maps.py`. The
   estimator: :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`. The
   cut-off and grade-tonnage curves:
   :ref:`sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py`.
"""

# %%
# Rebuild the project up to the estimate
# --------------------------------------
# ``copper_project(upto='estimate')`` gives the block model, the domains, the capped
# composites and the series estimate. We keep that estimate as the reference.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree

# %%
# The plugin pieces: declustering, the Gaussian-field engine, the geological metric,
# tonnage and the run record.

# %%
from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.gaussian_fields import (
    GaussianCovariance, GaussianFieldSimulator,
)
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField,
)
from gempy_plugins.property_estimation.tonnage import grade_tonnage_curve, tonnage_grade
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, copper_project,
)
from gempy_plugins.resource_reporting.plotting import section_slice, to_pyvista_grid
from gempy_plugins.resource_reporting.run_record import RunRecord

# %%
# The project up to the estimate. The series estimate is kept as the reference, and
# ``lower`` marks the cells of the lower unit.

# %%
project = copper_project(upto='estimate')
block_model, choices, composites = project.block_model, CHOICES, project.lower_samples
reference = {name: block_model.fields[name].copy()
             for name in ('cu', 'cu_kriging_variance')}
lower = block_model.domain_volume_fraction(project.lower_group) > 0
fault_id = block_model.fault.reshape(-1)
cell_tree = cKDTree(block_model.cell_centers)
# sphinx_gallery_start_ignore
# Plumbing for the figures below; it runs but is not shown on the page.
pd.set_option('display.max_colwidth', None)  # show the full text of every table cell


def show_section(ax, values, title, label, **kwargs):
    """One field on the series section, with the fault-block boundary (dashed)."""
    array, view = section_slice(block_model, np.where(lower, values, np.nan), SECTION)
    image = ax.imshow(np.ma.masked_invalid(array), origin='lower', extent=view.extent,
                      **kwargs)
    fault, _ = section_slice(block_model, fault_id.astype(float), SECTION)
    ax.contour(fault, levels=[.5], origin='lower', extent=view.extent, colors='k',
               linewidths=.8, linestyles='--')
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)', ylim=(20, 90))
    ax.figure.colorbar(image, ax=ax, label=label, shrink=.8)
    return view


def lower_cells(arrays, y_min=20.):
    """Lower-unit cells north of ``y_min`` (a cut-away) as a mesh with cell data."""
    keep = (lower & (block_model.cell_centers[:, 1] >= y_min)).astype(float)
    grid = to_pyvista_grid(block_model, dict(arrays, keep=keep))
    return grid.threshold(.5, scalars='keep')


def decorate(plotter, title, zoom=1.2):
    """Fault-block boundary plane, composites, title, axes and the shared camera."""
    plane = pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20, 55), direction=(1, 0, 0),
                     i_size=50, j_size=40)
    plotter.add_mesh(plane, color='k', opacity=.12)
    plotter.add_points(composites.xyz, color='w', point_size=7,
                       render_points_as_spheres=True)
    lines = title.count('\n') + 1  # fixed font size: corner text would rescale
    plotter.add_text(title, position=(.01, .985 - .045 * lines), viewport=True,
                     font_size=10)
    plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=8,
                        location='outer', n_ylabels=2, fmt='%.0f')
    plotter.camera_position = [(-40, -160, 140), (50, 20, 55), (0, 0, 1)]
    plotter.camera.zoom(zoom)
# sphinx_gallery_end_ignore

# %%
# The choices the series made, which this page keeps fixed except for the metric:

# %%
names = ('anisotropy_ratio', 'length_scale_m', 'nugget_fraction',
         'unknown_mean_factor', 'embedding', 'cutoff_pct', 'cap_pct')
pd.Series({name: str(choices[name]) for name in names}, name='CHOICES value').to_frame()

# %%
# Three geometries
# ----------------
# The metric counts a metre across bedding as 1 and a metre along bedding as
# ``1 / ratio``. The length scale stays 9 m, so the ratio stretches the along-bedding
# range only. The three geometries, all CP-defined for this synthetic example:
#
# * **isotropic** (ratio 1): the same range in every direction. Paths still stay inside
#   one fault block, so the fault remains a barrier. We call it "Euclidean" below.
# * **single ratio** (``CHOICES['anisotropy_ratio']``, 2): the series geometry.
# * **local map**: ratio 1 at the GemPy fault plane, x = 50 m, rising smoothly to 2 at
#   16 m. Near a fault, fracturing and alteration cut across the beds. Grade there
#   follows the beds less, so the CP relaxes the anisotropy in that damage zone.

# %%
FAULT_PLANE_X_M = 50.  # the GemPy fault (the cells' fault-block boundary is at 52 m)
DAMAGE_ZONE_M = 16.  # CP-defined for this synthetic example (width of the relaxed zone)
distance = np.abs(block_model.cell_centers[:, 0] - FAULT_PLANE_X_M)
t = np.clip(distance / DAMAGE_ZONE_M, 0., 1.)
single_ratio = choices['anisotropy_ratio']
ratio_map = 1. + (single_ratio - 1.) * t * t * (3. - 2. * t)  # smooth step, per cell

# %%
# The three geometries get names and colours that every later figure reuses.

# %%
single = f"single ratio ({single_ratio:g})"
local, euclidean = 'local map (fault damage zone)', 'Euclidean (ratio 1)'
GEOMETRIES = {euclidean: 1., single: single_ratio, local: ratio_map}
COLORS = dict(zip(GEOMETRIES, ('#7f7f7f', '#2a9d8f', '#d1495b')))  # not domain colours

# %%
# The ranges that follow from the length scale, and the local map over the lower unit:

# %%
practical = choices['length_scale_m'] * np.sqrt(2 * np.log(20.))  # correlation 0.05
pd.Series({
    'practical range across bedding (m)': practical,
    'along bedding at ratio 1 (m)': practical,
    f"along bedding at ratio {single_ratio:g} (m)": practical * single_ratio,
    'local map, minimum over the lower unit': ratio_map[lower].min(),
    'local map, mean over the lower unit': ratio_map[lower].mean(),
}, name='value').round(2).to_frame()

# %%
# The ratio of each geometry on the section:

# %%
fig, axes = plt.subplots(1, 3)
# sphinx_gallery_start_ignore
fig.set_size_inches(15, 3.8)  # three sections in a row
# sphinx_gallery_end_ignore
for ax, (name, ratio) in zip(axes, GEOMETRIES.items()):
    view = show_section(ax, np.broadcast_to(ratio, block_model.n_cells), name,
                        'anisotropy ratio (-)', cmap='cividis', vmin=1,
                        vmax=single_ratio)
axes[0].plot([], [], 'k--', lw=.8, label='fault-block boundary')
axes[0].legend(loc='lower left')
_ = fig.suptitle(f'Anisotropy ratio of the three geometries, lower unit, {view.label}')

# %%
# In 3D, the local map is a slab of low ratio along the fault. The view cuts the unit
# away south of y = 20 m, so the section face shows the map's interior.

# %%
plotter = pv.Plotter()
plotter.add_mesh(lower_cells({'ratio': ratio_map}), scalars='ratio', cmap='cividis',
                 clim=(1, 2), scalar_bar_args=dict(title='ratio (-)', vertical=True))
decorate(plotter, 'Local ratio map, lower unit cut away south of y = 20 m\n'
         '(grey plane: fault-block boundary; dots: all composites, most in the '
         'cut-away part)')
plotter.show()

# %%
# One estimator, three geometries
# -------------------------------
# ``estimate`` repeats the estimate stage of the helper for any ratio, scalar or map.
# Per domain it builds the metric, the graph and the embedding. It conditions on the
# capped grades with an unknown local mean, as on resource page 5. Only the metric
# changes; covariance, nugget and seeds stay the same. First the metric, the graph and
# the embedding of one fault block:

# %%
def build_embedding(fault_block, ratio):
    """Metric, graph and embedding of the lower unit in one fault block."""
    metric = GeologicalMetricField.from_gempy(
        project.geo_model, 'lower', fault_block=fault_block, anisotropy_ratio=ratio)
    graph = AnisotropicGraph.from_metric(
        metric, stencil_radius=choices['embedding']['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(
        graph, landmarks=choices['embedding']['landmarks'],
        dimensions=choices['embedding']['dimensions'])
    return graph, embedding

# %%
# Then each composite of the domain is matched to its cell among the embedded nodes.

# %%
def composite_positions(embedding, subset):
    """Index of each composite's cell among the embedded nodes."""
    nodes = embedding.node_indices
    cells = cell_tree.query(subset.xyz)[1]
    position = np.minimum(np.searchsorted(nodes, cells), len(nodes) - 1)
    if not (nodes[position] == cells).all():
        raise ValueError("composites fall outside the embedded unit")
    return position

# %%
# The field is conditioned on the capped grades of the domain, with the composite
# positions found above.

# %%
def condition(embedding, subset):
    """Condition the Gaussian field on the capped composites of one domain."""
    mean = declustered_mean(subset.values, subset.weights)
    sill = float(np.cov(subset.values, aweights=subset.weights))
    nugget = choices['nugget_fraction']
    covariance = GaussianCovariance(choices['length_scale_m'], (1. - nugget) * sill)
    simulator = GaussianFieldSimulator(
        embedding, covariance, dtype='float64',
        n_frequencies=choices['n_frequencies'], basis_seed=choices['basis_seed'])
    return simulator.condition(
        composite_positions(embedding, subset), subset.values, mean=mean,
        noise_variance=nugget * sill,
        unknown_mean_variance=choices['unknown_mean_factor'] * sill)

# %%
# A small helper writes the estimate, the kriging variance, the kriging efficiency (KE)
# and the slope of regression of one domain into per-cell arrays.

# %%
def store(out, nodes, estimator):
    """Write the moments and diagnostics of one domain into the output arrays."""
    moments = estimator.moments()
    diagnostics = estimator.diagnostics_for(np.arange(len(nodes)))
    out['cu'][nodes] = moments.mean.numpy()
    out['variance'][nodes] = moments.variance.numpy()
    out['ke'][nodes] = diagnostics['kriging_efficiency']
    out['slope'][nodes] = diagnostics['slope_of_regression']

# %%
# ``estimate`` loops over the domains and keeps those arrays for the whole block.

# %%
def estimate(ratio):
    """Estimate, kriging variance, KE and slope of regression per cell."""
    out = {name: np.full(block_model.n_cells, np.nan)
           for name in ('cu', 'variance', 'ke', 'slope')}
    out.update(retained=1., geometry={})
    for label, key in project.domains.items():
        graph, embedding = build_embedding(key[1], ratio)
        estimator = condition(embedding, project.by_domain[label])
        store(out, embedding.node_indices, estimator)
        kept = embedding.diagnostics[0]['retained_positive_fraction']
        out['retained'] = min(out['retained'], kept)
        out['geometry'][key[1]] = graph, embedding  # kept for the distance check below
    return out

# %%
# Each geometry goes through ``estimate``. The single ratio must reproduce the series
# estimate:

# %%
runs = {name: estimate(ratio) for name, ratio in GEOMETRIES.items()}
difference = np.nanmax(np.abs(runs[single]['cu'] - reference['cu']))
variance_gap = np.nanmax(
    np.abs(runs[single]['variance'] - reference['cu_kriging_variance']))
print(f"single ratio against copper_project(upto='estimate'): max |difference| in cu "
      f"{difference:.1e} %, in kriging variance {variance_gap:.1e} %^2")

# %%
# How much of the distance spectrum each embedding keeps:

# %%
pd.DataFrame({'embedding keeps at least (% of the distance spectrum)': {
    name: 100 * run['retained'] for name, run in runs.items()}}).round(1)

# %%
# The single-ratio run reproduces the series estimate exactly. The embedding keeps
# 87 to 93 % of the distance spectrum, so every geometry is an approximation. For the
# local map, the accuracy of local metrics in the embedding is still provisional.
#
# Estimates on the section
# ------------------------
# All panels share one colour scale, ending at the cap. The isotropic estimate makes
# rounder, shorter patches. The single ratio stretches them along the dipping beds.
# The local map is close to the single ratio; a later section shows where they differ.
# The fourth panel is the truth: a comparison only possible because the deposit is
# synthetic.

# %%
near = np.abs(composites.y - SECTION[1]) <= SAMPLE_WINDOW_M
estimates = {name: run['cu'] for name, run in runs.items()}
estimates['Truth (synthetic deposit only)'] = project.truth.grade
fig, axes = plt.subplots(2, 2)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 7)  # four sections in a grid
# sphinx_gallery_end_ignore
for ax, (name, values) in zip(axes.ravel(), estimates.items()):
    show_section(ax, values, name, 'Cu (%)', cmap='viridis', vmin=0,
                 vmax=choices['cap_pct'])
    ax.scatter(composites.x[near], composites.z[near], c=composites.values[near],
               vmin=0, vmax=choices['cap_pct'], edgecolors='k', s=22,
               label=f'composites within {SAMPLE_WINDOW_M:g} m')
axes[0, 0].legend(loc='lower left')
_ = fig.suptitle(f'Cu estimate of the three geometries and the truth, {view.label} '
                 '(dashed: fault-block boundary)')

# %%
# The 3D view puts the three estimates side by side, with the same cut-away and
# colour scale and linked cameras. At this scale they look alike: most cells differ by
# less than 0.1 % Cu (table below). The rich west patch is wider and brighter in the
# Euclidean estimate.

# %%
gaps = {other: np.abs(runs[other]['cu'] - runs[single]['cu'])[lower]
        for other in (euclidean, local)}
pd.DataFrame({
    'cells within 0.1 % Cu of the single ratio (%)': {
        name: 100 * np.mean(gap < .1) for name, gap in gaps.items()},
    'largest difference (% Cu)': {name: gap.max() for name, gap in gaps.items()},
}).round(2)

# %%
# The three estimates in 3D:

# %%

# sphinx_gallery_start_ignore
# Colour bar of the three-panel view: only its looks.
BAR = dict(title='Cu (%), all three views', n_labels=2, position_x=.15,
           position_y=.01, width=.7, height=.08, title_font_size=12,
           label_font_size=10)
# sphinx_gallery_end_ignore
plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 520))  # three views in a row
for k, (name, run) in enumerate(runs.items()):
    plotter.subplot(0, k)
    plotter.add_mesh(lower_cells({'Cu (%)': run['cu']}), scalars='Cu (%)',
                     cmap='viridis', clim=(0, choices['cap_pct']),
                     show_scalar_bar=k == 1, scalar_bar_args=BAR)
    decorate(plotter, name, zoom=.88)
plotter.link_views()
plotter.show()

# %%
# Where the local map changes the estimate
# ----------------------------------------
# The local map changes the ratio only within 16 m of the fault. The estimate changes
# most there, but not only there: the far west (x < 20 m) moves too. Two routes carry
# the change there:
#
# * The embedding places every cell from 32 shared landmarks. Between far-west cells
#   the graph distances are identical under both geometries, yet their embedding
#   distances shift (table below).
# * The estimate uses a global neighbourhood with an unknown mean. Composites in the
#   damage zone inform every cell of the block, so their new distances reach far west.
#
# Both routes are part of why local-map accuracy is still provisional.

# %%
change = np.abs(runs[local]['cu'] - runs[single]['cu'])
edges = np.array([0., 4., 8., 16., 30., 50.])  # display bins (m)
which = np.digitize(distance, edges) - 1
binned = [np.nanmean(change[lower & (which == k)]) for k in range(len(edges) - 1)]
pd.DataFrame(
    {'mean |local - single| (% Cu)': binned},
    index=[f"{lo:g} to {hi:g} m" for lo, hi in zip(edges[:-1], edges[1:])],
).rename_axis('distance from the fault').round(3)

# %%
# The largest change in the far west:

# %%
far_west = lower & (block_model.cell_centers[:, 0] < 20)
largest = np.nanmax(change[far_west])
print(f"far west (x < 20 m): largest |local - single| {largest:.2f} % Cu")

# %%
# The graph distances of the west block under both geometries, between 12 random
# far-west cells and all far-west cells:

# %%
(graph_s, embedding_s), (graph_l, embedding_l) = (
    runs[single]['geometry'][0], runs[local]['geometry'][0])  # west block
far = np.flatnonzero(graph_s.positions[:, 0] < 20)
sources = np.random.default_rng(0).choice(far, 12, replace=False)
path_s, path_l = (g.shortest_paths(sources)[:, far] for g in (graph_s, graph_l))

# %%
# The same pairs measured in the embedding, against the graph distance:

# %%
straight_s, straight_l = (
    np.linalg.norm(e.coordinates[sources][:, None] - e.coordinates[far][None], axis=-1)
    for e in (embedding_s, embedding_l))
pairs = path_s > 0
shift = np.abs(straight_l - straight_s)[pairs] / path_s[pairs]
graph_change = np.max(np.abs(path_l[pairs] / path_s[pairs] - 1))
pd.Series({
    'graph distances, largest relative change': f"{graph_change:.1e}",
    'embedding distances, median shift': f"{np.median(shift):.1%}",
    'embedding distances, P90 shift': f"{np.percentile(shift, 90):.1%}",
}, name='far-west pairs, local against single').to_frame()

# %%
# The change on the section, and against the distance to the fault:

# %%
fig, (ax_map, ax_d) = plt.subplots(1, 2)
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 3.9)  # a section beside a scatter plot
# sphinx_gallery_end_ignore
show_section(ax_map, change, '|local map - single ratio|', '|difference| (% Cu)',
             cmap='magma_r', vmin=0, vmax=.25)
ax_d.scatter(distance[lower], change[lower], s=5, color='0.6', label='lower-unit cells')
ax_d.stairs(binned, edges, color=COLORS[local], lw=2, label='mean per distance bin')
ax_d.axvspan(0, DAMAGE_ZONE_M, color=COLORS[local], alpha=.1,
             label='ratio below 2 (damage zone)')
ax_d.set(title='Change against distance to the fault',
         xlabel='distance to the fault plane x = 50 m (m)',
         ylabel='|difference| (% Cu)')
ax_d.legend()
_ = fig.suptitle('How far the local map reaches into the estimate')

# %%
# Kriging efficiency and slope of regression
# ------------------------------------------
# Both diagnostics come from the assumed covariance and the data positions, not the
# grades. A longer along-bedding range puts more composites "close" to every cell.
# So KE rises with the ratio whether or not the ratio is right. We count cells above
# the two KE thresholds that ``CHOICES`` uses for classification.

# %%
ke_thresholds = {'Measured': choices['measured']['kriging_efficiency'],
                 'Indicated': choices['indicated']['kriging_efficiency']}
rows = {}
for name, run in runs.items():
    ke, slope = run['ke'][lower], run['slope'][lower]
    rows[name] = {'KE median': np.median(ke), 'slope median': np.median(slope)}
    for category, value in ke_thresholds.items():
        share = 100 * np.mean(ke >= value)
        rows[name][f"cells with KE >= {value:g} (%), {category}"] = share
pd.DataFrame(rows).T.round(2)

# %%
# The distributions of both diagnostics:

# %%
fig, (ax_ke, ax_slope) = plt.subplots(1, 2)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 3.6)  # two histograms side by side
# sphinx_gallery_end_ignore
for name, run in runs.items():
    ax_ke.hist(run['ke'][lower], bins=np.linspace(-.2, 1, 37), histtype='step', lw=2,
               color=COLORS[name], label=name)
    ax_slope.hist(run['slope'][lower], bins=np.linspace(.6, 1.1, 41), histtype='step',
                  lw=2, color=COLORS[name], label=name)
for (category, value), style in zip(ke_thresholds.items(), (':', '--')):
    ax_ke.axvline(value, color='k', ls=style, lw=1, label=f'{category} KE threshold')
ax_ke.set(title='Kriging efficiency', xlabel='KE (-)', ylabel='lower-unit cells')
ax_slope.set(title='Slope of regression', xlabel='slope (-)', ylabel='lower-unit cells')
ax_ke.legend(loc='upper left')
_ = fig.suptitle('Point-support diagnostics of the three geometries')

# %%
# Grade-tonnage curves, tonnes and metal
# --------------------------------------
# The curves give tonnes and mean grade above each cut-off for the lower unit. The table
# gives tonnes, grade and metal at the series cut-off. The dashed curve, the truth row
# and the tabulated ratios are possible only because the deposit is synthetic. Smoothed
# estimates overstate tonnes at low and middle cut-offs and understate tonnes and grade
# at high ones. The estimates also use grades capped at 2.1 %; the truth is uncapped.

# %%
for name, run in runs.items():
    block_model.add_field(name, run['cu'], unit='%')
block_model.add_field('truth', project.truth.grade, unit='%')
cutoffs = np.array(choices['gt_cutoffs_pct'])
curves = {name: grade_tonnage_curve(block_model, lower, name, cutoffs,
                                    domain=project.lower_group)
          for name in [*runs, 'truth']}

# %%
# The curves of the three geometries and of the truth:

# %%
fig, (ax_t, ax_g) = plt.subplots(1, 2)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 3.8)  # two curves side by side
# sphinx_gallery_end_ignore
for name, curve in curves.items():
    if name == 'truth':
        style = dict(color='k', ls='--', label='truth (synthetic only)')
    else:
        style = dict(color=COLORS[name], label=name)
    ax_t.plot(cutoffs, curve.tonnes / 1e3, **style)
    ax_g.plot(cutoffs, curve.grade, **style)
for ax in (ax_t, ax_g):
    ax.axvline(choices['cutoff_pct'], color='0.4', lw=.8, ls=':',
               label=f"cut-off {choices['cutoff_pct']:g} % (CHOICES)")
ax_t.set(title='Tonnes above cut-off', ylabel='tonnes (kt, dry)')
ax_g.set(title='Mean grade above cut-off', ylabel='grade (% Cu)')
# sphinx_gallery_start_ignore
ax_t.set_xlabel('cut-off (% Cu)')
ax_g.set_xlabel('cut-off (% Cu)')
# sphinx_gallery_end_ignore
ax_t.legend()
_ = fig.suptitle('Grade-tonnage curves of the lower unit')

# %%
# Estimate over truth at a low, a middle and a high cut-off (synthetic only):

# %%
rows = {}
for name in runs:
    rows[name] = {}
    for cut in (.4, 1., 1.5):
        tonnes = np.interp(cut, cutoffs, curves[name].tonnes / curves['truth'].tonnes)
        grade = np.interp(cut, cutoffs, curves[name].grade / curves['truth'].grade)
        rows[name][f"tonnes at {cut:g} %"] = tonnes
        rows[name][f"grade at {cut:g} %"] = grade
pd.DataFrame(rows).T.round(2)

# %%
# Tonnes, grade and metal at or above the series cut-off:

# %%
def above_cutoff(name):
    """Tonnes (kt), grade (%) and metal (t Cu) of lower-unit cells at the cut-off."""
    selected = lower & (block_model.fields[name] >= choices['cutoff_pct'])
    result = tonnage_grade(block_model, selected, name, domain=project.lower_group)
    return result.tonnes / 1e3, result.grade[name], result.content[name] / 100.


table = pd.DataFrame({name: above_cutoff(name) for name in [*runs, 'truth']},
                     index=['tonnes (kt)', 'grade (% Cu)', 'metal (t Cu)']).T
table.round({'tonnes (kt)': 1, 'grade (% Cu)': 3, 'metal (t Cu)': 0})

# %%
# Errors against the truth (synthetic deposit only)
# -------------------------------------------------
# Because the deposit is synthetic, we can score each estimate cell by cell. The truth
# has fixed horizontal and vertical ranges, 45 and 22.5 m, a ratio of 2 with no damage
# zone. So the single ratio matches the truth by construction of the example, and the
# score is partly circular. The local map cannot win here; it shows how much a plausible
# geological alternative moves the numbers.

# %%
truth = project.truth.grade
damage = distance[lower] < DAMAGE_ZONE_M
scores = {}
for name, run in runs.items():
    error = run['cu'][lower] - truth[lower]
    scores[name] = {
        'bias (% Cu)': error.mean(),
        'RMSE (% Cu)': np.sqrt(np.mean(error ** 2)),
        'RMSE in the damage zone (% Cu)': np.sqrt(np.mean(error[damage] ** 2)),
        'correlation': np.corrcoef(run['cu'][lower], truth[lower])[0, 1],
    }
scores = pd.DataFrame(scores).T
scores.round(3)

# %%
# Each estimate against the truth, cell by cell:

# %%
fig, axes = plt.subplots(1, 3, sharey=True)
# sphinx_gallery_start_ignore
fig.set_size_inches(14, 4.2)  # three scatter plots in a row
# sphinx_gallery_end_ignore
for ax, (name, run) in zip(axes, runs.items()):
    ax.scatter(truth[lower], run['cu'][lower], s=5, alpha=.4, color=COLORS[name],
               label='lower-unit cells')
    ax.plot([0, 3.5], [0, 3.5], 'k-', lw=.8, label='1:1')
    ax.set(title=f"{name}\nRMSE {scores.loc[name, 'RMSE (% Cu)']:.3f} % Cu",
           xlabel='true Cu (%)', xlim=(0, 3.5), ylim=(0, 2.5))
    ax.legend(loc='upper left')
axes[0].set_ylabel('estimated Cu (%)')
_ = fig.suptitle('Estimate against the truth, per cell (synthetic deposit only)')

# %%
# Which cells cross the cut-off when the geometry changes? In 3D we compare the
# Euclidean estimate with the single ratio over the whole unit. Cells on the same side
# of the cut-off in both are faint; the opaque cells change status.

# %%

# 0 below in both, 1 above in both, 2 single only, 3 Euclidean only
status = np.where(lower, 0., np.nan)
above_e = block_model.fields[euclidean] >= choices['cutoff_pct']
above_s = block_model.fields[single] >= choices['cutoff_pct']
status[above_e & above_s] = 1
status[above_s & ~above_e] = 2
status[above_e & ~above_s] = 3
changed = status >= 2
pd.Series({
    'above only with the single ratio (cells)': int((status == 2).sum()),
    'above only in the Euclidean estimate (cells)': int((status == 3).sum()),
    'of these, in the east block (cells)': int((changed & (fault_id == 1)).sum()),
}, name='cells that change status').to_frame()

# %%
# Every cell of the lower unit in 3D, by status:

# %%

# sphinx_gallery_start_ignore
def add_status_legend(plotter):
    """Coloured text lines naming each class of cell."""
    labels = (('above in both (faint teal)', '#2a9d8f'),
              ('above, single ratio only', '#f4a259'),
              ('above, Euclidean only', '#d1495b'),
              ('below in both (faint grey)', '#888888'))
    for k, (label, color) in enumerate(labels):
        plotter.add_text(label, position=(.66, .94 - .045 * k), viewport=True,
                         font_size=10, color=color)
# sphinx_gallery_end_ignore
plotter = pv.Plotter()
cells = lower_cells({'status': status}, y_min=0.)
plotter.add_mesh(cells.threshold((.5, 1.5), scalars='status'), color='#2a9d8f',
                 opacity=.12)
plotter.add_mesh(cells.threshold(1.5, scalars='status'), scalars='status',
                 clim=(1.5, 3.5), cmap=['#f4a259', '#d1495b'], show_scalar_bar=False)
plotter.add_mesh(cells.threshold(.5, scalars='status', invert=True), color='#bbbbbb',
                 opacity=.25)
add_status_legend(plotter)
decorate(plotter, f"Cells at or above {choices['cutoff_pct']:g} % Cu, whole lower unit:"
         '\nEuclidean against single ratio')
plotter.show()

# %%
# Nearly all of the cells that change sit in the low-grade east block, where grades
# lie close to the cut-off.
#
# Sensitivity of the tonnes to the ratio
# --------------------------------------
# The CP chose ratio 2 without fitting it, so its sensitivity is evidence too. We sweep
# a few single ratios through the same estimator. The truth lines and the RMSE are
# possible only because the deposit is synthetic.

# %%
RATIOS = (1., 1.5, 2., 3., 4., 8.)  # CP-defined for this synthetic example
sweep = []
for ratio in RATIOS:
    run = estimate(ratio)
    block_model.add_field('sweep', run['cu'], unit='%')
    kt, grade, metal = above_cutoff('sweep')
    rmse = np.sqrt(np.mean((run['cu'][lower] - truth[lower]) ** 2))
    ke_median = float(np.median(run['ke'][lower]))
    sweep.append(dict(ratio=ratio, kt=round(kt, 1), grade_pct=round(grade, 3),
                      metal_t=round(metal), ke_median=round(ke_median, 3),
                      rmse_synthetic=round(float(rmse), 3)))
sweep_table = pd.DataFrame(sweep).set_index('ratio')
sweep_table

# %%
# The sweep as curves, with the truth and the chosen ratio:

# %%
truth_kt, _, truth_metal = above_cutoff('truth')
fig, axes = plt.subplots(1, 3)  # tonnes, metal, confidence
# sphinx_gallery_start_ignore
fig.set_size_inches(15, 4.4)  # three panels in a row, a legend below
# sphinx_gallery_end_ignore
for ax, key, label, true in (
        (axes[0], 'kt', 'tonnes above cut-off (kt, dry)', truth_kt),
        (axes[1], 'metal_t', 'metal above cut-off (t Cu)', truth_metal)):
    ax.plot(RATIOS, sweep_table[key], 'o-', color='#2a9d8f', label='estimate')
    ax.axhline(true, color='k', ls='--', label='truth (synthetic only)')
    ax.set(ylabel=label, title=label.split(' (')[0].capitalize())
axes[2].plot(RATIOS, sweep_table.ke_median, 'o-', color='#2a9d8f',
             label='median KE (model)')
twin = axes[2].twinx()
twin.plot(RATIOS, sweep_table.rmse_synthetic, 's--', color='#d1495b',
          label='RMSE (synthetic only)')
axes[2].set(title='Stated confidence against actual error', ylabel='median KE (-)')
# sphinx_gallery_start_ignore
twin.set_ylabel('RMSE against the truth (% Cu)')
for ax in axes:
    ax.set_xscale('log', base=2)
    ax.set_xticks(RATIOS, [f'{r:g}' for r in RATIOS])
    ax.set_xlabel('anisotropy ratio (-)')
    ax.axvline(single_ratio, color='0.4', ls=':', lw=1, label='chosen (CHOICES)')
    if ax is not axes[2]:
        ax.legend(loc='best')
# one legend for both axes of the third panel, below it, clear of the curves
handles = [*axes[2].get_legend_handles_labels()[0],
           *twin.get_legend_handles_labels()[0]]
axes[2].legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.2), ncols=2)
# sphinx_gallery_end_ignore
_ = fig.suptitle('Sensitivity of the lower-unit estimate to the anisotropy ratio')

# %%
# Tonnes move by about 4 % over the sweep, and not monotonically; metal moves by
# over 11 %. Median KE climbs steadily with the ratio. The error against the truth is
# lowest at the chosen ratio, by construction here, and rises again above 2, slowly at
# first. A high KE from a large ratio is the model's own confidence, not evidence that
# the ratio is right.
#
# At ratio 2 the metal matches the truth by chance. Tonnes are 7 % high and the grade
# 7 % low: the smoothing of a kriged estimate, which no ratio removes.
#
# Recording the choice
# --------------------
# The ratio is an estimation choice (``T1-4.2(ii)``). The record keeps the chosen value,
# the alternatives tried and the sweep. The RMSE stays out: no real study has a truth.

# %%
record = RunRecord('Synthetic copper project: anisotropy of the lower-unit estimate')
alternatives = [
    'isotropic (ratio 1)',
    f"ratio 1 at the fault rising to {single_ratio:g} at {DAMAGE_ZONE_M:g} m",
]
record.add('T1-4.2(ii)', 'method',
           dict(anisotropy_ratio=single_ratio, length_scale_m=choices['length_scale_m'],
                alternatives=alternatives),
           summary=f"Anisotropy ratio {single_ratio:g} along bedding, assumed by the "
                   'CP, not fitted; isotropic and fault damage-zone alternatives '
                   'compared.')

# %%
# The sensitivity sweep goes in as a diagnostic, without the RMSE:

# %%
kept = [{k: v for k, v in row.items() if k != 'rmse_synthetic'} for row in sweep]
record.add('T1-4.2(ii)', 'diagnostic',
           dict(cutoff_pct=choices['cutoff_pct'], sweep=kept),
           summary=f"Sensitivity of tonnes and metal at or above "
                   f"{choices['cutoff_pct']:g} % Cu to the anisotropy ratio.")
pd.DataFrame([{'item': item.item_id, 'kind': item.kind, 'summary': item.summary}
              for item in record.items])

# %%
# The payload of the method item, and the run id:

# %%
print(f"run id {record.metadata['run_id']}; to_json(), to_markdown() write the record")
payload = record.items[0].to_dict()['payload']
pd.Series(payload, name='method payload').astype(str).to_frame()

# %%
# Choices made here
# -----------------
# * Three geometries: isotropic, the single ratio 2 and a ratio map relaxed to 1
#   within 16 m of the fault. The map's width and shape are the CP's.
# * Everything else as in the series: covariance, nugget, unknown mean, seeds.
# * A sweep of single ratios from 1 to 8, recorded under ``T1-4.2(ii)``.

# %%
# With real data
# --------------
# * Directional variograms along and across bedding constrain the ratio; record their
#   fit.
# * A local map needs evidence: logged fracture density, alteration or a damage-zone
#   width from mapping. Without it, keep the single ratio and report the sweep.
# * There is no truth: cross-validation and reconciliation replace the error columns.

# %%
# Exercises
# ---------
# * Set ``DAMAGE_ZONE_M = 8.`` and re-run. Does the change still reach the far end of
#   the west block?
# * Add a ratio of 12 to ``RATIOS``. How high does median KE go, and what does the
#   RMSE do?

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


def built_with(package):
    """The installed metadata version, and the version and folder of the module."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = getattr(module, '__version__', '?') if module else 'not imported'
    return {'installed metadata': installed, 'imported': imported,
            'imported from': str(Path(source).parent) if source else 'no file'}


# %%
# One row per package:

# %%
packages = ["gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch",
            "matplotlib", "pyvista"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 2
