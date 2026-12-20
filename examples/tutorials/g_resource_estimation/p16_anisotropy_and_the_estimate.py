"""
Anisotropy and the estimate
===========================

The same composites, covariance and estimator give different grades when the distance
between them changes. This page re-runs the copper estimate with three geometries:
isotropic, the project's single anisotropy ratio, and a local ratio map near the fault.
It follows each one down to tonnes and metal above the cut-off, and records the
chosen ratio with its sensitivity.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (block model, geological coordinates, the
                       Gaussian-field engine, tonnage and the run record), ``torch``
                       (the spectral engine), ``scipy`` (graph paths and nearest-cell
                       search), ``matplotlib`` (figures), ``pyvista`` (3D views)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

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
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
from gempy_plugins.property_estimation.tonnage import grade_tonnage_curve, tonnage_grade
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice, to_pyvista_grid
from gempy_plugins.resource_reporting.run_record import RunRecord

project = copper_project(upto='estimate')
bm, c, composites = project.block_model, CHOICES, project.lower_samples
reference = {name: bm.fields[name].copy() for name in ('cu', 'cu_kriging_variance')}
for name in ('anisotropy_ratio', 'length_scale_m', 'nugget_fraction', 'unknown_mean_factor', 'embedding',
             'cutoff_pct', 'cap_pct'):
    print(f"{name:<20} {c[name]}")
lower = bm.domain_volume_fraction(project.lower_group) > 0
fault_id, cell_tree = bm.fault.reshape(-1), cKDTree(bm.cell_centers)


def show_section(ax, values, title, label, **kwargs):
    """One field on the series section, with the fault-block boundary of the cells (dashed)."""
    array, s = section_slice(bm, np.where(lower, values, np.nan), SECTION)
    image = ax.imshow(np.ma.masked_invalid(array), origin='lower', extent=s.extent, **kwargs)
    fault, _ = section_slice(bm, fault_id.astype(float), SECTION)
    ax.contour(fault, levels=[.5], origin='lower', extent=s.extent, colors='k', linewidths=.8, linestyles='--')
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)', ylim=(20, 90))
    ax.figure.colorbar(image, ax=ax, label=label, shrink=.8)
    return s


def lower_cells(arrays, y_min=20.):
    """Lower-unit cells north of ``y_min`` (a cut-away) as a pyvista mesh with ``arrays`` as cell data."""
    keep = (lower & (bm.cell_centers[:, 1] >= y_min)).astype(float)
    return to_pyvista_grid(bm, dict(arrays, keep=keep)).threshold(.5, scalars='keep')


def decorate(plotter, title, zoom=1.35):
    """Fault-block boundary plane, composites, title, axes and the shared camera."""
    plotter.add_mesh(pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20, 55), direction=(1, 0, 0), i_size=50,
                              j_size=40), color='k', opacity=.12)
    plotter.add_points(composites.xyz, color='w', point_size=7, render_points_as_spheres=True)
    lines = title.count('\n') + 1      # fixed font size (corner text would rescale with its length)
    plotter.add_text(title, position=(.01, .985 - .045 * lines), viewport=True, font_size=10)
    plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=8, location='outer',
                        n_ylabels=2, fmt='%.0f')
    plotter.camera_position = [(-40, -160, 140), (50, 20, 55), (0, 0, 1)]
    plotter.camera.zoom(zoom)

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
FAULT_PLANE_X_M = 50.     # the GemPy fault (the cells' fault-block boundary is at 52 m)
DAMAGE_ZONE_M = 16.       # CP-defined for this synthetic example (width of the relaxed zone)
t = np.clip(np.abs(bm.cell_centers[:, 0] - FAULT_PLANE_X_M) / DAMAGE_ZONE_M, 0., 1.)
ratio_map = 1. + (c['anisotropy_ratio'] - 1.) * t * t * (3. - 2. * t)   # smooth step, one value per cell
single, local, euclidean = f"single ratio ({c['anisotropy_ratio']:g})", 'local map (fault damage zone)', \
    'Euclidean (ratio 1)'
GEOMETRIES = {euclidean: 1., single: c['anisotropy_ratio'], local: ratio_map}
COLORS = dict(zip(GEOMETRIES, ('#7f7f7f', '#2a9d8f', '#d1495b')))   # not the series domain colours
practical = c['length_scale_m'] * np.sqrt(2 * np.log(20.))     # correlation 0.05 (see resource page 4)
print(f"practical range across bedding {practical:.0f} m; along bedding {practical:.0f} m at ratio 1, "
      f"{practical * c['anisotropy_ratio']:.0f} m at ratio {c['anisotropy_ratio']:g}")
print(f"local map over the lower unit: min {ratio_map[lower].min():.2f}, mean {ratio_map[lower].mean():.2f}")
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), layout='constrained')
for ax, (name, ratio) in zip(axes, GEOMETRIES.items()):
    s = show_section(ax, np.broadcast_to(ratio, bm.n_cells), name, 'anisotropy ratio (-)', cmap='cividis',
                     vmin=1, vmax=c['anisotropy_ratio'])
axes[0].plot([], [], 'k--', lw=.8, label='fault-block boundary')
axes[0].legend(loc='lower left', fontsize=8)
_ = fig.suptitle(f'Anisotropy ratio of the three geometries, lower unit, {s.label}')

# %%
# In 3D, the local map is a slab of low ratio along the fault. The view cuts the unit
# away south of y = 20 m, so the section face shows the map's interior.

# %%
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(lower_cells({'ratio': ratio_map}), scalars='ratio', cmap='cividis', clim=(1, 2),
                 scalar_bar_args=dict(title='ratio (-)', vertical=True))
decorate(plotter, 'Local ratio map, lower unit cut away south of y = 20 m\n'
         '(grey plane: fault-block boundary; dots: all composites, most in the cut-away part)')
plotter.show()

# %%
# One estimator, three geometries
# -------------------------------
# ``estimate`` repeats the estimate stage of the helper for any ratio, scalar or map.
# Per domain it builds the metric, the graph and the embedding. It conditions on the
# capped grades with an unknown local mean, as on resource page 5. Only the metric
# changes; covariance, nugget and seeds stay the same.

# %%


def estimate(ratio):
    """Estimate, kriging variance, kriging efficiency (KE) and slope of regression per cell."""
    out = {name: np.full(bm.n_cells, np.nan) for name in ('cu', 'variance', 'ke', 'slope')}
    out['retained'], out['geometry'] = 1., {}
    for label, key in project.domains.items():
        subset = project.by_domain[label]
        metric = GeologicalMetricField.from_gempy(project.geo_model, 'lower', fault_block=key[1],
                                                  anisotropy_ratio=ratio)
        graph = AnisotropicGraph.from_metric(metric, stencil_radius=c['embedding']['stencil_radius'])
        embedding = GeologicalEmbedding.from_graph(graph, landmarks=c['embedding']['landmarks'],
                                                   dimensions=c['embedding']['dimensions'])
        nodes, cells = embedding.node_indices, cell_tree.query(subset.xyz)[1]
        position = np.minimum(np.searchsorted(nodes, cells), len(nodes) - 1)
        if not (nodes[position] == cells).all():
            raise ValueError(f"{label}: composites fall outside the embedded unit")
        mean = declustered_mean(subset.values, subset.weights)
        sill = float(np.cov(subset.values, aweights=subset.weights))
        covariance = GaussianCovariance(c['length_scale_m'], (1. - c['nugget_fraction']) * sill)
        simulator = GaussianFieldSimulator(embedding, covariance, dtype='float64', n_frequencies=c['n_frequencies'],
                                           basis_seed=c['basis_seed'])
        estimator = simulator.condition(position, subset.values, mean=mean, noise_variance=c['nugget_fraction'] * sill,
                                        unknown_mean_variance=c['unknown_mean_factor'] * sill)
        moments, diagnostics = estimator.moments(), estimator.diagnostics_for(np.arange(len(nodes)))
        out['cu'][nodes], out['variance'][nodes] = moments.mean.numpy(), moments.variance.numpy()
        out['ke'][nodes], out['slope'][nodes] = diagnostics['kriging_efficiency'], diagnostics['slope_of_regression']
        out['retained'] = min(out['retained'], embedding.diagnostics[0]['retained_positive_fraction'])
        out['geometry'][key[1]] = graph, embedding     # per fault block, for the distance check below
    return out


runs = {name: estimate(ratio) for name, ratio in GEOMETRIES.items()}
print(f"single ratio against copper_project(upto='estimate'): max |difference| in cu "
      f"{np.nanmax(np.abs(runs[single]['cu'] - reference['cu'])):.1e} %, in kriging variance "
      f"{np.nanmax(np.abs(runs[single]['variance'] - reference['cu_kriging_variance'])):.1e} %^2")
for name, run in runs.items():
    print(f"{name:<30} embedding keeps at least {run['retained']:.0%} of the distance spectrum")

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
# The fourth panel is the truth: a comparison only possible because the deposit is synthetic.

# %%
near = np.abs(composites.y - SECTION[1]) <= SAMPLE_WINDOW_M
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
panels = {**{name: run['cu'] for name, run in runs.items()}, 'Truth (synthetic deposit only)': project.truth.grade}
for ax, (name, values) in zip(axes.ravel(), panels.items()):
    show_section(ax, values, name, 'Cu (%)', cmap='viridis', vmin=0, vmax=c['cap_pct'])
    ax.scatter(composites.x[near], composites.z[near], c=composites.values[near], vmin=0, vmax=c['cap_pct'],
               edgecolors='k', s=22, label=f'composites within {SAMPLE_WINDOW_M:g} m')
axes[0, 0].legend(loc='lower left', fontsize=8)
_ = fig.suptitle(f'Cu estimate of the three geometries and the truth, {s.label} (dashed: fault-block boundary)')

# %%
# The 3D view puts the three estimates side by side, with the same cut-away and
# colour scale and linked cameras. At this scale they look alike: most cells differ by
# less than 0.1 % Cu (printed below). The rich west patch is wider and brighter in the
# Euclidean estimate.

# %%
for other in (euclidean, local):
    gap = np.abs(runs[other]['cu'] - runs[single]['cu'])[lower]
    print(f"{other} against the single ratio: {np.mean(gap < .1):.0%} of cells differ by less than 0.1 % Cu, "
          f"largest difference {gap.max():.2f} % Cu")
plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 520))
for k, (name, run) in enumerate(runs.items()):
    plotter.subplot(0, k)
    plotter.add_mesh(lower_cells({'Cu (%)': run['cu']}), scalars='Cu (%)', cmap='viridis', clim=(0, c['cap_pct']),
                     show_scalar_bar=k == 1, scalar_bar_args=dict(title='Cu (%), all three views', n_labels=2,
                                                                    position_x=.15, width=.7, height=.12,
                                                                    title_font_size=14, label_font_size=12))
    decorate(plotter, name, zoom=.95)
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
#   distances shift (printed below).
# * The estimate uses a global neighbourhood with an unknown mean. Composites in the
#   damage zone inform every cell of the block, so their new distances reach far west.
#
# Both routes are part of why local-map accuracy is still provisional.

# %%
change = np.abs(runs[local]['cu'] - runs[single]['cu'])
distance = np.abs(bm.cell_centers[:, 0] - FAULT_PLANE_X_M)
edges = np.array([0., 4., 8., 16., 30., 50.])   # display bins (m)
which = np.digitize(distance, edges) - 1
binned = [np.nanmean(change[lower & (which == k)]) for k in range(len(edges) - 1)]
for k, value in enumerate(binned):
    print(f"{edges[k]:>4.0f}-{edges[k + 1]:<3.0f} m from the fault: mean |local - single| {value:.3f} % Cu")
print(f"far west (x < 20 m): largest |local - single| {np.nanmax(change[lower & (bm.cell_centers[:, 0] < 20)]):.2f} % Cu")
(graph_s, embedding_s), (graph_l, embedding_l) = runs[single]['geometry'][0], runs[local]['geometry'][0]  # west block
far = np.flatnonzero(graph_s.positions[:, 0] < 20)
sources = np.random.default_rng(0).choice(far, 12, replace=False)    # 12 far-west cells against all far-west cells
path_s, path_l = (g.shortest_paths(sources)[:, far] for g in (graph_s, graph_l))
straight_s, straight_l = (np.linalg.norm(e.coordinates[sources][:, None] - e.coordinates[far][None], axis=-1)
                          for e in (embedding_s, embedding_l))
pairs = path_s > 0
shift = np.abs(straight_l - straight_s)[pairs] / path_s[pairs]
print(f"far-west pairs: graph distances local/single, largest relative change "
      f"{np.max(np.abs(path_l[pairs] / path_s[pairs] - 1)):.1e}; embedding distances shift by "
      f"{np.median(shift):.1%} (median) and {np.percentile(shift, 90):.1%} (P90) of the graph distance")
fig, (ax_map, ax_d) = plt.subplots(1, 2, figsize=(12, 3.9), layout='constrained')
show_section(ax_map, change, '|local map - single ratio|', '|difference| (% Cu)', cmap='magma_r', vmin=0, vmax=.25)
ax_d.scatter(distance[lower], change[lower], s=5, color='0.6', label='lower-unit cells')
ax_d.stairs(binned, edges, color=COLORS[local], lw=2, label='mean per distance bin')
ax_d.axvspan(0, DAMAGE_ZONE_M, color=COLORS[local], alpha=.1, label='ratio below 2 (damage zone)')
ax_d.set(title='Change against distance to the fault', xlabel='distance to the fault plane x = 50 m (m)',
         ylabel='|difference| (% Cu)')
ax_d.legend(fontsize=8)
_ = fig.suptitle('How far the local map reaches into the estimate')

# %%
# Kriging efficiency and slope of regression
# ------------------------------------------
# Both diagnostics come from the assumed covariance and the data positions, not the
# grades. A longer along-bedding range puts more composites "close" to every cell.
# So KE rises with the ratio whether or not the ratio is right. We count cells above
# the two KE thresholds that ``CHOICES`` uses for classification.

# %%
ke_thresholds = {'Measured': c['measured']['kriging_efficiency'], 'Indicated': c['indicated']['kriging_efficiency']}
fig, (ax_ke, ax_slope) = plt.subplots(1, 2, figsize=(11, 3.6), layout='constrained')
for name, run in runs.items():
    ke, slope = run['ke'][lower], run['slope'][lower]
    print(f"{name:<30} KE median {np.median(ke):.2f}; cells with KE >= " +
          ', '.join(f"{v:g}: {np.mean(ke >= v):.0%}" for v in ke_thresholds.values()) +
          f"; slope median {np.median(slope):.2f}")
    ax_ke.hist(ke, bins=np.linspace(-.2, 1, 37), histtype='step', lw=2, color=COLORS[name], label=name)
    ax_slope.hist(slope, bins=np.linspace(.6, 1.1, 41), histtype='step', lw=2, color=COLORS[name], label=name)
for (category, value), style in zip(ke_thresholds.items(), (':', '--')):
    ax_ke.axvline(value, color='k', ls=style, lw=1, label=f'{category} KE threshold')
ax_ke.set(title='Kriging efficiency', xlabel='KE (-)', ylabel='lower-unit cells')
ax_slope.set(title='Slope of regression', xlabel='slope (-)', ylabel='lower-unit cells')
ax_ke.legend(fontsize=8, loc='upper left')
_ = fig.suptitle('Point-support diagnostics of the three geometries')

# %%
# Grade-tonnage curves, tonnes and metal
# --------------------------------------
# The curves give tonnes and mean grade above each cut-off for the lower unit. The table
# gives tonnes, grade and metal at the series cut-off. The dashed curve, the truth row
# and the printed ratios are possible only because the deposit is synthetic. Smoothed
# estimates overstate tonnes at low and middle cut-offs and understate tonnes and grade
# at high ones. The estimates also use grades capped at 2.1 %; the truth is uncapped.

# %%
for name, run in runs.items():
    bm.add_field(name, run['cu'], unit='%')
bm.add_field('truth', project.truth.grade, unit='%')
cutoffs = np.array(c['gt_cutoffs_pct'])
fig, (ax_t, ax_g) = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
curves = {name: grade_tonnage_curve(bm, lower, name, cutoffs, domain=project.lower_group) for name in [*runs, 'truth']}
for name, curve in curves.items():
    style = dict(color='k', ls='--', label='truth (synthetic only)') if name == 'truth' else \
        dict(color=COLORS[name], label=name)
    ax_t.plot(cutoffs, curve.tonnes / 1e3, **style)
    ax_g.plot(cutoffs, curve.grade, **style)
for ax in (ax_t, ax_g):
    ax.axvline(c['cutoff_pct'], color='0.4', lw=.8, ls=':', label=f"cut-off {c['cutoff_pct']:g} % (CHOICES)")
    ax.set_xlabel('cut-off (% Cu)')
ax_t.set(title='Tonnes above cut-off', ylabel='tonnes (kt, dry)')
ax_g.set(title='Mean grade above cut-off', ylabel='grade (% Cu)')
ax_t.legend(fontsize=8)
_ = fig.suptitle('Grade-tonnage curves of the lower unit')
for name in runs:      # estimate / truth at a low, a middle and a high cut-off (synthetic only)
    print(f"{name:<30} estimate / truth, tonnes and grade: " + '; '.join(
        f"{cut:g} %: {np.interp(cut, cutoffs, curves[name].tonnes / curves['truth'].tonnes):.2f}, "
        f"{np.interp(cut, cutoffs, curves[name].grade / curves['truth'].grade):.2f}" for cut in (.4, 1., 1.5)))


def above_cutoff(name):
    """Tonnes (kt), grade (%) and metal (t Cu) of lower-unit cells at or above the cut-off."""
    result = tonnage_grade(bm, lower & (bm.fields[name] >= c['cutoff_pct']), name, domain=project.lower_group)
    return result.tonnes / 1e3, result.grade[name], result.content[name] / 100.


print(f"at or above {c['cutoff_pct']:g} % Cu {'':<9} {'kt':>7} {'% Cu':>6} {'t Cu':>7}")
for name in [*runs, 'truth']:
    print(f"{name:<30} {above_cutoff(name)[0]:7.1f} {above_cutoff(name)[1]:6.3f} {above_cutoff(name)[2]:7.0f}")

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
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True, layout='constrained')
for ax, (name, run) in zip(axes, runs.items()):
    error, damage = run['cu'][lower] - truth[lower], distance[lower] < DAMAGE_ZONE_M
    rmse = np.sqrt(np.mean(error ** 2))
    print(f"{name:<30} bias {error.mean():+.3f} %, RMSE {rmse:.3f} % (damage zone "
          f"{np.sqrt(np.mean(error[damage] ** 2)):.3f} %), "
          f"correlation {np.corrcoef(run['cu'][lower], truth[lower])[0, 1]:.2f}")
    ax.scatter(truth[lower], run['cu'][lower], s=5, alpha=.4, color=COLORS[name], label='lower-unit cells')
    ax.plot([0, 3.5], [0, 3.5], 'k-', lw=.8, label='1:1')
    ax.set(title=f"{name}\nRMSE {rmse:.3f} % Cu", xlabel='true Cu (%)', xlim=(0, 3.5), ylim=(0, 2.5))
    ax.legend(fontsize=8, loc='upper left')
axes[0].set_ylabel('estimated Cu (%)')
_ = fig.suptitle('Estimate against the truth, per cell (synthetic deposit only)')

# %%
# Which cells cross the cut-off when the geometry changes? In 3D we compare the
# Euclidean estimate with the single ratio over the whole unit. Cells on the same side
# of the cut-off in both are faint; the opaque cells change status.

# %%
status = np.where(lower, 0., np.nan)    # 0 below in both, 1 above in both, 2 single only, 3 Euclidean only
above_e, above_s = bm.fields[euclidean] >= c['cutoff_pct'], bm.fields[single] >= c['cutoff_pct']
status[above_e & above_s], status[above_s & ~above_e], status[above_e & ~above_s] = 1, 2, 3
print(f"above only with the single ratio: {int((status == 2).sum())} cells; only in the Euclidean estimate: "
      f"{int((status == 3).sum())}; of these {int(((status >= 2) & (fault_id == 1)).sum())} in the east block")
plotter = pv.Plotter(window_size=(900, 600))
cells = lower_cells({'status': status}, y_min=0.)
plotter.add_mesh(cells.threshold((.5, 1.5), scalars='status'), color='#2a9d8f', opacity=.12)
plotter.add_mesh(cells.threshold(1.5, scalars='status'), scalars='status', clim=(1.5, 3.5),
                 cmap=['#f4a259', '#d1495b'], show_scalar_bar=False)
plotter.add_mesh(cells.threshold(.5, scalars='status', invert=True), color='#bbbbbb', opacity=.25)
for k, (label, color) in enumerate((('above in both (faint teal)', '#2a9d8f'), ('above, single ratio only', '#f4a259'),
                                    ('above, Euclidean only', '#d1495b'), ('below in both (faint grey)', '#888888'))):
    plotter.add_text(label, position=(.66, .94 - .045 * k), viewport=True, font_size=10, color=color)
decorate(plotter, f"Cells at or above {c['cutoff_pct']:g} % Cu, whole lower unit:\nEuclidean against single ratio")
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
RATIOS = (1., 1.5, 2., 3., 4., 8.)   # CP-defined for this synthetic example (ratios compared)
sweep = []
for ratio in RATIOS:
    run = estimate(ratio)
    bm.add_field('sweep', run['cu'], unit='%')
    kt, grade, metal = above_cutoff('sweep')
    sweep.append(dict(ratio=ratio, kt=round(kt, 1), grade_pct=round(grade, 3), metal_t=round(metal),
                      ke_median=round(float(np.median(run['ke'][lower])), 3),
                      rmse_synthetic=round(float(np.sqrt(np.mean((run['cu'][lower] - truth[lower]) ** 2))), 3)))
    print(sweep[-1])
truth_kt, _, truth_metal = above_cutoff('truth')
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), layout='constrained')
for ax, key, label, true in ((axes[0], 'kt', 'tonnes above cut-off (kt, dry)', truth_kt),
                             (axes[1], 'metal_t', 'metal above cut-off (t Cu)', truth_metal)):
    ax.plot(RATIOS, [row[key] for row in sweep], 'o-', color='#2a9d8f', label='estimate')
    ax.axhline(true, color='k', ls='--', label='truth (synthetic only)')
    ax.set(ylabel=label, title=label.split(' (')[0].capitalize())
axes[2].plot(RATIOS, [row['ke_median'] for row in sweep], 'o-', color='#2a9d8f', label='median KE (model)')
twin = axes[2].twinx()
twin.plot(RATIOS, [row['rmse_synthetic'] for row in sweep], 's--', color='#d1495b', label='RMSE (synthetic only)')
axes[2].set(title='Stated confidence against actual error', ylabel='median KE (-)')
twin.set_ylabel('RMSE against the truth (% Cu)')
for ax in axes:
    ax.set_xscale('log', base=2)
    ax.set_xticks(RATIOS, [f'{r:g}' for r in RATIOS])
    ax.set_xlabel('anisotropy ratio (-)')
    ax.axvline(c['anisotropy_ratio'], color='0.4', ls=':', lw=1, label='chosen (CHOICES)')
    ax.legend(fontsize=8, loc='best' if ax is not axes[2] else 'lower right')
twin.legend(fontsize=8, loc='center right')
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
record.add('T1-4.2(ii)', 'method', dict(anisotropy_ratio=c['anisotropy_ratio'], length_scale_m=c['length_scale_m'],
                                         alternatives=['isotropic (ratio 1)', 'ratio 1 at the fault rising to '
                                                       f"{c['anisotropy_ratio']:g} at {DAMAGE_ZONE_M:g} m"]),
           summary=f"Anisotropy ratio {c['anisotropy_ratio']:g} along bedding, assumed by the CP, not fitted; "
                   'isotropic and fault damage-zone alternatives compared.')
record.add('T1-4.2(ii)', 'diagnostic', dict(cutoff_pct=c['cutoff_pct'], sweep=[
    {k: v for k, v in row.items() if k != 'rmse_synthetic'} for row in sweep]),
           summary=f"Sensitivity of tonnes and metal at or above {c['cutoff_pct']:g} % Cu to the anisotropy ratio.")
for item in record.items:
    print(f"{item.item_id:<11} {item.kind:<11} {item.summary}")
print('method payload:', record.items[0].to_dict()['payload'])
print(f"run id {record.metadata['run_id']}; to_json() and to_markdown() write the record")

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
# * Directional variograms along and across bedding constrain the ratio; record their fit.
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
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
