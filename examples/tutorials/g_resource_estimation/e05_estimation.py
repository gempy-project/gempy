"""
5. Estimation on geological coordinates
=======================================

This page estimates the Cu grade of every block-model cell from the capped
composites. The estimator conditions a Gaussian field with an unknown local mean,
which is close to ordinary kriging. Distances follow the bedding and stop at the
fault. We look inside the estimate: the weights of one cell, and the diagnostics that
later inform the CP's confidence categories.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (block model, geological coordinates and the
                       Gaussian-field engine), ``torch`` (the spectral engine),
                       ``scipy`` (nearest-cell search), ``matplotlib`` (figures),
                       ``pyvista`` (the 3D view)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='block_model')`` rebuilds three earlier steps: the drillhole
   tables (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`),
   the domains and block model
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`) and
   the capped, declustered composites
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`).
   The continuity parameters come from
   :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py`.
"""

# %%
# Rebuild the project up to the block model
# -----------------------------------------
# The estimate needs the block model, the domains and the capped composites. We print
# the choices this page uses; all are CP-defined, none a default.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.block_model import scatter_active_nodes
from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, WEST, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice

project = copper_project(upto='block_model')
bm, geo_model = project.block_model, project.geo_model
for name in ('cap_pct', 'anisotropy_ratio', 'length_scale_m', 'nugget_fraction', 'unknown_mean_factor',
             'n_frequencies', 'embedding', 'basis_seed'):
    print(f"{name:<20} {CHOICES[name]}")
fault_id = bm.fault.reshape(-1)   # fault block of each cell; the two blocks meet at x = 52 m (see page 2)

# %%
# One estimator per domain
# ------------------------
# Each fault block of the ``lower`` unit is its own domain. The loop first builds its
# geological coordinates, as explained on
# :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py`. Then it
# conditions a Gaussian field on the composites of that domain only. The neighbourhood
# is global: every composite of the domain informs every cell. Three choices set the
# covariance:
#
# * the total variance (sill) is the declustered variance of the composites;
# * ``nugget_fraction`` of it is a nugget (noise); the rest is structured;
# * ``unknown_mean_factor`` times the sill is the prior variance of the local mean.

# %%
cell_tree = cKDTree(bm.cell_centers)
posterior = {name: np.full(bm.n_cells, np.nan) for name in ('mean', 'variance')}
engines, estimators = {}, {}
for label, key in project.domains.items():
    subset = project.by_domain[label]
    metric = GeologicalMetricField.from_gempy(geo_model, 'lower', fault_block=key[1],
                                              anisotropy_ratio=CHOICES['anisotropy_ratio'])
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=CHOICES['embedding']['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(graph, landmarks=CHOICES['embedding']['landmarks'],
                                               dimensions=CHOICES['embedding']['dimensions'])
    # each composite is attached to the active node of the cell that holds it
    cells = cell_tree.query(subset.xyz)[1]
    position = np.minimum(np.searchsorted(embedding.node_indices, cells), len(embedding.node_indices) - 1)
    if not (embedding.node_indices[position] == cells).all():
        raise ValueError(f"{label}: composites fall outside the embedded unit")
    values, weights = subset.values, subset.weights
    mean = declustered_mean(values, weights)
    sill = float(np.cov(values, aweights=weights))
    structured = (1. - CHOICES['nugget_fraction']) * sill   # the nugget is a share of the sill, not added on top
    simulator = GaussianFieldSimulator(embedding, GaussianCovariance(CHOICES['length_scale_m'], structured),
                                       dtype='float64', n_frequencies=CHOICES['n_frequencies'],
                                       basis_seed=CHOICES['basis_seed'])
    estimator = simulator.condition(position, values, mean=mean, noise_variance=CHOICES['nugget_fraction'] * sill,
                                    unknown_mean_variance=CHOICES['unknown_mean_factor'] * sill)
    moments = estimator.moments()
    for name, array in (('mean', moments.mean), ('variance', moments.variance)):
        cell_values = scatter_active_nodes(array.numpy(), embedding.node_indices, bm.n_cells)
        posterior[name] = np.where(np.isfinite(posterior[name]), posterior[name], cell_values)
    engines[label] = dict(simulator=simulator, embedding=embedding, graph=graph, metric=metric, nodes=position,
                          mean=mean, sill=sill, cell_tree=cell_tree)
    estimators[label] = estimator
    print(f"{label}: {len(values)} composites, {len(embedding.node_indices)} cells, declustered mean "
          f"{mean:.3f} %, sill {sill:.3f} %^2, method {estimator.estimation_method}")
bm.add_field('cu', posterior['mean'], unit='%')
bm.add_field('cu_kriging_variance', posterior['variance'], unit='%^2')

# %%
# The estimate beside the truth
# -----------------------------
# **Support.** The estimate is the value at the cell centre (point support). The
# statement uses it as the grade of the whole 4 m cell; pages 7, 11 and 13 return to it.
#
# This comparison is only possible because the deposit is synthetic. Both are values at
# cell centres. The estimate is smoother because kriging pulls each value towards the
# local mean; it does not reproduce the variability of the truth. The dashed line is the
# fault-block boundary of the block model, x = 52 m (see page 2). Colours end at the
# cap. One composite plots below the unit, which is deeper where it was drilled.

# %%
SECTION_AT = section_slice(bm, bm.cell_centers[:, 0], SECTION)[1]


def show_section(ax, values, title, label, extend='neither', **kwargs):
    array, s = section_slice(bm, values, SECTION)
    image = ax.imshow(np.ma.masked_invalid(array), origin='lower', extent=s.extent, **kwargs)
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)')
    fault, _ = section_slice(bm, fault_id.astype(float), SECTION)   # the fault-block boundary, from the cells
    ax.contour(fault, levels=[.5], origin='lower', extent=s.extent, colors='k', linewidths=.8, linestyles='--')
    ax.plot([], [], color='k', linewidth=.8, linestyle='--', label='fault-block boundary')   # legend entry
    ax.figure.colorbar(image, ax=ax, label=label, shrink=.8, extend=extend)
    return image


lower_samples = project.lower_samples
near = np.abs(lower_samples.y - SECTION_AT.coordinate) <= SAMPLE_WINDOW_M
vmax = CHOICES['cap_pct']
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
show_section(axes[0], bm.fields['cu'], 'Estimate (unknown-mean conditioning)', 'Cu (%)', 'max', vmin=0, vmax=vmax)
show_section(axes[1], project.truth.grade, 'Truth (synthetic only)', 'Cu (%)', 'max', vmin=0, vmax=vmax)
for ax in axes:
    ax.scatter(lower_samples.x[near], lower_samples.z[near], c=lower_samples.values[near], vmin=0, vmax=vmax,
               edgecolors='k', s=25, label=f'composites within {SAMPLE_WINDOW_M:g} m')
    ax.legend(loc='lower left', fontsize=8)
fig.suptitle(f'Cu grade on the {SECTION_AT.label}')

# %%
# The estimate in 3D. ``threshold(0.)`` keeps the estimated cells (the lower unit) and
# drops the NaN ones. A clip at y = 22 m keeps whole cells north of it (``crinkle``),
# so the cut face is the estimate section above. The composites south of the cut are
# spheres on the same colour scale. ``lighting=False`` keeps the colours true to the
# bar, so no face darkens. :ref:`Page 15 <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>`
# explains each PyVista call.

# %%
import pyvista as pv

from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

estimated = to_pyvista_grid(bm, {'cu': bm.fields['cu']}).threshold(0., scalars='cu')
front = lower_samples.y < SECTION_AT.coordinate
composites = pv.PolyData(lower_samples.xyz[front])
composites['cu'] = lower_samples.values[front]
cu_style = dict(scalars='cu', cmap='viridis', clim=(0., vmax), lighting=False, scalar_bar_args=dict(
    title='Cu (%)', vertical=True, position_x=.87, position_y=.42, height=.46, fmt='%.1f'))
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(estimated.clip(normal='y', origin=(0., SECTION_AT.coordinate, 0.), invert=False, crinkle=True),
                 show_edges=True, edge_color='#4d4d4d', **cu_style)
plotter.add_mesh(composites, **cu_style, show_scalar_bar=False, point_size=11, render_points_as_spheres=True)
plotter.add_mesh(pv.Box(bm.extent).outline(), color='#4d4d4d')
plotter.add_mesh(pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.), i_size=100.,
                          j_size=40.).extract_feature_edges(), color='k', line_width=2,
                 label='fault-block boundary')
plotter.add_legend(bcolor='w', face='rectangle', loc='upper left', size=(.25, .06)).SetPosition(.01, .85)
plotter.add_title('Cu estimate clipped at y = 22 m, with composites', font_size=11)
plotter.show_axes()
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]   # position, focal point, up
plotter.show()

# %%
# Inside the estimate: the weights of one cell
# --------------------------------------------
# The estimate of a cell is ``mean + weights @ (values - mean)``. Each weight says
# how much one composite counts for that cell. We pick a west-block cell on the
# section, west of the drill line, and draw every composite with its weight.

# %%
CHOSEN_XYZ = (34., 22., 50.)     # CP-defined for this synthetic example (a cell chosen for illustration)
engine, estimator, subset = engines[WEST], estimators[WEST], project.by_domain[WEST]
cell = int(cell_tree.query(CHOSEN_XYZ)[1])
node = int(np.searchsorted(engine['embedding'].node_indices, cell))
assert engine['embedding'].node_indices[node] == cell, 'the chosen cell is outside the west domain'
w = estimator.weights([node])[0]
by_hand = engine['mean'] + w @ (subset.values - engine['mean'])
print(f"Cell at {np.round(bm.cell_centers[cell], 1)}: by hand {by_hand:.4f} %, estimate {bm.fields['cu'][cell]:.4f} %")
print(f"Sum of weights {w.sum():.3f}; negative weights {int((w < 0).sum())} of {len(w)}; "
      f"five largest carry {np.sort(w)[-5:].sum():.0%}")

# %%
# Left: the composites projected onto the x-z plane; colour is the signed weight, size
# its magnitude. East-block composites (hollow) do not enter this estimator: weight 0.
# Many weights are slightly negative: nearer composites screen the ones behind them.
#
# Right: each weight against two distances from the cell. Against the geological
# (embedding) distance the weights decay cleanly; against the straight line they
# scatter more. The embedding counts a metre along bedding as half a metre
# (``anisotropy_ratio`` 2), so its unit is across-bedding metres.

# %%
coords = engine['embedding'].coordinates
geological = np.linalg.norm(coords[engine['nodes']] - coords[node], axis=1)
euclidean = np.linalg.norm(subset.xyz - bm.cell_centers[cell], axis=1)
east = project.by_domain[EAST]
limit = float(np.abs(w).max())
fig, (ax_map, ax_dist) = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
ax_map.scatter(east.x, east.z, s=18, facecolors='none', edgecolors='0.6',
               label='composites, east fault block (weight 0)')
points = ax_map.scatter(subset.x, subset.z, c=w, cmap='RdBu_r', vmin=-limit, vmax=limit, s=20 + 600 * np.abs(w) / limit,
                        edgecolors='k', linewidths=.4, label='composites, west fault block')
ax_map.scatter(*bm.cell_centers[cell, [0, 2]], marker='*', s=250, c='gold', edgecolors='k', label='estimated cell')
ax_map.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linewidth=.8, linestyle='--', label='fault-block boundary')
ax_map.set(title='Kriging weights of one cell (x-z projection)', xlabel='x (m)', ylabel='z (m)', xlim=(0, 100),
           ylim=(0, 100))
legend = ax_map.legend(loc='upper right', fontsize=8)
legend.legend_handles[1].set_sizes([30])        # one legend marker size; on the map the size is |weight|
fig.colorbar(points, ax=ax_map, label='weight (-)', location='bottom', shrink=.7)
ax_dist.scatter(geological, w, s=22, color=DOMAIN_COLORS[WEST], label='geological distance (across-bedding m)')
ax_dist.scatter(euclidean, w, s=22, marker='x', color='0.35', label='Euclidean distance')
ax_dist.axhline(0., color='0.5', linewidth=.8)
ax_dist.set(title='Weight against distance from the cell', xlabel='distance (m)', ylabel='weight (-)')
ax_dist.legend(fontsize=8)

# %%
# Kriging variance, kriging efficiency and slope of regression
# ------------------------------------------------------------
# The engine gives three point-support diagnostics for every cell:
#
# * **kriging variance**: the expected squared error at the cell centre;
# * **kriging efficiency** (KE): one minus that variance over the structured prior
#   variance; near 1 where data are dense. It turns negative far from data, where the
#   kriging variance (which includes the uncertainty of the local mean) exceeds it;
# * **slope of regression**: of the true grade on the estimate; near 1 means little
#   conditional bias.

# %%
diagnostics = {name: np.full(bm.n_cells, np.nan) for name in ('kriging_efficiency', 'slope_of_regression')}
for label, estimator in estimators.items():
    nodes = engines[label]['embedding'].node_indices
    result = estimator.diagnostics_for(np.arange(len(nodes)))
    for name in diagnostics:
        diagnostics[name][nodes] = result[name]
    print(f"{label}: KE 5th/50th percentile {np.nanpercentile(result['kriging_efficiency'], 5):.2f} / "
          f"{np.median(result['kriging_efficiency']):.2f}, median slope {np.median(result['slope_of_regression']):.2f}")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout='constrained')
show_section(axes[0], bm.fields['cu_kriging_variance'], 'Kriging variance', 'variance (%$^2$)', cmap='magma_r')
show_section(axes[1], diagnostics['kriging_efficiency'], 'Kriging efficiency', 'KE (-)', cmap='viridis',
             vmin=-.2, vmax=1)
show_section(axes[2], diagnostics['slope_of_regression'], 'Slope of regression', 'slope (-)', cmap='viridis',
             vmin=.2, vmax=1.1)
for ax in axes:
    ax.scatter(lower_samples.x[near], lower_samples.z[near], s=8, c='w', edgecolors='k', linewidths=.4,
               label=f'composites within {SAMPLE_WINDOW_M:g} m')
axes[0].legend(loc='lower left', fontsize=8)
fig.suptitle(f'Point-support diagnostics on the {SECTION_AT.label}')

# %%
# Read these with care:
#
# * The kriging variance depends on the data positions and the assumed covariance,
#   not on the grade. It misses the proportional effect: richer zones look no more
#   uncertain. Within each domain its correlation with the estimate is near zero
#   (below). The west block is higher only because its sill is higher.
# * KE and the slope also follow from the assumed model: another length scale or
#   nugget share changes them with the same data.

# %%
for label, key in project.domains.items():
    inside = bm.volume_fraction[key] > 0
    r = np.corrcoef(bm.fields['cu'][inside], bm.fields['cu_kriging_variance'][inside])[0, 1]
    print(f"{label}: correlation of kriging variance with the estimate {r:+.2f}")

# %%
# How much does the unknown mean matter?
# --------------------------------------
# ``unknown_mean_factor`` sets the prior variance of the local mean. A small factor
# pins the mean near the declustered mean (simple kriging); a large one lets the data
# decide (ordinary kriging). We re-condition each domain for a few factors.
#
# As the factor grows, the sum of weights moves to 1. The median slope changes
# little. Far from the data (10th percentile) it falls: the estimate leans on distant
# composites instead of the declustered mean. With a known mean the slope is
# identically 1 and carries no information, so the engine stores NaN.

# %%
FACTORS = (0.1, 0.3, 1., 3., 10., 100., 1000.)   # CP-defined for this synthetic example (factors compared)
fig, (ax_slope, ax_sum) = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
for label, engine in engines.items():
    subset, sill = project.by_domain[label], engine['sill']
    stats = []
    for factor in FACTORS:
        field = engine['simulator'].condition(engine['nodes'], subset.values, mean=engine['mean'],
                                              noise_variance=CHOICES['nugget_fraction'] * sill,
                                              unknown_mean_variance=factor * sill)
        result = field.diagnostics_for(np.arange(len(engine['embedding'].node_indices)))
        stats.append((np.median(result['slope_of_regression']), np.percentile(result['slope_of_regression'], 10),
                      np.median(result['sum_of_weights'])))
    stats = np.array(stats)
    ax_slope.plot(FACTORS, stats[:, 0], 'o-', color=DOMAIN_COLORS[label], label=f'{label}, median')
    ax_slope.plot(FACTORS, stats[:, 1], 's--', color=DOMAIN_COLORS[label], label=f'{label}, 10th percentile')
    ax_sum.plot(FACTORS, stats[:, 2], 'o-', color=DOMAIN_COLORS[label], label=label)
for ax in (ax_slope, ax_sum):
    ax.axvline(CHOICES['unknown_mean_factor'], color='0.4', linestyle=':', label='value used (CHOICES)')
    ax.set_xscale('log')
    ax.set_xlabel('unknown_mean_factor (prior mean variance / sill)')
    ax.legend(fontsize=7)
ax_slope.set(title='Slope of regression over the cells', ylabel='slope (-)')
ax_sum.set(title='Sum of kriging weights (median)', ylabel='sum of weights (-)')

# %%
# The estimate on this page is the one the statement reports. Its method, mean and
# sill per domain are estimation evidence (``T1-4.2(ii)``); the software and run
# parameters belong to ``T1-4.2(iv)``. The next page checks the estimate against the
# composites: :ref:`sphx_glr_tutorials_g_resource_estimation_f06_validation.py`.

# %%
# Choices made here
# -----------------
# * One estimator per fault block, on geological coordinates (``anisotropy_ratio`` 2).
#   :ref:`sphx_glr_tutorials_g_resource_estimation_p16_anisotropy_and_the_estimate.py`
#   compares this with a Euclidean metric and a local anisotropy map.
# * Global neighbourhood: all composites of the domain inform every cell.
# * Gaussian covariance, length scale 9 m, assumed and not fitted (see page 4).
# * Sill from the declustered variance; nugget 30 % of it.
# * Unknown mean with prior variance 10 times the sill.

# %%
# With real data
# --------------
# * The covariance would be fitted to experimental variograms and justified.
# * A large domain might need a restricted search neighbourhood for speed.
# * The CP's geological model would differ from the truth, and so would the domains.
# * There is no truth section; the next page's checks replace it.

# %%
# Exercises
# ---------
# * Add ``CHOICES['length_scale_m'] = 4.`` before the estimation cell and re-run.
#   KE falls everywhere, most away from the infill holes near the fault.
# * Move ``CHOSEN_XYZ`` next to the fault, to x = 46 m. Do the east-block composites
#   just across it get any weight?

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
