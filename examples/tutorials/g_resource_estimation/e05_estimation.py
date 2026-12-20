"""
5. Estimation on geological coordinates
=======================================

This page estimates the Cu grade of every block-model cell from the capped
composites. The estimator conditions a Gaussian field with an unknown local mean,
which is close to ordinary kriging. Distances follow the bedding and stop at the
fault. We look inside the estimate: the weights of one cell, and the diagnostics that
later inform the CP's confidence categories.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 2 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (block model, geological coordinates and
   the Gaussian-field engine), ``torch`` (the spectral engine), ``scipy``
   (nearest-cell search), ``matplotlib`` (figures), ``pyvista`` (the 3D view)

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
# The estimate needs the block model, the domains and the capped composites.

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

from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION,
    WEST, copper_project,
)

project = copper_project(upto='block_model')
block_model, geo_model = project.block_model, project.geo_model
# fault block of each cell; the two blocks meet at x = 52 m (see page 2)
fault_id = block_model.fault.reshape(-1)

# %%
# The table lists the choices this page uses; all are CP-defined, none a default.

# %%
shown = ('cap_pct', 'anisotropy_ratio', 'length_scale_m', 'nugget_fraction',
         'unknown_mean_factor', 'n_frequencies', 'embedding', 'basis_seed')
pd.Series({key: CHOICES[key] for key in shown}, dtype=object).to_frame('value')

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
#
# We write each step of the loop as a small function. The first builds the geological
# coordinates of the lower unit in one fault block.

# %%
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField,
)


def geological_embedding(fault_block):
    """Geological coordinates of the lower unit in one fault block (see page 4)."""
    metric = GeologicalMetricField.from_gempy(
        geo_model, 'lower', fault_block=fault_block,
        anisotropy_ratio=CHOICES['anisotropy_ratio'])
    settings = CHOICES['embedding']
    graph = AnisotropicGraph.from_metric(
        metric, stencil_radius=settings['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(
        graph, landmarks=settings['landmarks'], dimensions=settings['dimensions'])
    return embedding, graph, metric


# %%
# Each composite is attached to the active node of the cell that holds it. A
# nearest-cell search finds that cell.

# %%
from scipy.spatial import cKDTree

cell_tree = cKDTree(block_model.cell_centers)


def composite_nodes(label, embedding, xyz):
    """Position, among the embedded nodes, of the cell that holds each composite."""
    cells = cell_tree.query(xyz)[1]
    nodes = embedding.node_indices
    position = np.minimum(np.searchsorted(nodes, cells), len(nodes) - 1)
    if not (nodes[position] == cells).all():
        raise ValueError(f"{label}: composites fall outside the embedded unit")
    return position


# %%
# The Gaussian field of one domain takes the declustered mean and variance of its
# composites. Only the structured part of the sill goes into the covariance.

# %%
from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.gaussian_fields import (
    GaussianCovariance, GaussianFieldSimulator,
)


def domain_simulator(embedding, values, weights):
    """The Gaussian field of one domain, with its declustered mean and sill."""
    mean = declustered_mean(values, weights)
    sill = float(np.cov(values, aweights=weights))
    # the nugget is a share of the sill, not added on top
    structured = (1. - CHOICES['nugget_fraction']) * sill
    simulator = GaussianFieldSimulator(
        embedding, GaussianCovariance(CHOICES['length_scale_m'], structured),
        dtype='float64', n_frequencies=CHOICES['n_frequencies'],
        basis_seed=CHOICES['basis_seed'])
    return simulator, mean, sill


# %%
# The loop runs the three steps for each domain and conditions the field on the
# composites: the nugget is the noise variance, and ``unknown_mean_factor`` sets the
# prior variance of the local mean.

# %%
engines, estimators = {}, {}
for label, key in project.domains.items():
    subset = project.by_domain[label]
    embedding, graph, metric = geological_embedding(fault_block=key[1])
    position = composite_nodes(label, embedding, subset.xyz)
    simulator, mean, sill = domain_simulator(embedding, subset.values, subset.weights)
    estimators[label] = simulator.condition(
        position, subset.values, mean=mean,
        noise_variance=CHOICES['nugget_fraction'] * sill,
        unknown_mean_variance=CHOICES['unknown_mean_factor'] * sill)
    engines[label] = dict(simulator=simulator, embedding=embedding, graph=graph,
                          metric=metric, nodes=position, mean=mean, sill=sill,
                          cell_tree=cell_tree)

# %%
# One row per domain: its data, its cells, the mean and sill it was given, and the
# method the engine reports.

# %%
pd.DataFrame.from_dict({
    label: {'composites': len(engine['nodes']),
            'cells': len(engine['embedding'].node_indices),
            'declustered mean (% Cu)': engine['mean'],
            'sill (%^2)': engine['sill'],
            'method': estimators[label].estimation_method}
    for label, engine in engines.items()
}, orient='index').round(3)

# %%
# The posterior mean of each domain is the estimate, and its posterior variance the
# kriging variance. Both go from the embedded nodes onto the block-model cells.

# %%
from gempy_plugins.property_estimation.block_model import scatter_active_nodes

n_cells = block_model.n_cells
posterior = {name: np.full(n_cells, np.nan) for name in ('mean', 'variance')}
for label, estimator in estimators.items():
    moments = estimator.moments()
    node_indices = engines[label]['embedding'].node_indices
    for name, array in (('mean', moments.mean), ('variance', moments.variance)):
        cell_values = scatter_active_nodes(array.numpy(), node_indices, n_cells)
        posterior[name] = np.where(np.isfinite(posterior[name]), posterior[name],
                                   cell_values)
block_model.add_field('cu', posterior['mean'], unit='%')
block_model.add_field('cu_kriging_variance', posterior['variance'], unit='%^2')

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
#
# A small helper draws one block-model field on the section, with the fault-block
# boundary taken from the cells.

# %%
from gempy_plugins.resource_reporting.plotting import section_slice

SECTION_AT = section_slice(block_model, block_model.cell_centers[:, 0], SECTION)[1]


def show_section(ax, values, title, label, extend='neither', **kwargs):
    """One field on the section, its colour bar and the fault-block boundary."""
    array, s = section_slice(block_model, values, SECTION)
    image = ax.imshow(np.ma.masked_invalid(array), origin='lower', extent=s.extent,
                      **kwargs)
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)')
    fault, _ = section_slice(block_model, fault_id.astype(float), SECTION)
    ax.contour(fault, levels=[.5], origin='lower', extent=s.extent, colors='k',
               linewidths=.8, linestyles='--')
    ax.plot([], [], color='k', linewidth=.8, linestyle='--',
            label='fault-block boundary')  # legend entry
    ax.figure.colorbar(image, ax=ax, label=label, shrink=.8, extend=extend)
    return image


# %%
# The composites within a few metres of the section are drawn on both panels, on the
# same colour scale.

# %%
lower_samples = project.lower_samples
near = np.abs(lower_samples.y - SECTION_AT.coordinate) <= SAMPLE_WINDOW_M
vmax = CHOICES['cap_pct']
fig, axes = plt.subplots(1, 2)
show_section(axes[0], block_model.fields['cu'], 'Estimate (unknown-mean conditioning)',
             'Cu (%)', 'max', vmin=0, vmax=vmax)
show_section(axes[1], project.truth.grade, 'Truth (synthetic only)', 'Cu (%)', 'max',
             vmin=0, vmax=vmax)
for ax in axes:
    ax.scatter(lower_samples.x[near], lower_samples.z[near],
               c=lower_samples.values[near], vmin=0, vmax=vmax, edgecolors='k', s=25,
               label=f'composites within {SAMPLE_WINDOW_M:g} m')
fig.suptitle(f'Cu grade on the {SECTION_AT.label}')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.6)  # two sections side by side, each with a colour bar
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
# sphinx_gallery_end_ignore

# %%
# The estimate in 3D. ``threshold(0.)`` keeps the estimated cells (the lower unit) and
# drops the NaN ones. A clip at y = 22 m keeps whole cells north of it (``crinkle``),
# so the cut face is the estimate section above. The composites south of the cut are
# spheres on the same colour scale.

# %%
import pyvista as pv

from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

grid = to_pyvista_grid(block_model, {'cu': block_model.fields['cu']})
estimated = grid.threshold(0., scalars='cu')
clipped = estimated.clip(normal='y', origin=(0., SECTION_AT.coordinate, 0.),
                         invert=False, crinkle=True)
front = lower_samples.y < SECTION_AT.coordinate
composites = pv.PolyData(lower_samples.xyz[front])
composites['cu'] = lower_samples.values[front]
boundary = pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.),
                    i_size=100., j_size=40.).extract_feature_edges()

# %%
# ``lighting=False`` keeps the colours true to the bar, so no face darkens.
# :ref:`Page 15 <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>`
# explains each PyVista call.

# %%

# sphinx_gallery_start_ignore
CU_BAR = dict(title='Cu (%)', vertical=True, position_x=.87, position_y=.42, height=.46,
              fmt='%.1f')
# sphinx_gallery_end_ignore
cu_style = dict(scalars='cu', cmap='viridis', clim=(0., vmax), lighting=False)
plotter = pv.Plotter()
plotter.add_mesh(clipped, show_edges=True, edge_color='#4d4d4d',
                 scalar_bar_args=CU_BAR, **cu_style)
plotter.add_mesh(composites, show_scalar_bar=False, point_size=11,
                 render_points_as_spheres=True, **cu_style)
plotter.add_mesh(pv.Box(block_model.extent).outline(), color='#4d4d4d')
plotter.add_mesh(boundary, color='k', line_width=2, label='fault-block boundary')
plotter.add_title('Cu estimate clipped at y = 22 m, with composites', font_size=11)
# sphinx_gallery_start_ignore
legend = plotter.add_legend(bcolor='w', face='rectangle', loc='upper left',
                            size=(.25, .06))
legend.SetPosition(.01, .85)
plotter.show_axes()
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Inside the estimate: the weights of one cell
# --------------------------------------------
# The estimate of a cell is ``mean + weights @ (values - mean)``. Each weight says
# how much one composite counts for that cell. We pick a west-block cell on the
# section, west of the drill line, and draw every composite with its weight.

# %%
# CP-defined for this synthetic example (a cell chosen for illustration)
CHOSEN_XYZ = (34., 22., 50.)
engine, estimator, subset = engines[WEST], estimators[WEST], project.by_domain[WEST]
cell = int(cell_tree.query(CHOSEN_XYZ)[1])
node = int(np.searchsorted(engine['embedding'].node_indices, cell))
assert engine['embedding'].node_indices[node] == cell, \
    'the chosen cell is outside the west domain'
weights = estimator.weights([node])[0]
by_hand = engine['mean'] + weights @ (subset.values - engine['mean'])

# %%
# The estimate by hand matches the block model, and a few composites carry most of
# the weight:

# %%
pd.Series({
    'cell centre (m)': str(tuple(np.round(block_model.cell_centers[cell], 1))),
    'estimate by hand (% Cu)': f"{by_hand:.4f}",
    'estimate in the block model (% Cu)': f"{block_model.fields['cu'][cell]:.4f}",
    'sum of weights': f"{weights.sum():.3f}",
    'negative weights': f"{int((weights < 0).sum())} of {len(weights)}",
    'share of the five largest weights': f"{np.sort(weights)[-5:].sum():.0%}",
}).to_frame('value')

# %%
# The first figure projects the composites onto the x-z plane; colour is the signed
# weight, size its magnitude. East-block composites (hollow) do not enter this
# estimator: weight 0. Many weights are slightly negative: nearer composites screen
# the ones behind them.

# %%
east = project.by_domain[EAST]
limit = float(np.abs(weights).max())
fig, ax = plt.subplots()
ax.scatter(east.x, east.z, s=18, facecolors='none', edgecolors='0.6',
           label='composites, east fault block (weight 0)')
points = ax.scatter(subset.x, subset.z, c=weights, cmap='RdBu_r', vmin=-limit,
                    vmax=limit, s=20 + 600 * np.abs(weights) / limit, edgecolors='k',
                    linewidths=.4, label='composites, west fault block')
ax.scatter(*block_model.cell_centers[cell, [0, 2]], marker='*', s=250, c='gold',
           edgecolors='k', label='estimated cell')
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linewidth=.8, linestyle='--',
           label='fault-block boundary')
ax.set(title='Kriging weights of one cell (x-z projection)', xlabel='x (m)',
       ylabel='z (m)')
fig.colorbar(points, ax=ax, label='weight (-)', location='bottom', shrink=.7)
# sphinx_gallery_start_ignore
ax.set(xlim=(0, 100), ylim=(0, 100))
legend = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.))
legend.legend_handles[1].set_sizes([30])  # on the map, marker size is |weight|
# sphinx_gallery_end_ignore

# %%
# The second figure draws each weight against two distances from the cell. Against
# the geological (embedding) distance the weights decay cleanly; against the straight
# line they scatter more. The embedding counts a metre along bedding as half a metre
# (``anisotropy_ratio`` 2), so its unit is across-bedding metres.

# %%
coords = engine['embedding'].coordinates
geological = np.linalg.norm(coords[engine['nodes']] - coords[node], axis=1)
euclidean = np.linalg.norm(subset.xyz - block_model.cell_centers[cell], axis=1)
fig, ax = plt.subplots()
ax.scatter(geological, weights, s=22, color=DOMAIN_COLORS[WEST],
           label='geological distance (across-bedding m)')
ax.scatter(euclidean, weights, s=22, marker='x', color='0.35',
           label='Euclidean distance')
ax.axhline(0., color='0.5', linewidth=.8)
ax.set(title='Weight against distance from the cell', xlabel='distance (m)',
       ylabel='weight (-)')
ax.legend()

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
#
# We collect KE and the slope on the cells of each domain; the table summarises them.

# %%
diagnostics = {name: np.full(block_model.n_cells, np.nan)
               for name in ('kriging_efficiency', 'slope_of_regression')}
spread = {}
for label, estimator in estimators.items():
    nodes = engines[label]['embedding'].node_indices
    result = estimator.diagnostics_for(np.arange(len(nodes)))
    for name in diagnostics:
        diagnostics[name][nodes] = result[name]
    efficiency = result['kriging_efficiency']
    spread[label] = {'KE, 5th percentile': np.nanpercentile(efficiency, 5),
                     'KE, 50th percentile': np.median(efficiency),
                     'slope, median': np.median(result['slope_of_regression'])}
pd.DataFrame.from_dict(spread, orient='index').round(2)

# %%
# The three diagnostics on the section:

# %%
fig, axes = plt.subplots(1, 3)
show_section(axes[0], block_model.fields['cu_kriging_variance'], 'Kriging variance',
             'variance (%$^2$)', cmap='magma_r')
show_section(axes[1], diagnostics['kriging_efficiency'], 'Kriging efficiency',
             'KE (-)', cmap='viridis', vmin=-.2, vmax=1)
show_section(axes[2], diagnostics['slope_of_regression'], 'Slope of regression',
             'slope (-)', cmap='viridis', vmin=.2, vmax=1.1)
for ax in axes:
    ax.scatter(lower_samples.x[near], lower_samples.z[near], s=8, c='w',
               edgecolors='k', linewidths=.4,
               label=f'composites within {SAMPLE_WINDOW_M:g} m')
fig.suptitle(f'Point-support diagnostics on the {SECTION_AT.label}')
# sphinx_gallery_start_ignore
fig.set_size_inches(14, 4.6)  # three sections side by side, each with a colour bar
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
# sphinx_gallery_end_ignore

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
correlation = {}
for label, key in project.domains.items():
    inside = block_model.volume_fraction[key] > 0
    correlation[label] = np.corrcoef(block_model.fields['cu'][inside],
                                     block_model.fields['cu_kriging_variance'][inside])
pd.Series({label: r[0, 1] for label, r in correlation.items()},
          name='correlation of kriging variance with the estimate').round(2).to_frame()

# %%
# How much does the unknown mean matter?
# --------------------------------------
# ``unknown_mean_factor`` sets the prior variance of the local mean. A small factor
# pins the mean near the declustered mean (simple kriging); a large one lets the data
# decide (ordinary kriging). We re-condition each domain for a few factors.

# %%
# CP-defined for this synthetic example (factors compared)
FACTORS = (0.1, 0.3, 1., 3., 10., 100., 1000.)
rows = []
for label, engine in engines.items():
    subset, sill = project.by_domain[label], engine['sill']
    for factor in FACTORS:
        field = engine['simulator'].condition(
            engine['nodes'], subset.values, mean=engine['mean'],
            noise_variance=CHOICES['nugget_fraction'] * sill,
            unknown_mean_variance=factor * sill)
        result = field.diagnostics_for(np.arange(len(engine['embedding'].node_indices)))
        slope = result['slope_of_regression']
        rows.append({'domain': label, 'factor': factor, 'median': np.median(slope),
                     '10th percentile': np.percentile(slope, 10),
                     'sum of weights': np.median(result['sum_of_weights'])})
sweep = pd.DataFrame(rows).set_index('factor')

# %%
# As the factor grows, the sum of weights moves to 1. The median slope changes
# little. Far from the data (10th percentile) it falls: the estimate leans on distant
# composites instead of the declustered mean. With a known mean the slope is
# identically 1 and carries no information, so the engine stores NaN.

# %%
fig, (ax_slope, ax_sum) = plt.subplots(1, 2)
for label, stats in sweep.groupby('domain', sort=False):
    color = DOMAIN_COLORS[label]
    ax_slope.plot(stats['median'], 'o-', color=color, label=f'{label}, median')
    ax_slope.plot(stats['10th percentile'], 's--', color=color,
                  label=f'{label}, 10th percentile')
    ax_sum.plot(stats['sum of weights'], 'o-', color=color, label=label)
for ax in (ax_slope, ax_sum):
    ax.axvline(CHOICES['unknown_mean_factor'], color='0.4', linestyle=':',
               label='value used (CHOICES)')
    ax.set(xscale='log', xlabel='unknown_mean_factor (prior mean variance / sill)')
ax_slope.set(title='Slope of regression over the cells', ylabel='slope (-)')
ax_sum.set(title='Sum of kriging weights (median)', ylabel='sum of weights (-)')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 5.)  # two panels side by side, one legend below them
# the left panel's entries also name the right panel's lines (solid: median)
fig.legend(*ax_slope.get_legend_handles_labels(), loc='outside lower center', ncols=3)
# sphinx_gallery_end_ignore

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
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'numpy', 'scipy', 'torch',
            'pandas', 'matplotlib', 'pyvista')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 2
