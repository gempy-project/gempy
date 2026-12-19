"""
4. Spatial continuity on geological coordinates
===============================================

An estimate spreads each composite's grade over its neighbours; the variogram says how
far. This page builds the geological coordinates the engine measures distance in, then
draws experimental variograms per domain, a downhole variogram for the nugget and the
model the series assumes. The deposit is synthetic, so the true variogram is drawn too.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (geological coordinates, the normal-score
                       transform and the shared synthetic project), ``torch`` (the
                       spectral field behind the synthetic truth), ``scipy`` (graph
                       shortest paths and neighbour searches), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='block_model')`` rebuilds the drillhole tables and samples
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the domains
   and the block model
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`), and
   the capped composites with their declustering weights per domain
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`).
"""

# %%
# Rebuild the project up to the block model
# -----------------------------------------
# We print the choices this page uses. Three of them, ``length_scale_m``,
# ``anisotropy_ratio`` and ``nugget_fraction``, are **assumed** for this synthetic
# example, not fitted.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.block_model import scatter_active_nodes
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
from gempy_plugins.property_estimation.transforms import NormalScoreTransform
from gempy_plugins.resource_reporting.evaluation.synthetic_truth import PRACTICAL_RANGE_FACTOR
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, SECTION, WEST, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice

p = copper_project(upto='block_model')
bm, c = p.block_model, CHOICES
COLORS = DOMAIN_COLORS   # the series domain colours
for name in ('length_scale_m', 'anisotropy_ratio', 'nugget_fraction', 'embedding', 'hole_azimuth', 'hole_dip'):
    print(f"{name:<18} {c[name]}")
print(p, {label: len(subset) for label, subset in p.by_domain.items()}, 'composites per domain')

# %%
# Geological coordinates
# ----------------------
# The engine does not measure distance in a straight line. ``GeologicalMetricField``
# reads the bedding orientation from the gradient of the GemPy scalar field, one
# fault block of the ``lower`` unit at a time. ``AnisotropicGraph`` joins neighbouring
# cells inside the domain, with a cost that counts a metre across bedding as 1 and a
# metre along bedding as ``1 / anisotropy_ratio``. ``GeologicalEmbedding`` places the
# cells in a 3-D space whose straight distances approximate those path costs. Each
# composite is attached to the node of the cell that holds it.

# %%
cell_tree = cKDTree(bm.cell_centers)
geo = {}
for label, key in p.domains.items():
    subset = p.by_domain[label]
    metric = GeologicalMetricField.from_gempy(p.geo_model, 'lower', fault_block=key[1],
                                              anisotropy_ratio=c['anisotropy_ratio'])
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=c['embedding']['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(graph, landmarks=c['embedding']['landmarks'],
                                               dimensions=c['embedding']['dimensions'])
    cells = cell_tree.query(subset.xyz)[1]
    position = np.minimum(np.searchsorted(embedding.node_indices, cells), len(embedding.node_indices) - 1)
    if not (embedding.node_indices[position] == cells).all():
        raise ValueError(f"{label}: composites fall outside the embedded unit")
    geo[label] = dict(metric=metric, graph=graph, embedding=embedding, nodes=position)
    print(f"{label:<24} {len(embedding.node_indices)} cells, {len(np.unique(position))} hold composites; "
          f"embedding keeps {embedding.diagnostics[0]['retained_positive_fraction']:.0%} of the distance spectrum")

# %%
# Distance from one composite
# ---------------------------
# The two maps show the distance from one west-block composite to every cell of the
# ``lower`` unit. They are drawn on the series section, y = 22 m; the composite lies at
# y = 23 m. The dashed line is the fault-block boundary (see page 2). The Euclidean
# distance grows in circles and runs straight through the fault. The geological
# distance grows slower along the dipping beds and is undefined east of the fault
# (grey): a composite there can never inform the west block. Units differ: geological
# distances are metres across bedding, and a metre along bedding counts as half.

# %%
west = p.by_domain[WEST]
source = int(np.argmin(np.linalg.norm(west.xyz - [47., 23., 65.], axis=1)))   # figure choice: near the fault
emb = geo[WEST]['embedding']
geological = np.linalg.norm(emb.coordinates - emb.coordinates[geo[WEST]['nodes'][source]], axis=1)
lower_cells = bm.domain_volume_fraction(p.lower_group) > 0
maps = {'Euclidean distance (m)': np.where(lower_cells, np.linalg.norm(bm.cell_centers - west.xyz[source], axis=1),
                                           np.nan),
        'Geological distance (m across bedding)': scatter_active_nodes(geological, emb.node_indices, bm.n_cells)}
practical = c['length_scale_m'] * PRACTICAL_RANGE_FACTOR   # practical range across bedding, explained below
ranges = {'Euclidean distance (m)': [practical, practical * c['anisotropy_ratio']],
          'Geological distance (m across bedding)': [practical]}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
for ax, (name, values) in zip(axes, maps.items()):
    unit, s = section_slice(bm, np.where(lower_cells, 1., np.nan), SECTION)
    ax.imshow(unit, origin='lower', extent=s.extent, cmap=matplotlib.colors.ListedColormap(['#d9d9d9']))
    array, s = section_slice(bm, values, SECTION)
    image = ax.imshow(array, origin='lower', extent=s.extent, cmap='magma_r', vmin=0, vmax=60)
    lines = ax.contour(array, levels=ranges[name], origin='lower', extent=s.extent, colors='w', linewidths=1.5)
    ax.clabel(lines, fmt='%.0f', fontsize=8)
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1, label='fault-block boundary')
    ax.plot(west.x[source], west.z[source], 'c*', ms=14, mec='k', label='source composite')
    ax.set(xlabel='x (m)', ylabel='z (m)', title=name, ylim=(20, 90))
    ax.legend(loc='lower left', fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.8, label=name)
_ = fig.suptitle(f'Distance from one composite, {s.label}; white lines: practical ranges of the model (m)')

# %%
# The model and its practical range
# ---------------------------------
# The engine's covariance is Gaussian in geological coordinates,
# ``C(h) = sill * exp(-h^2 / (2 l^2))`` with ``l = length_scale_m``. A Gaussian never
# reaches zero, so the *practical range* is where the correlation falls to 0.05:
# ``l * sqrt(2 ln 20)``, about ``2.45 l`` (an industry convention, used for illustration
# only). In normal scores (variance 1) the nugget is a share of the total variance, and
# the variogram of the model is ``nugget + (1 - nugget) * (1 - exp(-h^2 / (2 l^2)))``.

# %%
print(f"length scale {c['length_scale_m']:g} m -> practical range {practical:.1f} m across bedding, "
      f"{practical * c['anisotropy_ratio']:.1f} m along bedding")


def model_gamma(h):
    """Variogram of the assumed model for normal scores (total variance 1)."""
    return c['nugget_fraction'] + (1 - c['nugget_fraction']) * (1 - np.exp(-0.5 * (h / c['length_scale_m']) ** 2))


def experimental(distance, scores, edges):
    """Semivariance, mean lag and pair count per lag bin, over all pairs i < j."""
    i, j = np.triu_indices(len(scores), k=1)
    lag, half_sq = distance[i, j], 0.5 * (scores[i] - scores[j]) ** 2
    which = np.digitize(lag, edges) - 1
    keep = (which >= 0) & (which < len(edges) - 1)
    count = np.bincount(which[keep], minlength=len(edges) - 1)
    with np.errstate(invalid='ignore'):
        gamma = np.bincount(which[keep], half_sq[keep], len(edges) - 1) / count
        mean_lag = np.bincount(which[keep], lag[keep], len(edges) - 1) / count
    return mean_lag, gamma, count

# %%
# Experimental variograms per domain
# ----------------------------------
# Grades are skewed, so the variograms use normal scores: the declustered transform of
# each domain, as used later for simulation. Their variance is 1 under the declustering
# weights and a little lower without them (dotted line: 1). Left: lags in the engine's
# geological distance; right: Euclidean distance; numbers are pair counts. Each domain
# is computed on its own: pooled Euclidean lags would pair composites across the fault,
# whose mean grades differ by a factor of more than two. About 50 composites per
# domain give noisy variograms: they can question the assumed parameters but cannot
# confirm them. In a real study the CP fits them.
#
# In the west, the points at 8-14 m sit above the sill, near 1.0-1.2. Each holds about
# 200 pairs, but all from ten holes, so the pairs are not independent. The exhaustive
# true variogram further down shows no such rise.

# %%
GEO_EDGES = np.arange(0., 33., 3.)    # CP-defined for this synthetic example (lag bins, m across bedding)
EUC_EDGES = np.arange(0., 66., 6.)    # CP-defined for this synthetic example (lag bins, m)
MIN_PAIRS = 25                         # CP-defined for this synthetic example (fewer pairs: hollow, unreliable)
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex='col', sharey=True, layout='constrained')
h = np.linspace(0.01, GEO_EDGES[-1], 200)
scores_of = {}
for row, (label, subset) in enumerate(p.by_domain.items()):
    transform = NormalScoreTransform.fit(subset.values, subset.weights)
    scores = scores_of[label] = transform.forward(subset.values)
    coords = geo[label]['embedding'].coordinates[geo[label]['nodes']]
    for ax, distance, edges in ((axes[row, 0], np.linalg.norm(coords[:, None] - coords[None], axis=-1), GEO_EDGES),
                                (axes[row, 1], np.linalg.norm(subset.xyz[:, None] - subset.xyz[None], axis=-1),
                                 EUC_EDGES)):
        lag, gamma, count = experimental(distance, scores, edges)
        ax.plot(lag[count >= MIN_PAIRS], gamma[count >= MIN_PAIRS], 'o', color=COLORS[label], label='composites')
        ax.plot(lag[count < MIN_PAIRS], gamma[count < MIN_PAIRS], 'o', color=COLORS[label], mfc='w',
                label=f'under {MIN_PAIRS} pairs')
        for x, y, n in zip(lag, gamma, count):
            ax.annotate(f'{n}', (x, y), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7)
        ax.axhline(1., color='0.5', lw=0.8, ls=':')
    axes[row, 0].plot(h, model_gamma(h), 'k-', label='assumed model')
    axes[row, 0].axvline(practical, color='k', ls='--', lw=0.8, label=f'practical range {practical:.0f}')
    axes[row, 1].axvspan(practical, practical * c['anisotropy_ratio'], color='0.85',
                         label='model practical range,\nacross to along bedding')
    axes[row, 0].set(ylabel=f'{label}\nsemivariance of normal scores (-)')
    for ax in axes[row]:
        ax.legend(fontsize=7, loc='lower right')
axes[1, 0].set_xlabel('Lag, geological distance (m across bedding)')
axes[1, 1].set_xlabel('Lag, Euclidean distance (m)')
axes[0, 0].set_title('Geological distance (the engine)')
axes[0, 1].set_title('Euclidean distance')
axes[0, 0].set_ylim(0, 1.6)
_ = fig.suptitle('Experimental variograms of the composites, per domain (labels: pair counts)')

# %%
# The downhole variogram and the nugget
# -------------------------------------
# The shortest lags in a deposit are down the holes. The 2.5 m assays of the
# ``lower`` unit, paired only within a hole and a domain, show how the variogram
# behaves near zero; its intercept estimates the nugget. Their normal scores use
# equal weights. The lag is the distance along the hole; the model curve is converted
# with the geological length of one metre of hole, from the bedding orientation at the
# assays. The assays are 2.5 m long, but ``nugget_fraction`` applies to the 5 m
# composites. Averaging two assays roughly halves the noise part of the variance.

# %%
raw = p.geo_model.solutions.raw_arrays
assays = p.samples.to_conditioning_data('cu')
assays.assign_domains(p.geo_model, raw.lith_block, raw.fault_block)
depth = 0.5 * (p.samples.from_ + p.samples.to)[np.isfinite(p.samples.variables['cu'])]
DOWNHOLE_EDGES = np.arange(1.25, 22., 2.5)   # CP-defined for this synthetic example (centred on 2.5 m steps)
direction = np.array([np.cos(np.radians(c['hole_dip'])) * np.sin(np.radians(c['hole_azimuth'])),
                      np.cos(np.radians(c['hole_dip'])) * np.cos(np.radians(c['hole_azimuth'])),
                      np.sin(np.radians(c['hole_dip']))])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout='constrained')
for ax, (label, key) in zip(axes, p.domains.items()):
    inside = (assays.lith_id == key[0]) & (assays.fault_id == key[1])
    scores = NormalScoreTransform.fit(assays.values[inside]).forward(assays.values[inside])
    same_hole = assays.hole_id[inside][:, None] == assays.hole_id[inside][None]
    distance = np.where(same_hole, np.abs(depth[inside][:, None] - depth[inside][None]), np.inf)
    lag, gamma, count = experimental(distance, scores, DOWNHOLE_EDGES)
    normals = geo[label]['metric'].normals[cell_tree.query(assays.xyz[inside])[1]]
    cosine = np.abs(normals @ direction)   # share of each metre of hole that crosses the beds
    per_metre = np.mean(np.sqrt(cosine ** 2 + (1 - cosine ** 2) / c['anisotropy_ratio'] ** 2))
    n_holes = len(np.unique(assays.hole_id[inside]))
    ax.plot(lag, gamma, 'o-', color=COLORS[label], label=f'{inside.sum()} assays, {n_holes} holes')
    for x, y, n in zip(lag, gamma, count):
        ax.annotate(f'{n}', (x, y), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7)
    hh = np.linspace(0.01, DOWNHOLE_EDGES[-1], 100)
    ax.plot(hh, model_gamma(hh * per_metre), 'k-', label=f'assumed model ({per_metre:.2f} geological m per m)')
    ax.axhline(c['nugget_fraction'], color='k', ls='--', lw=0.8, label=f"assumed nugget {c['nugget_fraction']:g}")
    ax.set(xlabel='Lag along the hole (m)', title=label, xlim=(0, DOWNHOLE_EDGES[-1]))
    ax.legend(fontsize=7, loc='lower right')
axes[0].set(ylabel='Semivariance of normal scores (-)', ylim=(0, 1.4))
_ = fig.suptitle('Downhole variograms of the 2.5 m assays (labels: pair counts)')

# %%
# A check only a synthetic deposit allows
# ---------------------------------------
# The true grade is known in every cell, so the variogram can be computed from all
# cells of each domain, with the same geological distance. This is only possible
# because the deposit is synthetic. The truth's normal score is exact by construction,
# ``(ln grade - log_mean) / log_std``. The truth was generated with no nugget and a
# Gaussian covariance on axis-scaled Euclidean distances. Its practical ranges, 45 m
# horizontally and 22.5 m vertically, are close to the assumed 44 m along and 22 m
# across the gently dipping beds. The example set them there; the data did not show it.

# %%
truth_spec = c['truth']   # the synthetic world, unknown to the CP
print({k: p.truth.covariance[k] for k in ('model', 'practical_range', 'axes', 'nugget')}, truth_spec)
TRUTH_EDGES = np.arange(0., 31.5, 1.5)   # CP-defined for this synthetic example (lag bins, m across bedding)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout='constrained')
for ax, (label, subset) in zip(axes, p.by_domain.items()):
    emb = geo[label]['embedding']
    z = (np.log(p.truth.grade[emb.node_indices]) - truth_spec['log_mean']) / truth_spec['log_std']
    distance = np.linalg.norm(emb.coordinates[:, None] - emb.coordinates[None], axis=-1)
    lag, gamma, count = experimental(distance, z, TRUTH_EDGES)
    ax.plot(lag, gamma, '-', color=COLORS[label], lw=2.5, label=f'truth, all {len(z)} cells')
    coords = emb.coordinates[geo[label]['nodes']]
    lag, gamma, _ = experimental(np.linalg.norm(coords[:, None] - coords[None], axis=-1), scores_of[label], GEO_EDGES)
    ax.plot(lag, gamma, 'o', color=COLORS[label], mfc='w', label=f'composites ({len(subset)})')
    ax.plot(h, model_gamma(h), 'k-', label='assumed model')
    ax.plot(h, 1 - np.exp(-0.5 * (h / c['length_scale_m']) ** 2), 'k:', label='its shape without the nugget')
    ax.set(xlabel='Lag, geological distance (m across bedding)', title=label)
    ax.legend(fontsize=8, loc='lower right')
axes[0].set(ylabel='Semivariance of normal scores (-)', ylim=(0, 1.6))
_ = fig.suptitle('Exhaustive true variogram (synthetic deposit only) beside the composites and the model')

# %%
# Reading the four figures together
# ---------------------------------
# * The geological distance follows the beds and stops at the fault; the engine
#   never pairs data across it. :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py`
#   shows how this metric is built from the scalar-field gradients.
# * The experimental points scatter widely: a few dozen to a few hundred pairs per
#   lag, all from eight to ten holes. They neither confirm nor reject the range.
# * The shortest downhole lag sits close to or below the assumed nugget of 0.3. The
#   synthetic assays carry 15 % noise, and a 5 m composite keeps about half of that
#   noise variance. So the assumed nugget is generous: it smooths the estimate and
#   widens its stated variance.
# * Down the holes the points rise faster than the model, as if the range across
#   bedding were shorter. The west-block truth rises slower than the model: from ten
#   holes the downhole variogram pointed the wrong way.
# * Synthetic deposit only: the truth starts at zero (no nugget). In the east it levels
#   off near 1 at the model's range; in the west it stays below 1, because one fault
#   block of a long-range field does not show the full variance.

# %%
# Choices made here
# -----------------
# * Gaussian covariance in geological coordinates with ``length_scale_m`` 9 m,
#   ``anisotropy_ratio`` 2 and ``nugget_fraction`` 0.3, assumed, not fitted.
# * Geological coordinates per fault block, with the ``embedding`` settings.
# * Variograms of normal scores per domain; lag bins and pair minimum are display only.

# %%
# With real data
# --------------
# * The CP fits the model to experimental variograms in several directions, usually
#   along and across bedding, and records the fit (``T1-4.2(ii)``).
# * Grades rarely behave like a Gaussian model near the origin; check the short lags.
# * The downhole variogram of the raw assays sets the nugget; QA/QC duplicates
#   bound its sampling part. Sparse domains may borrow a variogram from an analogue.

# %%
# Exercises
# ---------
# * Set ``anisotropy_ratio`` to 1 and rebuild the embedding. How do the distance map
#   and the geological variogram change?
# * Halve the lag bins (``GEO_EDGES``). How many lags keep ``MIN_PAIRS`` pairs?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "matplotlib"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
