"""
4. Spatial continuity on geological coordinates
===============================================

An estimate spreads each composite's grade over its neighbours; the variogram says how
far. This page builds the geological coordinates the engine measures distance in, then
draws experimental variograms per domain, a downhole variogram for the nugget and the
model the series assumes. The deposit is synthetic, so the true variogram is drawn too.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 1 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (geological coordinates, the normal-score
   transform and the shared synthetic project), ``torch`` (the spectral field behind
   the synthetic truth), ``scipy`` (graph shortest paths and neighbour searches),
   ``matplotlib`` (figures), ``pandas`` (the tables)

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
# The table lists the choices this page uses. Three of them, ``length_scale_m``,
# ``anisotropy_ratio`` and ``nugget_fraction``, are **assumed** for this synthetic
# example, not fitted. First the libraries:

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, SECTION, WEST, copper_project,
)
# sphinx_gallery_start_ignore
# Plumbing for the figures below; it runs but is not shown on the page.
GREY = matplotlib.colors.ListedColormap(['#d9d9d9'])  # the lower unit under a map


def label_counts(ax, lag, gamma, count):
    """Write the pair count above each experimental point."""
    for x, y, n in zip(lag, gamma, count):
        ax.annotate(f'{n}', (x, y), textcoords='offset points', xytext=(0, 6),
                    ha='center', fontsize=7)
# sphinx_gallery_end_ignore

# %%
# We rebuild the project and list the choices:

# %%
project = copper_project(upto='block_model')
block_model = project.block_model
shown = ('length_scale_m', 'anisotropy_ratio', 'nugget_fraction', 'embedding',
         'hole_azimuth', 'hole_dip')
pd.Series({name: CHOICES[name] for name in shown}, dtype=object).to_frame('value')

# %%
# The project has run the stages up to the block model. Each domain holds its own
# capped composites:

# %%
print(project)
composites = {label: len(subset) for label, subset in project.by_domain.items()}
pd.Series(composites, name='composites').to_frame()

# %%
# Geological coordinates
# ----------------------
# The engine does not measure distance in a straight line. ``GeologicalMetricField``
# reads the bedding orientation from the gradient of the GemPy scalar field, one
# fault block of the ``lower`` unit at a time. ``AnisotropicGraph`` joins neighbouring
# cells inside the domain, with a cost that counts a metre across bedding as 1 and a
# metre along bedding as ``1 / anisotropy_ratio``. ``GeologicalEmbedding`` places the
# cells in a 3-D space whose straight distances approximate those path costs.

# %%
geo = {}
for label, (unit_id, fault_block) in project.domains.items():
    metric = GeologicalMetricField.from_gempy(
        project.geo_model, 'lower', fault_block=fault_block,
        anisotropy_ratio=CHOICES['anisotropy_ratio'],
    )
    graph = AnisotropicGraph.from_metric(
        metric, stencil_radius=CHOICES['embedding']['stencil_radius'],
    )
    embedding = GeologicalEmbedding.from_graph(
        graph, landmarks=CHOICES['embedding']['landmarks'],
        dimensions=CHOICES['embedding']['dimensions'],
    )
    geo[label] = dict(metric=metric, graph=graph, embedding=embedding)

# %%
# Each composite is attached to the node of the cell that holds it. A composite
# outside the embedded unit stops the page with an error.

# %%
cell_tree = cKDTree(block_model.cell_centers)
for label, subset in project.by_domain.items():
    node_cells = geo[label]['embedding'].node_indices   # the cell of each node
    cells = cell_tree.query(subset.xyz)[1]
    nodes = np.minimum(np.searchsorted(node_cells, cells), len(node_cells) - 1)
    if not (node_cells[nodes] == cells).all():
        raise ValueError(f"{label}: composites fall outside the embedded unit")
    geo[label]['nodes'] = nodes

# %%
# Per domain: the cells of the embedding, how many hold composites, and how much of
# the distance spectrum the embedding keeps.

# %%
pd.DataFrame({
    label: {
        'cells': len(g['embedding'].node_indices),
        'cells holding composites': len(np.unique(g['nodes'])),
        'distance spectrum kept (%)':
            100 * g['embedding'].diagnostics[0]['retained_positive_fraction'],
    }
    for label, g in geo.items()
}).T.round().astype(int)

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
from gempy_plugins.property_estimation.block_model import scatter_active_nodes

west = project.by_domain[WEST]
near_fault = [47., 23., 65.]   # figure choice: a composite near the fault
source = int(np.argmin(np.linalg.norm(west.xyz - near_fault, axis=1)))
embedding = geo[WEST]['embedding']
source_coords = embedding.coordinates[geo[WEST]['nodes'][source]]
geological = np.linalg.norm(embedding.coordinates - source_coords, axis=1)
lower_cells = block_model.domain_volume_fraction(project.lower_group) > 0
euclidean = np.linalg.norm(block_model.cell_centers - west.xyz[source], axis=1)
maps = {
    'Euclidean distance (m)': np.where(lower_cells, euclidean, np.nan),
    'Geological distance (m across bedding)': scatter_active_nodes(
        geological, embedding.node_indices, block_model.n_cells),
}

# %%
# The white lines on the maps are the practical ranges of the model, explained in the
# next section. Both maps and the unit behind them are cut on the series section:

# %%
from gempy_plugins.resource_reporting.evaluation.synthetic_truth import (
    PRACTICAL_RANGE_FACTOR,
)
from gempy_plugins.resource_reporting.plotting import section_slice

practical = CHOICES['length_scale_m'] * PRACTICAL_RANGE_FACTOR   # across bedding
along = practical * CHOICES['anisotropy_ratio']                  # along bedding
ranges = {'Euclidean distance (m)': [practical, along],
          'Geological distance (m across bedding)': [practical]}
unit, section = section_slice(block_model, np.where(lower_cells, 1., np.nan), SECTION)
slices = {name: section_slice(block_model, values, SECTION)[0]
          for name, values in maps.items()}
IMAGE = dict(origin='lower', extent=section.extent)

# %%
# The two maps side by side:

# %%
fig, axes = plt.subplots(1, 2)
for ax, (name, array) in zip(axes, slices.items()):
    ax.imshow(unit, cmap=GREY, **IMAGE)
    image = ax.imshow(array, cmap='magma_r', vmin=0, vmax=60, **IMAGE)
    lines = ax.contour(array, levels=ranges[name], colors='w', linewidths=1.5, **IMAGE)
    ax.clabel(lines, fmt='%.0f')
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1,
               label='fault-block boundary')
    ax.plot(west.x[source], west.z[source], 'c*', ms=14, mec='k',
            label='source composite')
    ax.set(xlabel='x (m)', ylabel='z (m)', title=name, ylim=(20, 90))
    fig.colorbar(image, ax=ax, shrink=0.8, label=name)
_ = fig.suptitle(f'Distance from one composite, {section.label}; '
                 'white lines: practical ranges of the model (m)')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.3)   # two maps with their colour bars
for ax in axes:
    ax.legend(loc='lower left', fontsize=8)
    for text in ax.texts:      # the contour labels
        text.set_fontsize(8)
# sphinx_gallery_end_ignore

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
length, nugget = CHOICES['length_scale_m'], CHOICES['nugget_fraction']
print(f"length scale {length:g} m -> practical range {practical:.1f} m across "
      f"bedding, {along:.1f} m along bedding")


def model_gamma(h):
    """Variogram of the assumed model for normal scores (total variance 1)."""
    return nugget + (1 - nugget) * (1 - np.exp(-0.5 * (h / length) ** 2))


# %%
# ``experimental`` bins every pair of samples by its lag; ``pairwise`` gives the
# distance between every pair of points.

# %%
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


def pairwise(points):
    """Distance between every pair of points (rows)."""
    return np.linalg.norm(points[:, None] - points[None], axis=-1)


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
from gempy_plugins.property_estimation.transforms import NormalScoreTransform

# CP-defined for this synthetic example: lag bins (m across bedding, and m) and the
# pair minimum (fewer pairs: hollow, unreliable)
GEO_EDGES = np.arange(0., 33., 3.)
EUC_EDGES = np.arange(0., 66., 6.)
MIN_PAIRS = 25
scores_of, variograms = {}, {}
for label, subset in project.by_domain.items():
    transform = NormalScoreTransform.fit(subset.values, subset.weights)
    scores = scores_of[label] = transform.forward(subset.values)
    coords = geo[label]['embedding'].coordinates[geo[label]['nodes']]
    variograms[label] = {
        'geological': experimental(pairwise(coords), scores, GEO_EDGES),
        'euclidean': experimental(pairwise(subset.xyz), scores, EUC_EDGES),
    }

# %%
# ``plot_experimental`` draws one experimental variogram: filled points where a lag
# holds at least ``MIN_PAIRS`` pairs, hollow points elsewhere, and the dotted line at 1.

# %%
def plot_experimental(ax, lag, gamma, count, color):
    """Experimental points, hollow under MIN_PAIRS pairs, labelled with pair counts."""
    enough = count >= MIN_PAIRS
    ax.plot(lag[enough], gamma[enough], 'o', color=color, label='composites')
    ax.plot(lag[~enough], gamma[~enough], 'o', color=color, mfc='w', mec=color,
            mew=1.2, label=f'under {MIN_PAIRS} pairs')
    label_counts(ax, lag, gamma, count)
    ax.axhline(1., color='0.5', lw=0.8, ls=':')


# %%
# Both domains, on the two kinds of distance, with the assumed model:

# %%
fig, axes = plt.subplots(2, 2, sharex='col', sharey=True)
h = np.linspace(0.01, GEO_EDGES[-1], 200)
for row, (label, columns) in zip(axes, variograms.items()):
    for ax, (lag, gamma, count) in zip(row, columns.values()):
        plot_experimental(ax, lag, gamma, count, DOMAIN_COLORS[label])
    row[0].plot(h, model_gamma(h), 'k-', label='assumed model')
    row[0].axvline(practical, color='k', ls='--', lw=0.8,
                   label=f'practical range {practical:.0f}')
    row[1].axvspan(practical, along, fc='0.85', ec='0.55', lw=0.8,
                   label='model practical range,\nacross to along bedding')
    row[0].set_ylabel(f'{label}\nsemivariance of normal scores (-)')
axes[1, 0].set_xlabel('Lag, geological distance (m across bedding)')
axes[1, 1].set_xlabel('Lag, Euclidean distance (m)')
_ = fig.suptitle('Experimental variograms of the composites, per domain '
                 '(labels: pair counts)')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 7.5)   # two domains by two distances
axes[0, 0].set_title('Geological distance (the engine)')
axes[0, 1].set_title('Euclidean distance')
axes[0, 0].set_ylim(0, 1.6)
for ax in axes.ravel():
    ax.legend(fontsize=7.5, loc='lower right')
# sphinx_gallery_end_ignore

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
raw = project.geo_model.solutions.raw_arrays
assays = project.samples.to_conditioning_data('cu')
assays.assign_domains(project.geo_model, raw.lith_block, raw.fault_block)
has_cu = np.isfinite(project.samples.variables['cu'])
depth = 0.5 * (project.samples.from_ + project.samples.to)[has_cu]   # along the hole
dip, azimuth = np.radians(CHOICES['hole_dip']), np.radians(CHOICES['hole_azimuth'])
direction = np.array([np.cos(dip) * np.sin(azimuth),
                      np.cos(dip) * np.cos(azimuth),
                      np.sin(dip)])   # unit vector along the holes

# %%
# Per domain, the assays are paired only within a hole, by their distance along it:

# %%
# CP-defined for this synthetic example: lag bins centred on the 2.5 m steps
DOWNHOLE_EDGES = np.arange(1.25, 22., 2.5)
inside_of, downhole, legend_of = {}, {}, {}
for label, (unit_id, fault_block) in project.domains.items():
    inside = (assays.lith_id == unit_id) & (assays.fault_id == fault_block)
    values, holes = assays.values[inside], assays.hole_id[inside]
    scores = NormalScoreTransform.fit(values).forward(values)   # equal weights
    same_hole = holes[:, None] == holes[None]
    along_hole = np.abs(depth[inside][:, None] - depth[inside][None])
    distance = np.where(same_hole, along_hole, np.inf)
    downhole[label] = experimental(distance, scores, DOWNHOLE_EDGES)
    inside_of[label] = inside
    legend_of[label] = f'{inside.sum()} assays, {len(np.unique(holes))} holes'

# %%
# The geological length of one metre of hole depends on how steeply the hole crosses
# the beds; we average it over the assays of each domain:

# %%
per_metre = {}
for label, inside in inside_of.items():
    normals = geo[label]['metric'].normals[cell_tree.query(assays.xyz[inside])[1]]
    cosine = np.abs(normals @ direction)   # share of each metre of hole across the beds
    along_bedding = (1 - cosine ** 2) / CHOICES['anisotropy_ratio'] ** 2
    per_metre[label] = np.mean(np.sqrt(cosine ** 2 + along_bedding))

# %%
# The downhole variograms with the converted model and the assumed nugget:

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
hh = np.linspace(0.01, DOWNHOLE_EDGES[-1], 100)
for ax, (label, (lag, gamma, count)) in zip(axes, downhole.items()):
    ax.plot(lag, gamma, 'o-', color=DOMAIN_COLORS[label], label=legend_of[label])
    label_counts(ax, lag, gamma, count)
    ax.plot(hh, model_gamma(hh * per_metre[label]), 'k-',
            label=f'assumed model ({per_metre[label]:.2f} geological m per m)')
    ax.axhline(nugget, color='k', ls='--', lw=0.8, label=f'assumed nugget {nugget:g}')
    ax.set(xlabel='Lag along the hole (m)', title=label,
           xlim=(0, DOWNHOLE_EDGES[-1]))
axes[0].set(ylabel='Semivariance of normal scores (-)', ylim=(0, 1.4))
_ = fig.suptitle('Downhole variograms of the 2.5 m assays (labels: pair counts)')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 4)   # two domains side by side
for ax in axes:
    ax.legend(fontsize=7.5, loc='upper left')
# sphinx_gallery_end_ignore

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
truth_spec = CHOICES['truth']   # the synthetic world, unknown to the CP
covariance = {key: project.truth.covariance[key]
              for key in ('model', 'practical_range', 'axes', 'nugget')}
pd.concat({
    'truth covariance': pd.Series(covariance, dtype=object),
    "CHOICES['truth']": pd.Series(truth_spec, dtype=object),
}).to_frame('value')

# %%
# The exhaustive variogram of each domain uses every cell of its embedding:

# %%
# CP-defined for this synthetic example: lag bins (m across bedding)
TRUTH_EDGES = np.arange(0., 31.5, 1.5)
truth_variograms = {}
for label, g in geo.items():
    log_grade = np.log(project.truth.grade[g['embedding'].node_indices])
    z = (log_grade - truth_spec['log_mean']) / truth_spec['log_std']
    distance = pairwise(g['embedding'].coordinates)
    truth_variograms[label] = experimental(distance, z, TRUTH_EDGES)

# %%
# The truth beside the composites (the geological variograms above) and the model:

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, label in zip(axes, variograms):
    color = DOMAIN_COLORS[label]
    n_cells = len(geo[label]['embedding'].node_indices)
    ax.plot(*truth_variograms[label][:2], '-', color=color, lw=2.5,
            label=f'truth, all {n_cells} cells')
    ax.plot(*variograms[label]['geological'][:2], 'o', color=color, mfc='w', mec=color,
            mew=1.2, label=f'composites ({len(scores_of[label])})')
    ax.plot(h, model_gamma(h), 'k-', label='assumed model')
    ax.plot(h, 1 - np.exp(-0.5 * (h / length) ** 2), 'k:',
            label='its shape without the nugget')
    ax.set(xlabel='Lag, geological distance (m across bedding)', title=label)
axes[0].set(ylabel='Semivariance of normal scores (-)', ylim=(0, 1.6))
_ = fig.suptitle('Exhaustive true variogram (synthetic deposit only) beside the '
                 'composites and the model')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 4)   # two domains side by side
for ax in axes:
    ax.legend(fontsize=8, loc='lower right')
# sphinx_gallery_end_ignore

# %%
# Reading the four figures together
# ---------------------------------
# * The geological distance follows the beds and stops at the fault; the engine
#   never pairs data across it.
#   :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py`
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
            'pandas', 'matplotlib')
pd.DataFrame({package: package_row(package) for package in packages}).T
