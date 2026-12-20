"""
6. Validating the estimate against the composites
=================================================

An estimate is only as good as its checks against the data. This page runs three of
them: a swath plot, the global mean per domain and hole-out cross-validation. None
applies a tolerance; judging them is the Competent Person's (CP's) job. The results
are evidence for ``T1-4.2(v)`` (model checked against the data).

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 1 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (validation tools, the Gaussian-field
   engine and the swath plot), ``torch`` (the spectral engine), ``scipy``
   (nearest-cell search), ``matplotlib`` (figures)

.. admonition:: So far
   :class: tip

   ``copper_project(upto='estimate')`` rebuilds four earlier steps. They are the
   drillhole tables
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`),
   the domains and block model
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   the capped, declustered composites
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`)
   and the estimate (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`).
   The continuity parameters come from
   :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py`.
"""

# %%
# Rebuild the project up to the estimate
# --------------------------------------
# The checks need the estimate and the composites it came from, so we rebuild the
# project up to the estimate. We show the choices this page uses: CP-defined for this
# synthetic example, none a recommendation.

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

from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.validation import (
    cross_validate, global_mean_check, swath,
)
from gempy_plugins.resource_reporting import plot_swath
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, copper_project,
)

project = copper_project(upto='estimate')
block_model, domains = project.block_model, project.domains
# sphinx_gallery_start_ignore
pd.set_option('display.max_colwidth', None)  # show the full text of every table cell


def per_domain_axes(title):
    """One panel per domain, in the domain's colour, under a shared title."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    fig.suptitle(title)
    return ((ax, label, DOMAIN_COLORS[label]) for ax, label in zip(axes, domains))
# sphinx_gallery_end_ignore
pd.Series({name: CHOICES[name] for name in
           ('cap_pct', 'nugget_fraction', 'unknown_mean_factor')}).to_frame('value')

# %%
# The swath width is CP-defined too (a swath edge falls on the fault-block boundary).
# The fault blocks of the block model meet at x = 52 m, not at the GemPy fault
# (x = 50 m); see page 2.

# %%
SWATH_WIDTH_M = 13.  # CP-defined for this synthetic example
x_cells, fault_id = block_model.cell_centers[:, 0], block_model.fault.reshape(-1)
print(f"fault-block boundary of the block model at x = {FAULT_BLOCK_BOUNDARY_X_M:g} m")

# %%
# Swath plot
# ----------
# A swath plot cuts the model into slices along one axis. In each slice it compares
# the mean of the estimate with the mean of the composites. We slice along x, which
# crosses the fault.
#
# A slice that straddles the fault-block boundary would average two populations. So
# the width puts a slice edge on it: 13 m, with edges at 0, 13, ..., 52, ... m. Cells
# fall in a slice by their centre, so a slice holds three or four 4 m columns; the
# last one runs past the model edge and holds two.
#
# The composites are declustered. Each domain's weights sum to 1, so we scale them by
# the domain's share of the volume before pooling the two domains. The estimate is
# weighted by tonnes, because the block model has a density.

# %%
volumes = {label: block_model.cell_volume * block_model.volume_fraction[key].sum()
           for label, key in domains.items()}
samples = project.lower_samples
sample_weights = np.zeros(len(samples))
for label, key in domains.items():
    inside = samples.fault_id == key[1]
    share = volumes[label] / sum(volumes.values())
    sample_weights[inside] = project.by_domain[label].weights * share
lower_cells = block_model.domain_volume_fraction(project.lower_group) > 0

# %%
# Now the swath itself, and a count of the slices that still hold cells of both fault
# blocks.

# %%
swath_result = swath(block_model, samples, 'cu', axis=0, width=SWATH_WIDTH_M,
                     mask=lower_cells, sample_weights=sample_weights)
edges = np.array(swath_result.metadata['edges'])
slice_id = np.searchsorted(edges, x_cells, side='right') - 1
cell_slice = np.clip(slice_id, 0, len(edges) - 2)
mixed = [k for k in range(len(edges) - 1)
         if len(np.unique(fault_id[lower_cells & (cell_slice == k)])) > 1]
print(f"swath edges {edges.tolist()} m; slices holding cells of both fault blocks: "
      f"{len(mixed)}")

# %%
# ``plot_swath`` draws the two means slice by slice, with the number of composites
# per slice below them; we add the fault-block boundary as a dashed line.

# %%
caption = ('Swath along x of the Cu estimate and of the declustered capped composites; '
           'the dashed line is the fault-block boundary of the block model '
           f'(x = {FAULT_BLOCK_BOUNDARY_X_M:g} m).')
fig_swath, (ax_mean, _) = plot_swath(swath_result, unit='%', caption=caption)
ax_mean.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linewidth=.8, linestyle='--',
                label='fault-block boundary')
ax_mean.legend()

# %%
# Read the swath plot slice by slice. The step at the fault-block boundary appears in
# both series: the west block is more than twice as rich. Within a fault block the
# estimate is smoother than the composites, as any estimate is. Slices with only a few
# composites say little; the lower panel shows how many each holds.

# %%
# Global mean per domain
# ----------------------
# Over a whole domain, the estimate mean should sit close to the declustered mean of
# the composites. Both are spatial averages; the naive mean overweights the infill
# cluster.
# ``global_mean_check`` weights the cells by volume, to match the declustered mean.
#
# The truth bar is only possible because the deposit is synthetic. It is the uncapped
# true grade; the other three bars use the capped grades.

# %%
checks, rows = {}, []
for label, key in domains.items():
    subset, inside = project.by_domain[label], block_model.volume_fraction[key] > 0
    declustered = declustered_mean(subset.values, subset.weights)
    check = global_mean_check(block_model, 'cu', declustered, mask=inside)
    checks[label] = check
    rows.append((subset.values.mean(), check.declustered_mean, check.estimate_mean,
                 np.nanmean(project.truth.grade[inside])))
pd.DataFrame({
    'estimate mean (%)': [c.estimate_mean for c in checks.values()],
    'declustered mean (%)': [c.declustered_mean for c in checks.values()],
    'difference (%)': [100 * c.relative_difference for c in checks.values()],
}, index=pd.Index(checks, name='domain')).round(3)

# %%
# The bars compare the four means for each domain.

# %%
fig, ax = plt.subplots()
names = ('naive composite mean', 'declustered composite mean', 'estimate mean',
         'truth, uncapped (synthetic only)')
# shades of grey: blue and orange mean the west and east blocks on this page
for k, (name, colour) in enumerate(zip(names, ('0.82', '0.55', '0.2', 'w'))):
    ax.bar(np.arange(2) + 0.2 * (k - 1.5), [row[k] for row in rows], width=.18,
           color=colour, label=name, edgecolor='k', linewidth=.6,
           hatch='//' if k == 3 else None)
ax.set_xticks(np.arange(2), list(domains))
ax.set(title='Global Cu mean per domain', ylabel='Cu (%)')
ax.legend()

# %%
# In both domains the estimate mean is within a few per cent of the declustered mean.
# In the west block it is lower. The truth suggests the estimate is closer here: the
# declustered mean is itself uncertain with only ten holes. Both composite means
# are capped and the truth is not, so the truth bar is a guide, not a like-for-like
# check. A real study has no truth bar, so the CP reads the difference as a range, not
# as an error of the estimate.

# %%
# Hole-out cross-validation
# -------------------------
# Cross-validation leaves out every composite of one hole, re-estimates them from the
# other holes and compares. Leaving out a whole hole matters: composites down the
# same hole would otherwise estimate each other too well.
#
# The estimator below re-conditions the domain's engine with the same settings as
# the estimate. The declustered mean and the sill are not refitted per hole. The
# held-out value is a composite, which carries the nugget. So its error variance is
# the kriging variance plus the nugget share of the sill.
#
# We also keep the engine's theoretical slope of regression at each held-out
# composite.

# %%
def nearest_nodes(engine, xyz):
    """Index of the engine node holding the cell nearest to each point."""
    nodes = engine['embedding'].node_indices
    return np.searchsorted(nodes, engine['cell_tree'].query(xyz)[1])


# %%
# The estimator itself, wrapped so that it can keep the theoretical slopes:

# %%
def make_estimator(engine, slopes):
    # Re-condition the domain's engine on the training holes; estimate and variance.
    nugget = CHOICES['nugget_fraction'] * engine['sill']

    def engine_estimator(training, query_xyz):
        query_nodes = nearest_nodes(engine, query_xyz)
        field = engine['simulator'].condition(
            nearest_nodes(engine, training.xyz), training.values,
            mean=engine['mean'], noise_variance=nugget,
            unknown_mean_variance=CHOICES['unknown_mean_factor'] * engine['sill'])
        residual = training.values - engine['mean']
        values = engine['mean'] + field.weights(query_nodes) @ residual
        diagnostics = field.diagnostics_for(query_nodes)
        slopes.append(diagnostics['slope_of_regression'])
        return values, diagnostics['kriging_variance'] + nugget

    engine_estimator.__name__ = 'engine_unknown_mean_point'
    return engine_estimator


# %%
# We run the cross-validation by hole in each domain and tabulate the statistics.

# %%
results, theoretical = {}, {}
for label in domains:
    slopes = []
    estimator = make_estimator(project.engines[label], slopes)
    results[label] = cross_validate(project.by_domain[label], estimator, by='hole')
    theoretical[label] = np.concatenate(slopes)
columns = {'n': 'composites', 'mean_error': 'mean error (% Cu)',
           'rmse': 'RMSE (% Cu)', 'correlation': 'correlation'}
cv_table = pd.DataFrame({label: r.statistics() for label, r in results.items()}).T
cv_table = cv_table[list(columns)].astype({'n': int}).rename(columns=columns)
cv_table.rename_axis('domain').round(3)

# %%
# Estimate against held-out value
# -------------------------------
# Each point is one composite, estimated without its own hole. The dashed line is the
# regression of the held-out value on the estimate. Its slope is the
# cross-validation regression slope: 1 means high estimates are neither too high nor
# too low on average. The row of west-block values at 2.1 % is the cap.

# %%
title = 'Hole-out cross-validation: estimate against held-out composite'
for ax, label, colour in per_domain_axes(title):
    r, stats = results[label], results[label].statistics()
    ax.scatter(r.estimated, r.observed, s=22, color=colour, edgecolors='k',
               linewidths=.3)
    span = np.array([0., max(r.observed.max(), r.estimated.max()) * 1.05])
    ax.plot(span, span, color='0.5', linewidth=1, label='1:1')
    intercept = r.observed.mean() - stats['regression_slope'] * r.estimated.mean()
    ax.plot(span, intercept + stats['regression_slope'] * span, 'k--', linewidth=1,
            label=f"regression, slope {stats['regression_slope']:.2f}")
    ax.set(title=f"{label} (correlation {stats['correlation']:.2f})",
           xlabel='estimate (Cu %)', ylabel='held-out composite (Cu %)',
           xlim=span, ylim=span, aspect='equal')
    ax.legend(loc='upper left')

# %%
# Standardised errors
# -------------------
# The standardised error is the error divided by its stated standard deviation. If the
# stated variance is right, these errors have mean 0 and variance 1. Plotted against
# the estimate, they should show no trend and no funnel.

# %%
std_error = {label: (r.estimated - r.observed) / np.sqrt(r.variance)
             for label, r in results.items()}
for ax, label, colour in per_domain_axes('Standardised error against estimate'):
    ax.scatter(results[label].estimated, std_error[label], s=22, color=colour,
               edgecolors='k', linewidths=.3)
    for level in (-2., 0., 2.):
        ax.axhline(level, color='0.5', linewidth=.8,
                   linestyle='-' if level == 0 else ':')
    ax.set(title=label, xlabel='estimate (Cu %)', ylabel='standardised error (-)',
           ylim=(-4, 4))

# %%
# The histograms of the same errors, against a standard normal curve:

# %%
fig, ax = plt.subplots()
bins = np.linspace(-4, 4, 17)
for label, colour in DOMAIN_COLORS.items():
    ax.hist(std_error[label], bins=bins, density=True, histtype='step', linewidth=2,
            color=colour, label=label)
grid = np.linspace(-4, 4, 200)
ax.plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), 'k--',
        label='standard normal')
ax.set(title='Histogram of standardised errors', xlabel='standardised error (-)',
       ylabel='probability density (-)')
ax.legend()

# %%
# Two different slopes of regression
# ----------------------------------
# The engine reports a **theoretical** slope of regression for each cell
# (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`). It follows
# from the assumed covariance alone. Cross-validation gives an **observed** slope,
# from real errors. If the model fits, the two should be close.
#
# The mean squared standardised error (MSSE) asks the same of the variance. Near 1,
# the stated variance matches the errors. Below 1 it overstates them; above 1 it
# understates them.

# %%
slope_table = pd.DataFrame({
    'theoretical slope (mean at held-out)': {
        label: theoretical[label].mean() for label in results},
    'cross-validation slope': {
        label: r.statistics()['regression_slope'] for label, r in results.items()},
    'mean standardised error': {
        label: r.statistics()['mean_standardized_error']
        for label, r in results.items()},
    'MSSE': {
        label: r.statistics()['mean_squared_standardized_error']
        for label, r in results.items()},
})
slope_table.index.name = 'domain'
slope_table.round(2)

# %%
# The evidence items these checks leave for the report, by ID:

# %%
evidence = [swath_result] + [item for label in domains
                             for item in (checks[label], results[label])]
pd.DataFrame([(e.item_id, e.summary) for report in evidence
              for e in report.to_evidence()], columns=['item', 'summary'])

# %%
# What the numbers say, in this run:
#
# * **West block.** The cross-validation slope is above 1 and the MSSE well below 1.
#   The stated variance is nearly twice the observed error variance. The assumed
#   model looks too pessimistic here: too much nugget, or too short a range. The
#   downhole variogram on
#   :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py` already
#   suggested the nugget share was generous.
# * **East block.** The correlation is weak and the cross-validation slope below 1.
#   High estimates there tend to be too high. The MSSE above 1 says the variance is
#   slightly understated.
# * With 8 to 10 holes per domain these statistics are noisy. Read them as evidence
#   about the assumed model, not as a verdict.
#
# The weak east block is the CP's reason for the override on
# :ref:`sphx_glr_tutorials_g_resource_estimation_j10_classification.py`. Its grades are
# not known well enough for Measured.

# %%
# Choices made here
# -----------------
# * Swaths 13 m wide along x, so that a swath edge sits on the fault-block boundary
#   of the block model (x = 52 m) and no swath mixes the two fault blocks.
# * Composite means declustered per domain, pooled by domain volume.
# * Cross-validation by hole, with the estimate's settings and no refit per hole.
# * Error variance of a held-out composite: kriging variance plus the nugget.

# %%
# With real data
# --------------
# * There is no truth bar; the declustered mean is the only reference.
# * Swaths along y and z, and along each domain, would also be checked.
# * Production data (grade control, mill) would be compared once they exist.
# * Poor cross-validation would send the CP back to the variography of page 4.

# %%
# Exercises
# ---------
# * Set ``CHOICES['nugget_fraction'] = 0.15`` before ``copper_project`` and re-run.
#   Does the west-block MSSE move towards 1? What happens in the east block?
# * Change ``SWATH_WIDTH_M`` to 12.5 m. The printed count of mixed slices becomes 1.
#   How does the 50-62.5 m swath blur the step at the fault-block boundary?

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
            "pandas", "matplotlib"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 3
