"""
6. Validating the estimate against the composites
=================================================

An estimate is only as good as its checks against the data. This page runs three of
them: a swath plot, the global mean per domain and hole-out cross-validation. None
applies a tolerance; judging them is the Competent Person's (CP's) job. The results
are evidence for ``T1-4.2(v)`` (model checked against the data).

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (validation tools, the Gaussian-field engine and
                       the swath plot), ``torch`` (the spectral engine), ``scipy``
                       (nearest-cell search), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='estimate')`` rebuilds four earlier steps. They are the
   drillhole tables (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`),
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
# project up to the estimate. We print the choices this page uses: CP-defined for this
# synthetic example, none a recommendation.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np

from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.validation import cross_validate, global_mean_check, swath
from gempy_plugins.resource_reporting import plot_swath
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, copper_project)

project = copper_project(upto='estimate')
bm, domains = project.block_model, project.domains
for name in ('cap_pct', 'nugget_fraction', 'unknown_mean_factor'):
    print(f"{name:<20} {CHOICES[name]}")
SWATH_WIDTH_M = 13.    # CP-defined for this synthetic example (a swath edge falls on the fault-block boundary)
# The fault blocks of the block model meet at x = 52 m, not at the GemPy fault (x = 50 m); see page 2
x_cells, fault_id = bm.cell_centers[:, 0], bm.fault.reshape(-1)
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
volumes = {label: bm.cell_volume * bm.volume_fraction[key].sum() for label, key in domains.items()}
samples = project.lower_samples
sample_weights = np.zeros(len(samples))
for label, key in domains.items():
    inside = samples.fault_id == key[1]
    sample_weights[inside] = project.by_domain[label].weights * volumes[label] / sum(volumes.values())
lower_cells = bm.domain_volume_fraction(project.lower_group) > 0
swath_result = swath(bm, samples, 'cu', axis=0, width=SWATH_WIDTH_M, mask=lower_cells, sample_weights=sample_weights)
edges = np.array(swath_result.metadata['edges'])
cell_slice = np.clip(np.searchsorted(edges, x_cells, side='right') - 1, 0, len(edges) - 2)
mixed = [k for k in range(len(edges) - 1) if len(np.unique(fault_id[lower_cells & (cell_slice == k)])) > 1]
print(f"swath edges {edges.tolist()} m; slices holding cells of both fault blocks: {len(mixed)}")
fig_swath, (ax_mean, _) = plot_swath(swath_result, unit='%', figsize=(9, 5),
                                     caption='Swath along x of the Cu estimate and of the declustered capped '
                                             'composites; the dashed line is the fault-block boundary of the '
                                             f'block model (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m).')
ax_mean.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linewidth=.8, linestyle='--', label='fault-block boundary')
ax_mean.legend(fontsize=8)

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
    subset, inside = project.by_domain[label], bm.volume_fraction[key] > 0
    checks[label] = global_mean_check(bm, 'cu', declustered_mean(subset.values, subset.weights), mask=inside)
    rows.append((subset.values.mean(), checks[label].declustered_mean, checks[label].estimate_mean,
                 np.nanmean(project.truth.grade[inside])))
    print(f"{label}: estimate {checks[label].estimate_mean:.3f} %, declustered {checks[label].declustered_mean:.3f} % "
          f"({100 * checks[label].relative_difference:+.1f} %)")
fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
names = ('naive composite mean', 'declustered composite mean', 'estimate mean', 'truth, uncapped (synthetic only)')
# shades of grey: blue and orange mean the west and east blocks on this page
for k, (name, colour) in enumerate(zip(names, ('0.82', '0.55', '0.2', 'w'))):
    ax.bar(np.arange(2) + 0.2 * (k - 1.5), [row[k] for row in rows], width=.18, color=colour, label=name,
           edgecolor='k', linewidth=.6, hatch='//' if k == 3 else None)
ax.set_xticks(np.arange(2), list(domains))
ax.set(title='Global Cu mean per domain', ylabel='Cu (%)')
ax.legend(fontsize=8)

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
results, theoretical = {}, {}
for label in domains:
    subset, engine, slopes = project.by_domain[label], project.engines[label], []

    def engine_estimator(training, query_xyz, engine=engine, slopes=slopes):
        """Re-condition the domain's engine on the training holes; point estimate and error variance."""
        nodes = engine['embedding'].node_indices
        train_nodes = np.searchsorted(nodes, engine['cell_tree'].query(training.xyz)[1])
        query_nodes = np.searchsorted(nodes, engine['cell_tree'].query(query_xyz)[1])
        field = engine['simulator'].condition(train_nodes, training.values, mean=engine['mean'],
                                              noise_variance=CHOICES['nugget_fraction'] * engine['sill'],
                                              unknown_mean_variance=CHOICES['unknown_mean_factor'] * engine['sill'])
        values = engine['mean'] + field.weights(query_nodes) @ (training.values - engine['mean'])
        diagnostics = field.diagnostics_for(query_nodes)
        slopes.append(diagnostics['slope_of_regression'])
        return values, diagnostics['kriging_variance'] + CHOICES['nugget_fraction'] * engine['sill']

    engine_estimator.__name__ = 'engine_unknown_mean_point'
    results[label] = cross_validate(subset, engine_estimator, by='hole')
    theoretical[label] = np.concatenate(slopes)
    stats = results[label].statistics()
    print(f"{label}: {stats['n']} composites, mean error {stats['mean_error']:+.3f} %, RMSE {stats['rmse']:.3f} %, "
          f"correlation {stats['correlation']:.2f}")

# %%
# Estimate against held-out value
# -------------------------------
# Each point is one composite, estimated without its own hole. The dashed line is the
# regression of the held-out value on the estimate. Its slope is the
# cross-validation regression slope: 1 means high estimates are neither too high nor
# too low on average. The row of west-block values at 2.1 % is the cap.

# %%


def per_domain_axes(title, figsize=(11, 4.2)):
    fig, axes = plt.subplots(1, 2, figsize=figsize, layout='constrained')
    fig.suptitle(title)
    return ((ax, label, DOMAIN_COLORS[label]) for ax, label in zip(axes, domains))


for ax, label, colour in per_domain_axes('Hole-out cross-validation: estimate against held-out composite'):
    r, stats = results[label], results[label].statistics()
    ax.scatter(r.estimated, r.observed, s=22, color=colour, edgecolors='k', linewidths=.3)
    span = np.array([0., max(r.observed.max(), r.estimated.max()) * 1.05])
    ax.plot(span, span, color='0.5', linewidth=1, label='1:1')
    intercept = r.observed.mean() - stats['regression_slope'] * r.estimated.mean()
    ax.plot(span, intercept + stats['regression_slope'] * span, 'k--', linewidth=1,
            label=f"regression, slope {stats['regression_slope']:.2f}")
    ax.set(title=f"{label} (correlation {stats['correlation']:.2f})", xlabel='estimate (Cu %)',
           ylabel='held-out composite (Cu %)', xlim=span, ylim=span, aspect='equal')
    ax.legend(fontsize=8, loc='lower right')

# %%
# Standardised errors
# -------------------
# The standardised error is the error divided by its stated standard deviation. If the
# stated variance is right, these errors have mean 0 and variance 1. Plotted against
# the estimate, they should show no trend and no funnel.

# %%
z = {label: (r.estimated - r.observed) / np.sqrt(r.variance) for label, r in results.items()}
for ax, label, colour in per_domain_axes('Standardised error against estimate'):
    ax.scatter(results[label].estimated, z[label], s=22, color=colour, edgecolors='k', linewidths=.3)
    for level in (-2., 0., 2.):
        ax.axhline(level, color='0.5', linewidth=.8, linestyle='-' if level == 0 else ':')
    ax.set(title=label, xlabel='estimate (Cu %)', ylabel='standardised error (-)', ylim=(-4, 4))

fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
bins = np.linspace(-4, 4, 17)
for label, colour in DOMAIN_COLORS.items():
    ax.hist(z[label], bins=bins, density=True, histtype='step', linewidth=2, color=colour, label=label)
grid = np.linspace(-4, 4, 200)
ax.plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), 'k--', label='standard normal')
ax.set(title='Histogram of standardised errors', xlabel='standardised error (-)', ylabel='probability density (-)')
ax.legend(fontsize=8)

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
for label, r in results.items():
    stats = r.statistics()
    print(f"{label}: theoretical slope {theoretical[label].mean():.2f} (mean at the held-out composites), "
          f"cross-validation slope {stats['regression_slope']:.2f}; mean standardised error "
          f"{stats['mean_standardized_error']:+.2f}, MSSE {stats['mean_squared_standardized_error']:.2f}")
evidence = [swath_result] + [item for label in domains for item in (checks[label], results[label])]
for item in (e for report in evidence for e in report.to_evidence()):
    print(f"  {item.item_id}: {item.summary}")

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
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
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
