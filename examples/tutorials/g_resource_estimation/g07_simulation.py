"""
7. Simulation and uncertainty
=============================

An estimate gives one smoothed grade per cell. Conditional simulation draws many equally
likely grade fields that honour the composites and the assumed continuity. This page
builds them, checks what they reproduce and turns them into panel intervals and
grade-tonnage curves. The estimate still feeds the statement; the realizations describe
its uncertainty.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (normal-score transform, Gaussian fields on
                       geological coordinates, panels, grade-tonnage curves and figures),
                       ``torch`` (the spectral Gaussian-field engine),
                       ``scipy`` (the standard normal distribution),
                       ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='estimate')`` rebuilds the drillhole tables and samples
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the domains
   and the block model (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   the capped composites and declustering weights
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`),
   the assumed continuity (:ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py`)
   and the estimate (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`).
   The checks of :ref:`sphx_glr_tutorials_g_resource_estimation_f06_validation.py` are not
   needed here.
"""

# %%
# The project so far, and the choices this page uses
# --------------------------------------------------
# Each fault block of the ``lower`` unit is a domain with its own geological
# coordinates (an embedding), composites and declustering weights. This page reuses
# them, so the realizations share the domains and the continuity model of the estimate.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np

from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.property_estimation.realizations import PropertyRealizations, spawn_unit_seeds
from gempy_plugins.property_estimation.tonnage import grade_tonnage_curve
from gempy_plugins.property_estimation.transforms import NormalScoreTransform
from gempy_plugins.resource_reporting import PanelScheme, panel_intervals, plot_grade_tonnage, plot_panel_intervals
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, copper_project)
from gempy_plugins.resource_reporting.panels import panel_means
from gempy_plugins.resource_reporting.plotting import SERIES_COLORS, section_slice

project = copper_project(upto='estimate')
bm, c = project.block_model, CHOICES
for name in ('nugget_fraction', 'length_scale_m', 'n_frequencies', 'basis_seed', 'master_seed', 'n_realizations',
             'cap_pct', 'panel_reblock', 'panel_level', 'cutoff_pct', 'gt_cutoffs_pct'):
    print(f"{name:<16} {c[name]}")

# %%
# The normal-score transform
# --------------------------
# Gaussian simulation needs Gaussian data. The normal-score transform matches the
# quantiles of the grades to those of a standard normal distribution, per domain and
# with the declustering weights. Read the right panel as a Q-Q plot. Scores beyond the
# table are clamped at the lowest and highest composite (in the west block, the cap).
# No realization is richer than the richest composite.

# %%
transforms = {label: NormalScoreTransform.fit(s.values, s.weights) for label, s in project.by_domain.items()}
scores = np.linspace(-4., 4., 161)
fig, (ax_cdf, ax_qq) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for label, t in transforms.items():
    color = DOMAIN_COLORS[label]
    print(f"{label}: {t}")
    ax_cdf.step(t.values, np.cumsum(t.weights), where='post', color=color, label=label)
    ax_qq.plot(t.scores, t.values, 'o', ms=3, color=color, label=f"{label.split(', ')[-1]}: table")
    ax_qq.plot(scores, t.back(scores), color=color, lw=1, label=f"{label.split(', ')[-1]}: back-transform")
ax_cdf.set(xlabel='capped Cu (%)', ylabel='declustered cumulative probability (-)',
           title='Declustered distribution of composites')
ax_qq.set(xlabel='normal score (-)', ylabel='capped Cu (%)',
          title='Transform curve: grade against normal quantile')
for ax, corner in ((ax_cdf, 'lower right'), (ax_qq, 'upper left')):
    ax.grid(True, color='#e6e6e6')
    ax.legend(fontsize=8, frameon=False, loc=corner)

# %%
# Conditional realizations on the known-mean path
# -----------------------------------------------
# Normal scores have mean 0 and variance 1 by construction, so the simulation uses that
# known mean. An unknown mean would inflate the variance and pile values into the
# clamped tails. The nugget is a share of the total variance: the structured covariance
# carries ``1 - nugget_fraction`` and the nugget is noise at the composites. The
# realizations are the structured field at cell centres, with no nugget added back.

# %%
seeds = spawn_unit_seeds(c['master_seed'], len(project.domains))
parts, latent = [], {}
for (label, key), seed in zip(project.domains.items(), seeds):
    subset, engine = project.by_domain[label], project.engines[label]
    transform = transforms[label]
    unit_sill = GaussianFieldSimulator(engine['embedding'],
                                       GaussianCovariance(c['length_scale_m'], 1. - c['nugget_fraction']),
                                       dtype='float64', n_frequencies=c['n_frequencies'], basis_seed=c['basis_seed'])
    conditioned = unit_sill.condition(engine['nodes'], transform.forward(subset.values), mean=0.,
                                      noise_variance=c['nugget_fraction'])
    draws = conditioned.simulate(realizations=c['n_realizations'], seed=seed)
    latent[label] = (conditioned, draws)
    parts.append(PropertyRealizations.from_conditional_gaussian(draws, n_cells=bm.n_cells, transform=transform,
                                                                name='cu'))
realizations = PropertyRealizations.combine(parts, name='cu')
print(f"realizations {realizations.values.shape} (point support at cell centres), seeds {seeds}")

# %%
# Four realizations beside their mean (the e-type) and the estimate of page 5. Each is
# as variable as the deposit could be; their mean and the estimate are both smooth.
# The dashed line is the fault-block boundary, x = 52 m (see page 2).

# %%
samples = project.lower_samples.xyz
etype = realizations.mean()
layer = section_slice(bm, etype, SECTION)[1].coordinate   # centre of the drawn cell layer (m)
near = np.abs(samples[:, 1] - layer) <= SAMPLE_WINDOW_M   # composites drawn on the section
panels_shown = [(f"realization {r}", realizations.values[r]) for r in range(4)]
panels_shown += [('e-type mean of 64 realizations', etype), ('estimate (e05)', bm.fields['cu'])]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, sharey=True, layout='constrained')
for ax, (title, values) in zip(axes.flat, panels_shown):
    array, s = section_slice(bm, values, SECTION)
    image = ax.imshow(array, origin='lower', extent=s.extent, cmap='viridis', vmin=0., vmax=c['cap_pct'])
    ax.scatter(samples[near, 0], samples[near, 2], s=6, c='k', label=f"composites within {SAMPLE_WINDOW_M:g} m")
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8, label='fault-block boundary')
    ax.set(title=title, facecolor='#e6e6e6')
fig.supxlabel('x (m)')
fig.supylabel('z (m)')
axes[0, 0].legend(fontsize=8, loc='upper left')
fig.colorbar(image, ax=axes, label='Cu (%)', shrink=.8)
_ = fig.suptitle(f"Simulated Cu, {s.label}; grey: outside the lower unit")

# %%
# Never back-transform the normal-score mean
# ------------------------------------------
# The back-transform of the posterior score mean is the median of each cell's
# distribution, not its mean. For skewed grades it is biased low. Here the two stay
# close, as each transform curve is nearly straight. Average after the back-transform,
# or use the estimate. In the west block the cells do not sit where the composites do,
# so cell averages differ from the declustered mean. The e-type is lower still, most
# likely because the realizations carry no nugget and stop at the cap.

# %%
for label, (conditioned, _) in latent.items():
    nodes = project.engines[label]['embedding'].node_indices
    shortcut = transforms[label].back(conditioned.moments().mean.numpy())
    print(f"{label}: declustered composites {project.engines[label]['mean']:.3f} %, estimate "
          f"{np.nanmean(bm.fields['cu'][nodes]):.3f} %, e-type {etype[nodes].mean():.3f} %, back-transformed score "
          f"mean {shortcut.mean():.3f} % (largest cell difference {np.abs(shortcut - etype[nodes]).max():.2f} %)")

# %%
# What the realizations reproduce
# -------------------------------
# Top: each realization's distribution over a domain's cells against the composites.
# Bottom: semivariance of the simulated scores against embedding distance (the engine's
# metric) and the assumed model. Both show the structured field, without the nugget, so
# the tails are thinner than the composites'. West, the realizations exceed the model
# beyond 10 m, as the composites do (page 4); the model is assumed, not fitted. East,
# the scores vary less than the structured share: both parts printed below are smaller
# than in the west. A domain one to two practical ranges (22 m) across is a small sample.

# %%
rng = np.random.default_rng(0)   # picks node pairs for the variogram check (not a modelling choice)
lags = np.arange(0., 32., 2.)
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
for col, (label, (conditioned, draws)) in enumerate(latent.items()):
    embedding, color = project.engines[label]['embedding'], DOMAIN_COLORS[label]
    for r, values in enumerate(realizations.values[:, embedding.node_indices]):
        axes[0, col].plot(np.sort(values), np.linspace(0, 1, len(values)), color=color, lw=.5,
                          alpha=.3, label='realizations (cells)' if r == 0 else None)
    t = transforms[label]
    axes[0, col].step(t.values, np.cumsum(t.weights), where='post', color='k', label='composites (declustered)')
    axes[0, col].set(xlabel='Cu (%)', ylabel='cumulative probability (-)', title=label)
    i, j = rng.integers(0, len(embedding.node_indices), size=(2, 20000))
    h = np.linalg.norm(embedding.coordinates[i] - embedding.coordinates[j], axis=1)
    gamma = 0.5 * (draws.values.numpy()[:, i] - draws.values.numpy()[:, j]) ** 2
    bins = np.digitize(h, lags)
    experimental = np.array([[g[bins == b].mean() for b in range(1, len(lags))] for g in gamma])
    centres = 0.5 * (lags[1:] + lags[:-1])
    axes[1, col].fill_between(centres, experimental.min(0), experimental.max(0), color=color, alpha=.25,
                              label='min-max over realizations')
    axes[1, col].plot(centres, experimental.mean(0), 'o-', ms=3, color=color, label='mean')
    structured = GaussianCovariance(c['length_scale_m'], 1. - c['nugget_fraction'])
    axes[1, col].plot(centres, structured.variance - structured(centres), 'k--', label='assumed model (structured)')
    axes[1, col].set(xlabel='embedding distance (m, geological coordinates)', ylabel='semivariance of scores (-)')
    moments = conditioned.moments()
    print(f"{label}: variance of simulated scores {draws.values.numpy().var():.2f} "
          f"(structured share {1. - c['nugget_fraction']:.2f}; mean conditional variance "
          f"{moments.variance.numpy().mean():.2f}, variance of the conditional mean {moments.mean.numpy().var():.2f})")
for ax in axes.flat:
    ax.grid(True, color='#e6e6e6')
    ax.legend(fontsize=8, frameon=False)

# %%
# Panel intervals
# ---------------
# Like the estimate, a realization gives a cell-centre value used as the grade of the
# 4 m cell (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`). That
# point support varies more than any mined volume, so uncertainty is reported on panels
# of 3 x 3 x 3 cells (12 m). A panel's grade is the tonnage-weighted mean of its cells;
# its interval is the central ``panel_level`` range of the 64 panel grades (``T1-4.4(i)``).
# The crosses are the true panel grades, only known because the deposit is synthetic.
# The richest lie far above their intervals: the cap and the clamped tail rule them out.

# %%
scheme = PanelScheme(reblock=c['panel_reblock'])
intervals = panel_intervals(realizations, bm, scheme, c['panel_level'], domain=project.lower_group)
true_panel = panel_means(project.truth.grade[None, :], intervals.panels)[0][0]
for item in intervals.to_evidence():
    print(f"{item.item_id}: {item.summary}")
_ = plot_panel_intervals(intervals, truth=true_panel, variable='cu', unit='%', figsize=(9, 4.5),
                         caption='Simulated 90 % intervals of 12 m panel grades; crosses are the synthetic truth.')

# %%
# Coverage against the nominal level (synthetic only)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Only a synthetic deposit lets us count how often the truth falls inside the interval.
# Coverage below the nominal level is expected here: the grades were capped, the
# normal-score tails are clamped at the data range, and the variogram and the geology
# are fixed. The series' evaluation found 0.79 to 0.86 at nominal 0.9 over 30 synthetic
# deposits (``gempy_plugins/resource_reporting/evaluation/RESULTS.md``, section M1); this
# one falls lower. One deposit gives a noisy count: neighbouring panels err together.

# %%
levels = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])   # levels of the check, not choices for reporting
cell_truth = project.truth.grade
inside_lower = np.isfinite(realizations.values[0])
panel_cover, cell_cover = [], []
for level in levels:
    panel_cover.append(panel_intervals(realizations, bm, intervals.panels, level).contains(true_panel).mean())
    lo, hi = realizations.quantile([(1 - level) / 2, (1 + level) / 2])[:, inside_lower]
    cell_cover.append(np.mean((lo <= cell_truth[inside_lower]) & (cell_truth[inside_lower] <= hi)))
n = realizations.n_realizations
fig, ax = plt.subplots(figsize=(5.5, 4.5), layout='constrained')
ax.plot(levels, levels, 'k--', lw=.8, label='nominal')
ax.plot(levels, levels * (n - 1) / (n + 1), 'k:', lw=.8, label=f"expected from {n} draws")
ax.plot(levels, panel_cover, 'o-', color=SERIES_COLORS[2], label=f"panels ({intervals.n_panels})")
ax.plot(levels, cell_cover, 's-', color=SERIES_COLORS[1], label=f"cells ({int(inside_lower.sum())})")
ax.set(xlabel='nominal interval level (-)', ylabel='share containing the truth (-)',
       title='Coverage of the true grade (synthetic only)')
ax.grid(True, color='#e6e6e6')
_ = ax.legend(fontsize=8, frameon=False)

# %%
# Grade-tonnage curves and support
# --------------------------------
# The estimate is smoothed towards the domain mean (page 5). Against the true cell
# grades (synthetic only), it gives more tonnes at a lower grade above the 0.4 % cut-off,
# below the mean. Above a high cut-off it gives fewer. The realizations carry no nugget,
# so at cell support they are smoother than the truth too; panels average more of it
# away. The uncapped truth runs to higher grades.

# %%
cutoffs = np.asarray(c['gt_cutoffs_pct'])
HIGH_CUTOFF_PCT = 1.5   # a high cut-off for the printed comparison, for illustration only
lower_cells = bm.domain_volume_fraction(project.lower_group) > 0
panel_values = intervals.panels.broadcast(panel_means(realizations.values, intervals.panels)[0])
as_panels = PropertyRealizations(panel_values, realizations.domain_keys, realizations.seeds, name='cu')
truth = PropertyRealizations(cell_truth[None, :], realizations.domain_keys, realizations.seeds[:1], name='cu')
curves = [grade_tonnage_curve(bm, lower_cells, 'cu', cutoffs, domain=project.lower_group)]
curves += [grade_tonnage_curve(bm, lower_cells, 'cu', cutoffs, realizations=r, domain=project.lower_group)
           for r in (realizations, as_panels, truth)]
fig, (ax_t, ax_g) = plot_grade_tonnage(curves[:3], labels=['estimate', 'realizations, cells', 'realizations, panels'],
                                       figsize=(8, 7))
for ax, values in ((ax_t, curves[3].tonnes[0]), (ax_g, curves[3].grade[0])):
    ax.plot(cutoffs, values, 'k--', lw=1.2, label='truth, cells (synthetic only)')
    ax.axvline(c['cutoff_pct'], color='k', lw=.8, ls=':', label=f"cut-off {c['cutoff_pct']} %")
ax_t.legend(fontsize=8, frameon=False)
for cutoff in (c['cutoff_pct'], HIGH_CUTOFF_PCT):
    k = int(np.flatnonzero(np.isclose(cutoffs, cutoff))[0])
    for name, curve in zip(['estimate', 'cells', 'panels', 'truth'], curves):
        tonnes, grade = np.atleast_2d(curve.tonnes)[:, k] / 1e3, np.atleast_2d(curve.grade)[:, k]
        print(f"above {cutoff} % Cu, {name:<9}: {tonnes.mean():6.1f} kt at {np.nanmean(grade):.2f} % Cu "
              f"(tonnes over realizations {tonnes.min():.1f} to {tonnes.max():.1f} kt)")

# %%
# Which result feeds the statement
# --------------------------------
# The statement reports the **estimate** of :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`,
# with tonnes from the block model. It is one reproducible figure per cell, built from
# the capped grades with an unknown local mean. The realizations do not replace it: they
# measure how far it may be off, per panel, and they feed the panel indicators of
# :ref:`sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py`. A cut-off
# on a smoothed estimate selects differently from a cut-off on mined panels.

# %%
# Choices made here
# -----------------
# * Normal-score transform per domain, declustering-weighted, tails at the data range.
# * Known-mean simulation of the scores; structured share ``1 - nugget_fraction``.
# * 64 realizations from ``master_seed``, one seed per domain.
# * Panels of 3 x 3 x 3 cells; 90 % intervals (an industry convention, for illustration only).
# * Cut-offs from 0 to 2 % Cu for the curves; the cut-off of 0.4 % marked.

# %%
# With real data
# --------------
# * There is no truth: coverage cannot be counted, only argued from validation.
# * The variogram would be fitted, and its uncertainty is not in these intervals.
# * Panel size would follow the mining method or a production period.
# * Tails would be set from geology and assay knowledge, not the capped maximum.

# %%
# Exercises
# ---------
# * Set ``n_realizations`` to 16 and redraw the coverage plot: how noisy is it?
# * Change ``panel_reblock`` to ``(5, 5, 5)``: do the intervals narrow, and does the
#   panel grade-tonnage curve move towards the estimate?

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
