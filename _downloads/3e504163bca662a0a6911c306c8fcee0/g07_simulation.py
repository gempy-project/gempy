"""
7. Simulation and uncertainty
=============================

An estimate gives one smoothed grade per cell. Conditional simulation draws many equally
likely grade fields that honour the composites and the assumed continuity. This page
builds them, checks what they reproduce and turns them into panel intervals and
grade-tonnage curves. The estimate still feeds the statement; the realizations describe
its uncertainty.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 2 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (normal-score transform, Gaussian fields on
   geological coordinates, panels, grade-tonnage curves and figures), ``torch`` (the
   spectral Gaussian-field engine), ``scipy`` (the standard normal distribution),
   ``pandas`` (tables), ``matplotlib`` (figures)

.. admonition:: So far
   :class: tip

   ``copper_project(upto='estimate')`` rebuilds the drillhole tables and samples
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the domains
   and the block model
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   the capped composites and declustering weights
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`),
   the assumed continuity
   (:ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py`)
   and the estimate
   (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`).
   The checks of
   :ref:`sphx_glr_tutorials_g_resource_estimation_f06_validation.py` are not
   needed here.
"""

# %%
# The project so far, and the choices this page uses
# --------------------------------------------------
# Each fault block of the ``lower`` unit is a domain with its own geological
# coordinates (an embedding), composites and declustering weights. This page reuses
# them, so the realizations share the domains and the continuity model of the estimate.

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

from gempy_plugins.property_estimation.gaussian_fields import (
    GaussianCovariance, GaussianFieldSimulator,
)
from gempy_plugins.property_estimation.realizations import (
    PropertyRealizations, spawn_unit_seeds,
)
from gempy_plugins.property_estimation.tonnage import grade_tonnage_curve
from gempy_plugins.property_estimation.transforms import NormalScoreTransform

# %%
# The reporting helpers, the example project and its choices:

# %%
from gempy_plugins.resource_reporting import (
    PanelScheme, panel_intervals, plot_grade_tonnage, plot_panel_intervals,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION,
    copper_project,
)
from gempy_plugins.resource_reporting.panels import panel_means
from gempy_plugins.resource_reporting.plotting import SERIES_COLORS, section_slice

# sphinx_gallery_start_ignore
pd.set_option('display.max_colwidth', None)  # show the full text of every table cell
# sphinx_gallery_end_ignore

project = copper_project(upto='estimate')
block_model = project.block_model

# %%
# The choices that this page reads from the project:

# %%
shown = ['nugget_fraction', 'length_scale_m', 'n_frequencies', 'basis_seed',
         'master_seed', 'n_realizations', 'cap_pct', 'panel_reblock', 'panel_level',
         'cutoff_pct', 'gt_cutoffs_pct']
pd.DataFrame({'value': {name: CHOICES[name] for name in shown}})

# %%
# The normal-score transform
# --------------------------
# Gaussian simulation needs Gaussian data. The normal-score transform matches the
# quantiles of the grades to those of a standard normal distribution, per domain and
# with the declustering weights. Read the right panel as a Q-Q plot. Scores beyond the
# table are clamped at the lowest and highest composite (in the west block, the cap).
# No realization is richer than the richest composite.

# %%
# One transform per domain, fitted to its composites and weights:

# %%
transforms = {
    label: NormalScoreTransform.fit(sample.values, sample.weights)
    for label, sample in project.by_domain.items()
}

# %%
# The size of each table, its range and the tails that clamp the scores beyond it:

# %%
pd.DataFrame(
    {
        label: {
            'composites': len(t.values),
            'lowest Cu (%)': t.values[0],
            'highest Cu (%)': t.values[-1],
            'lower tail (%)': t.tails[0],
            'upper tail (%)': t.tails[1],
        }
        for label, t in transforms.items()
    }
).T.astype({'composites': int}).round(3)

# %%
# The declustered distribution of the composites (left) and the transform curve that
# maps a normal score back to a grade (right):

# %%
scores = np.linspace(-4., 4., 161)
fig, (ax_cdf, ax_qq) = plt.subplots(1, 2)
for label, t in transforms.items():
    color, short = DOMAIN_COLORS[label], label.split(', ')[-1]
    ax_cdf.step(t.values, np.cumsum(t.weights), where='post', color=color, label=label)
    ax_qq.plot(t.scores, t.values, 'o', ms=3, color=color, label=f"{short}: table")
    ax_qq.plot(scores, t.back(scores), color=color, lw=1,
               label=f"{short}: back-transform")
ax_cdf.set(xlabel='capped Cu (%)', ylabel='declustered cumulative probability (-)',
           title='Declustered distribution of composites')
ax_qq.set(xlabel='normal score (-)', ylabel='capped Cu (%)',
          title='Grade against normal quantile')
ax_cdf.legend(loc='lower right')
ax_qq.legend(loc='upper left')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 4.5)  # two panels side by side need a wider figure
# sphinx_gallery_end_ignore

# %%
# Conditional realizations on the known-mean path
# -----------------------------------------------
# Normal scores have mean 0 and variance 1 by construction, so the simulation uses that
# known mean. An unknown mean would inflate the variance and pile values into the
# clamped tails. The nugget is a share of the total variance: the structured covariance
# carries ``1 - nugget_fraction`` and the nugget is noise at the composites. The
# realizations are the structured field at cell centres, with no nugget added back.

# %%
# The simulation of one domain: condition the Gaussian field on the transformed
# composites, then draw the realizations of the scores.

# %%
structured = GaussianCovariance(
    CHOICES['length_scale_m'], 1. - CHOICES['nugget_fraction'])


def simulate_domain(label, seed):
    """Conditioned field and score draws of one domain."""
    engine = project.engines[label]
    simulator = GaussianFieldSimulator(
        engine['embedding'], structured, dtype='float64',
        n_frequencies=CHOICES['n_frequencies'], basis_seed=CHOICES['basis_seed'],
    )
    conditioned = simulator.condition(
        engine['nodes'], transforms[label].forward(project.by_domain[label].values),
        mean=0., noise_variance=CHOICES['nugget_fraction'],
    )
    return conditioned, conditioned.simulate(
        realizations=CHOICES['n_realizations'], seed=seed)

# %%
# One seed per domain, spawned from the master seed. The grades are the back-transformed
# scores, stacked into one set of realizations over the whole block model:

# %%
seeds = spawn_unit_seeds(CHOICES['master_seed'], len(project.domains))
latent, parts = {}, []
for label, seed in zip(project.domains, seeds):
    latent[label] = simulate_domain(label, seed)
    parts.append(PropertyRealizations.from_conditional_gaussian(
        latent[label][1], n_cells=block_model.n_cells,
        transform=transforms[label], name='cu',
    ))
realizations = PropertyRealizations.combine(parts, name='cu')
pd.Series({
    'realizations': realizations.values.shape[0],
    'cells (point support at cell centres)': realizations.values.shape[1],
    'seeds, one per domain': str(seeds),
}, name='value').to_frame()

# %%
# Four realizations beside their mean (the e-type) and the estimate of page 5. Each is
# as variable as the deposit could be; their mean and the estimate are both smooth.
# The dashed line is the fault-block boundary, x = 52 m (see page 2).

# %%
samples = project.lower_samples.xyz
etype = realizations.mean()
layer = section_slice(block_model, etype, SECTION)[1].coordinate  # drawn layer (m)
near = np.abs(samples[:, 1] - layer) <= SAMPLE_WINDOW_M  # composites on the section
panels_shown = [(f"realization {r}", realizations.values[r]) for r in range(4)]
panels_shown += [('e-type mean of 64 realizations', etype),
                 ('estimate (e05)', block_model.fields['cu'])]

# %%
# The six sections share one colour scale, from 0 to the cap:

# %%
fig, axes = plt.subplots(2, 3, sharex=True, sharey=True)
for ax, (title, values) in zip(axes.flat, panels_shown):
    array, section = section_slice(block_model, values, SECTION)
    image = ax.imshow(array, origin='lower', extent=section.extent,
                      vmin=0., vmax=CHOICES['cap_pct'])
    ax.scatter(samples[near, 0], samples[near, 2], s=6, c='k',
               label=f"composites within {SAMPLE_WINDOW_M:g} m")
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8,
               label='fault-block boundary')
    ax.set(title=title, facecolor='#e6e6e6')
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 7.)  # six sections need a larger figure
for ax in axes[1]:
    ax.set_xlabel('x (m)')
for ax in axes[:, 0]:
    ax.set_ylabel('z (m)')
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center',
           ncols=2)
# sphinx_gallery_end_ignore
fig.colorbar(image, ax=axes, label='Cu (%)', shrink=.8)
fig.suptitle(f"Simulated Cu, {section.label}; grey: outside the lower unit")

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
rows = {}
for label, (conditioned, _) in latent.items():
    engine = project.engines[label]
    cells = engine['embedding'].node_indices
    shortcut = transforms[label].back(conditioned.moments().mean.numpy())
    rows[label] = {
        'declustered composites (%)': engine['mean'],
        'estimate (%)': np.nanmean(block_model.fields['cu'][cells]),
        'e-type (%)': etype[cells].mean(),
        'back-transformed score mean (%)': shortcut.mean(),
        'largest cell difference (%)': np.abs(shortcut - etype[cells]).max(),
    }
pd.DataFrame(rows).T.round(3)

# %%
# What the realizations reproduce
# -------------------------------
# First, each realization's distribution over a domain's cells against the composites.
# Second, semivariance of the simulated scores against embedding distance (the engine's
# metric) and the assumed model. Both show the structured field, without the nugget, so
# the tails are thinner than the composites'. West, the realizations exceed the model
# beyond 10 m, as the composites do (page 4); the model is assumed, not fitted. East,
# the scores vary less than the structured share: both parts listed in the table below
# are smaller than in the west. A domain one to two practical ranges (22 m) across is a
# small sample.

# %%
# The distribution of each realization over the cells of a domain (thin lines), against
# the declustered composites (black):

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, label in zip(axes, latent):
    cells = project.engines[label]['embedding'].node_indices
    values = np.sort(realizations.values[:, cells], axis=1)
    curves = ax.plot(values.T, np.linspace(0, 1, values.shape[1]),
                     color=DOMAIN_COLORS[label], lw=.5, alpha=.3)
    curves[0].set_label('realizations (cells)')
    t = transforms[label]
    ax.step(t.values, np.cumsum(t.weights), where='post', color='k',
            label='composites (declustered)')
    ax.set(xlabel='Cu (%)', title=label)
    ax.legend(loc='lower right')
axes[0].set_ylabel('cumulative probability (-)')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 4.5)  # two panels side by side need a wider figure
# sphinx_gallery_end_ignore

# %%
# The semivariance of the simulated scores is estimated from 20000 random pairs of
# nodes, per realization, in lag classes of 2 m of embedding distance:

# %%
rng = np.random.default_rng(0)  # picks node pairs (not a modelling choice)
lags = np.arange(0., 32., 2.)
centres = 0.5 * (lags[1:] + lags[:-1])


def experimental_semivariance(embedding, scores, n_pairs=20000):
    """Semivariance of the scores per lag class, one row per realization."""
    i, j = rng.integers(0, len(embedding.node_indices), size=(2, n_pairs))
    h = np.linalg.norm(embedding.coordinates[i] - embedding.coordinates[j], axis=1)
    gamma = 0.5 * (scores[:, i] - scores[:, j]) ** 2
    bins = np.digitize(h, lags)
    return np.array([[g[bins == b].mean() for b in range(1, len(lags))] for g in gamma])


semivariance = {
    label: experimental_semivariance(
        project.engines[label]['embedding'], draws.values.numpy())
    for label, (_, draws) in latent.items()
}

# %%
# The range over the realizations (band) and their mean, against the assumed model
# without the nugget (dashed):

# %%
fig, axes = plt.subplots(1, 2)
for ax, (label, experimental) in zip(axes, semivariance.items()):
    color = DOMAIN_COLORS[label]
    ax.fill_between(centres, experimental.min(0), experimental.max(0), color=color,
                    alpha=.25, label='min-max over realizations')
    ax.plot(centres, experimental.mean(0), 'o-', ms=3, color=color, label='mean')
    ax.plot(centres, structured.variance - structured(centres), 'k--',
            label='assumed model (structured)')
    ax.set(xlabel='embedding distance (m, geological coordinates)',
           ylabel='semivariance of scores (-)', title=label)
    ax.legend(loc='upper left')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 4.5)  # two panels side by side need a wider figure
# sphinx_gallery_end_ignore

# %%
# The variance of the simulated scores, against the structured share and its two parts:
# the mean conditional variance and the variance of the conditional mean.

# %%
rows = {}
for label, (conditioned, draws) in latent.items():
    moments = conditioned.moments()
    rows[label] = {
        'variance of simulated scores': draws.values.numpy().var(),
        'structured share': 1. - CHOICES['nugget_fraction'],
        'mean conditional variance': moments.variance.numpy().mean(),
        'variance of the conditional mean': moments.mean.numpy().var(),
    }
pd.DataFrame(rows).T.round(2)

# %%
# Panel intervals
# ---------------
# Like the estimate, a realization gives a cell-centre value used as the grade of the
# 4 m cell (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`). That
# point support varies more than any mined volume, so uncertainty is reported on panels
# of 3 x 3 x 3 cells (12 m). A panel's grade is the tonnage-weighted mean of its
# cells; its interval is the central ``panel_level`` range of the 64 panel grades
# (``T1-4.4(i)``). The crosses are the true panel grades, only known because the
# deposit is synthetic. The richest lie far above their intervals: the cap and the
# clamped tail rule them out.

# %%
scheme = PanelScheme(reblock=CHOICES['panel_reblock'])
intervals = panel_intervals(
    realizations, block_model, scheme, CHOICES['panel_level'],
    domain=project.lower_group,
)
true_panel = panel_means(project.truth.grade[None, :], intervals.panels)[0][0]
pd.DataFrame([
    {'item': item.item_id, 'summary': item.summary} for item in intervals.to_evidence()
])

# %%
# The 64 panel grades give each panel its interval; the crosses mark the synthetic
# truth:

# %%
_ = plot_panel_intervals(
    intervals, truth=true_panel, variable='cu', unit='%',
    caption='Simulated 90 % intervals of 12 m panel grades; '
            'crosses are the synthetic truth.',
)

# %%
# Coverage against the nominal level (synthetic only)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Only a synthetic deposit lets us count how often the truth falls inside the interval.
# Coverage below the nominal level is expected here: the grades were capped, the
# normal-score tails are clamped at the data range, and the variogram and the geology
# are fixed. The series' evaluation found 0.79 to 0.86 at nominal 0.9 over 30
# synthetic deposits (``gempy_plugins/resource_reporting/evaluation/RESULTS.md``,
# section M1); this one falls lower. One deposit gives a noisy count: neighbouring
# panels err together.

# %%
levels = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])  # levels of the check only
cell_truth = project.truth.grade
inside_lower = np.isfinite(realizations.values[0])
truth_inside = cell_truth[inside_lower]
panel_cover, cell_cover = [], []
for level in levels:
    by_level = panel_intervals(realizations, block_model, intervals.panels, level)
    panel_cover.append(by_level.contains(true_panel).mean())
    lo, hi = realizations.quantile([(1 - level) / 2, (1 + level) / 2])[:, inside_lower]
    cell_cover.append(np.mean((lo <= truth_inside) & (truth_inside <= hi)))
n_draws = realizations.n_realizations

# %%
# Coverage against the nominal level, with the slight shortfall that a finite number
# of draws gives even for a perfect model (dotted):

# %%
fig, ax = plt.subplots()
ax.plot(levels, levels, 'k--', lw=.8, label='nominal')
ax.plot(levels, levels * (n_draws - 1) / (n_draws + 1), 'k:', lw=.8,
        label=f"expected from {n_draws} draws")
ax.plot(levels, panel_cover, 'o-', color=SERIES_COLORS[2],
        label=f"panels ({intervals.n_panels})")
ax.plot(levels, cell_cover, 's-', color=SERIES_COLORS[1],
        label=f"cells ({int(inside_lower.sum())})")
ax.set(xlabel='nominal interval level (-)', ylabel='share containing the truth (-)',
       title='Coverage of the true grade (synthetic only)')
ax.grid(True)
_ = ax.legend()

# %%
# Grade-tonnage curves and support
# --------------------------------
# The estimate is smoothed towards the domain mean (page 5). Against the true cell
# grades (synthetic only), it gives more tonnes at a lower grade above the 0.4 %
# cut-off, below the mean. Above a high cut-off it gives fewer. The realizations carry
# no nugget, so at cell support they are smoother than the truth too; panels average
# more of it away. The uncapped truth runs to higher grades.

# %%
# Four grade-tonnage curves: the estimate, the realizations at cell support, the same
# realizations averaged over panels, and the synthetic truth at cell support.

# %%
cutoffs = np.asarray(CHOICES['gt_cutoffs_pct'])
HIGH_CUTOFF_PCT = 1.5  # a high cut-off for the comparison table, for illustration only
lower_cells = block_model.domain_volume_fraction(project.lower_group) > 0
panel_values = intervals.panels.broadcast(
    panel_means(realizations.values, intervals.panels)[0])
as_panels = PropertyRealizations(
    panel_values, realizations.domain_keys, realizations.seeds, name='cu')
truth = PropertyRealizations(
    cell_truth[None, :], realizations.domain_keys, realizations.seeds[:1], name='cu')

# %%
# The curves, from the estimate and from each set of realizations:

# %%
curves = [grade_tonnage_curve(
    block_model, lower_cells, 'cu', cutoffs, domain=project.lower_group)]
curves += [
    grade_tonnage_curve(block_model, lower_cells, 'cu', cutoffs, realizations=r,
                        domain=project.lower_group)
    for r in (realizations, as_panels, truth)
]

# %%
# ``plot_grade_tonnage`` draws the first three; we add the synthetic truth and the
# cut-off:

# %%
fig, (ax_t, ax_g) = plot_grade_tonnage(
    curves[:3], labels=['estimate', 'realizations, cells', 'realizations, panels'])
for ax, values in ((ax_t, curves[3].tonnes[0]), (ax_g, curves[3].grade[0])):
    ax.plot(cutoffs, values, 'k--', lw=1.2, label='truth, cells (synthetic only)')
    ax.axvline(CHOICES['cutoff_pct'], color='k', lw=.8, ls=':',
               label=f"cut-off {CHOICES['cutoff_pct']} %")
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 7)  # two stacked panels, with the legend beside them
ax_t.legend(loc='upper left', bbox_to_anchor=(1.02, 1.))
# sphinx_gallery_end_ignore

# %%
# At the 0.4 % cut-off and at a high cut-off, the tonnes and the grade of each result.
# The range of tonnes over the realizations is shown for the cells and the panels.

# %%
def comparison_row(cutoff, name, curve):
    """Tonnes (kt) and grade of one curve above one cut-off."""
    k = int(np.flatnonzero(np.isclose(cutoffs, cutoff))[0])
    tonnes = np.atleast_2d(curve.tonnes)[:, k] / 1e3
    return {'cut-off (% Cu)': cutoff, 'result': name, 'tonnes (kt)': tonnes.mean(),
            'grade (% Cu)': np.nanmean(np.atleast_2d(curve.grade)[:, k]),
            'lowest tonnes (kt)': tonnes.min(), 'highest tonnes (kt)': tonnes.max()}


names = ['estimate', 'cells', 'panels', 'synthetic truth']
pd.DataFrame([
    comparison_row(cutoff, name, curve)
    for cutoff in (CHOICES['cutoff_pct'], HIGH_CUTOFF_PCT)
    for name, curve in zip(names, curves)
]).round(2)

# %%
# Which result feeds the statement
# --------------------------------
# The statement reports the **estimate** of
# :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`, with tonnes from
# the block model. It is one reproducible figure per cell, built from the capped grades
# with an unknown local mean. The realizations do not replace it: they measure how far
# it may be off, per panel, and they feed the panel indicators of
# :ref:`sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py`.
# A cut-off on a smoothed estimate selects differently from a cut-off on mined panels.

# %%
# Choices made here
# -----------------
# * Normal-score transform per domain, declustering-weighted, tails at the data range.
# * Known-mean simulation of the scores; structured share ``1 - nugget_fraction``.
# * 64 realizations from ``master_seed``, one seed per domain.
# * Panels of 3 x 3 x 3 cells; 90 % intervals (an industry convention, for
#   illustration only).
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

# sphinx_gallery_thumbnail_number = 2
