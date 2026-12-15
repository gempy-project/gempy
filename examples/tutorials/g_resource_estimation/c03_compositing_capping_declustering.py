"""
3. Compositing, capping and declustering
========================================

Before any estimate, the Competent Person (CP) turns raw assay intervals into
statistics that can be trusted. This page composites the samples to equal length,
looks at the grades of each domain, caps the upper tail and computes declustering
weights. Each step is a choice the CP records, because each one changes the grades
that reach the statement.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (compositing, capping, declustering and the
                       shared synthetic project), ``torch`` (the spectral field behind
                       the synthetic truth), ``scipy`` (normal quantiles of the
                       probability plot), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='samples')`` rebuilds the drillhole tables of two campaigns
   and their desurveyed samples
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), and the
   CP's GemPy model with its two mineralised domains, the ``lower`` unit west and
   east of the fault
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`).
   Page 2 came first, so that the geology and the block model are known before the
   sample statistics. It borrowed the composites built here, for their density
   measurements and positions; this page builds and explains them.
"""

# %%
# Rebuild the project up to the samples
# -------------------------------------
# The helper rebuilds the drillhole tables, the samples and the GemPy model. We print
# the choices used here; compositing, the pooled cap and per-domain statistics follow.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtri

from gempy_plugins.property_estimation.capping import cap, capping_diagnostics
from gempy_plugins.property_estimation.compositing import composite
from gempy_plugins.property_estimation.declustering import (
    cell_declustering_weights, declustered_mean, declustering_curve)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, WEST, copper_project)

p = copper_project(upto='samples')
COLORS = {**DOMAIN_COLORS, 'pooled': '#4d4d4d'}   # the series domain colours; grey for the pooled unit
for name in ('composite_length_m', 'composite_min_fraction', 'cap_candidates_pct', 'cap_pct', 'decluster_cell_m',
             'decluster_curve_m'):
    print(f"{name:<24} {CHOICES[name]}")
print(f"{p}, {len(p.samples)} assay intervals")

# %%
# Compositing at domain contacts
# ------------------------------
# Assay intervals differ in length, so a plain mean would weigh a long interval like a
# short one. Compositing cuts each hole into equal lengths and averages the grade over
# each, weighted by length. Composites break at every change of logged unit, so none
# mixes the ``lower`` unit with waste. A short residual is merged into the previous
# composite or dropped; the length and that rule are the CP's choices (``T1-4.2(ii)``).

# %%
composites, compositing_report = composite(p.samples, CHOICES['composite_length_m'],
                                           min_fraction=CHOICES['composite_min_fraction'],
                                           break_on_domain=True, weight_by='length')
print(compositing_report.to_evidence()[0].summary)

# %%
# Each composite takes the domain of the cell holding its midpoint, as page 2 explains.
# Only Cu of the ``lower`` unit is assayed, so the conditioning data keep those only.

# %%
raw = p.geo_model.solutions.raw_arrays
uncapped = composites.to_conditioning_data('cu')   # rows without a Cu assay are dropped
uncapped.assign_domains(p.geo_model, raw.lith_block, raw.fault_block)
fault_of = np.full(len(composites), -1)
fault_of[np.isfinite(composites.variables['cu'])] = uncapped.fault_id
grades = {label: uncapped.for_domain(key).values for label, key in p.domains.items()}
grades['pooled'] = uncapped.for_domain(p.lower_group).values
for label, values in grades.items():
    print(f"{label:<24} {len(values):>3} composites, mean {values.mean():.3f} %, "
          f"CV {values.std() / values.mean():.2f}, max {values.max():.2f} %")

# %%
# One hole, down the hole
# -----------------------
# Hole ``B-DH005`` crosses the fault inside the ``lower`` unit. Left: the logged unit.
# Right: the 2.5 m assays (thin grey steps) and the composites (thick bars), coloured
# by the domain of their midpoint. Composites restart at each logged contact. The
# 35-40 m composite straddles the fault; its midpoint is west of the crossing, so it
# counts in the west block. Here the west composites are poorer than the east ones,
# the reverse of the domain means below: one hole is not typical of its domain.

# %%
HOLE = 'B-DH005'
UNIT_COLORS = {p.units.index(e.name) + 1: e.color   # the GemPy element colours, as on page 1
               for e in p.geo_model.structural_frame.structural_elements if e.name in p.units}
in_hole = p.samples.hole_id == HOLE
collar = np.array([p.tables['collar'][axis][p.tables['collar']['hole_id'] == HOLE][0] for axis in 'xyz'])
crossing = p.campaigns['B-'].contacts['fault'][list(p.campaigns['B-'].tables['collar']['hole_id']).index(HOLE[2:])]
fault_depth = np.linalg.norm(crossing - collar)   # straight hole: along-hole depth of the logged fault crossing

fig, (ax_log, ax_cu) = plt.subplots(1, 2, figsize=(7.5, 6), sharey=True, width_ratios=(1, 5),
                                    layout='constrained')
for top, bottom, unit in zip(p.samples.from_[in_hole], p.samples.to[in_hole], p.samples.logged_domain[in_hole]):
    ax_log.axhspan(top, bottom, color=UNIT_COLORS[int(unit)], lw=0)
ax_log.set(xticks=[], ylabel='Depth along hole (m)', title='Logged unit')
ax_log.legend(handles=[matplotlib.patches.Patch(color=UNIT_COLORS[p.units.index(name) + 1], label=name)
                       for name in ('upper', 'lower', 'basement')], loc='lower center', bbox_to_anchor=(0.5, -0.2),
              fontsize=8, frameon=False)
ax_cu.stairs(p.samples.variables['cu'][in_hole], np.r_[p.samples.from_[in_hole], p.samples.to[in_hole][-1]],
             orientation='horizontal', color='0.6', lw=1, label='2.5 m assays')
for row in np.flatnonzero((composites.hole_id == HOLE) & (fault_of >= 0)):
    label = list(p.domains)[fault_of[row]]
    ax_cu.plot([composites.variables['cu'][row]] * 2, [composites.from_[row], composites.to[row]],
               color=COLORS[label], lw=4, solid_capstyle='butt', label=f'{CHOICES["composite_length_m"]:g} m '
               f'composite, {label}')
for ax in (ax_log, ax_cu):
    ax.axhline(fault_depth, color='k', ls='--', lw=1)
ax_cu.text(ax_cu.get_xlim()[1], fault_depth, ' logged fault crossing', va='bottom', ha='right', fontsize=8)
unique = {label: handle for handle, label in zip(*ax_cu.get_legend_handles_labels())}
ax_cu.legend(unique.values(), unique.keys(), loc='lower right', fontsize=8)
ax_cu.set(xlabel='Cu (%)', title=f'Hole {HOLE}: assays and composites')
_ = ax_cu.set_ylim(p.samples.to[in_hole].max(), 0)   # depth increases downwards

# %%
# Grades per domain
# -----------------
# The west block is more than twice as rich as the east block. On a logarithmic axis
# the skewed, roughly lognormal shape of base-metal grades shows clearly. The candidate
# caps sit far above every east-block composite.

# %%
bins = np.geomspace(0.05, 5.0, 31)   # CP-defined for this synthetic example (display bins only)
LOG_TICKS = (0.05, 0.1, 0.2, 0.5, 1, 2, 5)
fig, ax = plt.subplots(figsize=(7.5, 4), layout='constrained')
for label in (WEST, EAST):
    ax.hist(grades[label], bins=bins, histtype='stepfilled', alpha=0.45, color=COLORS[label],
            label=f'{label} (n = {len(grades[label])})')
    ax.axvline(grades[label].mean(), color=COLORS[label], lw=2, label=f'mean {grades[label].mean():.2f} %')
for k, candidate in enumerate(CHOICES['cap_candidates_pct']):
    ax.axvline(candidate, color='k', lw=1, ls=':', label='candidate caps' if k == 0 else None)
ax.set(xscale='log', xlabel='Cu of the composites (%, log scale)', ylabel='Number of composites',
       title='Composite grades per domain, before capping', xticks=LOG_TICKS, xticklabels=[f'{t:g}' for t in LOG_TICKS])
_ = ax.legend(fontsize=8, loc='upper left')

# %%
# Capping: diagnostics before a decision
# --------------------------------------
# A few very high grades can carry much of the metal and spread it far in the estimate.
# Capping (top-cutting) replaces every grade above a cap with the cap. There is no
# default cap: ``capping_diagnostics`` compares candidates without applying any, for
# the pooled ``lower`` unit and for each fault block.

# %%
for label, values in grades.items():
    diagnostics = capping_diagnostics(values, candidates=CHOICES['cap_candidates_pct'])
    effects = ', '.join(f"{c:g} %: {e['n_capped']} capped, {100 * e['metal_removed_fraction']:.1f} % metal "
                        f"(P{100 * e['quantile']:.0f})" for c, e in diagnostics.candidates.items())
    print(f"{label:<24} P95 {diagnostics.metadata['percentiles']['95']:.2f} % | {effects}")

# %%
# Two plots support the choice. A log-probability plot draws each sorted grade on a
# normal-quantile axis; a lognormal population plots as a straight line. A break or
# isolated points in the upper tail suggest a cap. The second plot shows metal removed.

# %%
sweep = np.linspace(1.0, 3.0, 41)   # CP-defined for this synthetic example (caps scanned for the plot)
probability_ticks = np.array([0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98])
fig, (ax_prob, ax_metal) = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
for label, values in grades.items():
    order = np.sort(values)
    plotting_position = (np.arange(len(order)) + 0.5) / len(order)
    ax_prob.plot(order, ndtri(plotting_position), 'o' if label != 'pooled' else '-', ms=4, color=COLORS[label],
                 label=label, zorder=2 if label != 'pooled' else 1)
    removed = [capping_diagnostics(values, candidates=[c]).candidates[c]['metal_removed_fraction'] for c in sweep]
    ax_metal.plot(sweep, 100 * np.asarray(removed), color=COLORS[label], lw=2, label=label)
for ax in (ax_prob, ax_metal):
    for candidate in CHOICES['cap_candidates_pct']:
        chosen = candidate == CHOICES['cap_pct']
        ax.axvline(candidate, color='k', lw=1.5 if chosen else 0.8, ls='-' if chosen else ':')
ax_prob.set(xscale='log', xlabel='Cu (%, log scale)', ylabel='Cumulative probability',
            xticks=LOG_TICKS, xticklabels=[f'{t:g}' for t in LOG_TICKS],
            yticks=ndtri(probability_ticks), yticklabels=[f'{q:g}' for q in probability_ticks],
            title='Log-probability plot; lines: candidate caps')
ax_metal.set(xlabel='Cap (%)', ylabel='Metal removed (%)', title='Metal removed by a cap (solid line: chosen)')
ax_prob.legend(fontsize=8, loc='upper left')
_ = ax_metal.legend(fontsize=8)

# %%
# The CP's decision: one cap on the pooled unit
# ---------------------------------------------
# The cap is judged on the pooled ``lower`` unit, a CP decision for this synthetic
# example. Pooling hides that the domains differ: their declustered means, computed
# below, are about 1.17 % (west) and 0.45 % (east). Every composite above the candidate
# caps is in the west block, so the chosen cap acts there only. A CP could instead read
# one cap per domain from its own tail. Both are defensible; the decision and its basis
# go into the record (``T1-4.2(ii)``). The helper and this series use the pooled cap.

# %%
logged = composites.logged_domain.astype(int)
cu_lower = np.where(logged == p.lower, composites.variables['cu'], np.nan)
composites.variables['cu_cap'], capping_report = cap(cu_lower, CHOICES['cap_pct'])
print(capping_report.to_evidence()[0].summary)
west_effect = capping_diagnostics(grades[WEST], candidates=[CHOICES['cap_pct']]).candidates[CHOICES['cap_pct']]
print(f"The cap is the P{100 * capping_report.metadata['cap_quantile']:.0f} of the pooled unit; in the west block "
      f"alone it removes {100 * west_effect['metal_removed_fraction']:.1f} % of the metal")

# %%
# Declustering
# ------------
# The six infill holes form a cluster that a plain mean would let dominate. Cell
# declustering lays a coarse grid of *declustering cells* (not the 4 m cells of the
# block model) over the composites. Each composite gets the weight ``1 / (L n)``: ``L``
# occupied declustering cells, ``n`` composites in its own. The weights sum to 1 per
# domain. Domains are declustered separately, so the infill does not borrow weight
# across the fault. The declustering cell size is the CP's choice: about the regular
# hole spacing horizontally, half of it vertically. The grid origin matters too, so we
# also print the mean over shifted origins.

# %%
N_ORIGINS, ORIGIN_SEED = 25, 3   # CP-defined for this synthetic example (shifted grid origins, comparison only)
data = composites.to_conditioning_data('cu_cap')
data.assign_domains(p.geo_model, raw.lith_block, raw.fault_block)
by_domain = {}
for label, key in p.domains.items():
    subset = data.for_domain(key)
    subset.weights = cell_declustering_weights(subset.xyz, CHOICES['decluster_cell_m'])   # one origin
    by_domain[label] = subset
    shifted = cell_declustering_weights(subset.xyz, CHOICES['decluster_cell_m'], n_offsets=N_ORIGINS, seed=ORIGIN_SEED)
    print(f"{label:<24} capped grades: naive mean {subset.values.mean():.3f} %, declustered "
          f"{declustered_mean(subset.values, subset.weights):.3f} % (one origin), "
          f"{declustered_mean(subset.values, shifted):.3f} % ({N_ORIGINS} origins)")

# %%
# The map shows each composite in plan, coloured by its weight relative to a plain mean
# (1: the same weight). Most infill composites, near the centre, get less than 1. The
# declustering cells are 3-D: a composite alone in its 10 m slice gets a large weight
# even there. The line at x = 52 m is the fault-block boundary (see page 2).

# %%
fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
relative = np.concatenate([len(s) * s.weights for s in by_domain.values()])
norm = matplotlib.colors.LogNorm(vmin=relative.min(), vmax=relative.max())
for (label, subset), marker in zip(by_domain.items(), ('o', 's')):
    points = ax.scatter(subset.x, subset.y, c=len(subset) * subset.weights, cmap='viridis', norm=norm, s=45,
                        marker=marker, edgecolors=COLORS[label], linewidths=1.2, label=label)
fault_xy = np.concatenate([c.contacts['fault'] for c in p.campaigns.values()])
ax.plot(fault_xy[:, 0], fault_xy[:, 1], 'kx', ms=7, label='logged fault crossings')
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1, label='fault-block boundary')
ax.set(xlabel='x (m)', ylabel='y (m)', aspect='equal', xlim=(0, 100), ylim=(0, 40),
       title='Declustering weights of the composites, in plan')
colorbar = fig.colorbar(points, ax=ax, shrink=0.6, label='Weight relative to\nequal weighting (-)')
colorbar.set_ticks([0.5, 1, 2, 4], labels=['0.5', '1', '2', '4'])
colorbar.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
_ = ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncols=2, frameon=False)

# %%
# The declustering curve
# ----------------------
# The declustered mean depends on the cell size. Very small cells leave the weights
# equal; a cell larger than the domain merges everything again. The curves use the
# sizes of ``decluster_curve_m`` with the 2:1 shape of the chosen cell. With about 50
# composites per domain the one-origin curve jumps as the grid moves across holes;
# shifted origins (dashed) show the trend. The chosen weights use one origin, as in the
# helper. Every declustered mean of the series carries this origin sensitivity. In the
# east the mean is about 0.45 % with one origin against 0.47 % over 25 (printed above).
#
# The infill samples lower grades in the west and higher grades in the east, so
# declustering raises the west mean and lowers the east mean. The usual rule, the size
# at the lowest mean, suits infill in high grade only. Here the CP ties the size to the
# 20 m regular spacing, as the helper does.

# %%
shape = np.asarray(CHOICES['decluster_cell_m']) / CHOICES['decluster_cell_m'][0]   # 1 : 1 : 0.5
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
for ax, (label, subset) in zip(axes, by_domain.items()):
    candidates = [size * shape for size in CHOICES['decluster_curve_m']]
    sizes, means = declustering_curve(subset.xyz, subset.values, candidates)
    _, smooth = declustering_curve(subset.xyz, subset.values, candidates, n_offsets=N_ORIGINS, seed=ORIGIN_SEED)
    ax.plot(sizes[:, 0], means, 'o-', color=COLORS[label], label='declustered mean, one origin')
    ax.plot(sizes[:, 0], smooth, '--', color=COLORS[label], label=f'mean over {N_ORIGINS} shifted origins')
    ax.axhline(subset.values.mean(), color='k', ls=':', label='naive mean')
    ax.plot(CHOICES['decluster_cell_m'][0], declustered_mean(subset.values, subset.weights), '*', ms=16,
            color='k', label='chosen declustering cell {:g} x {:g} x {:g} m'.format(*CHOICES['decluster_cell_m']))
    ax.set(xlabel='Horizontal declustering cell size (m; vertical size is half)', ylabel='Mean Cu, capped (%)',
           title=label)
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, fontsize=8)
_ = fig.suptitle('Declustering curves per domain (line colour: domain)')

# %%
# Choices made here
# -----------------
# * 5 m composites, breaking at logged contacts, in the domain of their midpoint
#   cell; short residuals merged (``composite_length_m``, ``composite_min_fraction``).
# * One 2.1 % Cu cap judged on the pooled ``lower`` unit; it acts on the west block
#   only (``cap_pct``, ``cap_candidates_pct``).
# * Cell declustering per domain, 20 x 20 x 10 m declustering cells and one grid
#   origin (``decluster_cell_m``); the curve sizes (``decluster_curve_m``).
# * Display only: histogram bins, scanned caps and the 25 shifted origins.

# %%
# With real data
# --------------
# * The composite length follows sample lengths, cell size and selectivity.
# * Caps are judged per domain, with the position of the high grades and the metal
#   at risk; limiting the reach of high grades is an alternative.
# * Check why the infill was drilled: infill in high grade lowers the declustered
#   mean, infill in low grade raises it.
# * QA/QC of the assays comes first and is outside this package.

# %%
# Exercises
# ---------
# * Lower ``CHOICES['cap_pct']`` to 1.0 %. The cap now reaches the east block too:
#   how much metal does it remove in each domain?
# * Composite to 2.5 m (``composite_length_m``) and redraw the hole and the
#   histogram. Which statistics change most?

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
