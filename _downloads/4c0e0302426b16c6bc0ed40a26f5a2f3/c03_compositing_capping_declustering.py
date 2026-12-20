"""
3. Compositing, capping and declustering
========================================

Before any estimate, the Competent Person (CP) turns raw assay intervals into
statistics that can be trusted. This page composites the samples to equal length,
looks at the grades of each domain, caps the upper tail and computes declustering
weights. Each step is a choice the CP records, because each one changes the grades
that reach the statement.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 1 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (compositing, capping, declustering and
   the shared synthetic project), ``torch`` (the spectral field behind the synthetic
   truth), ``scipy`` (normal quantiles of the probability plot), ``matplotlib``
   (figures)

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
# The helper rebuilds the drillhole tables, the samples and the GemPy model. We show
# the choices used here; compositing, the pooled cap and per-domain statistics follow.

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
from matplotlib.colors import LogNorm
from scipy.special import ndtri

from gempy_plugins.property_estimation.capping import cap, capping_diagnostics
from gempy_plugins.property_estimation.compositing import composite
from gempy_plugins.property_estimation.declustering import (
    cell_declustering_weights, declustered_mean, declustering_curve,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, WEST, copper_project,
)
# sphinx_gallery_start_ignore
# Plumbing for the figures below; it runs but is not shown on the page.
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

LOG_TICKS = (0.05, 0.1, 0.2, 0.5, 1, 2, 5)  # Cu (%) ticks of the log axes
PROBABILITY_TICKS = np.array([0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98])


def hole_axes(depth):
    """A narrow log track and a wide Cu panel sharing depth, increasing downwards."""
    fig, (ax_log, ax_cu) = plt.subplots(1, 2, figsize=(7.5, 6), sharey=True,
                                        width_ratios=(1, 5))
    ax_log.set(xticks=[], ylabel='Depth along hole (m)', title='Logged unit')
    ax_cu.set(xlabel='Cu (%)', title=f'Hole {HOLE}: assays and composites')
    ax_cu.set_ylim(depth, 0)  # depth increases downwards
    return fig, (ax_log, ax_cu)


def add_hole_legends(ax_log, ax_cu, fault_depth):
    """Unit legend under the log, the fault label, and one legend entry per label."""
    units = [Patch(color=UNIT_COLORS[project.units.index(name) + 1], label=name)
             for name in ('upper', 'lower', 'basement')]
    ax_log.legend(handles=units, loc='upper center', bbox_to_anchor=(0.5, -0.02),
                  fontsize=8)
    ax_cu.text(ax_cu.get_xlim()[1], fault_depth, ' logged fault crossing',
               va='bottom', ha='right', fontsize=8)
    handles, labels = ax_cu.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax_cu.legend(unique.values(), unique.keys(), loc='lower right', fontsize=8)


def plain_log_ticks(ax):
    """Plain-number tick labels on a logarithmic Cu axis."""
    ax.set(xticks=LOG_TICKS, xticklabels=[f'{t:g}' for t in LOG_TICKS])
    ax.xaxis.set_minor_formatter(NullFormatter())


def probability_axis(ax):
    """Cumulative-probability labels on a normal-quantile axis."""
    ax.set(yticks=ndtri(PROBABILITY_TICKS),
           yticklabels=[f'{q:g}' for q in PROBABILITY_TICKS])
# sphinx_gallery_end_ignore

# %%
# The project, the number of assay intervals, and the CP's choices for this page:

# %%
project = copper_project(upto='samples')
# the series domain colours; grey for the pooled unit
COLORS = {**DOMAIN_COLORS, 'pooled': '#4d4d4d'}
print(f"{project}, {len(project.samples)} assay intervals")
shown = ('composite_length_m', 'composite_min_fraction', 'cap_candidates_pct',
         'cap_pct', 'decluster_cell_m', 'decluster_curve_m')
pd.Series({name: CHOICES[name] for name in shown}, dtype=object).to_frame('value')

# %%
# Compositing at domain contacts
# ------------------------------
# Assay intervals differ in length, so a plain mean would weigh a long interval like a
# short one. Compositing cuts each hole into equal lengths and averages the grade over
# each, weighted by length. Composites break at every change of logged unit, so none
# mixes the ``lower`` unit with waste. A short residual is merged into the previous
# composite or dropped; the length and that rule are the CP's choices (``T1-4.2(ii)``).

# %%
composites, compositing_report = composite(
    project.samples,
    CHOICES['composite_length_m'],
    min_fraction=CHOICES['composite_min_fraction'],
    break_on_domain=True,
    weight_by='length',
)
print(compositing_report.to_evidence()[0].summary)

# %%
# Each composite takes the domain of the cell holding its midpoint, as page 2 explains.
# Only Cu of the ``lower`` unit is assayed, so the conditioning data keep those only.

# %%
raw = project.geo_model.solutions.raw_arrays
uncapped = composites.to_conditioning_data('cu')  # rows without a Cu assay are dropped
uncapped.assign_domains(project.geo_model, raw.lith_block, raw.fault_block)
fault_of = np.full(len(composites), -1)  # domain index of each composite; -1: none
fault_of[np.isfinite(composites.variables['cu'])] = uncapped.fault_id

# %%
# The Cu of the composites per domain, and of the pooled ``lower`` unit: count, mean,
# coefficient of variation (CV) and maximum.

# %%
grades = {label: uncapped.for_domain(key).values
          for label, key in project.domains.items()}
grades['pooled'] = uncapped.for_domain(project.lower_group).values
pd.DataFrame.from_dict({
    label: {'composites': len(values), 'mean Cu (%)': values.mean(),
            'CV': values.std() / values.mean(), 'max Cu (%)': values.max()}
    for label, values in grades.items()
}, orient='index').round({'mean Cu (%)': 3, 'CV': 2, 'max Cu (%)': 2})

# %%
# One hole, down the hole
# -----------------------
# Hole ``B-DH005`` crosses the fault inside the ``lower`` unit. Left: the logged unit.
# Right: the 2.5 m assays (thin grey steps) and the composites (thick bars), coloured
# by the domain of their midpoint. Composites restart at each logged contact. The
# 35-40 m composite straddles the fault; its midpoint is west of the crossing, so it
# counts in the west block. Here the west composites are poorer than the east ones,
# the reverse of the domain means below: one hole is not typical of its domain.
#
# First the samples of the hole, the unit colours and the depth of the fault crossing:

# %%
HOLE = 'B-DH005'
UNIT_COLORS = {  # the GemPy element colours, as on page 1
    project.units.index(element.name) + 1: element.color
    for element in project.geo_model.structural_frame.structural_elements
    if element.name in project.units
}
samples = project.samples
in_hole = samples.hole_id == HOLE
collars = project.tables['collar']
collar = np.array([collars[axis][collars['hole_id'] == HOLE][0] for axis in 'xyz'])
campaign = project.campaigns['B-']
hole_row = list(campaign.tables['collar']['hole_id']).index(HOLE[2:])
crossing = campaign.contacts['fault'][hole_row]
# straight hole: along-hole depth of the logged fault crossing
fault_depth = np.linalg.norm(crossing - collar)

# %%
# Then the figure: the logged units on the left; the assays, the composites and the
# fault crossing on the right.

# %%
fig, (ax_log, ax_cu) = hole_axes(depth=samples.to[in_hole].max())
for top, bottom, unit in zip(samples.from_[in_hole], samples.to[in_hole],
                             samples.logged_domain[in_hole]):
    ax_log.axhspan(top, bottom, color=UNIT_COLORS[int(unit)], lw=0)
edges = np.r_[samples.from_[in_hole], samples.to[in_hole][-1]]
ax_cu.stairs(samples.variables['cu'][in_hole], edges, orientation='horizontal',
             color='0.6', lw=1, label='2.5 m assays')
for row in np.flatnonzero((composites.hole_id == HOLE) & (fault_of >= 0)):
    label = list(project.domains)[fault_of[row]]
    ax_cu.plot([composites.variables['cu'][row]] * 2,
               [composites.from_[row], composites.to[row]],
               color=COLORS[label], lw=4, solid_capstyle='butt',
               label=f"{CHOICES['composite_length_m']:g} m composite, {label}")
for ax in (ax_log, ax_cu):
    ax.axhline(fault_depth, color='k', ls='--', lw=1)
# sphinx_gallery_start_ignore
add_hole_legends(ax_log, ax_cu, fault_depth)
# sphinx_gallery_end_ignore

# %%
# Grades per domain
# -----------------
# The west block is more than twice as rich as the east block. On a logarithmic axis
# the skewed, roughly lognormal shape of base-metal grades shows clearly. The candidate
# caps sit far above every east-block composite.

# %%

# CP-defined for this synthetic example (display bins only)
bins = np.geomspace(0.05, 5.0, 31)
fig, ax = plt.subplots()
for label in (WEST, EAST):
    values = grades[label]
    ax.hist(values, bins=bins, histtype='stepfilled', alpha=0.45, color=COLORS[label],
            label=f'{label} (n = {len(values)})')
    ax.axvline(values.mean(), color=COLORS[label], lw=2,
               label=f'mean {values.mean():.2f} %')
for k, candidate in enumerate(CHOICES['cap_candidates_pct']):
    ax.axvline(candidate, color='k', lw=1, ls=':',
               label='candidate caps' if k == 0 else None)
ax.set(xscale='log', xlabel='Cu of the composites (%, log scale)',
       ylabel='Number of composites',
       title='Composite grades per domain, before capping')
_ = ax.legend(loc='upper left')
# sphinx_gallery_start_ignore
plain_log_ticks(ax)
# sphinx_gallery_end_ignore

# %%
# Capping: diagnostics before a decision
# --------------------------------------
# A few very high grades can carry much of the metal and spread it far in the estimate.
# Capping (top-cutting) replaces every grade above a cap with the cap. There is no
# default cap: ``capping_diagnostics`` compares candidates without applying any, for
# the pooled ``lower`` unit and for each fault block. One row per domain and candidate:
# the number of composites capped, the metal removed, and the percentile the cap sits
# at; P95 is the 95th percentile of the domain.

# %%
rows = []
for label, values in grades.items():
    diagnostics = capping_diagnostics(values, candidates=CHOICES['cap_candidates_pct'])
    p95 = diagnostics.metadata['percentiles']['95']
    for candidate, effect in diagnostics.candidates.items():
        rows.append({'domain': label, 'cap (%)': candidate, 'P95 (%)': p95,
                     'capped': effect['n_capped'],
                     'metal removed (%)': 100 * effect['metal_removed_fraction'],
                     'cap percentile (P)': round(100 * effect['quantile'])})
table = pd.DataFrame(rows).set_index(['domain', 'cap (%)'])
table.round({'P95 (%)': 2, 'metal removed (%)': 1})

# %%
# Two plots support the choice. A log-probability plot draws each sorted grade on a
# normal-quantile axis; a lognormal population plots as a straight line. A break or
# isolated points in the upper tail suggest a cap. The second plot shows metal removed.
#
# Two small functions compute what the plots draw; then the metal removed is scanned
# over a range of caps:


# %%
def normal_scores(values):
    """Normal quantile of each sorted grade, plotting position (i + 0.5) / n."""
    return ndtri((np.arange(len(values)) + 0.5) / len(values))


def metal_removed(values, cap_value):
    """Percent of the metal a cap removes from these grades."""
    effect = capping_diagnostics(values, candidates=[cap_value]).candidates[cap_value]
    return 100 * effect['metal_removed_fraction']


# CP-defined for this synthetic example (caps scanned for the plot)
sweep = np.linspace(1.0, 3.0, 41)
removed = {label: [metal_removed(values, c) for c in sweep]
           for label, values in grades.items()}

# %%
# Left: the log-probability plot; right: the metal removed by each cap. The vertical
# lines are the candidate caps, the solid one the chosen cap.

# %%
fig, (ax_prob, ax_metal) = plt.subplots(1, 2)
for label, values in grades.items():
    pooled = label == 'pooled'
    ax_prob.plot(np.sort(values), normal_scores(values), '-' if pooled else 'o', ms=4,
                 color=COLORS[label], label=label, zorder=1 if pooled else 2)
    ax_metal.plot(sweep, removed[label], color=COLORS[label], lw=2, label=label)
for ax in (ax_prob, ax_metal):
    for candidate in CHOICES['cap_candidates_pct']:
        chosen = candidate == CHOICES['cap_pct']
        ax.axvline(candidate, color='k', lw=1.5 if chosen else 0.8,
                   ls='-' if chosen else ':')
ax_prob.set(xscale='log', xlabel='Cu (%, log scale)', ylabel='Cumulative probability',
            title='Log-probability plot; lines: candidate caps')
ax_metal.set(xlabel='Cap (%)', ylabel='Metal removed (%)',
             title='Metal removed by a cap (solid line: chosen)')
# sphinx_gallery_start_ignore
plain_log_ticks(ax_prob)
probability_axis(ax_prob)
# one legend for both panels: the colour is the domain in each
fig.legend(*ax_metal.get_legend_handles_labels(), loc='outside lower center', ncols=3)
# sphinx_gallery_end_ignore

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
cu_lower = np.where(logged == project.lower, composites.variables['cu'], np.nan)
composites.variables['cu_cap'], capping_report = cap(cu_lower, CHOICES['cap_pct'])
print(capping_report.to_evidence()[0].summary)

# %%
# Where the cap sits in the pooled unit, and what it removes in the west block alone:

# %%
quantile = capping_report.metadata['cap_quantile']
west_removed = metal_removed(grades[WEST], CHOICES['cap_pct'])
print(f"The cap is the P{100 * quantile:.0f} of the pooled unit; in the west block "
      f"alone it removes {west_removed:.1f} % of the metal")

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
# also show the mean over shifted origins.
#
# First the weights of the capped composites, with one grid origin per domain:

# %%
cell_size = CHOICES['decluster_cell_m']
data = composites.to_conditioning_data('cu_cap')
data.assign_domains(project.geo_model, raw.lith_block, raw.fault_block)
by_domain = {}
for label, key in project.domains.items():
    subset = data.for_domain(key)
    subset.weights = cell_declustering_weights(subset.xyz, cell_size)  # one origin
    by_domain[label] = subset

# %%
# The capped grades per domain, in Cu (%): the naive mean, the declustered mean with
# one origin, and the declustered mean over shifted origins.

# %%

# CP-defined for this synthetic example (shifted grid origins, comparison only)
N_ORIGINS, ORIGIN_SEED = 25, 3
declustered = {}
for label, subset in by_domain.items():
    shifted = cell_declustering_weights(subset.xyz, cell_size, n_offsets=N_ORIGINS,
                                        seed=ORIGIN_SEED)
    declustered[label] = {
        'naive mean': subset.values.mean(),
        'declustered (one origin)': declustered_mean(subset.values, subset.weights),
        f'declustered ({N_ORIGINS} origins)': declustered_mean(subset.values, shifted),
    }
pd.DataFrame(declustered).T.round(3)

# %%
# The map shows each composite in plan, coloured by its weight relative to a plain mean
# (1: the same weight). Most infill composites, near the centre, get less than 1. The
# declustering cells are 3-D: a composite alone in its 10 m slice gets a large weight
# even there. The line at x = 52 m is the fault-block boundary (see page 2).

# %%
# First the relative weights and a logarithmic colour scale shared by both domains:

# %%
relative = np.concatenate([len(s) * s.weights for s in by_domain.values()])
norm = LogNorm(vmin=relative.min(), vmax=relative.max())

# %%
fig, ax = plt.subplots()
for (label, subset), marker in zip(by_domain.items(), ('o', 's')):
    points = ax.scatter(subset.x, subset.y, c=len(subset) * subset.weights,
                        cmap='viridis', norm=norm, s=45, marker=marker,
                        edgecolors=COLORS[label], linewidths=1.2, label=label)
fault_xy = np.concatenate([c.contacts['fault'] for c in project.campaigns.values()])
ax.plot(fault_xy[:, 0], fault_xy[:, 1], 'kx', ms=7, mew=1.5,
        label='logged fault crossings')
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1,
           label='fault-block boundary')
ax.set(xlabel='x (m)', ylabel='y (m)', aspect='equal', xlim=(0, 100), ylim=(0, 40),
       title='Declustering weights of the composites, in plan')
colorbar = fig.colorbar(points, ax=ax, shrink=0.6,
                        label='Weight relative to\nequal weighting (-)')
# sphinx_gallery_start_ignore
colorbar.set_ticks([0.5, 1, 2, 4], labels=['0.5', '1', '2', '4'])
colorbar.ax.yaxis.set_minor_formatter(NullFormatter())
fig.legend(loc='outside lower center', ncols=2)
# sphinx_gallery_end_ignore

# %%
# The declustering curve
# ----------------------
# The declustered mean depends on the cell size. Very small cells leave the weights
# equal; a cell larger than the domain merges everything again. The curves use the
# sizes of ``decluster_curve_m`` with the 2:1 shape of the chosen cell. With about 50
# composites per domain the one-origin curve jumps as the grid moves across holes;
# shifted origins (dashed) show the trend. The chosen weights use one origin, as in the
# helper. Every declustered mean of the series carries this origin sensitivity. In the
# east the mean is about 0.45 % with one origin against 0.47 % over 25 (table above).
#
# The infill samples lower grades in the west and higher grades in the east, so
# declustering raises the west mean and lowers the east mean. The usual rule, the size
# at the lowest mean, suits infill in high grade only. Here the CP ties the size to the
# 20 m regular spacing, as the helper does.
#
# First the curves, with one origin and over the shifted origins:

# %%
shape = np.asarray(cell_size) / cell_size[0]  # 1 : 1 : 0.5
candidates = [size * shape for size in CHOICES['decluster_curve_m']]
curves = {}
for label, subset in by_domain.items():
    sizes, one_origin = declustering_curve(subset.xyz, subset.values, candidates)
    _, over_origins = declustering_curve(subset.xyz, subset.values, candidates,
                                         n_offsets=N_ORIGINS, seed=ORIGIN_SEED)
    curves[label] = (sizes[:, 0], one_origin, over_origins)  # horizontal size, means

# %%
# Then one panel per domain, with the naive mean and the chosen declustering cell:

# %%
chosen = 'chosen declustering cell {:g} x {:g} x {:g} m'.format(*cell_size)
fig, axes = plt.subplots(1, 2)
for ax, (label, subset) in zip(axes, by_domain.items()):
    sizes, one_origin, over_origins = curves[label]
    ax.plot(sizes, one_origin, 'o-', color=COLORS[label],
            label='declustered mean, one origin')
    ax.plot(sizes, over_origins, '--', color=COLORS[label],
            label=f'mean over {N_ORIGINS} shifted origins')
    ax.axhline(subset.values.mean(), color='k', ls=':', label='naive mean')
    ax.plot(cell_size[0], declustered_mean(subset.values, subset.weights), '*',
            ms=16, color='k', label=chosen)
    ax.set(ylabel='Mean Cu, capped (%)', title=label,
           xlabel='Horizontal cell size (m; vertical: half)')
_ = fig.suptitle('Declustering curves per domain (line colour: domain)')
# sphinx_gallery_start_ignore
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
# sphinx_gallery_end_ignore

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
            'pandas', 'matplotlib')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 2
