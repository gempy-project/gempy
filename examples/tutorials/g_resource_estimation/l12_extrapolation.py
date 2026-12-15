"""
12. Extrapolation of Inferred material
======================================

Inferred material may lie some way beyond the drilling. Clause 6.7 (``C6.7``) asks
the CP to disclose how far, and how much of it. This page measures the nominal drill
spacing, defines "extrapolated" on a stated basis, reports the extrapolated share of
the reported Inferred tonnes and draws the diagram that goes with it.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the copper project, spacing, extrapolation
                       and plotting helpers), ``scipy`` (nearest-composite searches and the
                       convex hull), ``torch`` (the estimate rebuilt by the project
                       helper), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='extraction')`` rebuilds the drillhole tables
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the block
   model (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   the composites (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`),
   the estimate (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`), the
   realizations (:ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py`), the
   geological ensemble (:ref:`sphx_glr_tutorials_g_resource_estimation_h08_geological_uncertainty.py`),
   the indicators and drill spacing (:ref:`sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py`),
   the classification (:ref:`sphx_glr_tutorials_g_resource_estimation_j10_classification.py`)
   and the economic-extraction test (:ref:`sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py`).
"""

# %%
# The project so far, and the choices used here
# ---------------------------------------------
# This page treats the basis of "nominal sampling spacing" and of "extrapolated" as
# CP-defined, stated and recorded. The thresholds come from ``CHOICES``.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.tonnage import cell_tonnes
from gempy_plugins.resource_reporting import (
    CATEGORY_COLORS, Category, assess_extrapolation, hole_reference_points, max_distance_by_category,
    nearest_sample_distance, nominal_spacing, plot_extrapolation)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice

project = copper_project(upto='extraction')
bm, samples = project.block_model, project.lower_samples    # capped composites of the lower unit
lower = bm.domain_volume_fraction(project.lower_group) > 0
for key in ('regular_spacing_m', 'extrapolation_factor', 'inferred_dist_m'):
    print(f"{key:<22} {CHOICES[key]}")

FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)   # CP-defined for this synthetic example (sensitivity series)
HALO = [withStroke(linewidth=2.4, foreground='w')]   # keeps the boundary visible on dark colours
BOUNDARY = Line2D([], [], color='k', linestyle='--', linewidth=.8, path_effects=HALO, label='fault-block boundary')


def mark_boundary(ax):
    """Draw the fault-block boundary of the block model, x = 52 m (page 2 explains why not 50 m)."""
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8, path_effects=HALO)

# %%
# The nominal drill spacing
# -------------------------
# One point per hole: where it enters the lower unit (its highest composite there).
# The spacing is the median distance from each hole to its nearest neighbour, in plan.
# Only the regular campaign (``A-`` holes) counts: the infill cluster would make the
# pattern look much denser than it is over most of the deposit.

# %%
regular = np.char.startswith(samples.hole_id.astype(str), 'A-')
hole_ids, tops = hole_reference_points(samples, point='top', mask=regular)
spacing = nominal_spacing(tops, method='nearest_neighbour_median', plane='xy')
n_drilled = len(project.campaigns['A-'].tables['collar']['hole_id'])
print(f"Nominal spacing of the {len(hole_ids)} regular holes with composites in the lower unit ({n_drilled} drilled): "
      f"{spacing.nominal_spacing:.2f} m (a {CHOICES['regular_spacing_m']:g} m pattern; collars jittered)")
print(f"Same value as the indicator step: {spacing.nominal_spacing == project.spacing.nominal_spacing}")
all_ids, all_tops = hole_reference_points(samples, point='top')
mean_basis = nominal_spacing(tops, method='nearest_neighbour_mean', plane='xy')
with_infill = nominal_spacing(all_tops, method='nearest_neighbour_median', plane='xy')
print(f"Other bases: mean {mean_basis.nominal_spacing:.2f} m; median with the infill holes "
      f"{with_infill.nominal_spacing:.2f} m")

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 3.6), layout='constrained', width_ratios=(2.2, 1))
infill_tops = all_tops[~np.isin(all_ids, hole_ids)]
neighbour = cKDTree(tops[:, :2]).query(tops[:, :2], k=2)[1][:, 1]
for a, b in enumerate(neighbour):
    ax0.plot(*tops[[a, b], :2].T, color='#7f7f7f', linewidth=1, zorder=1)
ax0.scatter(*tops[:, :2].T, color='k', label='regular hole (A-)', zorder=2)
ax0.scatter(*infill_tops[:, :2].T, color='#e6a23c', marker='^', label='infill hole (B-), not counted', zorder=2)
mark_boundary(ax0)
ax0.set(xlim=(0, 100), ylim=(0, 40), aspect='equal', xlabel='x (m)', ylabel='y (m)',
        title='Holes at the top of the lower unit; lines join nearest neighbours')
ax0.legend(handles=ax0.collections + [BOUNDARY], loc='upper left', bbox_to_anchor=(1.01, 1.), frameon=False,
           fontsize=8)
ax1.bar(hole_ids.astype(str), spacing.per_hole, color='#7f7f7f')
ax1.axhline(spacing.nominal_spacing, color='k', linestyle='--')
ax1.set(ylabel='distance to nearest hole (m)',
        title=f"Per regular hole\n(dashed: median {spacing.nominal_spacing:.1f} m)")
ax1.tick_params(axis='x', rotation=90)

# %%
# What is assessed, and how far it lies from the composites
# ---------------------------------------------------------
# The assessment covers the material that would be *reported* as Inferred: Inferred
# **and** passing the economic-extraction test. For every cell we measure the
# Euclidean distance from its centre to the nearest composite of the lower unit, from
# either fault block. A cell is *extrapolated* when that distance exceeds
# ``extrapolation_factor`` times the nominal spacing (a strict ``>``). The cyan mark
# on the colour bar is that threshold. The far cells sit at the west edge, beyond the
# westernmost holes. The dashed line is the fault-block boundary (see page 2).

# %%
category = project.classification.category
inferred_reported = (category == Category.INFERRED.code) & project.extraction.mask
distance = nearest_sample_distance(bm.cell_centers, samples.xyz)
threshold = CHOICES['extrapolation_factor'] * spacing.nominal_spacing
print(f"{int(inferred_reported.sum())} reported Inferred cells; threshold {threshold:.1f} m")

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 3.6), layout='constrained', width_ratios=(1.5, 1))
column = bm.reshape(np.where(inferred_reported, distance, -1.)).max(axis=2).T   # largest per z column, -1 if none
footprint = bm.reshape(lower).any(axis=2).T
ax0.imshow(np.where(footprint, 0., np.nan), origin='lower', extent=bm.extent[:4], cmap=ListedColormap(['#e0e0e0']))
image = ax0.imshow(np.where(column >= 0, column, np.nan), origin='lower', extent=bm.extent[:4], cmap='magma_r',
                   interpolation='nearest')
ax0.scatter(*samples.xyz[:, :2].T, s=4, color='c', label='composites')
mark_boundary(ax0)
ax0.set(title='Reported Inferred: largest nearest-composite distance per z column', xlabel='x (m)', ylabel='y (m)')
ax0.legend(handles=ax0.collections + [plt.Rectangle((0, 0), 1, 1, color='#e0e0e0'), BOUNDARY],
           labels=['composites', 'no reported Inferred', 'fault-block boundary'], loc='upper right', fontsize=8,
           framealpha=.9)
bar = fig.colorbar(image, ax=ax0, label='distance to nearest\ncomposite (m)', shrink=.8)
bar.ax.axhline(threshold, color='c', linewidth=3)   # the threshold on the colour scale
tonnes = cell_tonnes(bm, domain=project.lower_group)
ax1.hist(distance[inferred_reported], bins=np.arange(0, 40, 2), weights=tonnes[inferred_reported] / 1e3,
         color=CATEGORY_COLORS[Category.INFERRED], edgecolor='w')
ax1.axvline(threshold, color='c', linewidth=2)
ax1.set(xlabel='distance to nearest composite (m)', ylabel='reported Inferred (kt)',
        title=f"Reported Inferred tonnes by distance\n(cyan: threshold {threshold:.1f} m)")

# %%
# The share, the distance and the diagram
# ---------------------------------------
# ``assess_extrapolation`` turns this into evidence: the extrapolated share by tonnes
# and by volume, and the largest distance (``C6.7``, ``T1-4.2(ii)``). The diagram is the
# figure that accompanies the disclosure: a plan view and a section. In plan, the
# dotted circles show where a cell can lie within the threshold of a composite. The
# horizontal dashed line in plan is the trace of the section.

# %%
report = assess_extrapolation(bm, samples.xyz, inferred_reported, basis='distance', nominal_spacing=spacing,
                              factor=CHOICES['extrapolation_factor'], domain=project.lower_group)
for item in report.to_evidence():
    print(f"{item.item_id:<11} {item.summary}")
print(f"Largest distance over the extrapolated cells: {report.metadata['max_distance_extrapolated_m']:.1f} m")
fig, axes = plot_extrapolation(report, bm, samples, section=SECTION, mask=inferred_reported,
                               sample_window=SAMPLE_WINDOW_M, figsize=(12, 5),
                               caption='Reported Inferred cells (Inferred after the economic-extraction test).')
for ax in axes:
    mark_boundary(ax)
legend = axes[1].get_legend()   # add the boundary to the plugin's legend
axes[1].legend(handles=legend.legend_handles + [BOUNDARY],
               labels=[t.get_text().replace('Samples', 'Composites') for t in legend.get_texts()]
               + ['fault-block boundary (vertical)'],
               loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8, frameon=False)

# %%
# How much the factor matters
# ---------------------------
# The factor is a CP choice, so the share depends on it. Here a factor of 0.5 would
# call most of the Inferred tonnes extrapolated, and 2 would call none. Showing this
# curve to the reader of a disclosure makes the basis concrete.

# %%
shares = [assess_extrapolation(bm, samples.xyz, inferred_reported, basis='distance', nominal_spacing=spacing,
                               factor=f, domain=project.lower_group).proportion_tonnes for f in FACTORS]
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout='constrained')
ax.plot(FACTORS, 100 * np.asarray(shares), 'o-', color='k')
ax.axvline(CHOICES['extrapolation_factor'], color='c', linestyle='--',
           label=f"chosen factor {CHOICES['extrapolation_factor']:g} ({threshold:.1f} m)")
ax.set(xlabel='factor (x nominal spacing)', ylabel='extrapolated share of\nreported Inferred tonnes (%)',
       title='Extrapolated share against the factor')
ax.legend(frameon=False)

# %%
# The largest distance by category
# --------------------------------
# A reader also wants to know how far each category reaches from the data.
# ``max_distance_by_category`` gives the largest nearest-composite distance per
# category over the whole model, so Unclassified includes the waste units. The box
# plot shows the full distribution over the reported cells.

# %%
whole_model = max_distance_by_category(bm, samples.xyz, category)
print('Largest nearest-composite distance by category, whole model (m):',
      {c.value: round(d, 1) for c, d in whole_model.items()})
reported = [Category.MEASURED, Category.INDICATED, Category.INFERRED]
fig, ax = plt.subplots(figsize=(7, 3.8), layout='constrained')
boxes = ax.boxplot([distance[(category == c.code) & project.extraction.mask] for c in reported],
                   orientation='horizontal',
                   tick_labels=[c.label for c in reported], patch_artist=True, whis=(0, 100),
                   medianprops=dict(color='k'))
for patch, c in zip(boxes['boxes'], reported):
    patch.set_facecolor(CATEGORY_COLORS[c])
ax.axvline(threshold, color='c', linestyle='--', label=f"extrapolation threshold {threshold:.1f} m")
ax.axvline(CHOICES['inferred_dist_m'], color='#7f7f7f', linestyle=':',
           label=f"Inferred rule: nearest composite within {CHOICES['inferred_dist_m']:g} m")
ax.set(xlabel='distance to nearest composite (m)', title='Reported cells: nearest-composite distance by category')
ax.legend(frameon=False, fontsize=8, loc='lower right')

# %%
# A distance basis or a hull basis
# --------------------------------
# A second common basis calls a cell extrapolated when it lies outside the convex hull
# of the composites. The two disagree. The composites lie between y = 9 m and y = 33 m,
# so the hull is a thin slab: every cell beyond the outer holes is outside it, however
# close. Here every cell extrapolated on the distance basis is also outside the hull,
# and the hull adds many cells next to the outer holes.

# %%
hull = assess_extrapolation(bm, samples.xyz, inferred_reported, basis='hull', nominal_spacing=None, factor=None,
                            domain=project.lower_group)
print(f"Extrapolated share of the reported Inferred tonnes: distance basis {report.proportion_tonnes:.0%}, "
      f"hull basis {hull.proportion_tonnes:.0%}")
classes = np.select([report.extrapolated_mask & hull.extrapolated_mask, report.extrapolated_mask,
                     hull.extrapolated_mask, inferred_reported], [4., 3., 2., 1.], np.where(lower, 0., np.nan))
names = ['other lower-unit cells', 'not extrapolated', 'hull only', 'distance only', 'both bases']
colours = ['#dcdcdc', '#84b9f3', '#e6a23c', '#c0392b', '#5b2c6f']
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 3.8), layout='constrained', width_ratios=(1, 1))
cmap, norm = ListedColormap(colours), BoundaryNorm(np.arange(6) - .5, 5)
plan = np.nanmax(bm.reshape(classes), axis=2).T
ax0.imshow(plan, origin='lower', extent=bm.extent[:4], cmap=cmap, norm=norm, interpolation='nearest')
ax0.scatter(*samples.xyz[:, :2].T, s=6, color='k')
mark_boundary(ax0)
ax0.set(title='Plan view (strongest class per z column)', xlabel='x (m)', ylabel='y (m)')
array, s = section_slice(bm, classes, SECTION)
ax1.imshow(array, origin='lower', extent=s.extent, cmap=cmap, norm=norm, interpolation='nearest')
near = np.abs(samples.xyz[:, 1] - s.coordinate) <= SAMPLE_WINDOW_M
mark_boundary(ax1)
ax1.scatter(samples.xyz[near, 0], samples.xyz[near, 2], s=6, color='k', label='composites')
ax1.set(title=f"Reported Inferred cells, {s.label}", xlabel='x (m)', ylabel='z (m)')
ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colours[::-1]] + ax1.collections[-1:] + [BOUNDARY],
           labels=names[::-1] + ['composites', 'fault-block boundary'], loc='upper left', bbox_to_anchor=(1.01, 1.),
           frameon=False, fontsize=8)
fig.suptitle('Extrapolated on the distance basis, the hull basis, or both')

# %%
# Choices made here
# -----------------
# * Nominal spacing: median nearest-neighbour distance in plan of the regular holes at
#   the top of the lower unit.
# * Extrapolated: Euclidean distance to the nearest composite above
#   ``extrapolation_factor`` times that spacing, from either fault block.
# * Assessed material: Inferred cells that pass the economic-extraction test.
# * The hull basis is shown for comparison only; the disclosure states one basis.

# %%
# With real data
# --------------
# * Hole spacing varies; state which campaign and which surface define the spacing.
# * A variogram metric (``metric=``) measures distance along the continuity directions.
# * Per-domain composites stop distances at faults; the basis then says so.
# * The disclosure gives the share, the largest distance and the diagram together.

# %%
# Exercises
# ---------
# * Assess each fault block with its own composites (``project.by_domain``) and compare
#   with the pooled result. Here no cell changes class: find out why, and sketch a
#   drilling layout where it would.
# * Pass ``with_infill`` (the spacing with the infill holes) as the nominal spacing.
#   How does the extrapolated share change, and is that spacing a fair basis?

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
