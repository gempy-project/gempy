"""
12. Extrapolation of Inferred material
======================================

Inferred material may lie some way beyond the drilling. Clause 6.7 (``C6.7``) asks
the CP to disclose how far, and how much of it. This page measures the nominal drill
spacing, defines "extrapolated" on a stated basis, reports the extrapolated share of
the reported Inferred tonnes and draws the diagram that goes with it.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the copper project, spacing,
   extrapolation and plotting helpers), ``scipy`` (nearest-composite searches and the
   convex hull), ``torch`` (the estimate rebuilt by the project helper),
   ``matplotlib`` (figures)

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

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.tonnage import cell_tonnes
from gempy_plugins.resource_reporting import (
    CATEGORY_COLORS, Category, assess_extrapolation, hole_reference_points,
    max_distance_by_category, nearest_sample_distance, nominal_spacing,
    plot_extrapolation,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, copper_project,
)
from gempy_plugins.resource_reporting.plotting import section_slice

# %%
# The copper project, rebuilt up to the economic-extraction test. ``samples`` are the
# capped composites of the lower unit and ``lower`` flags the cells that hold it:

# %%
project = copper_project(upto='extraction')
block_model, samples = project.block_model, project.lower_samples
lower = block_model.domain_volume_fraction(project.lower_group) > 0
keys = ('regular_spacing_m', 'extrapolation_factor', 'inferred_dist_m')
pd.Series({key: CHOICES[key] for key in keys}, name='value').to_frame()

# %%
# The factors of the sensitivity series are CP-defined for this synthetic example. A
# small helper, ``mark_boundary``, hidden on this page, draws the fault-block boundary
# (page 2 explains why it is at x = 52 m and not 50 m) on any axes:

# %%
FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)  # CP-defined, synthetic example

# sphinx_gallery_start_ignore
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

HALO = [withStroke(linewidth=2.4, foreground='w')]  # keeps the line visible on dark
BOUNDARY = Line2D([], [], color='k', linestyle='--', linewidth=.8, path_effects=HALO,
                  label='fault-block boundary')


def mark_boundary(ax):
    """Draw the fault-block boundary of the block model at x = 52 m."""
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8,
               path_effects=HALO)


def legend_outside(ax, handles, labels=None):
    """Place a frameless legend to the right of the axes."""
    ax.legend(handles=handles, labels=labels, loc='upper left',
              bbox_to_anchor=(1.01, 1.))
# sphinx_gallery_end_ignore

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
print(f"Nominal spacing of the {len(hole_ids)} regular holes with composites in the "
      f"lower unit ({n_drilled} drilled): {spacing.nominal_spacing:.2f} m "
      f"(a {CHOICES['regular_spacing_m']:g} m pattern; collars jittered)")

# %%
# Two other bases for comparison: the mean instead of the median, and the median with
# the infill holes included. The sentence checks that the value used is the one the
# indicator step used.

# %%
all_ids, all_tops = hole_reference_points(samples, point='top')
mean_basis = nominal_spacing(tops, method='nearest_neighbour_mean', plane='xy')
with_infill = nominal_spacing(all_tops, method='nearest_neighbour_median', plane='xy')
same = spacing.nominal_spacing == project.spacing.nominal_spacing
print(f"Same value as the indicator step: {same}")
pd.Series({
    'median, regular holes (used)': spacing.nominal_spacing,
    'mean, regular holes': mean_basis.nominal_spacing,
    'median, with the infill holes': with_infill.nominal_spacing,
}, name='nominal spacing (m)').round(2).to_frame()

# %%
# The plan view joins each regular hole to its nearest neighbour, and the bars give
# the distance per hole:

# %%
infill_tops = all_tops[~np.isin(all_ids, hole_ids)]
neighbour = cKDTree(tops[:, :2]).query(tops[:, :2], k=2)[1][:, 1]
fig, (ax0, ax1) = plt.subplots(1, 2, width_ratios=(2.2, 1))
for a, b in enumerate(neighbour):
    ax0.plot(*tops[[a, b], :2].T, color='#7f7f7f', linewidth=1, zorder=1)
ax0.scatter(*tops[:, :2].T, color='k', label='regular hole (A-)', zorder=2)
ax0.scatter(*infill_tops[:, :2].T, color='#e6a23c', marker='^', zorder=2,
            label='infill hole (B-), not counted')
mark_boundary(ax0)
ax0.set(xlim=(0, 100), ylim=(0, 40), aspect='equal',
        title='Holes at the top of the lower unit; lines join nearest neighbours')
ax1.bar(hole_ids.astype(str), spacing.per_hole, color='#7f7f7f')
ax1.axhline(spacing.nominal_spacing, color='k', linestyle='--')
ax1.set(ylabel='distance to nearest hole (m)',
        title=f"Per regular hole\n(dashed: median {spacing.nominal_spacing:.1f} m)")
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 3.6)  # a wide plan beside a narrow bar chart
ax0.set(xlabel='x (m)', ylabel='y (m)')
legend_outside(ax0, ax0.collections + [BOUNDARY])
ax1.tick_params(axis='x', rotation=90)
# sphinx_gallery_end_ignore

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
distance = nearest_sample_distance(block_model.cell_centers, samples.xyz)
threshold = CHOICES['extrapolation_factor'] * spacing.nominal_spacing
print(f"{int(inferred_reported.sum())} reported Inferred cells; "
      f"threshold {threshold:.1f} m")

# %%
# For the map, the largest distance of the reported Inferred cells in each z column
# (-1 where there are none) and the footprint of the lower unit; for the histogram, the
# tonnes of each cell:

# %%
extent = block_model.extent[:4]
column = block_model.reshape(np.where(inferred_reported, distance, -1.)).max(axis=2).T
footprint = block_model.reshape(lower).any(axis=2).T
tonnes = cell_tonnes(block_model, domain=project.lower_group)

# %%
# On the left, the largest nearest-composite distance of the reported Inferred cells in
# each z column; on the right, the reported Inferred tonnes by distance:

# %%
fig, (ax0, ax1) = plt.subplots(1, 2, width_ratios=(1.5, 1))
ax0.imshow(np.where(footprint, 0., np.nan), origin='lower', extent=extent,
           cmap=ListedColormap(['#e0e0e0']))
image = ax0.imshow(np.where(column >= 0, column, np.nan), origin='lower',
                   extent=extent, cmap='magma_r', interpolation='nearest')
ax0.scatter(*samples.xyz[:, :2].T, s=4, color='c', label='composites')
mark_boundary(ax0)
ax0.set_title('Reported Inferred: largest distance per z column')
bar = fig.colorbar(image, ax=ax0, label='distance to nearest\ncomposite (m)')
bar.ax.axhline(threshold, color='c', linewidth=3)  # threshold on the colour scale
ax1.hist(distance[inferred_reported], bins=np.arange(0, 40, 2),
         weights=tonnes[inferred_reported] / 1e3,
         color=CATEGORY_COLORS[Category.INFERRED], edgecolor='w')
ax1.axvline(threshold, color='c', linewidth=2)
ax1.set_title(f"Inferred tonnes by distance\n(cyan: threshold {threshold:.1f} m)")
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.2)  # a wide map beside a histogram, legend below
ax0.set(xlabel='x (m)', ylabel='y (m)')
ax1.set(xlabel='distance to nearest composite (m)', ylabel='reported Inferred (kt)')
fig.legend(handles=ax0.collections + [plt.Rectangle((0, 0), 1, 1, color='#e0e0e0'),
                                      BOUNDARY],
           labels=['composites', 'no reported Inferred', 'fault-block boundary'],
           loc='outside lower left', ncol=3)
# sphinx_gallery_end_ignore

# %%
# The share, the distance and the diagram
# ---------------------------------------
# ``assess_extrapolation`` turns this into evidence: the extrapolated share by tonnes
# and by volume, and the largest distance (``C6.7``, ``T1-4.2(ii)``). The diagram is the
# figure that accompanies the disclosure: a plan view and a section. In plan, the
# dotted circles show where a cell can lie within the threshold of a composite. The
# horizontal dashed line in plan is the trace of the section.

# %%
report = assess_extrapolation(
    block_model, samples.xyz, inferred_reported, basis='distance',
    nominal_spacing=spacing, factor=CHOICES['extrapolation_factor'],
    domain=project.lower_group,
)
largest = report.metadata['max_distance_extrapolated_m']
print(f"Largest distance over the extrapolated cells: {largest:.1f} m")
pd.DataFrame(
    [(item.item_id, item.summary) for item in report.to_evidence()],
    columns=['item', 'summary'],
).set_index('item')

# %%
# The diagram, drawn by ``plot_extrapolation``, with the fault-block boundary added to
# the plan and the section, and to the plugin's legend:

# %%
fig, axes = plot_extrapolation(
    report, block_model, samples, section=SECTION, mask=inferred_reported,
    sample_window=SAMPLE_WINDOW_M,
    caption='Reported Inferred cells (Inferred after the economic-extraction test).',
)
for ax in axes:
    mark_boundary(ax)
# sphinx_gallery_start_ignore
legend = axes[1].get_legend()   # add the boundary to the plugin's legend
legend_outside(
    axes[1], legend.legend_handles + [BOUNDARY],
    [t.get_text().replace('Samples', 'Composites') for t in legend.get_texts()]
    + ['fault-block boundary (vertical)'],
)
# sphinx_gallery_end_ignore

# %%
# How much the factor matters
# ---------------------------
# The factor is a CP choice, so the share depends on it. Here a factor of 0.5 would
# call most of the Inferred tonnes extrapolated, and 2 would call none. Showing this
# curve to the reader of a disclosure makes the basis concrete.

# %%
shares = [
    assess_extrapolation(
        block_model, samples.xyz, inferred_reported, basis='distance',
        nominal_spacing=spacing, factor=f, domain=project.lower_group,
    ).proportion_tonnes
    for f in FACTORS
]

# %%
# The curve, with the chosen factor marked:

# %%
fig, ax = plt.subplots()
ax.plot(FACTORS, 100 * np.asarray(shares), 'o-', color='k')
chosen = CHOICES['extrapolation_factor']
ax.axvline(chosen, color='c', linestyle='--',
           label=f"chosen factor {chosen:g} ({threshold:.1f} m)")
ax.set(xlabel='factor (x nominal spacing)',
       ylabel='extrapolated share of\nreported Inferred tonnes (%)',
       title='Extrapolated share against the factor')
ax.legend()
# sphinx_gallery_start_ignore
fig.set_size_inches(6.5, 3.8)  # a narrower figure: one short curve
# sphinx_gallery_end_ignore

# %%
# The largest distance by category
# --------------------------------
# A reader also wants to know how far each category reaches from the data.
# ``max_distance_by_category`` gives the largest nearest-composite distance per
# category over the whole model, so Unclassified includes the waste units. The box
# plot shows the full distribution over the reported cells.

# %%
whole_model = max_distance_by_category(block_model, samples.xyz, category)
pd.Series({c.value: d for c, d in whole_model.items()},
          name='largest distance (m), whole model').round(1).to_frame()

# %%
reported = [Category.MEASURED, Category.INDICATED, Category.INFERRED]
cells = [distance[(category == c.code) & project.extraction.mask] for c in reported]
rule = CHOICES['inferred_dist_m']

# %%
# The boxes run from the smallest to the largest distance, with the extrapolation
# threshold and the Inferred rule as vertical lines:

# %%
fig, ax = plt.subplots()
boxes = ax.boxplot(
    cells, orientation='horizontal', tick_labels=[c.label for c in reported],
    patch_artist=True, whis=(0, 100), medianprops=dict(color='k'),
)
for patch, c in zip(boxes['boxes'], reported):
    patch.set_facecolor(CATEGORY_COLORS[c])
ax.axvline(threshold, color='c', linestyle='--',
           label=f"extrapolation threshold {threshold:.1f} m")
ax.axvline(rule, color='#7f7f7f', linestyle=':',
           label=f"Inferred rule: nearest composite within {rule:g} m")
ax.set(xlabel='distance to nearest composite (m)',
       title='Reported cells: nearest-composite distance by category')
# sphinx_gallery_start_ignore
fig.set_size_inches(7, 4.2)  # a short figure: three boxes, legend below
fig.legend(loc='outside lower center', ncol=2)
# sphinx_gallery_end_ignore

# %%
# A distance basis or a hull basis
# --------------------------------
# A second common basis calls a cell extrapolated when it lies outside the convex hull
# of the composites. The two disagree. The composites lie between y = 9 m and y = 33 m,
# so the hull is a thin slab: every cell beyond the outer holes is outside it, however
# close. Here every cell extrapolated on the distance basis is also outside the hull,
# and the hull adds many cells next to the outer holes.

# %%
hull = assess_extrapolation(
    block_model, samples.xyz, inferred_reported, basis='hull',
    nominal_spacing=None, factor=None, domain=project.lower_group,
)
shares_by_basis = pd.Series(
    {'distance basis': report.proportion_tonnes, 'hull basis': hull.proportion_tonnes},
    name='extrapolated share of reported Inferred tonnes',
)
shares_by_basis.map('{:.0%}'.format).to_frame()

# %%
# Each lower-unit cell gets one class, from "other lower-unit cells" up to "both
# bases". The plan keeps the strongest class per z column; the section keeps one
# layer, and the composites near it:

# %%
classes = np.select(
    [report.extrapolated_mask & hull.extrapolated_mask, report.extrapolated_mask,
     hull.extrapolated_mask, inferred_reported],
    [4., 3., 2., 1.], np.where(lower, 0., np.nan),
)
plan = np.nanmax(block_model.reshape(classes), axis=2).T
array, section = section_slice(block_model, classes, SECTION)
near = np.abs(samples.xyz[:, 1] - section.coordinate) <= SAMPLE_WINDOW_M

# %%
# The plan view and the section, one colour per class (the legend names them):

# %%
colours = ['#dcdcdc', '#84b9f3', '#e6a23c', '#c0392b', '#5b2c6f']
cmap, norm = ListedColormap(colours), BoundaryNorm(np.arange(6) - .5, 5)
fig, (ax0, ax1) = plt.subplots(1, 2)
ax0.imshow(plan, origin='lower', extent=extent, cmap=cmap, norm=norm,
           interpolation='nearest')
ax0.scatter(*samples.xyz[:, :2].T, s=6, color='k')
ax0.set_title('Plan view (strongest class per z column)')
ax1.imshow(array, origin='lower', extent=section.extent, cmap=cmap, norm=norm,
           interpolation='nearest')
ax1.scatter(samples.xyz[near, 0], samples.xyz[near, 2], s=6, color='k')
ax1.set_title(f"Reported Inferred cells, {section.label}")
for ax in (ax0, ax1):
    mark_boundary(ax)
fig.suptitle('Extrapolated on the distance basis, the hull basis, or both')
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 3.8)  # wide: two maps and a legend
ax0.set(xlabel='x (m)', ylabel='y (m)')
ax1.set(xlabel='x (m)', ylabel='z (m)')
names = ['other lower-unit cells', 'not extrapolated', 'hull only', 'distance only',
         'both bases']
patches = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours[::-1]]
legend_outside(
    ax1, patches + ax1.collections[-1:] + [BOUNDARY],
    names[::-1] + ['composites', 'fault-block boundary'],
)
# sphinx_gallery_end_ignore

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
# row shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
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
            "matplotlib"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 5
