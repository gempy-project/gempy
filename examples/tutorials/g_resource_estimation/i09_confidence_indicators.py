"""
9. Confidence indicators and drill spacing
==========================================

Before any category is assigned, the CP looks at measurements of confidence in every
cell. This page computes them per domain and merges them. They cover data density,
estimation quality, simulated uncertainty and domain stability. It also measures the
drill spacing of the regular campaign.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the shared tutorial project, the indicators and
                       the spacing measures), ``torch`` (diagnostics of the Gaussian-field
                       engine), ``scipy`` (neighbour searches), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='ensemble')`` rebuilds the drillhole tables and samples
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the domains
   and block model (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   the capped composites and declustering weights
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`),
   the estimate with the assumed continuity
   (:ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py`,
   :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`), the realizations
   (:ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py`) and the geological
   ensemble (:ref:`sphx_glr_tutorials_g_resource_estimation_h08_geological_uncertainty.py`).
"""

# %%
# Rebuild the project up to the geological ensemble
# -------------------------------------------------
# Indicators are measurements, not verdicts: which of them matter, and every threshold,
# are the CP's decision on the next page. Here we only compute and look at them, as
# evidence ``T1-4.4(i)`` (indicators) and ``T1-3.1(vi)`` (spacing).

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

from gempy_plugins.resource_reporting import (
    LocalSpacingOptions, PanelScheme, compute_indicators, hole_reference_points, nominal_spacing)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, SECTION, WEST, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice

p = copper_project(upto='ensemble')
bm, c = p.block_model, CHOICES
for name in ('nth_hole', 'spacing_n_holes', 'panel_reblock', 'regular_spacing_m', 'n_geological_realizations'):
    print(f"{name:<26} {c[name]}")

# %%
# Indicators per domain, then merged
# ----------------------------------
# Each fault block is its own domain, with its own composites, engine and realizations.
# Computing per domain keeps every distance and weight inside one fault block. The two
# reports cover disjoint cells, so merging just fills one with the other.

# %%
indicator_reports, merged = [], {}
for label, key in p.domains.items():
    report = compute_indicators(p.block_model, p.by_domain[label], engine=p.estimators[label],
                                realizations=p.realizations, domain_ensemble=p.ensemble,
                                panel=PanelScheme(reblock=c['panel_reblock']), domain=key, nth_hole=c['nth_hole'],
                                spacing=LocalSpacingOptions(n_holes=c['spacing_n_holes'], plane='xy', point='top'))
    indicator_reports.append(report)
    for name, values in report.items():
        merged[name] = values if name not in merged else np.where(np.isfinite(merged[name]), merged[name], values)

for label, report in zip(p.domains, indicator_reports):
    print(f"{label}: {report.metadata['populated_cells']} cells, {len(report.available())} keys available")
print('n_holes:', indicator_reports[0].metadata['provenance']['n_holes'])

# %%
# A key that the inputs cannot provide stays NaN, with the reason in the provenance.
# ``n_holes`` is NaN here: the engine knows nodes, not hole ids. A rule on hole
# counts would then never pass, so the series uses ``dist_nth_hole`` instead.
#
# Distance to the Nth hole
# ------------------------
# ``dist_nearest`` is the distance from a cell centre to the closest composite.
# ``dist_nth_hole`` first takes the distance to the closest composite of each hole. It
# then keeps the ``nth_hole``-th smallest. Three holes nearby say more than one close
# composite. Below, the ranking for one cell next to the infill.

# %%
samples = p.by_domain[WEST]
holes = np.unique(samples.hole_id)
cell = np.flatnonzero(np.isfinite(merged['dist_nth_hole']) & (bm.fault.reshape(-1) == p.domains[WEST][1]))
# a cell next to the infill, picked for display (CP-defined for this synthetic example)
cell = cell[np.argmin(np.linalg.norm(bm.cell_centers[cell] - [40., 22., 58.], axis=1))]
where = '(' + ', '.join(f'{v:.0f}' for v in bm.cell_centers[cell]) + ') m'
per_hole = np.array([cKDTree(samples.xyz[samples.hole_id == h]).query(bm.cell_centers[cell])[0] for h in holes])
order = np.argsort(per_hole)
print(f"cell at {where}: dist_nearest {merged['dist_nearest'][cell]:.1f} m, "
      f"dist_nth_hole {merged['dist_nth_hole'][cell]:.1f} m (hole ranked {c['nth_hole']})")

fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
colors = ['k' if rank == c['nth_hole'] - 1 else DOMAIN_COLORS[WEST] for rank in range(len(holes))]
ax.bar(range(len(holes)), per_hole[order], color=colors)
ax.set_xticks(range(len(holes)), holes[order], rotation=45, ha='right', fontsize=8)
ax.axhline(merged['dist_nth_hole'][cell], color='k', ls='--',
           label=f"dist_nth_hole (hole ranked {c['nth_hole']})")
ax.axhline(merged['dist_nearest'][cell], color='grey', ls=':', label='dist_nearest (closest composite)')
ax.set_xlabel(f'Hole of the {WEST}, nearest first')
ax.set_ylabel('Distance to nearest composite (m)')
ax.set_title(f'Distances from the cell at {where} to each hole')
ax.legend()

# %%
# Drill spacing
# -------------
# The indicator stage also records the nominal spacing of the regular campaign, with
# its method. The bases, the methods and their comparison are taught on
# :ref:`sphx_glr_tutorials_g_resource_estimation_l12_extrapolation.py`.

# %%
lower = p.lower_samples
regular = np.char.startswith(lower.hole_id.astype(str), 'A-')
_, tops = hole_reference_points(lower, point='top', mask=regular)
spacing = nominal_spacing(tops, method='nearest_neighbour_median', plane='xy')
print(f"Nominal spacing ({spacing.method}): {spacing.nominal_spacing:.1f} m over {len(tops)} holes")
mean = nominal_spacing(tops, method='nearest_neighbour_mean', plane='xy').nominal_spacing
print(f"  for comparison, nearest_neighbour_mean: {mean:.1f} m")
print(spacing.to_evidence()[0].item_id, spacing.to_evidence()[0].summary)

# %%
# ``local_spacing`` is a different measure: the mean plan distance from a cell to its
# ``spacing_n_holes`` nearest holes. On a square grid of spacing ``s`` it is about
# 0.7 ``s``, so it is not on the scale of the nominal spacing. Being a plan measure,
# it is constant down each column. Each fault block measures from its own hole points.
# Infill holes that cross the fault have one point in each fault block.

# %%
column = np.nanmean(bm.reshape(merged['local_spacing']), axis=2)   # (x, y): one value per column
fig, (ax_map, ax_hist) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained', width_ratios=(1.6, 1))
image = ax_map.imshow(column.T, origin='lower', extent=bm.extent[:4], cmap='viridis_r', aspect='equal')
fig.colorbar(image, ax=ax_map, label='local_spacing (m)', shrink=.8)
for label, subset in p.by_domain.items():
    ids, points = hole_reference_points(subset, point='top')   # the points local_spacing used in this fault block
    infill = np.char.startswith(ids.astype(str), 'B-')
    ax_map.scatter(*points[~infill, :2].T, c=DOMAIN_COLORS[label], edgecolors='k', s=36, label=f'{label}, regular (A-)')
    ax_map.scatter(*points[infill, :2].T, c=DOMAIN_COLORS[label], edgecolors='k', s=36, marker='^',
                   label=f'{label}, infill (B-)')
ax_map.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1, label='fault-block boundary')
ax_map.set(xlabel='x (m)', ylabel='y (m)', title='Plan: local spacing and hole points at the unit roof')
ax_map.legend(loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, fontsize=8)
ax_hist.hist(spacing.per_hole, bins=8, color='#bbbbbb', edgecolor='k')
ax_hist.axvline(spacing.nominal_spacing, color='k',
                label=f'nominal (median) {spacing.nominal_spacing:.1f} m')
ax_hist.axvline(c['regular_spacing_m'], color='k', ls=':', label=f"design {c['regular_spacing_m']:.0f} m")
ax_hist.set(xlabel='Distance to the nearest other hole (m)', ylabel='Holes', title='Regular campaign')
ax_hist.legend(fontsize=8)

# %%
# Every indicator on one section
# ------------------------------
# Small multiples of the merged indicators on the series section. The first row is
# data geometry; the second estimation, simulation and geology. ``sim_cv_panel`` is on
# panel support (3 x 3 x 3 cells), so it looks coarse. Black dots are composites in the
# drawn layer; the dashed line is the fault-block boundary (see page 2).

# %%
PANELS = [('dist_nearest', '(m)', 'viridis'), ('dist_nth_hole', '(m)', 'viridis'),
          ('local_spacing', '(m)', 'viridis'), ('kriging_variance', '(%$^2$)', 'magma'),
          ('kriging_efficiency', '(-)', 'RdYlBu'), ('slope_of_regression', '(-)', 'RdYlBu'),
          ('sim_cv_panel', '(-)', 'magma'), ('domain_probability', 'share of realizations (-)', 'RdYlBu')]
_, s = section_slice(bm, merged['dist_nearest'], SECTION)
in_layer = np.abs(lower.xyz[:, s.axis] - s.coordinate) <= s.thickness / 2
fig, axes = plt.subplots(2, 4, figsize=(13, 4.9), layout='constrained', sharex=True, sharey=True)
for ax, (name, unit, cmap) in zip(axes.ravel(), PANELS):
    array, s = section_slice(bm, merged[name], SECTION)
    image = ax.imshow(array, origin='lower', extent=s.extent, cmap=cmap, interpolation='nearest')
    fig.colorbar(image, ax=ax, shrink=.8, label=unit)
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='grey', ls='--', lw=1)
    ax.scatter(lower.xyz[in_layer, s.h_axis], lower.xyz[in_layer, s.v_axis], s=4, c='k')
    ax.set_title(name, fontsize=10)
    ax.set_ylim(25, 85)   # the lower unit; CP-defined for this synthetic example (display window only)
for ax in axes[:, 0]:
    ax.set_ylabel('z (m)')
for ax in axes[1]:
    ax.set_xlabel('x (m)')
fig.legend(handles=[Line2D([], [], color='grey', ls='--', label='fault-block boundary'),
                    Line2D([], [], color='k', marker='.', ls='', label='composites in the drawn layer')],
           loc='outside lower center', ncol=2, fontsize=8)
fig.suptitle(f'Confidence indicators, {s.label} (blank: outside the lower unit)')

# %%
# Read the panels together:
#
# * Distances grow away from the holes and the infill.
# * The kriging efficiency falls where data are far.
# * The kriging variance depends only on the data geometry and the assumed model, not
#   on the local grade (no proportional effect).
# * It also scales with each fault block's sill, about five times larger in the west.
#   Compare the fault blocks with the efficiency instead.
# * The domain probability drops only near the contacts, in steps of 1/12.
#
# Two indicators side by side
# ---------------------------
# Indicators are correlated, because most of them measure the distance to data in some
# way. A rule set that uses two of them may be partly redundant.

# %%
fig, (ax_ke, ax_cv) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained', sharex=True)
for label, report in zip(p.domains, indicator_reports):
    color = DOMAIN_COLORS[label]
    ax_ke.scatter(report['dist_nth_hole'], report['kriging_efficiency'], s=6, alpha=.5, color=color, label=label)
    ax_cv.scatter(report['dist_nth_hole'], report['sim_cv_panel'], s=6, alpha=.5, color=color, label=label)
ax_ke.set(xlabel=f"dist_nth_hole, hole ranked {c['nth_hole']} (m)", ylabel='kriging_efficiency (-)',
          title='Estimation quality vs data distance')
ax_cv.set(xlabel=f"dist_nth_hole, hole ranked {c['nth_hole']} (m)", ylabel='sim_cv_panel (-)',
          title='Simulated panel CV vs data distance')
ax_ke.legend(markerscale=3)
for label, report in zip(p.domains, indicator_reports):
    ok = np.isfinite(report['dist_nth_hole'])
    rho = np.corrcoef(report['dist_nth_hole'][ok], report['kriging_efficiency'][ok])[0, 1]
    print(f"{label}: correlation of dist_nth_hole and kriging_efficiency {rho:.2f}")

# %%
# The kriging efficiency drops with distance in both fault blocks, but not along one
# curve: the holes are laid out differently in each. A high efficiency in the east block
# does not mean its grades are well predicted. It reflects the assumed model, and
# cross-validation (:ref:`sphx_glr_tutorials_g_resource_estimation_f06_validation.py`)
# says the east block predicts weakly. The next page acts on that.
# The simulated panel CV is less tied to distance. At the same distance it is often
# higher in the east block, where grades are lower.
#
# The evidence
# ------------
# Each report summarises its keys, provenance and populated cells as ``T1-4.4(i)``.

# %%
for report in indicator_reports:
    item = report.to_evidence()[0]
    print(item.item_id, item.summary)

# %%
# Choices made here
# -----------------
# * Indicators per fault block, with that fault block's composites, engine and realizations.
# * ``nth_hole`` = 3 and ``spacing_n_holes`` = 4, from ``CHOICES``.
# * Panels of 3 x 3 x 3 cells for ``sim_cv_panel`` and the other panel-support keys.
# * Spacing from the regular campaign only, measured in plan at the unit roof, by the
#   nearest-neighbour median (bases and methods on page 12).
# * Euclidean distances; a geological metric could be passed with ``metric=``.

# %%
# With real data
# --------------
# * Holes would rarely sit on a clean pattern; report the method with the spacing.
# * Downhole surveys would move pierce points away from the collars.
# * The engine might be a different estimator, with its own diagnostics.
# * Geological uncertainty would come from real alternative interpretations.

# %%
# Exercises
# ---------
# * Set ``nth_hole`` to 1 and compare ``dist_nth_hole`` with ``dist_nearest``.
# * Measure the spacing on all holes, infill included, with ``method='voronoi_area'``.
#   Why is it less than half the regular spacing, and is it a fair nominal spacing?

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
