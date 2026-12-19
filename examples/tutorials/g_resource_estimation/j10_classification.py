"""
10. Classification
==================

The CP turns the confidence indicators into Measured, Indicated and Inferred. This
page writes the CP's criteria as rules, applies them cell by cell, smooths the result
and adds one override. Each step is recorded, because the category drives what the
statement may say.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the shared tutorial project and the
                       classification tools), ``scipy`` (connected patches in the
                       smoothing), ``torch`` (the Gaussian-field engine inside the
                       shared project), ``matplotlib`` (figures), ``pyvista`` (the
                       3D view)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='indicators')`` rebuilds the drillhole data
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the domains
   and block model (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   the composites (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`),
   the estimate (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`), the
   realizations (:ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py`), the
   geological ensemble (:ref:`sphx_glr_tutorials_g_resource_estimation_h08_geological_uncertainty.py`)
   and the confidence indicators (:ref:`sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py`).
"""

# %%
# Rebuild the project up to the indicators
# ----------------------------------------
# Classification is the CP's decision: the tools ship no preset and no default
# threshold, so every number below comes from ``CHOICES``. They apply the CP's rules
# and record them as evidence ``T1-4.4(i)``.

# %%
import sys
from dataclasses import replace

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from gempy_plugins.resource_reporting import (
    Category, ClassificationCriteria, MajorityFilter, MinContiguousVolume, Rule, Smoothing, assign_categories,
    plot_categories_section)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, SECTION, copper_project)
from gempy_plugins.resource_reporting.plotting import CATEGORY_COLORS, section_slice

p = copper_project(upto='indicators')
bm, c, indicators = p.block_model, CHOICES, p.indicators
for name in ('measured', 'indicated', 'inferred_dist_m', 'nth_hole', 'smoothing_passes', 'smoothing_connectivity',
             'min_patch_m3', 'n_geological_realizations'):
    print(f"{name:<26} {c[name]}")

# %%
# The rules
# ---------
# A ``Rule`` compares one indicator with a value. All rules of a category must hold.
# Measured and Indicated need a high kriging efficiency, three holes close by and a
# stable domain. With 12 geological realizations, 0.9 and 0.75 mean 11 and 9 of 12.
# Inferred only needs a composite within two pattern spacings.

# %%
m, i = c['measured'], c['indicated']
rules = {
    Category.MEASURED: [Rule('kriging_efficiency', '>=', m['kriging_efficiency']),
                        Rule('dist_nth_hole', '<=', m['dist_nth_hole_m']),
                        Rule('domain_probability', '>=', m['domain_probability'])],
    Category.INDICATED: [Rule('kriging_efficiency', '>=', i['kriging_efficiency']),
                         Rule('dist_nth_hole', '<=', i['dist_nth_hole_m']),
                         Rule('domain_probability', '>=', i['domain_probability'])],
    Category.INFERRED: [Rule('dist_nearest', '<=', c['inferred_dist_m'])],
}
for category, category_rules in rules.items():
    print(f"{category.label:<10}", ' and '.join(rule.describe() for rule in category_rules))

# %%
# NaN never passes
# ----------------
# A NaN indicator means "not informative", never a number. A rule on it is False in
# every cell. Outside the ``lower`` unit every indicator is NaN, so those cells have no
# data. They stay unclassified; smoothing skips them, and only an override could change
# them.

# %%
on_holes = Rule('n_holes', '>=', c['nth_hole'])
print(f"cells passing {on_holes.describe()}: {on_holes.evaluate(indicators['n_holes']).sum()}")
names = ['kriging_efficiency', 'dist_nth_hole', 'domain_probability', 'dist_nearest']
no_data = np.logical_and.reduce([np.isnan(indicators[name]) for name in names])
print(f"cells with no data: {no_data.sum()} of {bm.n_cells}")

# %%
# Rule by rule
# ------------
# Each rule gives a pass mask. A category's rules combine with "and". Categories are
# then tested from Measured down, and the first match wins. So a cell that passes
# Indicated is assigned Indicated only if it failed Measured.

# %%
unassigned, assigned = ~no_data, {}
for category, category_rules in rules.items():
    hits = [rule.evaluate(indicators[rule.indicator]) for rule in category_rules]
    all_hold = np.logical_and.reduce(hits)
    assigned[category] = all_hold & unassigned
    unassigned &= ~all_hold
    print(f"{category.label:<10} rules pass: {[int(h.sum()) for h in hits]}, all hold: {all_hold.sum()}, "
          f"assigned: {assigned[category].sum()}")


def show(ax, values, colors, title):
    """Draw a per-cell class array (codes 0..n-1, NaN blank) on the series section, with the fault-block boundary."""
    array, s = section_slice(bm, np.where(no_data, np.nan, values), SECTION)
    ax.imshow(array, origin='lower', extent=s.extent, interpolation='nearest', cmap=ListedColormap(colors),
              norm=BoundaryNorm(np.arange(len(colors) + 1) - .5, len(colors)))
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=.8)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(25, 85)   # the lower unit; CP-defined for this synthetic example (display window only)
    return s


fig, axes = plt.subplots(3, 5, figsize=(14, 6.4), layout='constrained', sharex=True, sharey=True)
for row, (category, category_rules) in zip(axes, rules.items()):
    colors = ['#e6e6e6', CATEGORY_COLORS[category]]
    for ax, rule in zip(row, category_rules):
        s = show(ax, rule.evaluate(indicators[rule.indicator]).astype(float), colors, rule.describe())
    show(row[3], np.logical_and.reduce([r.evaluate(indicators[r.indicator]) for r in category_rules]).astype(float),
         colors, f'{category.label}: all rules hold')
    show(row[4], assigned[category].astype(float), colors, f'{category.label}: assigned (first match)')
    row[0].set_ylabel('z (m)')
for ax in axes[2, 1:3]:
    ax.set_axis_off()
axes[2, 1].text(.5, .5, 'Inferred has\na single rule', transform=axes[2, 1].transAxes, ha='center', va='center')
for ax in axes[-1]:
    ax.set_xlabel('x (m)')
BOUNDARY = Line2D([], [], color='k', ls='--', lw=.8, label='fault-block boundary (see page 2)')
handles = [Patch(color='#e6e6e6', label='fails, or not assigned')]
handles += [Patch(color=CATEGORY_COLORS[k], label=f'passes, {k.label}') for k in rules] + [BOUNDARY]
fig.legend(handles=handles, loc='outside lower center', ncol=5)
fig.suptitle(f'Pass masks of each rule, {s.label} (blank: no data)')

# %%
# The criteria
# ------------
# ``ClassificationCriteria`` bundles the rules with a written rationale, the
# convention label, the smoothing and the fallback. Every field is required. A
# ``convention_label`` of ``None`` records the rules as the CP's own. The rationale
# cannot be left empty.

# %%
rationale = ('Synthetic example. Measured needs three holes within about one pattern spacing of the infill, a '
             'high kriging efficiency and a stable domain; Indicated the same at the regular 20 m pattern; '
             'Inferred any material within two pattern spacings of a sample.')
smoothing = Smoothing((MajorityFilter(connectivity=c['smoothing_connectivity'], passes=c['smoothing_passes'],
                                      include_unclassified=False),
                       MinContiguousVolume(min_volume_m3=c['min_patch_m3'], connectivity=c['smoothing_connectivity'],
                                           categories=(Category.MEASURED, Category.INDICATED), action='downgrade')))
criteria = ClassificationCriteria(rules=rules, rationale=rationale, convention_label=None, smoothing=smoothing,
                                  fallback=Category.UNCLASSIFIED)
try:
    replace(criteria, rationale=' ')
except ValueError as error:
    print('Without a rationale:', error)
print('Label:', criteria.label)

# %%
# Smoothing
# ---------
# Rules work cell by cell, so the result is speckled. The majority filter lets a cell
# take a category held by more than half of its voting face neighbours. Voters are
# classified cells of the same domain, so a cell with one voter follows it. The filter
# can therefore upgrade a cell as well as downgrade it. Then Measured and Indicated
# patches below ``min_patch_m3`` drop one category. To see what smoothing does, apply
# the criteria once without it.

# %%
rules_only = assign_categories(indicators, replace(criteria, smoothing=None), block_model=bm)
proposal = assign_categories(indicators, criteria, block_model=bm)
first_match = sum(k.code * mask for k, mask in assigned.items())
print('rules only equals the first-match masks:', np.array_equal(rules_only.category, first_match))
for step in proposal.record['smoothing_steps']:
    print(f"{step['method']}: {step['cells_changed']} cells changed, {step['transitions']}")
changed = rules_only.category != proposal.category
in_layer = section_slice(bm, changed.astype(float), SECTION)[0]
print(f"changed cells in the drawn layer: {int(np.nansum(in_layer))}")

colors = [CATEGORY_COLORS[Category.from_code(k)] for k in range(4)]
legend = [Patch(color=CATEGORY_COLORS[k], label=k.label) for k in Category]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), layout='constrained', sharey=True)
show(axes[0], rules_only.category, colors, 'Rules only')
show(axes[1], proposal.category, colors, 'After smoothing')
s = show(axes[2], np.where(changed, proposal.category, 4.), colors + ['#ececec'],   # 4: unchanged, drawn pale
         'Changed cells in colour (unchanged: pale)')
axes[0].set_ylabel('z (m)')
for ax in axes:
    ax.set_xlabel('x (m)')
fig.legend(handles=legend + [BOUNDARY], loc='outside right center')
fig.suptitle(f'Categories before and after smoothing, {s.label}')

# %%
# Smoothing can give a cell a category whose rules it failed. Both directions appear
# in the recorded transitions, so the CP can see how much it moved.
#
# The override
# ------------
# The rules see indicators, not cross-validation. Hole-out cross-validation of the
# east block was weak (:ref:`sphx_glr_tutorials_g_resource_estimation_f06_validation.py`).
# The CP decides that its grades are not known well enough for Measured. An override
# is a mask, a category and a written reason, applied last.

# %%
east = (proposal.category == Category.MEASURED.code) & (bm.volume_fraction[p.domains[EAST]] > 0)
override = (east, Category.INDICATED, 'CP judgement for this synthetic example: hole-out cross-validation of the '
            'east block is weak, so its grades are not known well enough for Measured')
classification = assign_categories(indicators, criteria, block_model=bm, overrides=[override])
for stage, counts in classification.record['counts'].items():
    print(f"{stage:<16} {counts}")
print('override:', {key: classification.record['overrides'][0][key] for key in ('cells', 'transitions')})

# %%
# The final section, drawn with ``plot_categories_section``. The outline marks the cells
# the override moved from Measured to Indicated. The other units have no indicators,
# so they show as Unclassified. These categories are a proposal: the CP reviews them
# before any statement uses them.

# %%
fig, ax = plot_categories_section(classification, bm, section=SECTION, samples=p.lower_samples, figsize=(8, 4.6),
                                  caption='Proposed categories after smoothing and the CP override; a proposal '
                                          'for the CP to review, not a final classification.')
moved, s = section_slice(bm, east.astype(float), SECTION)
h = np.linspace(*s.extent[:2], moved.shape[1] + 1)
v = np.linspace(*s.extent[2:], moved.shape[0] + 1)
ax.contour((h[1:] + h[:-1]) / 2, (v[1:] + v[:-1]) / 2, moved, levels=[.5], colors=DOMAIN_COLORS[EAST],
           linewidths=1.5)   # the override acts on the east block, so it takes that domain's colour
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=.8)
handles = ax.get_legend().legend_handles + ax.get_legend_handles_labels()[0]   # categories, then samples
handles[-1].set_label('Composites')
handles += [Line2D([], [], color=DOMAIN_COLORS[EAST], label='override: Measured\nto Indicated'),
            Line2D([], [], color='k', ls='--', lw=.8, label='fault-block\nboundary')]
ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8, frameon=False)
ax.set_ylim(25, 85)   # display window only, as above

# %%
# The same categories in 3D. ``threshold`` keeps one category code at a time, so
# Unclassified (code 0) is never drawn. A clip at y = 22 m keeps whole cells north of
# the section (``crinkle``): Measured lies inside the body. The legend counts every
# cell of a category, the clipped ones too.
# :ref:`Page 15 <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>` explains each PyVista call.

# %%
import pyvista as pv

from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

grid = to_pyvista_grid(bm, {'category': classification.category})
plotter = pv.Plotter(window_size=(900, 600))
for category in (Category.MEASURED, Category.INDICATED, Category.INFERRED):
    cells = grid.threshold((category.code - .5, category.code + .5), scalars='category')
    plotter.add_mesh(cells.clip(normal='y', origin=(0., SECTION[1], 0.), invert=False, crinkle=True),
                     color=CATEGORY_COLORS[category], show_edges=True, edge_color='#666666', ambient=.3,
                     label=f"{category.label} ({cells.n_cells} cells)")
plotter.add_mesh(pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.), i_size=100.,
                          j_size=40.).extract_feature_edges(), color='k', line_width=2, label='fault-block boundary')
plotter.add_mesh(pv.Box(bm.extent).outline(), color='#4d4d4d')
plotter.add_legend(bcolor='w', face='rectangle', loc='upper left', size=(.3, .17)).SetPosition(.01, .74)
plotter.add_title('Proposed categories clipped at y = 22 m (Unclassified hidden)', font_size=11)
plotter.show_axes()
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]   # position, focal point, up
plotter.show()

# %%
# Category against indicator
# --------------------------
# A cross-table shows how each category sits on an indicator. The bin edges are the
# thresholds of the rules. A category outside its own bins got there by smoothing.
# A category below what its bin allows failed another rule, or was overridden.

# %%
d1, d2, k1, k2 = m['dist_nth_hole_m'], i['dist_nth_hole_m'], i['kriging_efficiency'], m['kriging_efficiency']
tables = [('dist_nth_hole', np.digitize(indicators['dist_nth_hole'], [d1, d2], right=True),   # bins match '<='
           [f'≤ {d1:g} m', f'{d1:g} to {d2:g} m', f'> {d2:g} m']),
          ('kriging_efficiency', np.digitize(indicators['kriging_efficiency'], [k1, k2]),      # bins match '>='
           [f'< {k1:g}', f'{k1:g} to {k2:g}', f'≥ {k2:g}'])]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout='constrained')
for ax, (name, bins, columns) in zip(axes, tables):
    table = np.array([[np.sum((classification.category == k.code) & (bins == b) & ~no_data)
                       for b in range(len(columns))] for k in Category])
    print(f"{name}: columns {columns}")
    for k, row in zip(Category, table):
        print(f"  {k.label:<13} {row}")
    ax.imshow(table, cmap='Blues', aspect='auto')
    for (r, col), n in np.ndenumerate(table):
        ax.text(col, r, n, ha='center', va='center', color='w' if n > table.max() / 2 else 'k')
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(4), [k.label for k in Category])
    ax.set(xlabel=f'{name} bin', title=f'Cells per category and {name}')
fig.suptitle('Final categories against two indicators (cells with data)')

# %%
# The evidence
# ------------
# The record holds the rules, the rationale, the NaN policy, the counts after each
# stage and every transition. It is the ``T1-4.4(i)`` evidence.

# %%
item = classification.to_evidence()[0]
print(item.item_id, item.summary)
print('NaN policy:', classification.record['nan_policy'])

# %%
# Choices made here
# -----------------
# * The rules of each category and their thresholds, from ``CHOICES``.
# * ``dist_nth_hole`` instead of ``n_holes``, which is NaN on this engine path.
# * A majority filter of one pass on face neighbours, then patches below
#   ``min_patch_m3`` downgraded.
# * Unclassified as the fallback, and one override of the east block to Indicated.

# %%
# With real data
# --------------
# * The CP would justify each threshold from the deposit's continuity and drilling.
# * Smoothing would be judged against mining scale, not only a patch volume.
# * Overrides would cite evidence such as reconciliation or twin holes.
# * Thresholds would be tested for sensitivity: how much tonnage moves per category.

# %%
# Exercises
# ---------
# * Set ``smoothing_passes`` to 3. Watch the transitions and the cross-table.
# * Replace ``dist_nth_hole`` with ``local_spacing`` in the Measured rule. Which value
#   gives a similar footprint, and why is it not 15 m?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
