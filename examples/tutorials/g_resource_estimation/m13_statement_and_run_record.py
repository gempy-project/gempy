"""
13. The statement and the run record
====================================

Every earlier step ends here: the classified cells that pass the economic-extraction
test become a resource statement. This page builds it, rounds and words it, and compares
it with a previous statement. It then collects the evidence of the whole study into a run
record indexed by Table 1 item.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the synthetic project, the statement, its
                       formatting and the run record), ``torch`` (the Gaussian-field
                       engine the project rebuilds), ``scipy`` (neighbour searches and
                       the constraining shell), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='extraction')`` rebuilds every earlier step: the drillhole
   tables (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the
   domains and block model (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   composites and caps (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`),
   the estimate (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`), the
   realizations (:ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py`), the
   geological ensemble (:ref:`sphx_glr_tutorials_g_resource_estimation_h08_geological_uncertainty.py`),
   the indicators (:ref:`sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py`),
   the classification (:ref:`sphx_glr_tutorials_g_resource_estimation_j10_classification.py`)
   and the extraction test (:ref:`sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py`).
"""

# %%
# The project so far, and the choices this page uses
# --------------------------------------------------
# The record serves a Competent Person (CP) preparing a disclosure oriented to the PERC
# Reporting Standard 2021. It is **not a compliance tool**: the CP writes and signs the
# disclosure.

# %%
import sys
import tempfile
from pathlib import Path

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.tonnage import cell_tonnes, grade_tonnage_curve, tonnage_grade
from gempy_plugins.property_estimation.validation import global_mean_check
from gempy_plugins.resource_reporting import (
    Category, CutoffRule, apply_cutoff, assess_extrapolation, build_statement, combine, min_contiguous_volume)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SECTION, copper_project)
from gempy_plugins.resource_reporting.plotting import CATEGORY_COLORS, SERIES_COLORS, section_slice
from gempy_plugins.resource_reporting.run_record import RunRecord
from gempy_plugins.resource_reporting.standards.perc_2021 import (
    TABLE1_ITEMS, evidence_index, format_statement, round_sig)

project = copper_project(upto='extraction')
bm, classification, extraction = project.block_model, project.classification, project.extraction
for key in ('cutoff_pct', 'previous_cutoff_pct', 'min_contiguous_m3', 'contiguity_connectivity',
            'extrapolation_factor', 'gt_cutoffs_pct', 'statement_sf', 'inferred_sf'):
    print(f"{key:<24} {CHOICES[key]}")

# %%
# What the statement counts
# -------------------------
# A cell is reported when two decisions agree: the CP gave it a category, and it passes
# the extraction test (cut-off, constraining shell, contiguity). Classified cells
# outside the test are excluded; unclassified cells never appear in a statement.

# %%
codes = classification.category.astype(float)
codes[bm.domain_volume_fraction(project.lower_group) == 0] = np.nan      # blank outside the lower unit
reported = (classification.category > 0) & extraction.mask
order = [Category.UNCLASSIFIED, Category.MEASURED, Category.INDICATED, Category.INFERRED]   # index = code
cmap = ListedColormap([CATEGORY_COLORS[c] for c in order])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained', sharey=True)
for ax, values, title in ((axes[0], codes, 'Category of every cell of the lower unit'),
                          (axes[1], np.where(reported, codes, np.nan), 'Reported: classified and inside the test')):
    array, s = section_slice(bm, values, SECTION)
    ax.imshow(array, origin='lower', extent=s.extent, cmap=cmap, vmin=-.5, vmax=3.5, interpolation='nearest')
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', lw=1, ls='--')
    ax.set(title=title, xlabel='x (m)')
axes[0].set_ylabel('z (m)')
axes[1].legend(handles=[Patch(color=CATEGORY_COLORS[c], label=c.label) for c in order[1:] + order[:1]]
               + [Line2D([], [], color='k', ls='--', label='fault-block boundary (see page 2)')],
               loc='upper left', bbox_to_anchor=(1.01, 1.), frameon=False)
fig.suptitle(f"What the statement counts, {s.label}")
fig_reported = fig

# %%
# Building the statement
# ----------------------
# ``build_statement`` splits the reported cells by category, domain and mining source.
# Tonnes are per-domain cell tonnes; grades are tonnage-weighted; contained copper is
# computed from unrounded values. The reference point and the density basis travel with
# every row (``T1-4.5(v)``, ``T1-4.5(vii)``). All reported cells lie inside the
# constraining shell, so the one source is open pit. The grades are the estimate, not the
# realizations, so the cut-off acted on a smoothed estimate. Each cell carries the
# estimate at its centre as the grade of the whole 4 m cell
# (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`).

# %%
how = dict(reference_point='in situ', density_basis='dry', by=('category', 'domain', 'source'),
           domains=project.domains, source_masks={'open_pit': project.shell.mask})
statement = build_statement(bm, classification, extraction, {'cu': '%'}, **how)
for row in statement.rows:
    print(f"{row.category.label:<10} {row.domain:<24} {row.source:<9} {row.tonnes:>9,.0f} t "
          f"{row.grades['cu']:.3f} % Cu {row.contained['cu']:>6,.0f} t Cu")
print('Excluded tonnes:', {k: round(v) for k, v in statement.metadata['excluded_tonnes'].items()
                           if isinstance(v, float)})
check = tonnage_grade(bm, reported, 'cu', domain=project.lower_group)
print(f"Total {statement.total().tonnes:,.0f} t at {statement.total().grades['cu']:.3f} % Cu; "
      f"tonnage_grade over the same cells: {check.tonnes:,.0f} t at {check.grade['cu']:.3f} % Cu")

# %%
# Rounding and wording
# --------------------
# The unrounded rows suggest a precision the estimate does not have. ``format_statement``
# rounds half-up to significant figures, fewer for Inferred, and qualifies every
# Inferred figure (``C6.22``). Contained content is rounded from its unrounded value.
# The number of figures is the CP's choice; here it is an illustrative convention.

# %%
formatted = format_statement(statement, sf=CHOICES['statement_sf'], inferred_sf=CHOICES['inferred_sf'])
print(formatted.to_markdown())
print('\nWording flags (C6.19):', formatted.term_flags or 'none')
for checked in formatted.record['sum_checks']:
    print(f"{checked['label']:<16} rounded parts add up: {checked['adds_up']}")

# %%
# The Inferred total does not add up after rounding, because each part is rounded on
# its own. ``format_statement`` also refuses two presentations (``C6.15``, ``C6.16``):
# a total of categories not shown on their own, and contained copper without its
# tonnes and grade.

# %%
west, east = (r.tonnes for r in statement.rows_for(Category.INFERRED))
print(f"{west:,.0f} t -> {round_sig(west, 2):,f}; {east:,.0f} t -> {round_sig(east, 2):,f}; "
      f"sum of rounded {round_sig(west, 2) + round_sig(east, 2):,f}; rounded sum {round_sig(west + east, 2):,f}")
for kwargs in (dict(categories=['measured', 'indicated']), dict(columns=('tonnes', 'contained'))):
    try:
        format_statement(statement, sf=CHOICES['statement_sf'], **kwargs)
    except ValueError as error:
        print(f"{kwargs} refused: {error}")

# %%
# The change since the previous statement
# ---------------------------------------
# A disclosure states how the estimate changed (``T1-4.5(vi)``). Here the "previous"
# statement is the same model at the earlier cut-off; in practice it is the last
# published one. It goes through the same chain (cut-off, shell, contiguity), so
# the two compare like with like.

# %%
previous_cutoff = apply_cutoff(bm, CutoffRule('cu', '>=', CHOICES['previous_cutoff_pct'], unit='%',
                                              basis='in situ Cu %, CP-defined for this synthetic example'))
previous_test = combine(previous_cutoff, project.shell)
previous_test = combine(previous_test, min_contiguous_volume(previous_test, bm, volume_m3=CHOICES['min_contiguous_m3'],
                                                             connectivity=CHOICES['contiguity_connectivity']))
previous = build_statement(bm, classification, previous_test, {'cu': '%'}, **how)
change = statement.diff(previous, previous_label=f"same model at {CHOICES['previous_cutoff_pct']:g} % Cu")
for row in change.rows:
    print(f"{row.category.label:<10} {row.domain:<24} {row.tonnes_previous:>9,.0f} t -> {row.tonnes_current:>9,.0f} t"
          f" ({row.tonnes_change:+,.0f} t), grade {row.grade_change['cu']:+.3f} % Cu")
print(change.to_evidence()[0].summary)

# %%
# A waterfall chart walks from the previous total to the current one, one statement row
# at a time. The steps are small against the total, so the axis does not start at zero.

# %%
steps = [(f"{r.category.label}\n{r.domain.split(', ')[1]}", r.tonnes_change / 1e3, r.category) for r in change.rows]
start, end = change.total.tonnes_previous / 1e3, change.total.tonnes_current / 1e3
assert np.isclose(start + sum(s[1] for s in steps), end)
fig, ax = plt.subplots(figsize=(9, 4.2), layout='constrained')
floor = 0.97 * start                                  # axis floor, kt (display only)
ax.bar(0, start - floor, bottom=floor, color='#666666')
level = start
for k, (label, delta, category) in enumerate(steps, start=1):
    ax.bar(k, delta, bottom=level, color=CATEGORY_COLORS[category])
    ax.annotate(f"{delta:+.1f}", (k, level + max(delta, 0)), ha='center', va='bottom', fontsize=8,
                xytext=(0, 2), textcoords='offset points')
    ax.plot([k - 1.4, k + .4], [level, level], color='k', lw=.6)
    level += delta
ax.plot([len(steps) - .4, len(steps) + .6], [end, end], color='k', lw=.6)
ax.bar(len(steps) + 1, end - floor, bottom=floor, color='#333333')
ax.bar_label(ax.containers[0], [f"{start:.1f}"], fontsize=8)
ax.bar_label(ax.containers[-1], [f"{end:.1f}"], fontsize=8)
ax.set_xticks(range(len(steps) + 2), [f"previous\n{CHOICES['previous_cutoff_pct']:g} % cut-off"]
              + [s[0] for s in steps] + [f"current\n{CHOICES['cutoff_pct']:g} % cut-off"], fontsize=8)
ax.set_ylim(floor, 1.03 * end)
ax.set(ylabel=f'Reported tonnes (kt; axis starts at {floor:.0f})', title='Change in reported tonnes since the '
       'previous statement, by statement row')
fig_waterfall = fig

# %%
# Where did the tonnes come from? The cells added by the lower cut-off sit at the edges
# of the reported body and are low grade. That is why each row that gains tonnes loses
# grade. The Inferred west row is unchanged: all its cells already passed at 0.5 %.

# %%
added = reported & ~previous_test.mask
array, s = section_slice(bm, np.where(reported & previous_test.mask, 1., np.where(added, 2., np.nan)), SECTION)
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout='constrained')
ax.imshow(array, origin='lower', extent=s.extent, interpolation='nearest', vmin=.5, vmax=2.5,
          cmap=ListedColormap(['#bdbdbd', SERIES_COLORS[2]]))
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', lw=1, ls='--')
ax.legend(handles=[Patch(color='#bdbdbd', label='in both statements'),
                   Patch(color=SERIES_COLORS[2], label=f"added at {CHOICES['cutoff_pct']:g} % Cu"),
                   Line2D([], [], color='k', ls='--', label='fault-block boundary\n(see page 2)')],
          loc='upper left', bbox_to_anchor=(1.01, 1.), frameon=False)
ax.set(xlabel='x (m)', ylabel='z (m)', title=f"Cells added since the previous statement\n{s.label}")
print(f"{added.sum()} cells added, mean estimated grade {np.nanmean(bm.fields['cu'][added]):.2f} % Cu")

# %%
# A check only a synthetic deposit allows
# ---------------------------------------
# The truth is known here, so we can evaluate the same reported cells with the true grade
# and density. A real study cannot do this. One seed illustrates; it does not evaluate
# the workflow, which is the job of the ``evaluation`` package.

# %%
true_tonnes = cell_tonnes(bm, domain=project.lower_group, density=project.truth.density)
fig, ax = plt.subplots(figsize=(7, 3.4), layout='constrained')
for k, row in enumerate(statement.rows):
    cells = reported & (classification.category == row.category.code) & (
        bm.domain_volume_fraction(project.domains[row.domain]) > 0)
    true_grade = np.sum((true_tonnes * project.truth.grade)[cells]) / np.sum(true_tonnes[cells])
    colour = CATEGORY_COLORS[row.category]
    ax.plot([row.grades['cu'], true_grade], [k, k], color=colour, lw=1)
    ax.scatter(row.grades['cu'], k, color=colour, zorder=3)
    ax.scatter(true_grade, k, facecolor='white', edgecolor=colour, zorder=3)
ax.set_yticks(range(len(statement.rows)), [f"{r.category.label}, {r.domain.split(', ')[1]}" for r in statement.rows])
ax.set(xlabel='Cu grade (%)', title='Grade of each statement row: estimate and truth')
ax.legend(handles=[Line2D([], [], color='k', marker='o', ls='', label='estimate'),
                   Line2D([], [], color='k', marker='o', mfc='white', ls='', label='truth (synthetic only)')],
          loc='lower right', fontsize=8)
ax.invert_yaxis()
true_total = np.sum((true_tonnes * project.truth.grade)[reported]) / np.sum(true_tonnes[reported])
print(f"All reported cells: estimate {statement.total().grades['cu']:.3f} % Cu, truth {true_total:.3f} % Cu; "
      f"{statement.total().tonnes:,.0f} t estimated vs {true_tonnes[reported].sum():,.0f} t with the true density")

# %%
# Tonnes agree closely: the density varies little. Grades differ more. Measured and
# Indicated west sit below the truth, partly because the estimate comes from capped
# composites while the true grades have no cap. The small Inferred east row, far from
# the holes, is the furthest off.

# %%
# The run record
# --------------
# Every report of the study has ``to_evidence()``. The run record collects them with the
# figures, the CP's notes and the software versions, and writes JSON and Markdown.
# The helper keeps the reports of each stage, so we gather them here. Three reports of
# other pages are recomputed here: the global mean check
# (:ref:`sphx_glr_tutorials_g_resource_estimation_f06_validation.py`), the grade-tonnage
# curve (:ref:`sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py`) and the
# extrapolation (:ref:`sphx_glr_tutorials_g_resource_estimation_l12_extrapolation.py`).
# Evidence with no report, such as the structural model, the CP adds as a note.

# %%
OUT = Path(tempfile.mkdtemp(prefix='statement_record_'))   # the record and its figures go here
record = RunRecord('Synthetic copper project: statement and evidence')
mean_checks = [global_mean_check(bm, 'cu', declustered_mean(project.by_domain[label].values,
                                                             project.by_domain[label].weights),
                                 mask=bm.volume_fraction[key] > 0) for label, key in project.domains.items()]
lower_cells = bm.domain_volume_fraction(project.lower_group) > 0
gt_curve = grade_tonnage_curve(bm, lower_cells, 'cu', np.array(CHOICES['gt_cutoffs_pct']),
                               domain=project.lower_group)
extrapolation = assess_extrapolation(bm, project.lower_samples.xyz,
                                     (classification.category == Category.INFERRED.code) & extraction.mask,
                                     basis='distance', nominal_spacing=project.spacing,
                                     factor=CHOICES['extrapolation_factor'], domain=project.lower_group)
for report in [project.compositing_report, project.capping_report, *mean_checks, project.ensemble, project.spacing,
               *project.indicator_reports, classification, extraction, gt_curve, extrapolation, check, statement,
               formatted]:
    record.extend(report)       # the statement after diff(), so T1-4.5(vi) holds the change table
c = CHOICES
record.add('T1-4.1(i)', 'note', dict(units=project.units, domains={k: list(v) for k, v in project.domains.items()}),
           summary='Structural model: two layers cut by a vertical fault, interpolated by GemPy.')
record.add('T1-4.2(ii)', 'method', {k: c[k] for k in ('length_scale_m', 'anisotropy_ratio', 'nugget_fraction',
                                                      'unknown_mean_factor', 'cap_pct', 'composite_length_m')},
           summary='Estimation: unknown-mean conditioning of capped grades on geological coordinates, per '
                   'fault block; the nugget is a share of the total variance.')
record.add('T1-4.2(iv)', 'parameter', {k: c[k] for k in ('n_frequencies', 'basis_seed', 'master_seed',
                                                         'n_realizations', 'geology_seed', 'embedding')},
           summary='Run parameters of the engine and the ensembles (seeds and basis sizes).')
for fig_, name, item_id in ((fig_reported, 'reported_cells', 'T1-4.4(i)'), (fig_waterfall, 'change', 'T1-4.5(vi)')):
    fig_.savefig(OUT / f'{name}.png', dpi=110)
    record.add(item_id, 'figure', dict(figure=name), artefacts=[str(OUT / f'{name}.png')],
               summary=f"Figure: {fig_.get_suptitle() or fig_.axes[0].get_title()}")
record.software_versions(['gempy', 'gempy_engine', 'gempy_plugins', 'numpy', 'scipy', 'torch', 'matplotlib'])
record.to_json(str(OUT / 'run_record.json'))
record.to_markdown(str(OUT / 'run_record.md'))
print(f"{len(record.items)} evidence items written to {OUT}:")
for item in record.items:
    print(f"  {item.item_id:<12} {item.kind:<10} {item.summary[:88]}")

# %%
# The Table 1 evidence index
# --------------------------
# ``evidence_index`` lists, per indexed item, what the record holds. "CP to complete"
# means this run produced nothing for it. "Out of scope" items are never produced by the
# package: QA/QC, sign-off, ESG and anything beyond Mineral Resources. ``T1-4.2(iii)``
# stays open because one variable is estimated; the industrial-minerals page produces
# that evidence (:ref:`sphx_glr_tutorials_g_resource_estimation_n14_industrial_minerals.py`).

# %%
index = evidence_index(record)
print(f"{'item':<12} {'paraphrase':<60} status")
for item_id, item in TABLE1_ITEMS.items():
    status = ('out of scope (CP)' if not item.in_scope else
              f"{len(index[item_id])} item(s)" if index[item_id] else 'CP to complete')
    print(f"{item_id:<12} {item.paraphrase:<60} {status}")

# %%
# Choices made here
# -----------------
# * Reference point in situ, dry density basis, rows by category, domain and source.
# * Rounding to ``statement_sf`` figures, ``inferred_sf`` for Inferred, qualified with
#   "approximately" (an industry convention, used for illustration only).
# * The "previous" statement is the same model at ``previous_cutoff_pct``, through the
#   same shell and contiguity step.
# * Grade-tonnage curve points ``gt_cutoffs_pct``, 0 to 2 % Cu in 0.1 % steps
#   (CP-defined), shared by the series through ``CHOICES``.

# %%
# With real data
# --------------
# * The previous statement is the last published one, often from another model and
#   other data. The change then needs an explanation per cause, not per row.
# * No truth exists; the check against reconciliation or production data replaces it.
# * Contained metal may be omitted; if shown, tonnes and grade must sit beside it.

# %%
# Exercises
# ---------
# * Set ``inferred_sf=3`` and check whether the Inferred total now adds up.
# * Change the previous cut-off to 0.3 % and see which rows gain tonnes and which lose grade.

# %%
# Built with
# ----------
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment. Each
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran. The same versions are in the run
# record as the software evidence (``T1-4.2(iv)``), which flags any difference.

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

(software,) = record.by_item('T1-4.2(iv)')[-1:]
print(f"\nRun record {record.metadata['run_id']}: {software.summary}")
for package, installed in software.payload['packages'].items():
    module = software.payload['imported'][package]
    print(f"  {package:<15} installed metadata {installed or 'not installed':<40} "
          f"imported {module['version'] if module else 'not imported'}")
print(f"Python {software.payload['python']} on {software.payload['platform']}")
