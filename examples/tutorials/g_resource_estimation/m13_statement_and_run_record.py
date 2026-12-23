"""
13. The statement and the run record
====================================

Every earlier step ends here: the classified cells that pass the economic-extraction
test become a resource statement. This page builds it, rounds and words it, and compares
it with a previous statement. It then collects the evidence of the whole study into a
run record indexed by Table 1 item.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the synthetic project, the statement, its
   formatting and the run record), ``torch`` (the Gaussian-field engine the project
   rebuilds), ``scipy`` (neighbour searches and the constraining shell), ``matplotlib``
   (figures)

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

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.tonnage import (
    cell_tonnes, grade_tonnage_curve, tonnage_grade,
)
from gempy_plugins.property_estimation.validation import global_mean_check

# %%
# The plugin imports of this page are the statement, its formatting and the run record:

# %%
from gempy_plugins.resource_reporting import (
    Category, CutoffRule, apply_cutoff, assess_extrapolation, build_statement, combine,
    min_contiguous_volume,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SECTION, copper_project,
)
from gempy_plugins.resource_reporting.plotting import (
    CATEGORY_COLORS, SERIES_COLORS, section_slice,
)
from gempy_plugins.resource_reporting.run_record import RunRecord
from gempy_plugins.resource_reporting.standards.perc_2021 import (
    TABLE1_ITEMS, evidence_index, format_statement, round_sig,
)

# sphinx_gallery_start_ignore
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

pd.set_option('display.max_colwidth', None)  # show the full text of every table cell
# sphinx_gallery_end_ignore

# %%
# ``copper_project`` rebuilds every earlier step. The choices this page reads all come
# from ``CHOICES``:

# %%
project = copper_project(upto='extraction')
block_model = project.block_model
classification, extraction = project.classification, project.extraction
shown = ('cutoff_pct', 'previous_cutoff_pct', 'min_contiguous_m3',
         'contiguity_connectivity', 'extrapolation_factor', 'gt_cutoffs_pct',
         'statement_sf', 'inferred_sf')
pd.Series({key: CHOICES[key] for key in shown}, dtype=object).to_frame('value')

# %%
# What the statement counts
# -------------------------
# A cell is reported when two decisions agree: the CP gave it a category, and it passes
# the extraction test (cut-off, constraining shell, contiguity). Classified cells
# outside the test are excluded; unclassified cells never appear in a statement.

# %%
codes = classification.category.astype(float)
in_lower = block_model.domain_volume_fraction(project.lower_group) > 0
codes[~in_lower] = np.nan  # blank outside the lower unit
reported = (classification.category > 0) & extraction.mask
order = [Category.UNCLASSIFIED, Category.MEASURED, Category.INDICATED,
         Category.INFERRED]
cmap = ListedColormap([CATEGORY_COLORS[c] for c in order])  # index = category code

# %%
# Two sections at the same place: every category of the lower unit, and only the cells
# the statement reports:

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
panels = ((codes, 'Category of every cell'),
          (np.where(reported, codes, np.nan), 'Reported: classified, inside the test'))
for ax, (values, title) in zip(axes, panels):
    array, view = section_slice(block_model, values, SECTION)
    ax.imshow(array, origin='lower', extent=view.extent, cmap=cmap, vmin=-.5, vmax=3.5,
              interpolation='nearest')
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', lw=1, ls='--')
    ax.set(title=title, xlabel='x (m)')
axes[0].set_ylabel('z (m)')
fig.suptitle(f"What the statement counts, {view.label}")
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 3.8)  # two wide panels and a legend on the right
categories = [Patch(color=CATEGORY_COLORS[c], label=c.label)
              for c in order[1:] + order[:1]]
boundary = Line2D([], [], color='k', ls='--', label='fault-block boundary (see page 2)')
axes[1].legend(handles=categories + [boundary], loc='upper left',
               bbox_to_anchor=(1.01, 1.))
# sphinx_gallery_end_ignore
fig_reported = fig

# %%
# Building the statement
# ----------------------
# ``build_statement`` splits the reported cells by category, domain and mining source.
# Tonnes are per-domain cell tonnes; grades are tonnage-weighted; contained copper is
# computed from unrounded values. The reference point and the density basis travel with
# every row (``T1-4.5(v)``, ``T1-4.5(vii)``). All reported cells lie inside the
# constraining shell, so the one source is open pit. The grades are the estimate, not
# the realizations, so the cut-off acted on a smoothed estimate. Each cell carries the
# estimate at its centre as the grade of the whole 4 m cell
# (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`).

# %%
how = dict(reference_point='in situ', density_basis='dry',
           by=('category', 'domain', 'source'), domains=project.domains,
           source_masks={'open_pit': project.shell.mask})
statement = build_statement(block_model, classification, extraction, {'cu': '%'}, **how)

# %%
# The unrounded rows, one per category and domain:

# %%
pd.DataFrame([{'category': row.category.label, 'domain': row.domain,
               'source': row.source, 'tonnes': row.tonnes,
               'Cu grade (%)': row.grades['cu'],
               'contained Cu (t)': row.contained['cu']}
              for row in statement.rows]).round(
    {'tonnes': 0, 'Cu grade (%)': 3, 'contained Cu (t)': 0})

# %%
# The excluded tonnes, and a check of the total against ``tonnage_grade`` over the same
# cells:

# %%
excluded = statement.metadata['excluded_tonnes']
print('Excluded tonnes:',
      {k: round(v) for k, v in excluded.items() if isinstance(v, float)})
check = tonnage_grade(block_model, reported, 'cu', domain=project.lower_group)
total = statement.total()
pd.DataFrame({'tonnes': [total.tonnes, check.tonnes],
              'Cu grade (%)': [total.grades['cu'], check.grade['cu']]},
             index=['statement total', 'tonnage_grade, same cells']).round(
    {'tonnes': 0, 'Cu grade (%)': 3})

# %%
# Rounding and wording
# --------------------
# The unrounded rows suggest a precision the estimate does not have.
# ``format_statement`` rounds half-up to significant figures, fewer for Inferred, and qualifies every
# Inferred figure (``C6.22``). Contained content is rounded from its unrounded value.
# The number of figures is the CP's choice; here it is an illustrative convention.

# %%
formatted = format_statement(statement, sf=CHOICES['statement_sf'],
                             inferred_sf=CHOICES['inferred_sf'])
pd.DataFrame(formatted.rows, columns=formatted.columns).set_index('Category')

# %%
# The notes that travel with the table, and the wording check of its text (``C6.19``):

# %%
print('Wording flags (C6.19):', formatted.term_flags or 'none')
pd.DataFrame({'notes of the statement': formatted.notes})

# %%
# Each part of the statement is rounded on its own, so the table also records whether
# its rounded parts add up:

# %%
pd.DataFrame(formatted.record['sum_checks']).set_index('label')

# %%
# The Inferred total does not add up after rounding, because each part is rounded on
# its own. ``format_statement`` also refuses two presentations (``C6.15``, ``C6.16``):
# a total of categories not shown on their own, and contained copper without its
# tonnes and grade. First the two Inferred rows, rounded to two figures:

# %%
west, east = (r.tonnes for r in statement.rows_for(Category.INFERRED))
inferred = {'west': west, 'west, rounded': round_sig(west, 2),
            'east': east, 'east, rounded': round_sig(east, 2),
            'sum of rounded': round_sig(west, 2) + round_sig(east, 2),
            'rounded sum': round_sig(west + east, 2)}
pd.Series({k: float(v) for k, v in inferred.items()}, name='Inferred tonnes').round()

# %%
# Then the two presentations, each refused with its reason:

# %%
refused = {}
for kwargs in (dict(categories=['measured', 'indicated']),
               dict(columns=('tonnes', 'contained'))):
    try:
        format_statement(statement, sf=CHOICES['statement_sf'], **kwargs)
    except ValueError as error:
        refused[str(kwargs)] = str(error)
pd.DataFrame({'refused with': refused}).rename_axis('presentation')

# %%
# The change since the previous statement
# ---------------------------------------
# A disclosure states how the estimate changed (``T1-4.5(vi)``). Here the "previous"
# statement is the same model at the earlier cut-off; in practice it is the last
# published one. It goes through the same chain (cut-off, shell, contiguity), so
# the two compare like with like.

# %%
previous_rule = CutoffRule('cu', '>=', CHOICES['previous_cutoff_pct'], unit='%',
                           basis='in situ Cu %, CP-defined for this synthetic example')
previous_test = combine(apply_cutoff(block_model, previous_rule), project.shell)
contiguous = min_contiguous_volume(previous_test, block_model,
                                   volume_m3=CHOICES['min_contiguous_m3'],
                                   connectivity=CHOICES['contiguity_connectivity'])
previous_test = combine(previous_test, contiguous)

# %%
# ``diff`` compares the two statements row by row:

# %%
previous = build_statement(block_model, classification, previous_test, {'cu': '%'},
                           **how)
change = statement.diff(
    previous, previous_label=f"same model at {CHOICES['previous_cutoff_pct']:g} % Cu"
)
print(change.to_evidence()[0].summary)
pd.DataFrame([{'category': row.category.label, 'domain': row.domain,
               'previous (t)': row.tonnes_previous, 'current (t)': row.tonnes_current,
               'change (t)': row.tonnes_change,
               'grade change (% Cu)': row.grade_change['cu']}
              for row in change.rows]).round(
    {'previous (t)': 0, 'current (t)': 0, 'change (t)': 0, 'grade change (% Cu)': 3})

# %%
# A waterfall chart walks from the previous total to the current one, one statement row
# at a time. The steps are small against the total, so the axis does not start at zero.

# %%
steps = [(f"{r.category.label}\n{r.domain.split(', ')[1]}", r.tonnes_change / 1e3,
          r.category) for r in change.rows]
start, end = change.total.tonnes_previous / 1e3, change.total.tonnes_current / 1e3
assert np.isclose(start + sum(step[1] for step in steps), end)
floor = 0.97 * start  # axis floor, kt (display only)

# %%
# The bars: grey for the two totals, the category colour for the change of each row.

# %%
fig, ax = plt.subplots()
ax.bar(0, start - floor, bottom=floor, color='#666666')
level = start
for k, (label, delta, category) in enumerate(steps, start=1):
    ax.bar(k, delta, bottom=level, color=CATEGORY_COLORS[category])
    level += delta
ax.bar(len(steps) + 1, end - floor, bottom=floor, color='#333333')
ax.set(ylabel=f'Reported tonnes (kt; axis starts at {floor:.0f})',
       title='Change in reported tonnes since the previous statement')
# sphinx_gallery_start_ignore
level = start
for k, (label, delta, category) in enumerate(steps, start=1):
    ax.annotate(f"{delta:+.1f}", (k, level + max(delta, 0)), ha='center', va='bottom',
                xytext=(0, 2), textcoords='offset points', fontsize=8)
    ax.plot([k - 1.4, k + .4], [level, level], color='k', lw=.6)
    level += delta
ax.plot([len(steps) - .4, len(steps) + .6], [end, end], color='k', lw=.6)
ax.bar_label(ax.containers[0], [f"{start:.1f}"], fontsize=8)
ax.bar_label(ax.containers[-1], [f"{end:.1f}"], fontsize=8)
ticks = ([f"previous\n{CHOICES['previous_cutoff_pct']:g} % cut-off"]
         + [step[0] for step in steps] + [f"current\n{CHOICES['cutoff_pct']:g} % cut-off"])
ax.set_xticks(range(len(steps) + 2), ticks, fontsize=8)
ax.set_ylim(floor, 1.03 * end)
fig.set_size_inches(9, 4.2)
# sphinx_gallery_end_ignore
fig_waterfall = fig

# %%
# Where did the tonnes come from? The cells added by the lower cut-off sit at the edges
# of the reported body and are low grade. That is why each row that gains tonnes loses
# grade. The Inferred west row is unchanged: all its cells already passed at 0.5 %.

# %%
added = reported & ~previous_test.mask
both = np.where(reported & previous_test.mask, 1., np.where(added, 2., np.nan))
array, view = section_slice(block_model, both, SECTION)
fig, ax = plt.subplots()
ax.imshow(array, origin='lower', extent=view.extent, interpolation='nearest', vmin=.5,
          vmax=2.5, cmap=ListedColormap(['#bdbdbd', SERIES_COLORS[2]]))
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', lw=1, ls='--')
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f"Cells added since the previous statement\n{view.label}")
# sphinx_gallery_start_ignore
ax.legend(handles=[Patch(color='#bdbdbd', label='in both statements'),
                   Patch(color=SERIES_COLORS[2],
                         label=f"added at {CHOICES['cutoff_pct']:g} % Cu"),
                   Line2D([], [], color='k', ls='--',
                          label='fault-block boundary\n(see page 2)')],
          loc='upper left', bbox_to_anchor=(1.01, 1.))
fig.set_size_inches(6.5, 3.8)
# sphinx_gallery_end_ignore

# %%
# The cells added, and their mean estimated grade:

# %%
mean_added = np.nanmean(block_model.fields['cu'][added])
pd.Series({'cells added': int(added.sum()),
           'mean estimated grade (% Cu)': round(mean_added, 2)}, name='added cells')

# %%
# A check only a synthetic deposit allows
# ---------------------------------------
# The truth is known here, so we can evaluate the same reported cells with the true
# grade and density. A real study cannot do this. One seed illustrates; it does not evaluate
# the workflow, which is the job of the ``evaluation`` package.

# %%
true_tonnes = cell_tonnes(block_model, domain=project.lower_group,
                          density=project.truth.density)
true_metal = true_tonnes * project.truth.grade
true_grades = []
for row in statement.rows:
    in_domain = block_model.domain_volume_fraction(project.domains[row.domain]) > 0
    cells = reported & (classification.category == row.category.code) & in_domain
    true_grades.append(true_metal[cells].sum() / true_tonnes[cells].sum())

# %%
# Each row as a line from its estimated grade (filled dot) to its true grade (open
# dot):

# %%
fig, ax = plt.subplots()
for k, (row, true_grade) in enumerate(zip(statement.rows, true_grades)):
    colour = CATEGORY_COLORS[row.category]
    ax.plot([row.grades['cu'], true_grade], [k, k], color=colour, lw=1)
    ax.scatter(row.grades['cu'], k, color=colour, zorder=3)
    ax.scatter(true_grade, k, facecolor='white', edgecolor=colour, zorder=3)
ax.set(xlabel='Cu grade (%)', title='Grade of each statement row: estimate and truth')
ax.invert_yaxis()
# sphinx_gallery_start_ignore
ax.set_yticks(range(len(statement.rows)),
              [f"{r.category.label}, {r.domain.split(', ')[1]}" for r in statement.rows])
ax.legend(handles=[Line2D([], [], color='k', marker='o', ls='', label='estimate'),
                   Line2D([], [], color='k', marker='o', mfc='white', mec='k', mew=1,
                          ls='', label='truth (synthetic only)')],
          loc='lower right', fontsize=8)
fig.set_size_inches(7, 3.4)
# sphinx_gallery_end_ignore

# %%
# All reported cells together, estimate against the synthetic truth:

# %%
true_total = true_metal[reported].sum() / true_tonnes[reported].sum()
pd.DataFrame({'tonnes': [total.tonnes, true_tonnes[reported].sum()],
              'Cu grade (%)': [total.grades['cu'], true_total]},
             index=['estimate', 'truth (synthetic, true density)']).round(
    {'tonnes': 0, 'Cu grade (%)': 3})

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
# (:ref:`sphx_glr_tutorials_g_resource_estimation_f06_validation.py`), the
# grade-tonnage curve
# (:ref:`sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py`) and the
# extrapolation (:ref:`sphx_glr_tutorials_g_resource_estimation_l12_extrapolation.py`).
# Evidence with no report, such as the structural model, the CP adds as a note.

# %%
OUT = Path(tempfile.mkdtemp(prefix='statement_record_'))  # record and figures go here
record = RunRecord('Synthetic copper project: statement and evidence')
mean_checks = []
for label, key in project.domains.items():
    by_domain = project.by_domain[label]
    mean = declustered_mean(by_domain.values, by_domain.weights)
    in_block = block_model.volume_fraction[key] > 0
    mean_checks.append(global_mean_check(block_model, 'cu', mean, mask=in_block))

# %%
# The grade-tonnage curve and the extrapolation report of the Inferred cells:

# %%
gt_curve = grade_tonnage_curve(block_model, in_lower, 'cu',
                               np.array(CHOICES['gt_cutoffs_pct']),
                               domain=project.lower_group)
is_inferred = classification.category == Category.INFERRED.code
inferred_reported = is_inferred & extraction.mask
extrapolation = assess_extrapolation(
    block_model, project.lower_samples.xyz, inferred_reported, basis='distance',
    nominal_spacing=project.spacing, factor=CHOICES['extrapolation_factor'],
    domain=project.lower_group,
)

# %%
# Every report goes in, in the order of the workflow. The statement goes in after
# ``diff()``, so ``T1-4.5(vi)`` holds the change table:

# %%
for report in [
    project.compositing_report, project.capping_report, *mean_checks, project.ensemble,
    project.spacing, *project.indicator_reports, classification, extraction, gt_curve,
    extrapolation, check, statement, formatted,
]:
    record.extend(report)

# %%
# The CP's notes are payloads the reports cannot write: the structural model, the
# estimation choices and the run parameters.

# %%
structure = dict(units=project.units,
                 domains={k: list(v) for k, v in project.domains.items()})
estimation = {key: CHOICES[key] for key in (
    'length_scale_m', 'anisotropy_ratio', 'nugget_fraction', 'unknown_mean_factor',
    'cap_pct', 'composite_length_m')}
run_parameters = {key: CHOICES[key] for key in (
    'n_frequencies', 'basis_seed', 'master_seed', 'n_realizations', 'geology_seed',
    'embedding')}

# %%
# Each note goes in under its item ID, with a summary sentence:

# %%
cp_notes = [
    ('T1-4.1(i)', 'note', structure,
     'Structural model: two layers cut by a vertical fault, interpolated by GemPy.'),
    ('T1-4.2(ii)', 'method', estimation,
     'Estimation: unknown-mean conditioning of capped grades on geological '
     'coordinates, per fault block; the nugget is a share of the total variance.'),
    ('T1-4.2(iv)', 'parameter', run_parameters,
     'Run parameters of the engine and the ensembles (seeds and basis sizes).'),
]
for item_id, kind, payload, note in cp_notes:
    record.add(item_id, kind, payload, summary=note)

# %%
# The two figures of this page go in as evidence, one item ID each:

# %%
figures = ((fig_reported, 'reported_cells', 'T1-4.4(i)'),
           (fig_waterfall, 'change', 'T1-4.5(vi)'))
for figure, name, item_id in figures:
    figure.savefig(OUT / f'{name}.png', dpi=110)
    title = figure.get_suptitle() or figure.axes[0].get_title()
    saved = str(OUT / f'{name}.png')
    record.add(item_id, 'figure', dict(figure=name), artefacts=[saved],
               summary=f"Figure: {title}")

# %%
# Last come the software versions. Then the record is written, as JSON and as Markdown:

# %%
record.software_versions(
    ['gempy', 'gempy_engine', 'gempy_plugins', 'numpy', 'scipy', 'torch', 'matplotlib']
)
record.to_json(str(OUT / 'run_record.json'))
record.to_markdown(str(OUT / 'run_record.md'))
print(f"{len(record.items)} evidence items written to {OUT}:")
pd.DataFrame([(item.item_id, item.kind, item.summary) for item in record.items],
             columns=['item ID', 'kind', 'summary'])

# %%
# The Table 1 evidence index
# --------------------------
# ``evidence_index`` lists, per indexed item, what the record holds. "CP to complete"
# means this run produced nothing for it. "Out of scope" items are never produced by the
# package: QA/QC, sign-off, ESG and anything beyond Mineral Resources. ``T1-4.2(iii)``
# stays open because one variable is estimated; the industrial-minerals page produces
# that evidence
# (:ref:`sphx_glr_tutorials_g_resource_estimation_n14_industrial_minerals.py`).

# %%
index = evidence_index(record)


def status(item_id, item):
    """What the record holds for one Table 1 item."""
    if not item.in_scope:
        return 'out of scope (CP)'
    return f"{len(index[item_id])} item(s)" if index[item_id] else 'CP to complete'


pd.DataFrame([(item_id, item.paraphrase, status(item_id, item))
              for item_id, item in TABLE1_ITEMS.items()],
             columns=['item', 'paraphrase', 'status']).set_index('item')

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
# * Change the previous cut-off to 0.3 % and see which rows gain tonnes and which lose
#   grade.

# %%
# Built with
# ----------
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment. Each
# row shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran. The same versions are in the run
# record as the software evidence (``T1-4.2(iv)``), which flags any difference.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version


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

# %%
# The software evidence of the run record, as it was written:

# %%
(software,) = record.by_item('T1-4.2(iv)')[-1:]
print(f"Run record {record.metadata['run_id']}, Python {software.payload['python']} on "
      f"{software.payload['platform']}: {software.summary}")
pd.DataFrame({
    package: {'installed metadata': installed or 'not installed',
              'imported': (software.payload['imported'][package] or {}).get(
                  'version', 'not imported')}
    for package, installed in software.payload['packages'].items()
}).T.rename_axis('package')

# sphinx_gallery_thumbnail_number = 2
