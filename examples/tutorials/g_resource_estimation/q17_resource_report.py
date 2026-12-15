"""
17. The resource report
=======================

Pages 1 to 16 each teach one step. This page runs the whole copper workflow in one
call and ends where a study ends: a report the Competent Person (CP) can review. It
rebuilds the statement and the run record of page 13 and adds the evidence figures.
``build_report`` then writes the report as Markdown, HTML and PDF.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz,resource-reporting-report]"``
             and the `pandoc <https://pandoc.org>`_ program on the PATH
   :Beyond core GemPy: ``gempy_plugins``: the project, statement, record and report.
                       ``torch`` and ``scipy``: used by the project helper.
                       ``matplotlib`` and ``pyvista``: 2D figures and 3D views.
                       ``pandoc`` and ``weasyprint``: the HTML and the PDF.
                       Poppler's ``pdftoppm`` (optional): the page previews.
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   The statement and run record of
   :ref:`page 13 <sphx_glr_tutorials_g_resource_estimation_m13_statement_and_run_record.py>`,
   the 3D views of :ref:`page 15 <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>`,
   and the figures of pages :ref:`6 <sphx_glr_tutorials_g_resource_estimation_f06_validation.py>`,
   :ref:`7 <sphx_glr_tutorials_g_resource_estimation_g07_simulation.py>`,
   :ref:`10 <sphx_glr_tutorials_g_resource_estimation_j10_classification.py>` to
   :ref:`12 <sphx_glr_tutorials_g_resource_estimation_l12_extrapolation.py>`.
"""

# %%
# The whole workflow in one call
# ------------------------------
# ``copper_project(upto='extraction')`` runs every stage of pages 1 to 13, in order. The
# report serves a CP preparing a disclosure oriented to the PERC Reporting Standard
# 2021. It is **not a compliance tool**: the CP reviews, completes and signs it.

# %%
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.lines import Line2D

from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.tonnage import cell_tonnes, grade_tonnage_curve, tonnage_grade
from gempy_plugins.property_estimation.validation import global_mean_check, swath
from gempy_plugins.resource_reporting import (
    Category, CutoffRule, PanelScheme, apply_cutoff, assess_extrapolation, build_report, build_statement, combine,
    min_contiguous_volume, panel_intervals)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, STAGES, copper_project)
from gempy_plugins.resource_reporting.plotting import (
    CATEGORY_COLORS, SERIES_COLORS, figure_evidence, plot_categories_section, plot_extrapolation, plot_grade_tonnage,
    plot_panel_intervals, plot_rpeee, plot_swath, to_pyvista_grid)
from gempy_plugins.resource_reporting.run_record import RunRecord
from gempy_plugins.resource_reporting.standards.perc_2021 import format_statement

project = copper_project(upto='extraction')
bm, classification, extraction = project.block_model, project.classification, project.extraction
c = CHOICES
for key in ('cap_pct', 'cutoff_pct', 'previous_cutoff_pct', 'panel_level', 'extrapolation_factor',
            'statement_sf', 'inferred_sf'):
    print(f"{key:<22} {c[key]}")

# %%
# What each stage produced
# ------------------------
# One call hides a lot of work, so we print one line per stage. The lines are counts
# and the evidence summaries the stages wrote; every number comes from this run.

# %%
lower = bm.domain_volume_fraction(project.lower_group) > 0          # cells of the mineralized unit
tables, composited = project.tables, project.compositing_report
STEP_NAMES = {'cutoff': 'cut-off', 'shell': 'constraining shell', 'contiguity': 'contiguity'}
summary = {
    'tables': f"{len(tables['collar']['hole_id'])} holes, {len(tables['assay']['hole_id'])} assay intervals; "
              f"GemPy units {project.units}",
    'samples': f"{len(project.samples.hole_id)} desurveyed intervals",
    'composites': f"{composited.n_input} intervals into {composited.n_output} composites of {composited.length:g} m; "
                  f"{project.capping_report.n_capped} values capped at {project.capping_report.cap_value} % Cu",
    'block_model': f"{bm.resolution} cells of {bm.cell_volume:g} m3; {int(lower.sum())} in the lower unit; "
                   f"{len(project.lower_samples.xyz)} composites in its two domains",
    'estimate': f"mean estimated Cu over the lower unit {np.nanmean(bm.fields['cu'][lower]):.3f} %",
    'realizations': f"{project.realizations.values.shape[0]} conditional realizations of Cu",
    'ensemble': project.ensemble.to_evidence()[0].summary,
    'indicators': f"{len(project.indicators)} indicators per cell; nominal spacing "
                  f"{project.spacing.nominal_spacing:.1f} m",
    'classification': ', '.join(f"{k.label} {n}" for k, n in classification.counts().items()) + ' cells',
    'extraction': ', '.join(f"{STEP_NAMES.get(k, k)} {n}" for k, n in extraction.record['step_retained_cells'].items())
                  + ' cells kept (whole model; cut-off and shell each alone, contiguity on the cells both keep)',
}
for stage in STAGES:
    print(f"{stage:<15} {summary[stage]}")

# %%
# The chain narrows the tonnes step by step. A cell is reported when the CP classified
# it **and** it passes the cut-off, the constraining shell and the contiguity step. The
# bars show the tonnes of the lower unit that survive each filter, in order. The table
# under the chart prints what each filter removes.

# %%
tonnes = cell_tonnes(bm, domain=project.lower_group)
classified = lower & (classification.category > 0)
funnel = [('lower unit', lower), ('classified', classified)]
for key, step in extraction.steps.items():                        # cutoff, shell, contiguity masks
    funnel.append((f"and {STEP_NAMES.get(key, key)}", funnel[-1][1] & np.asarray(step, dtype=bool)))
reported = funnel[-1][1]                                           # classified and kept by every step
fig, ax = plt.subplots(figsize=(8, 3.6), layout='constrained')
kt = [tonnes[mask].sum() / 1e3 for _, mask in funnel]
bars = ax.barh(range(len(funnel)), kt, color=[SERIES_COLORS[0]] * (len(funnel) - 1) + [SERIES_COLORS[2]])
ax.bar_label(bars, [f"{v:,.1f} kt" for v in kt], padding=3, fontsize=8)
ax.set_yticks(range(len(funnel)), [name for name, _ in funnel[:-1]] + [f"{funnel[-1][0]}:\nreported"])
ax.invert_yaxis()
ax.set_xlim(0, 1.15 * max(kt))
ax.set(xlabel='tonnes of the lower unit (kt, dry, in situ)',
       title='Tonnes left after each filter, from the lower unit to the reported cells')
print(f"{'filter':<26}{'cells removed':>14}{'kt removed':>12}")
for (_, before), (name, after), kt_before, kt_after in zip(funnel, funnel[1:], kt, kt[1:]):
    print(f"{name:<26}{int(before.sum() - after.sum()):>14}{kt_before - kt_after:>12.1f}")

# %%
# The model in 3D
# ---------------
# Before the paperwork, three views of what the report describes, as on page 15. They
# show the estimate with the composites, the categories (page 10), and the reported
# cells on the shell floor (page 11). All three keep the whole cells north of y = 22 m,
# the section of the 2D section figures. Cells are unlit, so their colors match the legend.

# %%
CAMERA = [(215., -198., 195.), (40., 12., 48.), (0., 0., 1.)]   # position, focal point, view-up (m)
CU = dict(cmap='viridis', clim=(0., c['cap_pct']), lighting=False, scalar_bar_args=dict(
    title='Cu (%)', vertical=True, position_x=.87, position_y=.42, height=.46, fmt='%.1f'))
BOUNDARY = pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.), i_size=100.,
                    j_size=40.).extract_feature_edges()
grid = to_pyvista_grid(bm, {'cu': bm.fields['cu'], 'lower': lower, 'category': classification.category,
                            'reported': reported, 'shell': project.shell.mask.astype(float)})


def new_plotter(title):
    """A plotter with the model box, the fault-block boundary, axes in m, a title and the series camera."""
    plotter = pv.Plotter(window_size=(900, 600))
    plotter.add_mesh(pv.Box(bm.extent).outline(), color='#4d4d4d')
    plotter.add_mesh(BOUNDARY, color='k', line_width=2, label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")
    plotter.add_title(title, font_size=11)
    plotter.show_bounds(xtitle='x (m)', ytitle=f"y, {bm.extent[2]:g} to {bm.extent[3]:g} m", ztitle='z (m)',
                        font_size=12, location='outer', n_xlabels=3, n_zlabels=3, show_ylabels=False, fmt='%.0f')
    plotter.camera_position = CAMERA
    return plotter


def add_legend(plotter, size, labels=None):
    """Lower-left legend, clear of the axis labels, with black text (VTK draws the text in the entry color)."""
    box = plotter.add_legend(labels=labels, bcolor='w', face='rectangle', loc='lower left', size=size)
    box.SetPosition(.01, .02)
    box.ScalarVisibilityOn()
    for i in range(box.GetNumberOfEntries()):
        swatch = pv.wrap(box.GetEntrySymbol(i)).copy()
        swatch.cell_data['rgb'] = np.tile((255 * np.array(box.GetEntryColor(i))).astype(np.uint8), (swatch.n_cells, 1))
        swatch.set_active_scalars('rgb', preference='cell')
        box.SetEntry(i, swatch, box.GetEntryString(i), [0., 0., 0.])


def opened(mesh):                                  # whole cells north of the section (y > 22 m)
    return mesh.clip(normal='y', origin=(0., SECTION[1], 0.), invert=False, crinkle=True)


def cells_of(mesh, code):                          # the cells of one category code
    return mesh.threshold((code - .5, code + .5), scalars='category')


samples = project.lower_samples                    # capped composites of the lower unit
points = pv.PolyData(samples.xyz)
points['cu'] = samples.values
plotter = new_plotter('Estimated Cu in the lower unit and the composites (cut near y = 22 m)')
plotter.add_mesh(opened(grid.threshold(.5, scalars='lower')), scalars='cu', show_edges=True, edge_color='#4d4d4d',
                 **CU)
plotter.add_mesh(points, scalars='cu', render_points_as_spheres=True, point_size=9, show_scalar_bar=False,
                 **{k: v for k, v in CU.items() if k != 'scalar_bar_args'})
add_legend(plotter, (.3, .09), labels=[[f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)", 'k'],
                                       [f"all {len(samples.xyz)} capped composites (not cut)", '#4d4d4d']])
plotter.show()

# %%
plotter = new_plotter('Categories of the lower unit (cut near y = 22 m)')
for category in (Category.MEASURED, Category.INDICATED, Category.INFERRED):
    part = opened(cells_of(grid, category.code))
    plotter.add_mesh(part, color=CATEGORY_COLORS[category], show_edges=True, edge_color='#4d4d4d', lighting=False,
                     label=f"{category.label}: {part.n_cells} cells shown")
add_legend(plotter, (.3, .14))
plotter.show()

# %%
floor = grid.cell_data_to_point_data().contour([.5], scalars='shell')
reported_cells = grid.threshold(.5, scalars='reported')
plotter = new_plotter('Reported cells on the floor of the shell (cells cut near y = 22 m)')
plotter.add_mesh(floor, color='#9e9e9e', opacity=.6, label='floor of the constraining shell (not cut)')
for category in (Category.MEASURED, Category.INDICATED, Category.INFERRED):
    total = cells_of(reported_cells, category.code).n_cells
    part = opened(cells_of(reported_cells, category.code))
    plotter.add_mesh(part, color=CATEGORY_COLORS[category], show_edges=True, edge_color='#4d4d4d', lighting=False,
                     label=f"{category.label}: {part.n_cells} of {total} reported cells shown")
add_legend(plotter, (.36, .17))
plotter.show()

# %%
# The statement
# -------------
# As on page 13, ``build_statement`` splits the reported cells by category, domain and
# source, and ``format_statement`` rounds them. The "previous" statement is the same
# model at the earlier cut-off, through the same chain. ``diff`` records the change.

# %%
how = dict(reference_point='in situ', density_basis='dry', by=('category', 'domain', 'source'),
           domains=project.domains, source_masks={'open_pit': project.shell.mask})
statement = build_statement(bm, classification, extraction, {'cu': '%'}, **how)
previous_test = combine(apply_cutoff(bm, CutoffRule('cu', '>=', c['previous_cutoff_pct'], unit='%',
                                                    basis='in situ Cu %, CP-defined for this synthetic example')),
                        project.shell)
previous_test = combine(previous_test, min_contiguous_volume(previous_test, bm, volume_m3=c['min_contiguous_m3'],
                                                             connectivity=c['contiguity_connectivity']))
previous = build_statement(bm, classification, previous_test, {'cu': '%'}, **how)
change = statement.diff(previous, previous_label=f"same model at {c['previous_cutoff_pct']:g} % Cu")
formatted = format_statement(statement, sf=c['statement_sf'], inferred_sf=c['inferred_sf'])
print(formatted.to_markdown())
print('\nWording flags of the statement (C6.19):', formatted.term_flags or 'none')
print(change.to_evidence()[0].summary)

# %%
# The evidence figures
# --------------------
# The report shows figures, and each figure is evidence for one item ID. The
# ``plot_*`` functions draw them with a caption; ``figure_evidence`` saves one and
# returns its evidence item. Finish a figure before saving it. Under each figure we
# print the number the CP should read from it. The first is the swath plot (page 6).

# %%
OUT = Path(tempfile.mkdtemp(prefix='resource_report_'))   # the figures and the report go here
figure_items = []
BOUNDARY_STYLE = dict(color='k', linestyle='-.', linewidth=.9)   # the plugin draws the section line dashed
BOUNDARY_2D = Line2D([], [], label='fault-block boundary', **BOUNDARY_STYLE)


def keep(fig, name, summary):
    """Save a finished ``plot_*`` figure and keep its evidence item."""
    figure_items.append(figure_evidence(fig, OUT / f'{name}.png', dpi=100, summary=f'Figure: {summary}'))


def add_boundary(axes, extra=()):
    """Draw the fault-block boundary on every axes; add it and ``extra`` handles to the plugin's legend."""
    for ax in axes:
        ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, **BOUNDARY_STYLE)
    legend, handles = axes[-1].get_legend(), list(extra) + [BOUNDARY_2D]
    axes[-1].legend(handles=legend.legend_handles + handles, labels=[t.get_text() for t in legend.get_texts()]
                    + [h.get_label() for h in handles], loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8,
                    frameon=False)


domains = project.domains                         # the two fault blocks of the lower unit
volumes = {label: bm.cell_volume * bm.volume_fraction[key].sum() for label, key in domains.items()}
weights = np.zeros(len(samples))                  # declustering weights, scaled by domain volume (page 6)
for label, key in domains.items():
    weights[samples.fault_id == key[1]] = project.by_domain[label].weights * volumes[label] / sum(volumes.values())
swath_result = swath(bm, samples, 'cu', axis=0, width=13., mask=lower, sample_weights=weights)
fig, (ax_mean, _) = plot_swath(swath_result, unit='%', figsize=(8, 4.8),
                               caption='Swath along x of the Cu estimate and the declustered capped composites; '
                                       f'dash-dot: fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m).')
ax_mean.axvline(FAULT_BLOCK_BOUNDARY_X_M, label='fault-block boundary', **BOUNDARY_STYLE)
ax_mean.legend(fontsize=8, frameon=False)
keep(fig, 'swath', 'swath plot of the Cu estimate and the declustered composites along x.')
k = np.flatnonzero(swath_result.centers < FAULT_BLOCK_BOUNDARY_X_M)[-1]   # last swath west of the boundary
print(f"Swaths at x = {swath_result.centers[k]:g} and {swath_result.centers[k + 1]:g} m: estimate "
      f"{swath_result.estimate_mean[k]:.2f} -> {swath_result.estimate_mean[k + 1]:.2f} % Cu, composites "
      f"{swath_result.sample_mean[k]:.2f} -> {swath_result.sample_mean[k + 1]:.2f} % Cu")

# %%
# Read the step across the fault-block boundary. The estimate and the composites drop
# together, so the estimate keeps the contrast between the blocks. Elsewhere the two
# curves stay close; the swath without composites shows the estimate alone.
#
# The panel intervals (page 7) come from the conditional realizations. Read their
# width: it is the local uncertainty behind the categories.

# %%
panel = ' x '.join(f"{n * (hi - lo) / cells:g}" for n, lo, hi, cells in   # panel size in m, from the run
                   zip(c['panel_reblock'], bm.extent[::2], bm.extent[1::2], bm.resolution)) + ' m'
intervals = panel_intervals(project.realizations, bm, PanelScheme(reblock=c['panel_reblock']), c['panel_level'],
                            domain=project.lower_group)
fig, _ = plot_panel_intervals(intervals, variable='cu', unit='%', figsize=(8, 4.2),
                              caption=f"Simulated {c['panel_level']:.0%} intervals of {panel} panel grades "
                                      f"({project.realizations.values.shape[0]} realizations).")
keep(fig, 'panel_intervals', f"simulated intervals of {panel} panel grades.")
q10, q50, q90 = np.nanpercentile(intervals.rel_halfwidth, [10, 50, 90])
print(f"{len(intervals.mean)} panels of {panel}; relative half-width of the {c['panel_level']:.0%} interval: "
      f"median {q50:.0%}, 10th to 90th percentile {q10:.0%} to {q90:.0%}")

# %%
# The grade-tonnage curve (page 11) shows how the tonnes and the grade answer the
# cut-off. Read both cut-offs of the statement. Over the whole lower unit the step
# between them is larger than the ``diff`` above, which counts only reported cells.

# %%
gt_curve = grade_tonnage_curve(bm, lower, 'cu', np.array(c['gt_cutoffs_pct']), domain=project.lower_group)
fig, axes = plot_grade_tonnage(gt_curve, labels=['lower unit, estimate'], figsize=(8, 5.6),
                               caption='Grade-tonnage curve of the Cu estimate over the lower unit (point support).')
for ax in axes:
    ax.axvline(c['cutoff_pct'], color='#c0392b', linestyle='--', label=f"CP cut-off {c['cutoff_pct']} %")
axes[0].legend(fontsize=8, frameon=False)
keep(fig, 'grade_tonnage', 'grade-tonnage curve of the lower unit with the CP cut-off.')
for cutoff in (c['cutoff_pct'], c['previous_cutoff_pct']):
    i = int(np.argmin(np.abs(gt_curve.cutoffs - cutoff)))
    print(f"cut-off {cutoff} % Cu: {gt_curve.tonnes[i] / 1e3:.1f} kt at {gt_curve.grade[i]:.2f} % Cu (lower unit)")

# %%
# The last three are sections at y = 22 m. The categories (page 10) come first. Read
# how they split between the fault blocks: here every Measured cell is in the west block.

# %%
fig, ax = plot_categories_section(classification, bm, section=SECTION, samples=samples,
                                  sample_window=SAMPLE_WINDOW_M, figsize=(7, 4.6),
                                  caption='Categories proposed by the CP criteria, after smoothing and the CP '
                                          'override; dash-dot: fault-block boundary.')
add_boundary([ax], extra=ax.get_legend_handles_labels()[0])   # the plugin's legend lacks the composites
keep(fig, 'categories', 'section through the categories at y = 22 m.')
for label, key in domains.items():
    in_block = bm.volume_fraction[key] > 0
    print(f"{label:<24}", ', '.join(f"{cat.label} {int(np.sum(in_block & (classification.category == cat.code)))}"
                                    for cat in (Category.MEASURED, Category.INDICATED, Category.INFERRED)), 'cells')

# %%
# The economic-extraction test (page 11) shows all steps combined, then each step. The
# cut-off and the shell each act alone; contiguity acts on the cells both keep. So its
# panel equals the combined one here. Read which cells each step removes: the shell
# takes the deep cells of the east block. The funnel table gives the tonnes; here
# contiguity removes none.

# %%
fig, axes = plot_rpeee(extraction, bm, section=SECTION, figsize=(11, 4.0),
                       caption='Economic-extraction test: cut-off, constraining shell and minimum contiguous volume.')
add_boundary(axes)
keep(fig, 'rpeee', 'the economic-extraction test, step by step, at y = 22 m.')

# %%
# The last figure is the clause 6.7 evidence (page 12). Read the share of reported
# Inferred tonnes beyond the CP's threshold distance from a composite (printed below).
# Then read where those cells sit: at the west edge of the model, past the last holes.

# %%
inferred_reported = (classification.category == Category.INFERRED.code) & extraction.mask
extrapolation = assess_extrapolation(bm, samples.xyz, inferred_reported, basis='distance',
                                     nominal_spacing=project.spacing, factor=c['extrapolation_factor'],
                                     domain=project.lower_group)
fig, axes = plot_extrapolation(extrapolation, bm, samples, section=SECTION, mask=inferred_reported,
                               sample_window=SAMPLE_WINDOW_M, figsize=(12, 5),
                               caption='Reported Inferred cells (Inferred after the economic-extraction test).')
add_boundary(axes, extra=[Line2D([], [], color='#191919', linestyle='--', linewidth=1,
                                 label=f"section y = {SECTION[1]:g} m (plan)")])
keep(fig, 'extrapolation', 'extrapolated reported Inferred cells, plan and section.')
print(f"{extrapolation.proportion_tonnes:.1%} of the reported Inferred tonnes are extrapolated (threshold "
      f"{extrapolation.metadata['threshold_distance_m']:.1f} m); farthest such cell "
      f"{extrapolation.metadata['max_distance_extrapolated_m']:.1f} m from a composite")

# %%
# The run record
# --------------
# As on page 13, the record collects every report's ``to_evidence()``, the CP's notes and
# the software versions. We add the six figure items and the swath and panel reports.
# The statement goes in after ``diff``, so ``T1-4.5(vi)`` holds the change table.

# %%
record = RunRecord('Synthetic copper project: resource report')
mean_checks = [global_mean_check(bm, 'cu', declustered_mean(project.by_domain[label].values,
                                                             project.by_domain[label].weights),
                                 mask=bm.volume_fraction[key] > 0) for label, key in domains.items()]
check = tonnage_grade(bm, reported, 'cu', domain=project.lower_group)
for report in [project.compositing_report, project.capping_report, *mean_checks, swath_result, project.ensemble,
               project.spacing, *project.indicator_reports, intervals, classification, extraction, gt_curve,
               extrapolation, check, statement, formatted]:
    record.extend(report)
record.extend(figure_items)
record.add('T1-4.1(i)', 'note', dict(units=project.units, domains={k: list(v) for k, v in domains.items()}),
           summary='Structural model: two layers cut by a vertical fault, interpolated by GemPy.')
record.add('T1-4.2(ii)', 'method', {k: c[k] for k in ('length_scale_m', 'anisotropy_ratio', 'nugget_fraction',
                                                      'unknown_mean_factor', 'cap_pct', 'composite_length_m')},
           summary='Estimation: unknown-mean conditioning of capped grades on geological coordinates, per '
                   'fault block; the nugget is a share of the total variance.')
record.add('T1-4.2(iv)', 'parameter', {k: c[k] for k in ('n_frequencies', 'basis_seed', 'master_seed',
                                                         'n_realizations', 'geology_seed', 'embedding')},
           summary='Run parameters of the engine and the ensembles (seeds and basis sizes).')
record.software_versions(['gempy', 'gempy_engine', 'gempy_plugins', 'numpy', 'scipy', 'torch', 'matplotlib'])
for item in figure_items:
    print(f"{item.item_id:<11} {Path(item.artefacts[0]).name:<20} {item.summary}")
print(f"{len(record.items)} evidence items for {len(set(record.item_ids()))} item IDs (Table 1 items and clause 6 IDs)")

# %%
# Building the report
# -------------------
# ``build_report`` writes ``report.md`` always, ``report.html`` with pandoc and
# ``report.pdf`` with WeasyPrint. A missing tool is listed in ``notes``; it never stops
# the script. ``project_notes`` are short lines for the cover. The returned
# ``ReportPaths`` say what was written. The report has a cover, four numbered sections
# and one heading per figure. The cover says the numbers are synthetic and that the
# tools are not a compliance tool; a blank waits for the CP's name. Everything goes to
# a temporary folder, with the run record as JSON and Markdown: copy it to keep it.

# %%
paths = build_report(record, formatted, OUT / 'report', project_notes=[
    'Deposit: synthetic faulted copper deposit, two layers and one vertical fault.',
    f"Data: {len(tables['collar']['hole_id'])} drillholes, {len(samples.xyz)} capped "
    f"{c['composite_length_m']:g} m composites in the mineralized unit.",
    'Scope: Mineral Resources only; sampling QA/QC and the CP sign-off are not covered.',
    'Built by the GemPy resource-estimation tutorial, page 17.'])
for name in ('markdown', 'html', 'pdf'):
    path = getattr(paths, name)
    print(f"{name:<9} {path.name:<12} {path.stat().st_size / 1e3:>8.0f} kB" if path else f"{name:<9} not written")
print('figures  ', [f.name for f in paths.figures])
print('notes    ', paths.notes or 'none')
print('term flags', [(f['term'], f['message'][:50]) for f in paths.term_flags] or 'none')
print('folder   ', OUT / 'report', sorted(path.name for path in (OUT / 'report').iterdir()))
text = paths.markdown.read_text()
print('\nSections:\n' + '\n'.join(line for line in text.splitlines() if line.startswith('#')))

# %%
# The evidence index
# ------------------
# Section 2 lists every item ID in scope (Table 1 items and clause 6 IDs) with a short
# paraphrase. It shows what the record holds and links each item to its figures. "none
# recorded" is work for the CP: this run produced nothing for it. The first rows:

# %%
index = text[text.index('## 2. Evidence index'):text.index('## 3. Figures')].strip().splitlines()
rows = [line for line in index if line.startswith('| `')]
print('\n'.join(index[:6] + rows[:14]))
print(f"... {len(rows)} rows; {sum('none recorded' in r for r in rows)} with no evidence recorded")
print(index[-1])

# %%
# The PDF, page by page
# ---------------------
# ``pdftoppm`` (from poppler) renders the first two pages at 100 dpi: the cover with the
# statement, then the evidence index. We trim the white margins and show one page per
# figure. Without ``pdftoppm`` or a PDF, we print a note and skip the preview.

# %%
if paths.pdf is not None and shutil.which('pdftoppm'):
    subprocess.run(['pdftoppm', '-r', '100', '-l', '2', '-png', str(paths.pdf), str(OUT / 'page')],
                   capture_output=True, timeout=60)
preview = sorted(OUT.glob('page-*.png'))           # page-1.png, page-2.png
print(f"{len(preview)} pages rendered" if preview else f"No preview: no PDF or no pdftoppm. {paths.notes}")
for number, png in enumerate(preview, start=1):
    image = plt.imread(png)
    rows, cols = np.nonzero(image[..., :3].min(axis=2) < .9)       # the printed part of the page
    fig, ax = plt.subplots(figsize=(7, 9.5), layout='constrained')
    ax.imshow(image[rows.min():rows.max() + 1, cols.min():cols.max() + 1])
    ax.set_axis_off()
    ax.set_title(f"report.pdf, page {number} (rendered at 100 dpi, margins trimmed)", fontsize=10)

# %%
# Choices made here
# -----------------
# * Every threshold comes from ``CHOICES``: CP-defined for this synthetic example.
# * A 13 m swath width, so a swath edge falls on the fault-block boundary (page 6).
# * Six evidence figures; a real report adds a drillhole plan and the geological model.
# * Previews of pages 1 and 2 only; the other pages hold the figures and the appendix.

# %%
# With real data
# --------------
# * The project helper becomes your own script: one function per stage, run in order.
# * The CP edits the Markdown, fills the blanks and adds what the record cannot hold.
# * Keep the run record with the report: it holds the payloads and software versions.

# %%
# Exercises
# ---------
# * Pass ``competent_person='A. Name'`` to ``build_report`` and find it on the cover.
# * Add the waterfall figure of page 13 with ``figures=[(path, caption)]`` and find it
#   in section 3.
# * Rerun ``assess_extrapolation`` with ``factor=1.5``, rebuild the record and the
#   report, and compare the C6.7 share in the appendix.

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "matplotlib", "pyvista",
                "weasyprint"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
