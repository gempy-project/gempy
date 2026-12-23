"""
17. The resource report
=======================

Pages 1 to 16 each teach one step. This page runs the whole copper workflow in one
call and ends where a study ends: a report the Competent Person (CP) can review. It
rebuilds the statement and the run record of page 13 and adds the evidence figures.
``build_report`` then writes the report as Markdown, HTML and PDF.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 8 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

    pip install \\
    "gempy_plugins[resource-reporting,resource-reporting-viz,resource-reporting-report]"

   **Beyond core GemPy:** ``gempy_plugins`` (the project, statement, record and
   report), ``torch`` and ``scipy`` (used by the project helper), ``matplotlib`` and
   ``pyvista`` (2D figures and 3D views), ``pandoc`` and ``weasyprint`` (the HTML and
   the PDF; the `pandoc <https://pandoc.org>`_ program must be on the PATH) and,
   optionally, Poppler's ``pdftoppm`` (the page previews).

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

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv

from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, STAGES, copper_project,
)

project = copper_project(upto='extraction')
block_model = project.block_model
classification, extraction = project.classification, project.extraction
# sphinx_gallery_start_ignore
# Plumbing for the tables and figures below; it runs but is not shown on the page.
from matplotlib.lines import Line2D

pd.set_option('display.max_colwidth', None)  # show the full text of every table cell

CAMERA = [(215., -198., 195.), (40., 12., 48.), (0., 0., 1.)]  # position, focus, up
CU_BAR = dict(title='Cu (%)', vertical=True, position_x=.87, position_y=.42, height=.46,
              fmt='%.1f')
BOUNDARY = pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.),
                    i_size=100., j_size=40.).extract_feature_edges()
BOUNDARY_STYLE = dict(color='k', linestyle='-.', linewidth=.9)  # section lines: dashed
BOUNDARY_2D = Line2D([], [], label='fault-block boundary', **BOUNDARY_STYLE)


def new_plotter(title):
    """A plotter with the model box, the fault-block boundary, axes and the camera."""
    plotter = pv.Plotter()
    plotter.add_mesh(pv.Box(block_model.extent).outline(), color='#4d4d4d')
    plotter.add_mesh(BOUNDARY, color='k', line_width=2,
                     label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")
    plotter.add_title(title, font_size=11)
    y0, y1 = block_model.extent[2:4]
    plotter.show_bounds(xtitle='x (m)', ytitle=f"y, {y0:g} to {y1:g} m", ztitle='z (m)',
                        font_size=12, location='outer', n_xlabels=3, n_zlabels=3,
                        show_ylabels=False, fmt='%.0f')
    plotter.camera_position = CAMERA
    return plotter


def add_legend(plotter, size, labels=None):
    """Lower-left legend with black text (VTK draws the text in the entry color)."""
    box = plotter.add_legend(labels=labels, bcolor='w', face='rectangle',
                             loc='lower left', size=size)
    box.SetPosition(.01, .02)
    box.ScalarVisibilityOn()
    for i in range(box.GetNumberOfEntries()):
        swatch = pv.wrap(box.GetEntrySymbol(i)).copy()
        rgb = (255 * np.array(box.GetEntryColor(i))).astype(np.uint8)
        swatch.cell_data['rgb'] = np.tile(rgb, (swatch.n_cells, 1))
        swatch.set_active_scalars('rgb', preference='cell')
        box.SetEntry(i, swatch, box.GetEntryString(i), [0., 0., 0.])


def add_boundary(axes, extra=(), plan_section=False):
    """Draw the fault-block boundary on every axes and add it to the plugin's legend."""
    for ax in axes:
        ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, **BOUNDARY_STYLE)
    handles = list(extra) + [BOUNDARY_2D]
    if plan_section:
        handles.insert(0, Line2D([], [], color='#191919', linestyle='--', linewidth=1,
                                 label=f"section y = {SECTION[1]:g} m (plan)"))
    legend = axes[-1].get_legend()
    labels = [t.get_text() for t in legend.get_texts()]
    labels += [h.get_label() for h in handles]
    axes[-1].legend(handles=legend.legend_handles + handles, labels=labels,
                    loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8)


def resize(fig, width, height):
    """Give a ``plot_*`` figure another shape and rewrap its caption to fit."""
    from gempy_plugins.resource_reporting.plotting import set_caption
    fig.set_size_inches(width, height)
    set_caption(fig, fig._resource_reporting['caption'])


def page_figure():
    """A portrait figure for one rendered PDF page."""
    return plt.subplots(figsize=(7, 9.5))


def markdown_table(lines):
    """A Markdown table as a DataFrame, without backticks and link targets."""
    import re
    cells = [[re.sub(r'`|\]\(#[^)]*\)|\[', '', cell).strip()
              for cell in line.strip().strip('|').split('|')] for line in lines]
    return pd.DataFrame(cells[2:], columns=cells[0])
# sphinx_gallery_end_ignore

# %%
# The CP's choices this page reads most, all from ``CHOICES``:

# %%
shown = ('cap_pct', 'cutoff_pct', 'previous_cutoff_pct', 'panel_level',
         'extrapolation_factor', 'statement_sf', 'inferred_sf')
pd.Series({key: CHOICES[key] for key in shown}, dtype=object).to_frame('value')

# %%
# What each stage produced
# ------------------------
# One call hides a lot of work, so we show one line per stage. The lines are counts
# and the evidence summaries the stages wrote; every number comes from this run. The
# first three stages read, desurvey and composite the drillholes:

# %%
tables, composited = project.tables, project.compositing_report
capped = project.capping_report
summary = {
    'tables': f"{len(tables['collar']['hole_id'])} holes, "
              f"{len(tables['assay']['hole_id'])} assay intervals; "
              f"GemPy units {project.units}",
    'samples': f"{len(project.samples.hole_id)} desurveyed intervals",
    'composites': f"{composited.n_input} intervals into {composited.n_output} "
                  f"composites of {composited.length:g} m; {capped.n_capped} values "
                  f"capped at {capped.cap_value} % Cu",
}

# %%
# The next four build the block model, the estimate and the two ensembles:

# %%
lower = block_model.domain_volume_fraction(project.lower_group) > 0  # lower-unit cells
summary.update({
    'block_model': f"{block_model.resolution} cells of {block_model.cell_volume:g} m3; "
                   f"{int(lower.sum())} in the lower unit; "
                   f"{len(project.lower_samples.xyz)} composites in its two domains",
    'estimate': "mean estimated Cu over the lower unit "
                f"{np.nanmean(block_model.fields['cu'][lower]):.3f} %",
    'realizations': f"{project.realizations.values.shape[0]} conditional realizations "
                    "of Cu",
    'ensemble': project.ensemble.to_evidence()[0].summary,
})

# %%
# The last three give the indicators, the categories and the economic-extraction test.
# The table lists all ten stages in order:

# %%
STEP_NAMES = {'cutoff': 'cut-off', 'shell': 'constraining shell',
              'contiguity': 'contiguity'}
kept = extraction.record['step_retained_cells']
categories = classification.counts().items()
summary.update({
    'indicators': f"{len(project.indicators)} indicators per cell; nominal spacing "
                  f"{project.spacing.nominal_spacing:.1f} m",
    'classification': ', '.join(f"{k.label} {n}" for k, n in categories) + ' cells',
    'extraction': ', '.join(f"{STEP_NAMES.get(k, k)} {n}" for k, n in kept.items())
                  + ' cells kept (whole model; cut-off and shell each alone, contiguity'
                  ' on the cells both keep)',
})
pd.DataFrame({'what it produced': [summary[stage] for stage in STAGES]},
             index=pd.Index(STAGES, name='stage'))

# %%
# The chain narrows the tonnes step by step. A cell is reported when the CP classified
# it **and** it passes the cut-off, the constraining shell and the contiguity step. We
# follow the cells of the lower unit through each filter, in order:

# %%
from gempy_plugins.property_estimation.tonnage import cell_tonnes

tonnes = cell_tonnes(block_model, domain=project.lower_group)
classified = lower & (classification.category > 0)
funnel = {'lower unit': lower, 'classified': classified}
for key, step in extraction.steps.items():  # cutoff, shell, contiguity masks
    kept_so_far = list(funnel.values())[-1]
    funnel[f"and {STEP_NAMES.get(key, key)}"] = kept_so_far & np.asarray(step, bool)
reported = list(funnel.values())[-1]  # classified and kept by every step
kt = pd.Series({name: tonnes[mask].sum() / 1e3 for name, mask in funnel.items()})
cells = pd.Series({name: int(mask.sum()) for name, mask in funnel.items()})

# %%
# The bars show the tonnes of the lower unit that survive each filter.

# %%
from gempy_plugins.resource_reporting.plotting import SERIES_COLORS

fig, ax = plt.subplots()
colors = [SERIES_COLORS[0]] * (len(kt) - 1) + [SERIES_COLORS[2]]
bars = ax.barh(kt.index, kt.values, color=colors)
ax.bar_label(bars, [f"{v:,.1f} kt" for v in kt], padding=3)
ax.invert_yaxis()
ax.set(xlabel='tonnes of the lower unit (kt, dry, in situ)',
       title='Tonnes left after each filter, from the lower unit to the reported cells')
# sphinx_gallery_start_ignore
ax.set_yticks(range(len(kt)), list(kt.index[:-1]) + [f"{kt.index[-1]}:\nreported"])
ax.set_xlim(0, 1.15 * kt.max())
fig.set_size_inches(8, 3.6)  # a short chart: five bars
# sphinx_gallery_end_ignore

# %%
# The table lists what each filter removes, in cells and in kilotonnes:

# %%
removed = pd.DataFrame({'cells removed': cells.shift() - cells,
                        'kt removed': kt.shift() - kt}).iloc[1:]
removed.astype({'cells removed': int}).round(1)

# %%
# The model in 3D
# ---------------
# Before the paperwork, three views of what the report describes, as on page 15. They
# show the estimate with the composites, the categories (page 10), and the reported
# cells on the shell floor (page 11). All three keep the whole cells north of y = 22 m,
# the section of the 2D section figures. Cells are unlit, so their colors match the
# legend. First the block model becomes a PyVista grid with the fields we draw:

# %%
from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

grid = to_pyvista_grid(block_model, {
    'cu': block_model.fields['cu'], 'lower': lower, 'category': classification.category,
    'reported': reported, 'shell': project.shell.mask.astype(float),
})
samples = project.lower_samples  # capped composites of the lower unit
points = pv.PolyData(samples.xyz)
points['cu'] = samples.values


def opened(mesh):
    """Whole cells north of the section (y > 22 m)."""
    return mesh.clip(normal='y', origin=(0., SECTION[1], 0.), invert=False,
                     crinkle=True)


def cells_of(mesh, code):
    """The cells of one category code."""
    return mesh.threshold((code - .5, code + .5), scalars='category')


# %%
# The estimate of the lower unit, cut at the section, with every composite:

# %%
CU = dict(cmap='viridis', clim=(0., CHOICES['cap_pct']), lighting=False)
plotter = new_plotter(
    'Estimated Cu in the lower unit and the composites (cut near y = 22 m)'
)
lower_cells = opened(grid.threshold(.5, scalars='lower'))
plotter.add_mesh(lower_cells, scalars='cu', show_edges=True, edge_color='#4d4d4d',
                 scalar_bar_args=CU_BAR, **CU)
plotter.add_mesh(points, scalars='cu', render_points_as_spheres=True, point_size=9,
                 show_scalar_bar=False, **CU)
add_legend(plotter, (.3, .09), labels=[
    [f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)", 'k'],
    [f"all {len(samples.xyz)} capped composites (not cut)", '#4d4d4d'],
])
plotter.show()

# %%
# The categories, one mesh per category:

# %%
from gempy_plugins.resource_reporting import Category
from gempy_plugins.resource_reporting.plotting import CATEGORY_COLORS

plotter = new_plotter('Categories of the lower unit (cut near y = 22 m)')
for category in (Category.MEASURED, Category.INDICATED, Category.INFERRED):
    part = opened(cells_of(grid, category.code))
    plotter.add_mesh(part, color=CATEGORY_COLORS[category], show_edges=True,
                     edge_color='#4d4d4d', lighting=False,
                     label=f"{category.label}: {part.n_cells} cells shown")
add_legend(plotter, (.3, .14))
plotter.show()

# %%
# The reported cells, by category, on the floor of the constraining shell:

# %%
floor = grid.cell_data_to_point_data().contour([.5], scalars='shell')
reported_cells = grid.threshold(.5, scalars='reported')
plotter = new_plotter('Reported cells on the shell floor (cells cut near y = 22 m)')
plotter.add_mesh(floor, color='#9e9e9e', opacity=.6,
                 label='floor of the constraining shell (not cut)')
for category in (Category.MEASURED, Category.INDICATED, Category.INFERRED):
    every = cells_of(reported_cells, category.code)
    part = opened(every)
    plotter.add_mesh(part, color=CATEGORY_COLORS[category], show_edges=True,
                     edge_color='#4d4d4d', lighting=False,
                     label=f"{category.label}: {part.n_cells} of {every.n_cells} "
                           "reported cells shown")
add_legend(plotter, (.36, .17))
plotter.show()

# %%
# The statement
# -------------
# As on page 13, ``build_statement`` splits the reported cells by category, domain and
# source, and ``format_statement`` rounds them. The "previous" statement is the same
# model at the earlier cut-off, through the same chain. ``diff`` records the change.

# %%
from gempy_plugins.resource_reporting import build_statement

how = dict(reference_point='in situ', density_basis='dry',
           by=('category', 'domain', 'source'), domains=project.domains,
           source_masks={'open_pit': project.shell.mask})
statement = build_statement(block_model, classification, extraction, {'cu': '%'}, **how)

# %%
# The previous test repeats the cut-off, shell and contiguity steps at the earlier
# cut-off:

# %%
from gempy_plugins.resource_reporting import (
    CutoffRule, apply_cutoff, combine, min_contiguous_volume,
)

previous_rule = CutoffRule('cu', '>=', CHOICES['previous_cutoff_pct'], unit='%',
                           basis='in situ Cu %, CP-defined for this synthetic example')
previous_test = combine(apply_cutoff(block_model, previous_rule), project.shell)
contiguous = min_contiguous_volume(previous_test, block_model,
                                   volume_m3=CHOICES['min_contiguous_m3'],
                                   connectivity=CHOICES['contiguity_connectivity'])
previous_test = combine(previous_test, contiguous)

# %%
# ``diff`` compares the two statements; ``format_statement`` rounds the current one:

# %%
from gempy_plugins.resource_reporting.standards.perc_2021 import format_statement

previous = build_statement(block_model, classification, previous_test, {'cu': '%'},
                           **how)
change = statement.diff(
    previous, previous_label=f"same model at {CHOICES['previous_cutoff_pct']:g} % Cu"
)
formatted = format_statement(statement, sf=CHOICES['statement_sf'],
                             inferred_sf=CHOICES['inferred_sf'])
print(change.to_evidence()[0].summary)
pd.DataFrame(formatted.rows, columns=formatted.columns).set_index('Category')

# %%
# The statement carries its notes, and the wording check of its text (C6.19):

# %%
print('Wording flags of the statement (C6.19):', formatted.term_flags or 'none')
pd.DataFrame({'notes of the statement': formatted.notes})

# %%
# The evidence figures
# --------------------
# The report shows figures, and each figure is evidence for one item ID. The
# ``plot_*`` functions draw them with a caption; ``figure_evidence`` saves one and
# returns its evidence item. Finish a figure before saving it. Under each figure we
# show the number the CP should read from it. The first is the swath plot (page 6).

# %%
import tempfile
from pathlib import Path

from gempy_plugins.resource_reporting.plotting import figure_evidence

OUT = Path(tempfile.mkdtemp(prefix='resource_report_'))  # figures and report go here
figure_items = []


def keep(fig, name, summary):
    """Save a finished ``plot_*`` figure and keep its evidence item."""
    figure_items.append(
        figure_evidence(fig, OUT / f'{name}.png', dpi=100, summary=f'Figure: {summary}')
    )


# %%
# The swath plot compares the estimate with the composites weighted by the
# declustering weights of page 6, scaled by the volume of each domain:

# %%
from gempy_plugins.property_estimation.validation import swath

domains = project.domains  # the two fault blocks of the lower unit
volumes = {label: block_model.cell_volume * block_model.volume_fraction[key].sum()
           for label, key in domains.items()}
weights = np.zeros(len(samples))  # declustering weights, scaled by domain volume
for label, key in domains.items():
    share = volumes[label] / sum(volumes.values())
    weights[samples.fault_id == key[1]] = project.by_domain[label].weights * share
swath_result = swath(block_model, samples, 'cu', axis=0, width=13., mask=lower,
                     sample_weights=weights)

# %%
# ``plot_swath`` draws the swath plot with its caption; we add the boundary and keep it:

# %%
from gempy_plugins.resource_reporting.plotting import plot_swath

fig, (ax_mean, _) = plot_swath(
    swath_result, unit='%',
    caption='Swath along x of the Cu estimate and the declustered capped composites; '
            f'dash-dot: fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m).',
)
ax_mean.axvline(FAULT_BLOCK_BOUNDARY_X_M, label='fault-block boundary',
                **BOUNDARY_STYLE)
# sphinx_gallery_start_ignore
ax_mean.legend(fontsize=8)
resize(fig, 8, 4.8)  # two stacked panels
# sphinx_gallery_end_ignore
keep(fig, 'swath',
     'swath plot of the Cu estimate and the declustered composites along x.')

# %%
# The mean of the two swaths either side of the fault-block boundary:

# %%
k = np.flatnonzero(swath_result.centers < FAULT_BLOCK_BOUNDARY_X_M)[-1]  # last one west
either_side = slice(k, k + 2)
pd.DataFrame({'estimate (% Cu)': swath_result.estimate_mean[either_side],
              'composites (% Cu)': swath_result.sample_mean[either_side]},
             index=pd.Index(swath_result.centers[either_side], name='swath at x (m)'),
             ).round(2)

# %%
# Read the step across the fault-block boundary. The estimate and the composites drop
# together, so the estimate keeps the contrast between the blocks. Elsewhere the two
# curves stay close; the swath without composites shows the estimate alone.
#
# The panel intervals (page 7) come from the conditional realizations. Read their
# width: it is the local uncertainty behind the categories.

# %%
from gempy_plugins.resource_reporting import PanelScheme, panel_intervals

reblock = np.array(CHOICES['panel_reblock'])
extent = np.array(block_model.extent)
panel_m = reblock * (extent[1::2] - extent[::2]) / np.array(block_model.resolution)
panel = ' x '.join(f"{size:g}" for size in panel_m) + ' m'  # panel size, from the run
intervals = panel_intervals(project.realizations, block_model,
                            PanelScheme(reblock=CHOICES['panel_reblock']),
                            CHOICES['panel_level'], domain=project.lower_group)

# %%
# ``plot_panel_intervals`` sorts the panels by mean and draws each interval. Under it,
# the spread of the interval widths:

# %%
from gempy_plugins.resource_reporting.plotting import plot_panel_intervals

level, n_real = CHOICES['panel_level'], project.realizations.values.shape[0]
fig, _ = plot_panel_intervals(
    intervals, variable='cu', unit='%',
    caption=f"Simulated {level:.0%} intervals of {panel} panel grades "
            f"({n_real} realizations).",
)
keep(fig, 'panel_intervals', f"simulated intervals of {panel} panel grades.")
q10, q50, q90 = np.nanpercentile(intervals.rel_halfwidth, [10, 50, 90])
print(f"{len(intervals.mean)} panels of {panel}; relative half-width of the "
      f"{level:.0%} interval: median {q50:.0%}, 10th to 90th percentile {q10:.0%} "
      f"to {q90:.0%}")

# %%
# The grade-tonnage curve (page 11) shows how the tonnes and the grade answer the
# cut-off. Read both cut-offs of the statement. Over the whole lower unit the step
# between them is larger than the ``diff`` above, which counts only reported cells.

# %%
from gempy_plugins.property_estimation.tonnage import grade_tonnage_curve
from gempy_plugins.resource_reporting.plotting import plot_grade_tonnage

cutoff = CHOICES['cutoff_pct']
gt_curve = grade_tonnage_curve(block_model, lower, 'cu',
                               np.array(CHOICES['gt_cutoffs_pct']),
                               domain=project.lower_group)
fig, axes = plot_grade_tonnage(
    gt_curve, labels=['lower unit, estimate'],
    caption='Grade-tonnage curve of the Cu estimate over the lower unit '
            '(point support).',
)
for ax in axes:
    ax.axvline(cutoff, color='#c0392b', linestyle='--', label=f"CP cut-off {cutoff} %")
# sphinx_gallery_start_ignore
axes[0].legend(fontsize=8)
resize(fig, 8, 5.6)  # two stacked panels
# sphinx_gallery_end_ignore
keep(fig, 'grade_tonnage', 'grade-tonnage curve of the lower unit with the CP cut-off.')

# %%
# The lower unit at the two cut-offs, read from the curve:

# %%
cutoffs = [CHOICES['cutoff_pct'], CHOICES['previous_cutoff_pct']]
at = [int(np.argmin(np.abs(gt_curve.cutoffs - value))) for value in cutoffs]
pd.DataFrame({'tonnes (kt)': np.asarray(gt_curve.tonnes)[at] / 1e3,
              'grade (% Cu)': np.asarray(gt_curve.grade)[at]},
             index=pd.Index(cutoffs, name='cut-off (% Cu), lower unit')).round(
    {'tonnes (kt)': 1, 'grade (% Cu)': 2})

# %%
# The last three are sections at y = 22 m. The categories (page 10) come first. Read
# how they split between the fault blocks: here every Measured cell is in the west
# block.

# %%
from gempy_plugins.resource_reporting.plotting import plot_categories_section

fig, ax = plot_categories_section(
    classification, block_model, section=SECTION, samples=samples,
    sample_window=SAMPLE_WINDOW_M,
    caption='Categories proposed by the CP criteria, after smoothing and the CP '
            'override; dash-dot: fault-block boundary.',
)
add_boundary([ax], extra=ax.get_legend_handles_labels()[0])  # adds the composites too
keep(fig, 'categories', 'section through the categories at y = 22 m.')

# %%
# The cells of each category in each fault block:

# %%
counts = {}
for label, key in domains.items():
    in_block = block_model.volume_fraction[key] > 0
    counts[label] = {
        cat.label: int(np.sum(in_block & (classification.category == cat.code)))
        for cat in (Category.MEASURED, Category.INDICATED, Category.INFERRED)
    }
pd.DataFrame(counts).T.rename_axis('cells')

# %%
# The economic-extraction test (page 11) shows all steps combined, then each step. The
# cut-off and the shell each act alone; contiguity acts on the cells both keep. So its
# panel equals the combined one here. Read which cells each step removes: the shell
# takes the deep cells of the east block. The funnel table gives the tonnes; here
# contiguity removes none.

# %%
from gempy_plugins.resource_reporting.plotting import plot_rpeee

fig, axes = plot_rpeee(
    extraction, block_model, section=SECTION,
    caption='Economic-extraction test: cut-off, constraining shell and minimum '
            'contiguous volume.',
)
add_boundary(axes)
# sphinx_gallery_start_ignore
resize(fig, 11, 4.)  # four panels side by side
# sphinx_gallery_end_ignore
keep(fig, 'rpeee', 'the economic-extraction test, step by step, at y = 22 m.')

# %%
# The last figure is the clause 6.7 evidence (page 12). Read the share of reported
# Inferred tonnes beyond the CP's threshold distance from a composite (printed below).
# Then read where those cells sit: at the west edge of the model, past the last holes.

# %%
from gempy_plugins.resource_reporting import assess_extrapolation

is_inferred = classification.category == Category.INFERRED.code
inferred_reported = is_inferred & extraction.mask
extrapolation = assess_extrapolation(
    block_model, samples.xyz, inferred_reported, basis='distance',
    nominal_spacing=project.spacing, factor=CHOICES['extrapolation_factor'],
    domain=project.lower_group,
)

# %%
# ``plot_extrapolation`` shows those cells in plan and in the section, then we print
# the share:

# %%
from gempy_plugins.resource_reporting.plotting import plot_extrapolation

fig, axes = plot_extrapolation(
    extrapolation, block_model, samples, section=SECTION, mask=inferred_reported,
    sample_window=SAMPLE_WINDOW_M,
    caption='Reported Inferred cells (Inferred after the economic-extraction test).',
)
add_boundary(axes, plan_section=True)
# sphinx_gallery_start_ignore
resize(fig, 12, 5)  # plan and section side by side, legend on the right
# sphinx_gallery_end_ignore
keep(fig, 'extrapolation', 'extrapolated reported Inferred cells, plan and section.')
meta = extrapolation.metadata
print(f"{extrapolation.proportion_tonnes:.1%} of the reported Inferred tonnes are "
      f"extrapolated (threshold {meta['threshold_distance_m']:.1f} m); farthest such "
      f"cell {meta['max_distance_extrapolated_m']:.1f} m from a composite")

# %%
# The run record
# --------------
# As on page 13, the record collects every report's ``to_evidence()``, the CP's notes
# and the software versions. We add the six figure items and the swath and panel
# reports. The statement goes in after ``diff``, so ``T1-4.5(vi)`` holds the change
# table.
# First the two reports this page has not built yet: a global mean check per fault
# block and the tonnes and grade of the reported cells.

# %%
from gempy_plugins.property_estimation.declustering import declustered_mean
from gempy_plugins.property_estimation.tonnage import tonnage_grade
from gempy_plugins.property_estimation.validation import global_mean_check
from gempy_plugins.resource_reporting.run_record import RunRecord

record = RunRecord('Synthetic copper project: resource report')
mean_checks = []
for label, key in domains.items():
    by_domain = project.by_domain[label]
    mean = declustered_mean(by_domain.values, by_domain.weights)
    in_block = block_model.volume_fraction[key] > 0
    mean_checks.append(global_mean_check(block_model, 'cu', mean, mask=in_block))
check = tonnage_grade(block_model, reported, 'cu', domain=project.lower_group)

# %%
# Every report goes in, in the order of the workflow, then the six figure items:

# %%
for report in [
    project.compositing_report, project.capping_report, *mean_checks, swath_result,
    project.ensemble, project.spacing, *project.indicator_reports, intervals,
    classification, extraction, gt_curve, extrapolation, check, statement, formatted,
]:
    record.extend(report)
record.extend(figure_items)

# %%
# The CP's notes are payloads the reports cannot write: the structural model, the
# estimation choices and the run parameters.

# %%
structure = dict(units=project.units, domains={k: list(v) for k, v in domains.items()})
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
# Last come the software versions. The table lists the six figure items:

# %%
record.software_versions(
    ['gempy', 'gempy_engine', 'gempy_plugins', 'numpy', 'scipy', 'torch', 'matplotlib']
)
print(f"{len(record.items)} evidence items for {len(set(record.item_ids()))} item IDs "
      "(Table 1 items and clause 6 IDs)")
pd.DataFrame([(item.item_id, Path(item.artefacts[0]).name, item.summary)
              for item in figure_items], columns=['item ID', 'file', 'summary'])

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
from gempy_plugins.resource_reporting import build_report

paths = build_report(record, formatted, OUT / 'report', project_notes=[
    'Deposit: synthetic faulted copper deposit, two layers and one vertical fault.',
    f"Data: {len(tables['collar']['hole_id'])} drillholes, {len(samples.xyz)} capped "
    f"{CHOICES['composite_length_m']:g} m composites in the mineralized unit.",
    'Scope: Mineral Resources only; sampling QA/QC and the CP sign-off are not '
    'covered.',
    'Built by the GemPy resource-estimation tutorial, page 17.',
])

# %%
# The three files it wrote, and their sizes:

# %%
written = {name: getattr(paths, name) for name in ('markdown', 'html', 'pdf')}
pd.DataFrame({
    'file': {name: path.name if path else 'not written'
             for name, path in written.items()},
    'size (kB)': {name: path.stat().st_size / 1e3 if path else None
                  for name, path in written.items()},
}).round(0).astype({'size (kB)': 'Int64'})

# %%
# The rest of ``ReportPaths``, and what the report folder holds:

# %%
flags = [f"{flag['term']}: {flag['message'][:50]}" for flag in paths.term_flags]
pd.DataFrame({'value': {
    'figures': ', '.join(figure.name for figure in paths.figures),
    'notes': '; '.join(paths.notes) or 'none',
    'term flags': '; '.join(flags) or 'none',
    'folder': str(OUT / 'report'),
    'folder holds': ', '.join(sorted(path.name for path in (OUT / 'report').iterdir())),
}})

# %%
# The sections of ``report.md``, read from its headings:

# %%
text = paths.markdown.read_text()
headings = [line for line in text.splitlines() if line.startswith('#')]
pd.DataFrame({'level': [len(line) - len(line.lstrip('#')) for line in headings],
              'heading': [line.lstrip('#').strip() for line in headings]})

# %%
# The evidence index
# ------------------
# Section 2 lists every item ID in scope (Table 1 items and clause 6 IDs) with a short
# paraphrase. It shows what the record holds and links each item to its figures. "none
# recorded" is work for the CP: this run produced nothing for it. The first rows:

# %%
index = text[text.index('## 2. Evidence index'):text.index('## 3. Figures')]
index = index.strip().splitlines()
rows = [line for line in index if line.startswith('| `')]
print(index[2])  # the sentence under the heading
markdown_table(index[4:6] + rows).head(14)

# %%
# How many rows have no evidence, and what the index leaves out of scope:

# %%
print(f"{len(rows)} rows; {sum('none recorded' in row for row in rows)} with no "
      f"evidence recorded. {index[-1]}")

# %%
# The PDF, page by page
# ---------------------
# ``pdftoppm`` (from poppler) renders the first two pages at 100 dpi: the cover with the
# statement, then the evidence index. We trim the white margins and show one page per
# figure. Without ``pdftoppm`` or a PDF, we print a note and skip the preview.

# %%
import shutil
import subprocess

if paths.pdf is not None and shutil.which('pdftoppm'):
    subprocess.run(
        ['pdftoppm', '-r', '100', '-l', '2', '-png', str(paths.pdf), str(OUT / 'page')],
        capture_output=True, timeout=60,
    )
preview = sorted(OUT.glob('page-*.png'))  # page-1.png, page-2.png
print(f"{len(preview)} pages rendered" if preview
      else f"No preview: no PDF or no pdftoppm. {paths.notes}")

# %%
# Each rendered page, trimmed to its printed part:

# %%
for number, png in enumerate(preview, start=1):
    image = plt.imread(png)
    rows, cols = np.nonzero(image[..., :3].min(axis=2) < .9)  # printed part of the page
    fig, ax = page_figure()
    ax.imshow(image[rows.min():rows.max() + 1, cols.min():cols.max() + 1])
    ax.set_axis_off()
    ax.set_title(f"report.pdf, page {number} (rendered at 100 dpi, margins trimmed)")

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
# row shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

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
            "matplotlib", "pyvista", "weasyprint"]
pd.DataFrame({package: built_with(package) for package in packages}).T
