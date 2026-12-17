"""
11. Economic extraction: cut-off and constraining shell
=======================================================

A classified estimate is not yet a Mineral Resource. Only material with reasonable
prospects for eventual economic extraction (RPEEE) is reported. This page builds that
test step by step: a cut-off, cell values, a constraining shell, nested shells, a
contiguity check and the grade-tonnage curve that informs the cut-off.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the copper project, cell values, cut-off,
   shell and grade-tonnage helpers), ``scipy`` (the maximum-flow solver of the shell
   and connected components), ``torch`` (the estimate rebuilt by the project helper),
   ``matplotlib`` (figures), ``pyvista`` (the 3D view)

.. admonition:: So far
   :class: tip

   ``copper_project(upto='classification')`` rebuilds the drillhole tables
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the domains
   and block model (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`),
   the composites (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`),
   the estimate (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`), the
   realizations (:ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py`), the
   geological ensemble (:ref:`sphx_glr_tutorials_g_resource_estimation_h08_geological_uncertainty.py`),
   the indicators (:ref:`sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py`)
   and the classification (:ref:`sphx_glr_tutorials_g_resource_estimation_j10_classification.py`).
"""

# %%
# The project so far, and the choices used here
# ---------------------------------------------
# Every price, cost and threshold below comes from ``CHOICES``. They are illustrative
# numbers for a synthetic deposit, not market data and not recommendations.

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
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm

from gempy_plugins.property_estimation.tonnage import cell_tonnes, grade_tonnage_curve
from gempy_plugins.resource_reporting import (
    Category, plot_grade_tonnage, plot_rpeee, rpeee,
)
from gempy_plugins.resource_reporting.rpeee import (
    CutoffRule, apply_cutoff, combine, min_contiguous_volume,
)

# %%
# The copper project rebuilds every earlier stage; ``lower`` marks the cells of the
# mineralised unit.

# %%
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SECTION, copper_project,
)

project = copper_project(upto='classification')
block_model = project.block_model
lower = block_model.domain_volume_fraction(project.lower_group) > 0
# sphinx_gallery_start_ignore
# Plumbing for the section figures below; it runs but is not shown on the page.
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from gempy_plugins.resource_reporting.plotting import section_slice, set_caption

pd.set_option('display.max_colwidth', None)  # show the full text of every table cell
HALO = [withStroke(linewidth=2.4, foreground='w')]  # keeps the boundary visible
BOUNDARY = Line2D([], [], color='k', linestyle='--', linewidth=.8, path_effects=HALO,
                  label='fault-block boundary')


def show(ax, values, title, **kwargs):
    """Draw a section of ``values``, outline the lower unit, mark the boundary."""
    array, section = section_slice(block_model, values, SECTION)
    image = ax.imshow(array, origin='lower', extent=section.extent,
                      interpolation='nearest', **kwargs)
    outline, _ = section_slice(block_model, lower.astype(float), SECTION)
    ax.contour(outline, levels=[.5], colors='k', linewidths=.8, extent=section.extent,
               origin='lower')
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8,
               path_effects=HALO)  # see page 2
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)')
    return image, section


def class_legend(ax, colours, labels):
    """Legend of colour classes plus the boundary, outside the axes on the right."""
    patches = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]
    ax.legend(handles=patches + [BOUNDARY],
              labels=list(labels) + ['fault-block boundary'], loc='upper left',
              bbox_to_anchor=(1.01, 1.))


def resize(fig, width, height):
    """Give a figure another shape (and rewrap the caption of a plugin figure)."""
    fig.set_size_inches(width, height)
    if hasattr(fig, '_resource_reporting'):
        set_caption(fig, fig._resource_reporting['caption'])
# sphinx_gallery_end_ignore

# %%
# The choices that act on this page:

# %%
keys = ('cutoff_pct', 'economics', 'min_contiguous_m3', 'contiguity_connectivity',
        'gt_cutoffs_pct')
choices = pd.Series({key: CHOICES[key] for key in keys}, name='value')
choices.rename_axis('choice').to_frame()

# %%
# The cut-off
# -----------
# A cut-off keeps the cells whose estimated grade is at least ``cutoff_pct``. The
# package convention is inclusive (``grade >= cut-off``); cells without a grade never
# pass. The cut-off acts on the estimate, which is smoother than the true grades. Below
# the mean, as here, it keeps more tonnes at a lower grade than the true grades would.
# On every section the dashed line is the fault-block boundary, x = 52 m (see page 2).

# %%
cutoff = apply_cutoff(
    block_model,
    CutoffRule('cu', '>=', CHOICES['cutoff_pct'], unit='%',
               basis='in situ Cu %, CP-defined for this synthetic example'),
)
print(f"{int(cutoff.mask.sum())} of {int(lower.sum())} cells of the lower unit "
      "pass the cut-off")

# %%
# The estimate on the left, and the cells that pass on the right. ``show`` is a small
# helper, hidden on this page, that draws a section of a cell array, outlines the lower
# unit and marks the fault-block boundary:

# %%
fig, (ax0, ax1) = plt.subplots(1, 2)
image, section = show(ax0, block_model.fields['cu'], 'Cu estimate', cmap='viridis')
fig.colorbar(image, ax=ax0, label='Cu (%)', shrink=.8)
passes = np.where(lower, cutoff.mask.astype(float), np.nan)
show(ax1, passes, f"Cut-off: Cu >= {CHOICES['cutoff_pct']} %",
     cmap=ListedColormap(['#d9d9d9', '#e6a23c']), norm=BoundaryNorm([-.5, .5, 1.5], 2))
# sphinx_gallery_start_ignore
resize(fig, 10, 3.6)
class_legend(ax1, ['#e6a23c', '#d9d9d9'], ['passes', 'below cut-off'])
# sphinx_gallery_end_ignore
fig.suptitle(f"The cut-off on the estimate, {section.label} (black line: lower unit)")

# %%
# From grade to cell value
# ------------------------
# The shell needs a value per cell, in money (``block_value``; the industry calls it
# the block value). A cell goes to the plant when its recovered metal pays the
# processing cost; otherwise it is mined as waste. Either way it costs ``mining_cost``
# per tonne. The grade at which plant and waste break even is
# the *implied marginal cut-off*. It comes from the economics; the cut-off above is a
# separate CP choice, set here just above it.

# %%
economics = rpeee.EconomicParameters(
    **CHOICES['economics'],
    basis='synthetic USD; price per t Cu; costs per t rock; CP-defined for this '
          'synthetic example',
)
# grade_factor converts % to t Cu per t rock
values = rpeee.block_value(block_model, 'cu', economics, density=None,
                           grade_factor=0.01)
marginal = values.record['implied_marginal_cutoff_grade']
pd.Series({
    'net price (USD per t Cu)': round(values.record['net_price_per_unit']),
    'implied marginal cut-off (% Cu)': round(marginal, 3),
    'cells sent to the plant': values.record['cells_to_process'],
}, name='value', dtype=object).to_frame()

# %%
# The value of one cell is the larger of the plant value and the waste cost:

# %%
grade = np.linspace(0., 1.5, 151)
net_price = economics.revenue_factor * economics.price - economics.selling_cost
plant = (grade * 0.01 * economics.recovery * net_price
         - economics.processing_cost - economics.mining_cost)

# %%
# Drawn against the grade, with the implied marginal cut-off and the CP cut-off:

# %%
fig, ax = plt.subplots()
ax.plot(grade, plant, color='#e6a23c', label='sent to the plant')
ax.axhline(-economics.mining_cost, color='#7f7f7f', label='mined as waste')
ax.plot(grade, np.maximum(plant, -economics.mining_cost), color='k', linewidth=2.5,
        alpha=.35, label='cell value: the larger')
ax.axvline(marginal, color='k', linestyle=':',
           label=f"implied marginal cut-off {marginal:.2f} %")
ax.axvline(CHOICES['cutoff_pct'], color='#c0392b', linestyle='--',
           label=f"CP cut-off {CHOICES['cutoff_pct']} %")
ax.set(xlabel='Cu grade (%)', ylabel='value (synthetic USD per t rock)',
       title='Value of one tonne of rock')
# sphinx_gallery_start_ignore
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.))  # clear of the lines
# sphinx_gallery_end_ignore

# %%
# On the section the cell values are negative everywhere except in the richer part of
# the lower unit. Each waste cell costs about one thousand synthetic USD to mine; the
# richest cells earn about fifteen thousand. The red scale is stretched so that the
# cost of the rock above the unit stays visible: a shell must pay for it.

# %%
fig, ax = plt.subplots()
thousands = values.values / 1e3
image, section = show(ax, thousands, f"Cell value, {section.label}", cmap='RdBu',
                norm=TwoSlopeNorm(0., thousands.min(), thousands.max()))
bar = fig.colorbar(image, ax=ax, label='cell value\n(thousand synthetic USD per cell)',
                   shrink=.8)
# sphinx_gallery_start_ignore
bar.set_ticks([-1, 0, 5, 10, 15])
resize(fig, 6, 3.6)
ax.legend(handles=[BOUNDARY], loc='lower left', frameon=True, framealpha=1.)
# sphinx_gallery_end_ignore

# %%
# The constraining shell
# ----------------------
# ``compute_pit_shell`` finds the set of cells with the largest total value that obeys
# the slope angle (a maximum-closure problem, solved as a minimum cut). It is a
# screening shell, not a pit design. It **contains waste**: rock above the rich cells,
# and low-grade cells inside the unit. So the shell is always combined with the cut-off.

# %%
shell = rpeee.compute_pit_shell(block_model, values, slopes=economics.slope_deg)
tonnes = shell.record['tonnes']
pd.Series({
    'cells in the shell': shell.record['cells_in_shell'],
    'shell value (M synthetic USD)': round(shell.record['shell_value'] / 1e6, 2),
    'plant feed (kt)': round(tonnes['plant_feed_tonnes'] / 1e3),
    'waste (kt)': round(tonnes['waste_tonnes'] / 1e3),
    'strip ratio': round(tonnes['strip_ratio'], 2),
}, name='shell', dtype=object).to_frame()

# %%
# Each cell falls in one of four classes, by the shell and the cut-off:

# %%
classes = np.select([shell.mask & cutoff.mask, shell.mask, cutoff.mask],
                    [3., 2., 1.], 0.)
labels = ['outside the shell, fails the cut-off',
          'outside the shell, passes the cut-off',
          'inside the shell, fails the cut-off',
          'inside the shell, passes the cut-off']
colours = ['#f2f2f2', '#9ecae1', '#bdbdbd', '#e6a23c']

# %%
# The four classes on the section:

# %%
fig, ax = plt.subplots()
show(ax, classes, f"Shell and cut-off, {section.label}", cmap=ListedColormap(colours),
     norm=BoundaryNorm(np.arange(5) - .5, 4))
# sphinx_gallery_start_ignore
resize(fig, 9, 3.8)
class_legend(ax, colours[::-1], labels[::-1])
# sphinx_gallery_end_ignore

# %%
# Grey cells are inside the shell but fail the cut-off: waste rock above the unit and
# low-grade cells inside it. They are not reported. Blue cells pass the cut-off but
# sit too deep or too far east to pay for the waste above them; the shell removes them.
#
# On the east the shell rises in a slope wall. On the west it has none: it runs into
# the edge of the model at x = 0 m. The solver charges no waste beyond the edge, so the
# strip ratio in the table above is too low. The block model must extend far enough to
# hold the shell walls; here the west wall is the model edge, which flatters the shell.

# %%
# Nested shells
# -------------
# How robust is the shell to the price? ``nested_shells`` solves it for several revenue
# factors (multipliers of the price) on one graph, so the shells nest exactly. A shell
# that grows quickly with the price shows material that is marginal.

# %%
REVENUE_FACTORS = (0.7, 0.85, 1.0, 1.15)  # CP-defined for this synthetic example
shells = rpeee.nested_shells(block_model, 'cu', economics, REVENUE_FACTORS,
                             density=None, grade_factor=0.01)
# the smallest factor whose shell holds the cell
smallest = np.full(block_model.n_cells, np.nan)
for result in reversed(shells):
    smallest[result.mask] = result.record['revenue_factor']
assert np.array_equal(shells[REVENUE_FACTORS.index(1.0)].mask, shell.mask)

# %%
# The map shows the smallest revenue factor whose shell holds each cell; the curves
# show how the shell value and the plant feed grow with the factor.

# %%
fig, (ax0, ax1) = plt.subplots(1, 2, width_ratios=(1.6, 1))
image, _ = show(ax0, smallest, 'Nested shells (white: outside every shell)',
                cmap=ListedColormap(['#08519c', '#3182bd', '#9ecae1', '#deebf7']),
                norm=BoundaryNorm(np.r_[REVENUE_FACTORS, 1.3] - .075, 4))
fig.colorbar(image, ax=ax0, ticks=REVENUE_FACTORS, shrink=.8,
             label='smallest revenue factor\nholding the cell (-)')
factors = [r.record['revenue_factor'] for r in shells]
ax1.plot(factors, [r.record['shell_value'] / 1e6 for r in shells], 'o-', color='k',
         label='shell value')
ax1.set(xlabel='revenue factor (x price)', ylabel='shell value (M synthetic USD)',
        title='Shell value and tonnes')
twin = ax1.twinx()
twin.plot(factors, [r.record['tonnes']['plant_feed_tonnes'] / 1e3 for r in shells],
          's--', color='#e6a23c', label='plant feed in the shell')
twin.set_ylabel('plant feed (kt)')
# sphinx_gallery_start_ignore
resize(fig, 11, 3.8)
ax0.legend(handles=[BOUNDARY], loc='lower left', frameon=True, framealpha=1.)
ax1.legend(handles=ax1.lines + twin.lines, loc='upper left')
# sphinx_gallery_end_ignore

# %%
# The share of each fault block's tonnes inside each shell:

# %%
cell_t = cell_tonnes(block_model, domain=project.lower_group)
blocks = [block_model.volume_fraction[key] > 0 for key in project.domains.values()]
share = pd.DataFrame(
    [[cell_t[r.mask & in_block].sum() / cell_t[in_block].sum() for in_block in blocks]
     for r in shells],
    index=pd.Index(factors, name='revenue factor'),
    columns=pd.Index(list(project.domains), name='share of the block tonnes (%)'),
)
(100 * share).round(0)

# %%
# The table gives the share of each fault block's tonnes inside each shell. The 0.7
# shell already holds almost all of the west block, so the four shells differ only on
# the east side. There the shell grows step by step with the price and jumps at the
# largest factor: the east-block material is marginal, the west block is not.

# %%
# Combine, then check contiguity
# ------------------------------
# ``combine`` keeps a cell only when every step keeps it (a logical AND). A minimum
# contiguous volume then drops small isolated groups that could not be mined alone.
# Here the kept cells form one body and nothing is dropped; the record shows the check
# was made (evidence ``T1-4.3``). ``plot_rpeee`` draws the combined mask and each step.
# The contiguity step is computed on the cells that pass both the cut-off and the
# shell, so its panel matches the combined one.

# %%
test = combine(cutoff, shell)
contiguity = min_contiguous_volume(
    test, block_model, volume_m3=CHOICES['min_contiguous_m3'],
    connectivity=CHOICES['contiguity_connectivity'],
)
extraction = combine(test, contiguity)
print(f"Contiguity: {contiguity.record['n_components']} connected group(s), "
      f"{contiguity.record['removed_cells']} cells removed")

# %%
# The cells each step keeps, and the evidence item of the check:

# %%
steps = extraction.record['step_retained_cells']
evidence = extraction.to_evidence()[0]
print(evidence.item_id, evidence.summary)
pd.Series(steps, name='cells kept').rename_axis('step').to_frame()

# %%
# ``plot_rpeee`` draws the combined mask and each step on the section:

# %%
fig, axes = plot_rpeee(
    extraction, block_model, section=SECTION,
    caption='Economic-extraction test: cut-off, constraining shell and minimum '
            'contiguous volume.',
)
# sphinx_gallery_start_ignore
resize(fig, 14, 4.8)
for ax in axes:
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8,
               path_effects=HALO)
legend = axes[-1].get_legend()
axes[-1].legend(handles=legend.legend_handles + [BOUNDARY],
                labels=[t.get_text() for t in legend.get_texts()]
                + ['fault-block boundary'],
                loc='upper left', bbox_to_anchor=(1.01, 1.))
# sphinx_gallery_end_ignore

# %%
# The shell and the retained cells in 3D. The shell is a cell mask. To draw it as a
# surface, ``cell_data_to_point_data`` averages the mask onto the cell corners and
# ``contour([0.5])`` draws where it crosses one half. The shell reaches the model top,
# so the surface is its floor. It is deepest in the west, where the shell meets the
# model edge, and rises in the east wall. The retained cells sit on it, coloured by the
# estimate and clipped at y = 22 m to show the floor. The averaging smooths the floor,
# so a few cells poke through it; it is for display, and the test uses the cells. The
# camera is raised 20 degrees to look down on it. The cells are drawn unlit
# (``lighting=False``), so their colours match the bar.
# :ref:`Page 15 <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>`
# explains each PyVista call.

# %%
import pyvista as pv

from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

grid = to_pyvista_grid(block_model, {
    'shell': shell.mask.astype(float),  # float: a bool mask would average to 0 or 1
    'retained': extraction.mask,
    'cu': block_model.fields['cu'],
})
floor = grid.cell_data_to_point_data().contour([.5], scalars='shell')
retained = grid.threshold(.5, scalars='retained').clip(
    normal='y', origin=(0., SECTION[1], 0.), invert=False, crinkle=True,
)

# %%
# The floor in grey and the retained cells coloured by the estimate:

# %%
plotter = pv.Plotter()
plotter.add_mesh(floor, color='#9e9e9e', show_edges=True, edge_color='#5e5e5e',
                 label='floor of the shell')
plotter.add_mesh(retained, scalars='cu', cmap='viridis', clim=(0., CHOICES['cap_pct']),
                 lighting=False, show_edges=True, edge_color='#4d4d4d',
                 scalar_bar_args=dict(title='Cu (%)', vertical=True, position_x=.87,
                                      position_y=.42, height=.46, fmt='%.1f'))
# sphinx_gallery_start_ignore
fault_plane = pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.),
                       direction=(1., 0., 0.), i_size=100., j_size=40.)
plotter.add_mesh(fault_plane.extract_feature_edges(), color='k', line_width=2,
                 label='fault-block boundary')
plotter.add_mesh(pv.Box(block_model.extent).outline(), color='#4d4d4d')
legend = plotter.add_legend(bcolor='w', face='rectangle', loc='upper left',
                            size=(.26, .09))
legend.SetPosition(.01, .82)
plotter.add_title('Constraining shell floor and retained cells (clipped at y = 22 m)',
                  font_size=11)
plotter.show_axes()
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]
plotter.camera.elevation = 20.  # look down on the floor
plotter.camera.zoom(.9)  # keep the raised box clear of the title
# sphinx_gallery_end_ignore
plotter.show()

# %%
# The grade-tonnage curve
# -----------------------
# The curve shows tonnes and mean grade above each cut-off (``T1-4.3(i)``). Drawn for
# the whole lower unit and for its cells inside the shell, it shows where the chosen
# cut-off sits and how much the shell removes. The estimate is smoother than reality.
# Above a cut-off below the mean it gives more tonnes at a lower grade. Above a high
# cut-off it gives fewer tonnes
# (:ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py` shows both curves).
# The curve is at point support: each 4 m cell carries the estimate at its centre
# (:ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`).

# %%
gt_cutoffs = np.asarray(CHOICES['gt_cutoffs_pct'])
curves = [
    grade_tonnage_curve(block_model, lower, 'cu', gt_cutoffs,
                        domain=project.lower_group),
    grade_tonnage_curve(block_model, lower & shell.mask, 'cu', gt_cutoffs,
                        domain=project.lower_group),
]

# %%
# ``plot_grade_tonnage`` draws both curves; the two cut-offs are added as lines:

# %%
fig, (ax_t, ax_g) = plot_grade_tonnage(
    curves, labels=['lower unit', 'lower unit inside the shell'],
    caption='Grade-tonnage curves of the Cu estimate (point support).',
)
for ax in (ax_t, ax_g):
    ax.axvline(CHOICES['cutoff_pct'], color='#c0392b', linestyle='--',
               label=f"CP cut-off {CHOICES['cutoff_pct']} %")
    ax.axvline(marginal, color='k', linestyle=':',
               label=f"implied marginal cut-off {marginal:.2f} %")
ax_t.legend()

# %%
# What the test keeps, by category
# --------------------------------
# The classification is independent of the test. The statement reports only cells that
# are classified **and** pass the test. The Inferred part of this is the material that
# :ref:`sphx_glr_tutorials_g_resource_estimation_l12_extrapolation.py` examines.

# %%
category = project.classification.category
categories = (Category.MEASURED, Category.INDICATED, Category.INFERRED)
pd.DataFrame({
    'classified (kt)': [cell_t[category == c.code].sum() / 1e3 for c in categories],
    'passes the test (kt)': [cell_t[(category == c.code) & extraction.mask].sum() / 1e3
                             for c in categories],
}, index=pd.Index([c.value for c in categories], name='category')).round(0)

# %%
# Choices made here
# -----------------
# * Cut-off ``cutoff_pct`` on the in situ Cu estimate, inclusive.
# * Price, recovery, costs and slope angle in ``economics``; synthetic USD, not market
#   data.
# * Revenue factors of the nested shells, and the grade-tonnage curve points
#   (``gt_cutoffs_pct``).
# * A minimum contiguous volume of ``min_contiguous_m3`` with face neighbours.
# * The cut-off is set just above the implied marginal cut-off; that link is a CP
#   choice.

# %%
# With real data
# --------------
# * Prices, costs and recoveries come from studies the CP must justify; the package
#   only records them.
# * Slope angles vary by azimuth and rock type (``slope_deg`` accepts sectors).
# * Topography and mined-out volumes go in as masks before the shell is solved.
# * The block model must include the waste domains, so the shell pays for them, and
#   it must extend far enough to hold the shell walls. Here the west wall is the model
#   edge, so the strip ratio is too low.

# %%
# Exercises
# ---------
# * Set ``slope_deg`` to 30 and then 50 degrees. How do the strip ratio and the
#   east-block cells inside the shell change?
# * Raise the cut-off to 1.2 %. The contiguity step now removes small isolated groups
#   of cells; find them in the ``plot_rpeee`` panels and in its record.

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
            "matplotlib", "pyvista"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 3
