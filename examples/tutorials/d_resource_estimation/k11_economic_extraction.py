"""
11. Economic extraction: cut-off and constraining shell
=======================================================

A classified estimate is not yet a Mineral Resource. Only material with reasonable
prospects for eventual economic extraction (RPEEE) is reported. This page builds that
test step by step: a cut-off, cell values, a constraining shell, nested shells, a
contiguity check and the grade-tonnage curve that informs the cut-off.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the copper project, cell values, cut-off,
                       shell and grade-tonnage helpers), ``scipy`` (the maximum-flow
                       solver of the shell and connected components),
                       ``torch`` (the estimate rebuilt by the project helper),
                       ``matplotlib`` (figures), ``pyvista`` (the 3D view)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='classification')`` rebuilds the drillhole tables
   (:ref:`sphx_glr_tutorials_d_resource_estimation_a01_drillhole_data.py`), the domains
   and block model (:ref:`sphx_glr_tutorials_d_resource_estimation_b02_domains_and_block_model.py`),
   the composites (:ref:`sphx_glr_tutorials_d_resource_estimation_c03_compositing_capping_declustering.py`),
   the estimate (:ref:`sphx_glr_tutorials_d_resource_estimation_e05_estimation.py`), the
   realizations (:ref:`sphx_glr_tutorials_d_resource_estimation_g07_simulation.py`), the
   geological ensemble (:ref:`sphx_glr_tutorials_d_resource_estimation_h08_geological_uncertainty.py`),
   the indicators (:ref:`sphx_glr_tutorials_d_resource_estimation_i09_confidence_indicators.py`)
   and the classification (:ref:`sphx_glr_tutorials_d_resource_estimation_j10_classification.py`).
"""

# %%
# The project so far, and the choices used here
# ---------------------------------------------
# Every price, cost and threshold below comes from ``CHOICES``. They are illustrative
# numbers for a synthetic deposit, not market data and not recommendations.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from gempy_plugins.property_estimation.tonnage import cell_tonnes, grade_tonnage_curve
from gempy_plugins.resource_reporting import Category, plot_grade_tonnage, plot_rpeee, rpeee
from gempy_plugins.resource_reporting.examples.tutorial_project import (CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SECTION,
                                                                        copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice
from gempy_plugins.resource_reporting.rpeee import CutoffRule, apply_cutoff, combine, min_contiguous_volume

project = copper_project(upto='classification')
bm = project.block_model
lower = bm.domain_volume_fraction(project.lower_group) > 0      # cells of the mineralised unit
for key in ('cutoff_pct', 'economics', 'min_contiguous_m3', 'contiguity_connectivity', 'gt_cutoffs_pct'):
    print(f"{key:<24} {CHOICES[key]}")

REVENUE_FACTORS = (0.7, 0.85, 1.0, 1.15)      # CP-defined for this synthetic example (nested-shell series)
HALO = [withStroke(linewidth=2.4, foreground='w')]   # keeps the boundary visible on dark colours
BOUNDARY = Line2D([], [], color='k', linestyle='--', linewidth=.8, path_effects=HALO, label='fault-block boundary')


def show(ax, values, title, **kwargs):
    """Draw a block-model section of ``values``, outline the lower unit and mark the fault-block boundary."""
    array, s = section_slice(bm, values, SECTION)
    image = ax.imshow(array, origin='lower', extent=s.extent, interpolation='nearest', **kwargs)
    outline, _ = section_slice(bm, lower.astype(float), SECTION)
    ax.contour(outline, levels=[.5], colors='k', linewidths=.8, extent=s.extent, origin='lower')
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8, path_effects=HALO)   # see page 2
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)')
    return image, s


# %%
# The cut-off
# -----------
# A cut-off keeps the cells whose estimated grade is at least ``cutoff_pct``. The
# package convention is inclusive (``grade >= cut-off``); cells without a grade never
# pass. The cut-off acts on the estimate, which is smoother than the true grades. Below
# the mean, as here, it keeps more tonnes at a lower grade than the true grades would.
# On every section the dashed line is the fault-block boundary, x = 52 m (see page 2).

# %%
cutoff = apply_cutoff(bm, CutoffRule('cu', '>=', CHOICES['cutoff_pct'], unit='%',
                                     basis='in situ Cu %, CP-defined for this synthetic example'))
print(f"{int(cutoff.mask.sum())} of {int(lower.sum())} cells of the lower unit pass the cut-off")

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
image, s = show(ax0, bm.fields['cu'], 'Cu estimate', cmap='viridis')
fig.colorbar(image, ax=ax0, label='Cu (%)', shrink=.8)
passes = np.where(lower, cutoff.mask.astype(float), np.nan)
show(ax1, passes, f"Cut-off: Cu >= {CHOICES['cutoff_pct']} %",
     cmap=ListedColormap(['#d9d9d9', '#e6a23c']), norm=BoundaryNorm([-.5, .5, 1.5], 2))
ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ('#e6a23c', '#d9d9d9')] + [BOUNDARY],
           labels=['passes', 'below cut-off', 'fault-block boundary'], loc='upper left', bbox_to_anchor=(1.01, 1.),
           frameon=False)
fig.suptitle(f"The cut-off on the estimate, {s.label} (black line: lower unit)")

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
economics = rpeee.EconomicParameters(**CHOICES['economics'], basis='synthetic USD; price per t Cu; costs per t '
                                                                   'rock; CP-defined for this synthetic example')
values = rpeee.block_value(bm, 'cu', economics, density=None, grade_factor=0.01)   # % -> t Cu per t rock
marginal = values.record['implied_marginal_cutoff_grade']
print(f"Net price {values.record['net_price_per_unit']:.0f} USD per t Cu; implied marginal cut-off {marginal:.3f} % "
      f"Cu; {values.record['cells_to_process']} cells go to the plant")

e = economics
grade = np.linspace(0., 1.5, 151)
plant = grade * 0.01 * e.recovery * (e.revenue_factor * e.price - e.selling_cost) - e.processing_cost - e.mining_cost
fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
ax.plot(grade, plant, color='#e6a23c', label='sent to the plant')
ax.axhline(-e.mining_cost, color='#7f7f7f', label='mined as waste')
ax.plot(grade, np.maximum(plant, -e.mining_cost), color='k', linewidth=2.5, alpha=.35, label='cell value: the larger')
ax.axvline(marginal, color='k', linestyle=':', label=f"implied marginal cut-off {marginal:.2f} %")
ax.axvline(CHOICES['cutoff_pct'], color='#c0392b', linestyle='--', label=f"CP cut-off {CHOICES['cutoff_pct']} %")
ax.set(xlabel='Cu grade (%)', ylabel='value (synthetic USD per t rock)', title='Value of one tonne of rock')
ax.legend(frameon=False, fontsize=8)

# %%
# On the section the cell values are negative everywhere except in the richer part of
# the lower unit. Each waste cell costs about one thousand synthetic USD to mine; the
# richest cells earn about fifteen thousand. The red scale is stretched so that the
# cost of the rock above the unit stays visible: a shell must pay for it.

# %%
fig, ax = plt.subplots(figsize=(6, 3.6), layout='constrained')
image, s = show(ax, values.values / 1e3, f"Cell value, {s.label}", cmap='RdBu',
                norm=TwoSlopeNorm(0., values.values.min() / 1e3, values.values.max() / 1e3))
fig.colorbar(image, ax=ax, label='cell value\n(thousand synthetic USD per cell)', shrink=.8,
             ticks=[-1, 0, 5, 10, 15])
ax.legend(handles=[BOUNDARY], loc='lower left', fontsize=8, framealpha=.9)

# %%
# The constraining shell
# ----------------------
# ``compute_pit_shell`` finds the set of cells with the largest total value that obeys
# the slope angle (a maximum-closure problem, solved as a minimum cut). It is a
# screening shell, not a pit design. It **contains waste**: rock above the rich cells,
# and low-grade cells inside the unit. So the shell is always combined with the cut-off.

# %%
shell = rpeee.compute_pit_shell(bm, values, slopes=economics.slope_deg)
tonnes = shell.record['tonnes']
print(f"Shell: {shell.record['cells_in_shell']} cells, value {shell.record['shell_value'] / 1e6:.2f} M synthetic "
      f"USD, plant feed {tonnes['plant_feed_tonnes'] / 1e3:.0f} kt, waste {tonnes['waste_tonnes'] / 1e3:.0f} kt, "
      f"strip ratio {tonnes['strip_ratio']:.2f}")

classes = np.select([shell.mask & cutoff.mask, shell.mask, cutoff.mask], [3., 2., 1.], 0.)
labels = ['outside the shell, fails the cut-off', 'outside the shell, passes the cut-off',
          'inside the shell, fails the cut-off', 'inside the shell, passes the cut-off']
colours = ['#f2f2f2', '#9ecae1', '#bdbdbd', '#e6a23c']
fig, ax = plt.subplots(figsize=(8, 3.6), layout='constrained')
show(ax, classes, f"Shell and cut-off, {s.label}", cmap=ListedColormap(colours),
     norm=BoundaryNorm(np.arange(5) - .5, 4))
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colours[::-1]] + [BOUNDARY],
          labels=labels[::-1] + ['fault-block boundary'], loc='upper left', bbox_to_anchor=(1.01, 1.),
          frameon=False, fontsize=8)

# %%
# Grey cells are inside the shell but fail the cut-off: waste rock above the unit and
# low-grade cells inside it. They are not reported. Blue cells pass the cut-off but
# sit too deep or too far east to pay for the waste above them; the shell removes them.
#
# On the east the shell rises in a slope wall. On the west it has none: it runs into
# the edge of the model at x = 0 m. The solver charges no waste beyond the edge, so the
# strip ratio printed above is too low. The block model must extend far enough to hold
# the shell walls; here the west wall is the model edge, which flatters the shell.
#
# Nested shells
# -------------
# How robust is the shell to the price? ``nested_shells`` solves it for several revenue
# factors (multipliers of the price) on one graph, so the shells nest exactly. A shell
# that grows quickly with the price shows material that is marginal.

# %%
shells = rpeee.nested_shells(bm, 'cu', economics, REVENUE_FACTORS, density=None, grade_factor=0.01)
smallest = np.full(bm.n_cells, np.nan)          # smallest revenue factor whose shell holds the cell
for result in reversed(shells):
    smallest[result.mask] = result.record['revenue_factor']
assert np.array_equal(shells[REVENUE_FACTORS.index(1.0)].mask, shell.mask)

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained', width_ratios=(1.6, 1))
image, _ = show(ax0, smallest, 'Nested shells (white: outside every shell)',
                cmap=ListedColormap(['#08519c', '#3182bd', '#9ecae1', '#deebf7']),
                norm=BoundaryNorm(np.r_[REVENUE_FACTORS, 1.3] - .075, 4))
fig.colorbar(image, ax=ax0, ticks=REVENUE_FACTORS, label='smallest revenue factor\nholding the cell (-)',
             shrink=.8)
ax0.legend(handles=[BOUNDARY], loc='lower left', fontsize=8, framealpha=.9)
factors = [r.record['revenue_factor'] for r in shells]
ax1.plot(factors, [r.record['shell_value'] / 1e6 for r in shells], 'o-', color='k', label='shell value')
ax1.set(xlabel='revenue factor (x price)', ylabel='shell value (M synthetic USD)', title='Shell value and tonnes')
twin = ax1.twinx()
twin.plot(factors, [r.record['tonnes']['plant_feed_tonnes'] / 1e3 for r in shells], 's--', color='#e6a23c',
          label='plant feed in the shell')
twin.set_ylabel('plant feed (kt)')
ax1.legend(handles=ax1.lines + twin.lines, frameon=False, fontsize=8, loc='upper left')

cell_t = cell_tonnes(bm, domain=project.lower_group)
blocks = [bm.volume_fraction[key] > 0 for key in project.domains.values()]   # cells of each fault block
print(f"{'revenue factor':<15}" + ''.join(f"{name:>30}" for name in project.domains))
for result in shells:
    shares = [cell_t[result.mask & in_block].sum() / cell_t[in_block].sum() for in_block in blocks]
    print(f"{result.record['revenue_factor']:<15}" + ''.join(f"{share:>30.0%}" for share in shares))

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
contiguity = min_contiguous_volume(test, bm, volume_m3=CHOICES['min_contiguous_m3'],
                                   connectivity=CHOICES['contiguity_connectivity'])
extraction = combine(test, contiguity)
print('Cells kept by each step:', extraction.record['step_retained_cells'])
print(f"Contiguity: {contiguity.record['n_components']} connected group(s), "
      f"{contiguity.record['removed_cells']} cells removed")
print(extraction.to_evidence()[0].item_id, extraction.to_evidence()[0].summary)
fig, axes = plot_rpeee(extraction, bm, section=SECTION, figsize=(14, 4.8),
                       caption='Economic-extraction test: cut-off, constraining shell and minimum contiguous volume.')
for ax in axes:
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8, path_effects=HALO)
legend = axes[-1].get_legend()
axes[-1].legend(handles=legend.legend_handles + [BOUNDARY],
                labels=[t.get_text() for t in legend.get_texts()] + ['fault-block boundary'],
                loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8, frameon=False)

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
# :ref:`Page 15 <sphx_glr_tutorials_d_resource_estimation_o15_3d_resource_model.py>` explains each PyVista call.

# %%
import pyvista as pv

from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

grid = to_pyvista_grid(bm, {'shell': shell.mask.astype(float),      # float: a bool mask would average to 0 or 1
                            'retained': extraction.mask, 'cu': bm.fields['cu']})
floor = grid.cell_data_to_point_data().contour([.5], scalars='shell')
retained = grid.threshold(.5, scalars='retained').clip(normal='y', origin=(0., SECTION[1], 0.), invert=False,
                                                       crinkle=True)
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(floor, color='#9e9e9e', show_edges=True, edge_color='#5e5e5e', label='floor of the shell')
plotter.add_mesh(retained, scalars='cu', cmap='viridis', clim=(0., CHOICES['cap_pct']), lighting=False,
                 show_edges=True, edge_color='#4d4d4d', scalar_bar_args=dict(
                     title='Cu (%)', vertical=True, position_x=.87, position_y=.42, height=.46, fmt='%.1f'))
plotter.add_mesh(pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.), i_size=100.,
                          j_size=40.).extract_feature_edges(), color='k', line_width=2, label='fault-block boundary')
plotter.add_mesh(pv.Box(bm.extent).outline(), color='#4d4d4d')
plotter.add_legend(bcolor='w', face='rectangle', loc='upper left', size=(.26, .09)).SetPosition(.01, .82)
plotter.add_title('Constraining shell floor and retained cells (clipped at y = 22 m)', font_size=11)
plotter.show_axes()
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]   # position, focal point, up
plotter.camera.elevation = 20.                             # look down on the floor
plotter.camera.zoom(.9)                                    # keep the raised box clear of the title
plotter.show()

# %%
# The grade-tonnage curve
# -----------------------
# The curve shows tonnes and mean grade above each cut-off (``T1-4.3(i)``). Drawn for
# the whole lower unit and for its cells inside the shell, it shows where the chosen
# cut-off sits and how much the shell removes. The estimate is smoother than reality.
# Above a cut-off below the mean it gives more tonnes at a lower grade. Above a high
# cut-off it gives fewer tonnes
# (:ref:`sphx_glr_tutorials_d_resource_estimation_g07_simulation.py` shows both curves).
# The curve is at point support: each 4 m cell carries the estimate at its centre
# (:ref:`sphx_glr_tutorials_d_resource_estimation_e05_estimation.py`).

# %%
gt_cutoffs = np.asarray(CHOICES['gt_cutoffs_pct'])
curves = [grade_tonnage_curve(bm, lower, 'cu', gt_cutoffs, domain=project.lower_group),
          grade_tonnage_curve(bm, lower & shell.mask, 'cu', gt_cutoffs, domain=project.lower_group)]
fig, (ax_t, ax_g) = plot_grade_tonnage(curves, labels=['lower unit', 'lower unit inside the shell'],
                                       caption='Grade-tonnage curves of the Cu estimate (point support).')
for ax in (ax_t, ax_g):
    ax.axvline(CHOICES['cutoff_pct'], color='#c0392b', linestyle='--', label=f"CP cut-off {CHOICES['cutoff_pct']} %")
    ax.axvline(marginal, color='k', linestyle=':', label=f"implied marginal cut-off {marginal:.2f} %")
ax_t.legend(frameon=False, fontsize=8)

# %%
# What the test keeps, by category
# --------------------------------
# The classification is independent of the test. The statement reports only cells that
# are classified **and** pass the test. The Inferred part of this is the material that
# :ref:`sphx_glr_tutorials_d_resource_estimation_l12_extrapolation.py` examines.

# %%
category = project.classification.category
print(f"{'category':<12} {'classified (kt)':>16} {'passes the test (kt)':>21}")
for cat in (Category.MEASURED, Category.INDICATED, Category.INFERRED):
    inside = category == cat.code
    print(f"{cat.value:<12} {cell_t[inside].sum() / 1e3:>16.0f} {cell_t[inside & extraction.mask].sum() / 1e3:>21.0f}")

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
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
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
