"""
1. Drillhole data: what the Competent Person receives
=====================================================

A resource estimate starts from drillhole tables, not from a model. This page opens
the four tables of a synthetic copper project: collar, survey, assay and lithology.
It turns them into positioned samples by desurveying. Then it looks at the holes in
plan, in section and down the hole. Every later page builds on these samples.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the synthetic project and the desurvey of
                       ``property_estimation.drillholes``), ``matplotlib`` (figures),
                       ``pyvista`` (the 3D view)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   This is the first page. ``copper_project(upto='tables')`` builds the synthetic
   deposit, drills it and hands over the tables, as a project would receive them. The
   next page, :ref:`sphx_glr_tutorials_d_resource_estimation_b02_domains_and_block_model.py`,
   turns the CP's GemPy model into domains and a block model.
"""

# %%
# The project and its choices
# ---------------------------
# The deposit is synthetic: a faulted two-layer sequence with copper in the ``lower``
# unit, drilled by two campaigns. We rebuild it and print the drilling entries of
# ``CHOICES``, which are CP-defined for this synthetic example, not recommendations.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from gempy_plugins.property_estimation.drillholes import DrillholeSamples, desurvey, positions_along_hole
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, WEST, copper_project)
from gempy_plugins.resource_reporting.plotting import SERIES_COLORS

project = copper_project(upto='tables')
for name in ('regular_spacing_m', 'infill_holes', 'infill_radius_m', 'hole_azimuth', 'hole_dip',
             'sample_length_m', 'assay_noise'):
    print(f"{name:<18} {CHOICES[name]}")
tables = project.tables
lithology = tables['lithology']      # the logged runs of both campaigns: hole_id, from, to, lith, fault_block

# %%
# The four tables
# ---------------
# Two campaigns drilled the deposit: a regular 20 m pattern (holes ``A-``) and a
# later cluster of infill holes (``B-``). The project hands the CP plain tables,
# one row per hole, station or interval:
#
# * **collar**: where each hole starts (x, y, z in m) and its length;
# * **survey**: the direction of the hole at stations down the hole;
# * **assay**: sampled intervals (``from``/``to`` in m along the hole) with Cu (%),
#   dry density (t/m3) and the unit logged for the interval (``lith``);
# * **lithology**: runs of constant unit and fault block, as logged by the geologist.
#
# Cu is missing (NaN) outside the ``lower`` unit: only that unit was assayed.


# %%
def preview(name, table, rows=4):
    """Print the first rows of a table given as a dict of columns."""
    columns = list(table)
    print(f"{name}: {len(table[columns[0]])} rows")
    print('  ' + ''.join(f"{c:>12}" for c in columns))
    for i in range(rows):
        cells = [f"{v:>12.2f}" if isinstance(v, (float, np.floating)) else f"{v!s:>12}"
                 for v in (table[c][i] for c in columns)]
        print('  ' + ''.join(cells))


preview('collar', tables['collar'])
preview('survey', tables['survey'])
first_cu = int(np.flatnonzero(np.isfinite(tables['assay']['cu']))[0])
preview('assay (from the first assayed interval)', {k: v[first_cu:] for k, v in tables['assay'].items()})
preview('lithology', lithology)
# GemPy counts the fault as the first element, so the unit ids start at 2
print('unit ids:', {i + 1: unit for i, unit in enumerate(project.units) if unit != 'fault'})

# %%
# Each hole has two survey stations with the same direction: these holes are
# straight, dipping 70 degrees to the east. A vertical fault splits the deposit into a
# west and an east block. Holes collared west of it reach it at depth; the lithology
# table shows where. The GemPy fault is the plane x = 50 m. The synthetic logs follow
# the 4 m model cells, so they put the fault-block boundary at x = 52 m (see page 2).
# Holes collared just west of 52 m cross it near surface, in ``upper``.

# %%
campaign = np.array([str(h)[:2] for h in tables['collar']['hole_id']])
for prefix in ('A-', 'B-'):
    keep = campaign == prefix
    print(f"campaign {prefix}: {keep.sum()} holes, {tables['collar']['max_depth'][keep].sum():.0f} m drilled")
crossing = {}
for hole in tables['collar']['hole_id']:
    runs = lithology['hole_id'] == hole
    change = np.flatnonzero(np.diff(lithology['fault_block'][runs]) != 0)
    if change.size:
        crossing[str(hole)] = project.units[lithology['lith'][runs][change[0] + 1] - 1]
print(f"{len(crossing)} holes cross the fault-block boundary; unit at the crossing: {crossing}")

# %%
# Desurveying: from depths to coordinates
# ---------------------------------------
# An assay row knows only its depth along the hole. Desurveying places it in space,
# from the collar and the survey. The conventions matter, so state them:
#
# * **azimuth** in degrees clockwise from +y (grid north), so 90 points east (+x);
# * **dip** in degrees from horizontal, **negative downwards**, so -90 is vertical.
#
# A unit direction then has components ``(cos(dip) sin(az), cos(dip) cos(az), sin(dip))``.
# Between two stations, *minimum curvature* bends the hole along a circular arc
# tangent to both directions. For a straight hole it reduces to collar plus depth
# times direction. We check that on the first hole.

# %%
azimuth, dip = np.radians(CHOICES['hole_azimuth']), np.radians(CHOICES['hole_dip'])
direction = np.array([np.cos(dip) * np.sin(azimuth), np.cos(dip) * np.cos(azimuth), np.sin(dip)])
print('unit direction (x, y, z):', np.round(direction, 3))

hole = tables['collar']['hole_id'][0]
collar = np.array([tables['collar'][axis][0] for axis in ('x', 'y', 'z')])
stations = tables['survey']['hole_id'] == hole
depths = np.array([12.5, 50.0])
by_method = desurvey(collar, tables['survey']['depth'][stations], tables['survey']['azimuth'][stations],
                     tables['survey']['dip'][stations], depths)
print(f"{hole} at depths {depths} m:\n", np.round(by_method, 2), '\n straight line:\n',
      np.round(collar + np.outer(depths, direction), 2))

# %%
# A curved hole shows what minimum curvature adds. The survey below is made up
# for this figure; it is not part of the project. The dip flattens from -70 to
# -45 degrees over 100 m. Joining the stations with straight segments cuts the corner.

# %%
curved = dict(depth=np.array([0., 50., 100.]), azimuth=np.full(3, 90.), dip=np.array([-70., -57.5, -45.]))
md = np.linspace(0., 100., 101)
arc = desurvey(collar, curved['depth'], curved['azimuth'], curved['dip'], md)
chords = desurvey(collar, curved['depth'], curved['azimuth'], curved['dip'], curved['depth'])

fig, ax = plt.subplots(figsize=(8.5, 5.5), layout='constrained')
ax.plot(arc[:, 0], arc[:, 2], color='k', label='minimum curvature (arcs)')
ax.plot(chords[:, 0], chords[:, 2], 'o--', color=SERIES_COLORS[3], label='straight segments between stations')
ax.plot(collar[0] + md * np.cos(dip), collar[2] + md * np.sin(dip), ':', color='0.4',
        label='first direction only')
ax.set(xlabel='x (m)', ylabel='z (m)', aspect='equal', xlim=(0, 75),
       title='Desurvey of a made-up curved survey\n(dip -70 to -45 degrees; not project data)')
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.))

# %%
# The samples
# -----------
# ``DrillholeSamples.from_tables`` desurveys every assay midpoint by minimum
# curvature. ``domain_column='lith'`` keeps the logged unit of each interval, which
# later breaks composites at contacts. It also records the conventions it used.

# %%
samples = DrillholeSamples.from_tables(tables['collar'], tables['survey'], tables['assay'], domain_column='lith')
print(f"{len(samples)} intervals in {len(samples.holes)} holes; variables {sorted(samples.variables)}")
print('desurvey:', {k: samples.metadata['desurvey'][k] for k in ('method', 'azimuth', 'dip')})
cu = samples.variables['cu']
print(f"{np.isfinite(cu).sum()} intervals assayed for Cu, mean {np.nanmean(cu):.2f} %, "
      f"range {np.nanmin(cu):.2f} to {np.nanmax(cu):.2f} %")

# %%
# The holes in plan
# -----------------
# The plan map shows the collars and the traces projected on the horizontal. The
# regular pattern has two rows, at about y = 10 and 30 m. The infill cluster
# tightens the spacing west of the fault-block boundary.

# %%
max_depth = dict(zip(tables['collar']['hole_id'], tables['collar']['max_depth']))
traces = {h: positions_along_hole(samples, h, np.linspace(0., max_depth[h], 30)) for h in samples.holes}
colors = {'A-': SERIES_COLORS[2], 'B-': SERIES_COLORS[6]}   # blue and orange stay for the two domains
labels = {'A-': 'regular campaign (A-)', 'B-': 'infill campaign (B-)'}

fig, ax = plt.subplots(figsize=(9, 4.6), layout='constrained')
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='0.2', ls='--', lw=1,
           label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")
for h, xyz in traces.items():
    prefix = str(h)[:2]
    ax.plot(xyz[:, 0], xyz[:, 1], color=colors[prefix], lw=1.5, alpha=.6)
    ax.plot(xyz[0, 0], xyz[0, 1], 'o', color=colors[prefix], label=labels.pop(prefix, None))
    ax.annotate(str(h), xyz[0, :2], xytext=(-4, 5), textcoords='offset points', fontsize=7, ha='right')
ax.set(xlim=(0, 100), ylim=(0, 40), aspect='equal', xlabel='x, east (m)', ylabel='y, north (m)',
       title='Collars (dots) and hole traces in plan; holes dip 70 degrees to the east')
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=3)

# %%
# The holes in section, over the GemPy model
# ------------------------------------------
# The holes run east at constant y, so each lies in a vertical x-z section. We draw
# the lithology of the CP's GemPy model at y = 10 m and at y = 30 m. Each hole goes on
# the nearer of the two. Dots are the assay midpoints coloured by raw Cu. The colour
# scale ends at the cap the CP sets on page 3 (``cap_pct``), as on pages 5, 7, 11 and
# 15. Assays above it take the top colour. Grades stop at the unit contacts and change across the
# fault-block boundary.

# %%
geo_model = project.geo_model
resolution = tuple(int(n) for n in geo_model.grid.regular_grid.resolution)
extent = np.asarray(geo_model.grid.regular_grid.extent, dtype=float)
lith_block = np.asarray(geo_model.solutions.raw_arrays.lith_block).reshape(resolution)   # x slowest, z fastest
unit_colors = {e.name: e.color for e in geo_model.structural_frame.structural_elements}
shown = project.units[1:]                       # upper, lower, basement: ids 2, 3, 4
lith_cmap = ListedColormap([unit_colors[u] for u in shown])
cell_y = (extent[3] - extent[2]) / resolution[1]
print(f"Cu colour scale 0 to {CHOICES['cap_pct']} % (the cap of page 3); "
      f"{int((cu > CHOICES['cap_pct']).sum())} raw assays lie above it, up to {np.nanmax(cu):.2f} %")

fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout='constrained', sharey=True)
for ax, y_section in zip(axes, (10., 30.)):
    j = int(y_section // cell_y)
    ax.imshow(lith_block[:, j, :].T, origin='lower', extent=extent[[0, 1, 4, 5]], cmap=lith_cmap,
              vmin=1.5, vmax=4.5, interpolation='nearest')
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1)
    for h, xyz in traces.items():
        if (10. if xyz[0, 1] < 20. else 30.) == y_section:     # the nearer of the two sections
            ax.plot(xyz[:, 0], xyz[:, 2], color='k', lw=.8)
    near = (np.abs(samples.xyz_mid[:, 1] - y_section) < 10.) & np.isfinite(cu)
    points = ax.scatter(samples.xyz_mid[near, 0], samples.xyz_mid[near, 2], c=cu[near], s=14,
                        cmap='viridis', vmin=0., vmax=CHOICES['cap_pct'], edgecolors='k', linewidths=.3,
                        zorder=3)
    ax.set(xlabel='x (m)', title=f"Lithology at y = {j * cell_y + cell_y / 2:g} m with nearby holes")
axes[0].set_ylabel('z (m)')
handles = [Patch(color=unit_colors[u], label=u) for u in shown] + \
          [plt.Line2D([], [], color='k', ls='--', label='fault-block boundary'),
           plt.Line2D([], [], color='k', lw=.8, label='hole')]
axes[1].legend(handles=handles, loc='lower right', fontsize=8)
fig.colorbar(points, ax=axes, label='raw Cu (%), assay midpoints (unassayed not drawn)', shrink=.8, extend='max')

# %%
# A 3D view shows all the drilling at once. Each hole becomes a line through the ends
# of its assay intervals, wrapped in a tube coloured by raw Cu on the same scale.
# Unassayed intervals are grey. The translucent plane is the GemPy fault (x = 50 m);
# the black outline is the fault-block boundary (x = 52 m). ``lighting=False`` keeps
# the tube colours true to the bar.
# :ref:`Page 15 <sphx_glr_tutorials_d_resource_estimation_o15_3d_resource_model.py>` explains each PyVista call.

# %%
import pyvista as pv

assay = tables['assay']
lines = []
for h in samples.holes:
    rows = assay['hole_id'] == h
    line = pv.lines_from_points(positions_along_hole(samples, h, np.append(assay['from'][rows], assay['to'][rows][-1])))
    line.cell_data['cu'] = assay['cu'][rows]                 # one value per interval (segment)
    lines.append(line)
fault = pv.Plane(center=(50., 20., 50.), direction=(1., 0., 0.), i_size=100., j_size=40.)
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(pv.merge(lines).tube(radius=.8), scalars='cu', cmap='viridis', clim=(0., CHOICES['cap_pct']),
                 nan_color='#bfbfbf', lighting=False, scalar_bar_args=dict(
                     title='raw Cu (%)', vertical=True, position_x=.87, position_y=.42, height=.46, fmt='%.1f'))
plotter.add_mesh(fault, color='#333333', opacity=.15, label='GemPy fault plane (x = 50 m)')
plotter.add_mesh(fault.translate((FAULT_BLOCK_BOUNDARY_X_M - 50., 0., 0.)).extract_feature_edges(), color='k',
                 line_width=2, label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")
plotter.add_mesh(pv.Box(extent).outline(), color='#4d4d4d')
plotter.add_legend(bcolor='w', face='rectangle', loc='upper left', size=(.36, .1)).SetPosition(.01, .81)
plotter.add_title('Drillholes coloured by assayed Cu (grey: not assayed)', font_size=11)
plotter.show_axes()
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]   # position, focal point, up
plotter.show()

# %%
# Down the hole: strip logs
# -------------------------
# A strip log puts the logged units beside the assays, by depth along the hole. Three
# holes: ``A-DH003`` crosses the fault in the basement, ``B-DH003`` inside the
# mineralised unit, and ``A-DH007`` stays east of it. The red line marks the logged
# fault-block boundary. Cu is drawn in the colour of its domain: the ``lower`` unit
# west or east of the fault.

# %%
strip_holes = ('A-DH003', 'B-DH003', 'A-DH007')
assay = tables['assay']
fig, axes = plt.subplots(1, 6, figsize=(11, 6), layout='constrained', sharey=True,
                         gridspec_kw=dict(width_ratios=[1, 3] * 3))
for k, h in enumerate(strip_holes):
    log_ax, cu_ax = axes[2 * k], axes[2 * k + 1]
    runs = lithology['hole_id'] == h
    starts, ends = lithology['from'][runs], lithology['to'][runs]
    for top, bottom, unit_id, block in zip(starts, ends, lithology['lith'][runs], lithology['fault_block'][runs]):
        log_ax.axhspan(top, bottom, color=unit_colors[project.units[unit_id - 1]])
        log_ax.text(.5, (top + bottom) / 2, 'WE'[block], ha='center', va='center', color='w', fontsize=9)
    rows = assay['hole_id'] == h
    middle = (assay['from'][rows] + assay['to'][rows]) / 2
    block = lithology['fault_block'][runs][np.searchsorted(ends, middle, side='right')]   # the run holding it
    for block_id, domain in enumerate((WEST, EAST)):
        cu_ax.stairs(np.where(block == block_id, assay['cu'][rows], np.nan),
                     np.append(assay['from'][rows], assay['to'][rows][-1]), orientation='horizontal',
                     color=DOMAIN_COLORS[domain], lw=1.5, baseline=None)
    fault = np.flatnonzero(np.diff(lithology['fault_block'][runs]) != 0)
    for ax in (log_ax, cu_ax):
        for f in fault:
            ax.axhline(ends[f], color='tab:red', lw=2.5, zorder=3)
    if fault.size:
        cu_ax.annotate('fault-block\nboundary', (4.4, ends[fault[0]]), xytext=(0, -4), textcoords='offset points',
                       color='tab:red', fontsize=8, ha='right', va='top')
    log_ax.set(xticks=[], xlim=(0, 1))
    log_ax.set_title('unit', fontsize=9)
    cu_ax.set(xlabel='Cu (%)', xlim=(0, 4.5), title=h)
    cu_ax.grid(alpha=.3)
axes[0].set(ylabel='depth along hole (m)', ylim=(110, 0))
axes[-1].legend(handles=[Patch(color=unit_colors[u], label=u) for u in shown] +
                [plt.Line2D([], [], color=DOMAIN_COLORS[d], lw=1.5, label=f"Cu, {d}") for d in (WEST, EAST)] +
                [plt.Line2D([], [], color='tab:red', lw=2, label='fault-block boundary')],
                loc='lower right', fontsize=8)
fig.suptitle('Strip logs: logged unit and fault block (W = west, E = east) beside the Cu assays by depth')

# %%
# In ``B-DH003`` the grade steps down across the fault-block boundary, from about
# 0.9 % to 0.6 %. One hole is a weak guide; the domain means differ much more (page 3).
# The two fault blocks are separate populations, so the next pages estimate each
# block of the ``lower`` unit as its own domain.

# %%
# Choices made here
# -----------------
# * The two campaigns, their spacing, hole direction, sample length and assay noise
#   come from ``CHOICES`` (CP-defined for this synthetic example).
# * Desurvey by minimum curvature, azimuth clockwise from +y, dip negative down.
# * The logged unit of each interval (``lith``) is kept as its domain label.

# %%
# With real data
# --------------
# * Tables arrive as CSV or database exports with typos, overlaps and gaps. Validate
#   them first: duplicate collars, ``from`` after ``to``, holes without survey.
# * Real holes deviate; downhole surveys have many stations and minimum curvature
#   matters. Collars come from a survey, not from the top of a model.
# * Logged contacts and assays come from different people and times; they disagree.
# * Assays carry QA/QC (standards, blanks, duplicates) that this page does not cover.

# %%
# Exercises
# ---------
# * Add a survey station at 50 m with dip -55 to one hole and re-run
#   ``DrillholeSamples.from_tables``. How far does the end of the hole move?
# * Count the assayed intervals per campaign. Which campaign dominates the samples
#   near x = 35 m, and why will that matter for declustering?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
