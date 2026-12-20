"""
1. Drillhole data: what the Competent Person receives
=====================================================

A resource estimate starts from drillhole tables, not from a model. This page opens
the four tables of a synthetic copper project: collar, survey, assay and lithology.
It loads them into a ``subsurface`` ``BoreholeSet``, which desurveys the holes and
carries the assays and logged contacts along them. It then builds positioned samples
from the set and checks that they equal ``DrillholeSamples.from_tables``, the
samples that the later pages use.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 2 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

    pip install \\
    "gempy_plugins[resource-reporting,resource-reporting-viz,property-estimation-drillholes]"

   **Beyond core GemPy:** ``gempy_plugins`` (the synthetic project, the table
   conversion and the samples), ``subsurface`` (the ``BoreholeSet``, its desurvey and
   the tubes), ``pandas``, ``matplotlib`` and ``pyvista`` (tables, figures, 3D views).

.. admonition:: So far
   :class: tip

   This is the first page. ``copper_project(upto='tables')`` builds the synthetic
   deposit, drills it and hands over the tables, as a project would receive them. The
   next page, :ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`,
   turns the CP's GemPy model into domains and a block model.
"""

# %%
# The project and its choices
# ---------------------------
# The deposit is synthetic: a faulted two-layer sequence with copper in the ``lower``
# unit, drilled by two campaigns. We rebuild it and show the drilling entries of
# ``CHOICES``, which are CP-defined for this synthetic example, not recommendations.
# First the libraries:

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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# %%
# Then ``subsurface`` for the boreholes and ``gempy_plugins`` for the project and the
# samples:

# %%
from subsurface.core.geological_formats.boreholes.boreholes import (
    BoreholeSet, MergeOptions,
)
from subsurface.core.geological_formats.boreholes.collars import Collars
from subsurface.core.geological_formats.boreholes.survey import Survey
from subsurface.modules.visualization import to_pyvista_line

from gempy_plugins.property_estimation.drillholes import (
    DrillholeSamples, borehole_set_from_tables, desurvey,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, WEST, copper_project,
)
from gempy_plugins.resource_reporting.plotting import SERIES_COLORS

# sphinx_gallery_start_ignore
# Plumbing for the 3D views and the plan map below; it runs but is not shown.
CAMERA = [(225., -190., 185.), (50., 20., 40.), (0., 0., 1.)]  # position, focus, up


def finish(plotter, title, legend_size, camera_position=CAMERA):
    """Model box with tick labels in meters, legend, title and camera; then show."""
    plotter.add_mesh(pv.Box(extent).outline(), color='#4d4d4d')
    plotter.add_legend(bcolor='w', face='rectangle', loc='lower left', size=legend_size)
    plotter.add_title(title, font_size=11)
    plotter.show_bounds(location='outer', font_size=12, n_xlabels=3, n_zlabels=3,
                        show_ylabels=False, xtitle='x (m)', ytitle='y, 0 to 40 m',
                        ztitle='z (m)', fmt='%.0f')
    plotter.renderer.cube_axes_actor.update_bounds(extent)  # the box, not the tubes
    plotter.camera_position = camera_position
    plotter.camera.zoom(.9)
    plotter.show()


def label_hole(ax, name, xy, above):
    """Hole name next to its collar; two holes go below, clear of their neighbors."""
    ax.annotate(name, xy, xytext=(-3, 4 if above else -4), textcoords='offset points',
                fontsize=7, ha='right', va='bottom' if above else 'top',
                bbox=dict(fc='w', ec='none', pad=.5, alpha=.8))
# sphinx_gallery_end_ignore

# %%
# We rebuild the project and show the drilling choices:

# %%
project = copper_project(upto='tables')
drilling = ('regular_spacing_m', 'infill_holes', 'infill_radius_m', 'hole_azimuth',
            'hole_dip', 'sample_length_m', 'assay_noise')
tables = project.tables
lithology = tables['lithology']  # the logged runs of both campaigns
pd.Series({name: CHOICES[name] for name in drilling}, name='choice').to_frame()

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
# Cu is missing (NaN) outside the ``lower`` unit: only that unit was assayed. The
# number of rows of each table:

# %%
frames = {name: pd.DataFrame(tables[name])
          for name in ('collar', 'survey', 'assay', 'lithology')}
pd.Series({name: len(frame) for name, frame in frames.items()}, name='rows').to_frame()

# %%
# The collar table, first rows:

# %%
frames['collar'].head(3).round(2)

# %%
# The survey table:

# %%
frames['survey'].head(3).round(2)

# %%
# The assay table, from the first assayed row:

# %%
frames['assay'].dropna(subset=['cu']).head(3).round(2)

# %%
# The lithology table:

# %%
frames['lithology'].head(3).round(2)

# %%
# GemPy counts the fault as the first element, so the unit ids start at 2:

# %%
pd.Series({unit: i + 1 for i, unit in enumerate(project.units) if unit != 'fault'},
          name='unit id').to_frame()

# %%
# Each hole has two survey stations with the same direction: these holes are
# straight, dipping 70 degrees to the east. A vertical fault splits the deposit into a
# west and an east block. The GemPy fault is the plane x = 50 m. The synthetic logs
# follow the 4 m model cells, so they put the fault-block boundary at x = 52 m
# (see page 2).
# The two campaigns, by the prefix of the hole name:

# %%
campaign = np.array([str(h)[:2] for h in tables['collar']['hole_id']])
max_depth = tables['collar']['max_depth']
prefixes = ['A-', 'B-']
pd.DataFrame({
    'holes': [(campaign == p).sum() for p in prefixes],
    'drilled (m)': [max_depth[campaign == p].sum().round() for p in prefixes],
}, index=prefixes)

# %%
# Some holes cross the fault-block boundary. The table gives the unit at the crossing:

# %%
crossing = {}
for hole in tables['collar']['hole_id']:
    runs = lithology['hole_id'] == hole
    change = np.flatnonzero(np.diff(lithology['fault_block'][runs]) != 0)
    if change.size:
        crossing[str(hole)] = project.units[lithology['lith'][runs][change[0] + 1] - 1]
print(f"{len(crossing)} holes cross the fault-block boundary")
pd.Series(crossing, name='unit at the crossing').to_frame()

# %%
# Desurveying and the inclination convention
# ------------------------------------------
# An assay row knows only its depth along the hole. Desurveying places it in space,
# from the collar and the survey. The project tables use two angle conventions.
#
# * **Azimuth** is in degrees clockwise from +y (grid north), so 90 points east (+x).
# * **Dip** is in degrees from horizontal, **negative downwards**, so -90 is vertical.
#
# ``subsurface`` instead takes an **inclination** measured from the vertical pointing
# *up*. Straight down is 180 and horizontal is 90, so ``inc = 90 - dip``. A hole
# dipping -70 has an inclination of 160. Between stations, ``subsurface`` bends the
# hole along circular arcs (*minimum curvature*, through ``wellpathpy``).
#
# A made-up curved survey shows both points. Its dip flattens from -70 to -45
# degrees over 100 m; it is not project data. We convert it by hand and compare with
# the minimum-curvature ``desurvey`` of the plugin. In the figure, the trajectory
# bends away from the dashed chords that join its stations.

# %%
collar = np.array([tables['collar'][axis][0] for axis in ('x', 'y', 'z')])
curved = pd.DataFrame({
    'id': 'curved', 'md': [0., 50., 100.], 'azi': 90., 'dip': [-70., -57.5, -45.],
})
curved['inc'] = 90. - curved['dip']  # subsurface: from the vertical pointing up
curved[['md', 'azi', 'dip', 'inc']]

# %%
# ``subsurface`` desurveys the made-up survey with 21 nodes, and the plugin does it at
# the same measured depths:

# %%
index = pd.Index(['curved'], name='id')
one_collar = Collars.from_df(pd.DataFrame([collar], columns=list('xyz'), index=index))
one_survey = Survey.from_df(curved[['id', 'md', 'azi', 'inc']].set_index('id'),
                            number_nodes=21)
one_hole = BoreholeSet(one_collar, one_survey, MergeOptions.INTERSECT)
one_hole = one_hole.combined_trajectory.data
arc = one_hole.vertex
arc_md = one_hole.points_attributes['measured_depths'].to_numpy(float)
plugin_arc = desurvey(collar, curved['md'].values, curved['azi'].values,
                      curved['dip'].values, arc_md)
print(f"subsurface against the plugin: largest difference "
      f"{np.abs(arc - plugin_arc).max():.1e} m")

# %%
dip0 = np.radians(curved['dip'][0])
chords = plugin_arc[np.isin(arc_md, curved['md'])]
fig, ax = plt.subplots()
# sphinx_gallery_start_ignore
fig.set_size_inches(6.5, 6.6)  # equal aspect, taller than wide
# sphinx_gallery_end_ignore
ax.plot(arc[:, 0], arc[:, 2], '.-', color='k', label='subsurface vertices')
ax.plot(chords[:, 0], chords[:, 2], 'o--', color=SERIES_COLORS[3],
        label='chords between the stations')
ax.plot(collar[0] + arc_md * np.cos(dip0), collar[2] + arc_md * np.sin(dip0), ':',
        color='0.4', label='first direction only')
ax.set(xlabel='x (m)', ylabel='z (m)', aspect='equal', xlim=(0, 90), ylim=(0, 105),
       title='Desurvey of a made-up curved survey\n'
             '(dip -70 to -45, inclination 160 to 135; not project data)')
ax.legend(loc='center right')

# %%
# The tables as a BoreholeSet
# ---------------------------
# ``borehole_set_from_tables`` does the same conversion for the project tables. It
# renames the columns to the ``subsurface`` ones (``id``, ``md``, ``azi``, ``inc``,
# ``top``, ``base``) and attaches the assays to the survey. The result holds the
# collars, the survey and one ``LineSet`` with every desurveyed trajectory.
# ``subsurface`` prints a harmless line about ``('cell',)`` coordinates here.

# %%
boreholes = borehole_set_from_tables(
    tables['collar'], tables['survey'], tables['assay'],
)
trajectory = boreholes.combined_trajectory
attrs = trajectory.data.points_attributes  # one row per trajectory vertex
vertex = np.asarray(trajectory.data.vertex, dtype=float)
well = attrs['well_id'].to_numpy(float).astype(int)
md = attrs['measured_depths'].to_numpy(float)
is_attr = attrs['is_attr_point'].to_numpy(bool)
well_number = boreholes.survey.well_id_mapper  # hole name -> number on the trajectory

# %%
# What the trajectory holds:

# %%
inclinations = sorted({float(v) for v in 90. - tables['survey']['dip']})
pd.Series({
    'inclination of the project holes': inclinations,
    'vertices': len(vertex),
    'segments': trajectory.data.n_elements,
    'holes': len(well_number),
    'vertices at assay interval ends': int(is_attr.sum()),
    'vertices added along the hole': int((~is_attr).sum()),
    'attributes on each vertex': ', '.join(attrs.columns),
}, name='value').to_frame()

# %%
# A straight hole is the collar plus the depth times the direction. We check
# ``A-DH001`` against that line:

# %%
azimuth, dip = np.radians(CHOICES['hole_azimuth']), np.radians(CHOICES['hole_dip'])
direction = np.array([np.cos(dip) * np.sin(azimuth), np.cos(dip) * np.cos(azimuth),
                      np.sin(dip)])
on = well == well_number['A-DH001']
straight = collar + np.outer(md[on], direction)
print(f"A-DH001 against the straight line: {np.abs(straight - vertex[on]).max():.1e} m")

# %%
# The holes in plan
# -----------------
# The plan map draws each trajectory projected on the horizontal. The regular
# pattern has two rows, at about y = 10 and 30 m. The infill cluster tightens the
# spacing west of the fault-block boundary. Every hole stops at the edge of the model
# box, x = 100 m or z = 0 m. So the easternmost holes, ``A-DH009`` and ``A-DH010``,
# are short. We gather each trace and pick a color per campaign:

# %%
traces = {h: vertex[well == n] for h, n in well_number.items()}  # down the hole
colors = {'A-': SERIES_COLORS[2], 'B-': SERIES_COLORS[6]}  # as the two domains
labels = {'A-': 'regular campaign (A-)', 'B-': 'infill campaign (B-)'}

# %%
fig, ax = plt.subplots()
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='0.2', ls='--', lw=1,
           label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")
for h, xyz in traces.items():
    prefix = str(h)[:2]
    ax.plot(xyz[:, 0], xyz[:, 1], color=colors[prefix], lw=1.5, alpha=.6)
    ax.plot(xyz[0, 0], xyz[0, 1], 'o', color=colors[prefix],
            label=labels.pop(prefix, None))
    label_hole(ax, str(h), xyz[0, :2], above=h not in ('B-DH002', 'B-DH004'))
ax.set(xlim=(0, 100), ylim=(0, 40), aspect='equal', xlabel='x, east (m)',
       ylabel='y, north (m)',
       title='Collars (dots) and desurveyed traces in plan; '
             'holes dip 70 degrees to the east')
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=3)

# %%
# In 3D, ``to_pyvista_line`` turns the ``LineSet`` into PyVista tubes with every vertex
# attribute on them. Color is the depth along the hole; the plane is the GemPy fault.
# :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py` teaches the same
# ``BoreholeSet`` and ``to_pyvista_line`` calls. :ref:`Page 15
# <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>` covers the
# plotter, camera and scalar-bar calls.

# %%
extent = np.asarray(project.geo_model.grid.regular_grid.extent, dtype=float)
fault = pv.Plane(center=(50., 20., 50.), direction=(1., 0., 0.),
                 i_size=100., j_size=40.)

# %%

# sphinx_gallery_start_ignore
depth_bar = dict(title='depth along hole (m)', vertical=True, position_x=.84,
                 position_y=.42, height=.46, fmt='%.0f', n_labels=5)
# sphinx_gallery_end_ignore
plotter = pv.Plotter()
tubes = to_pyvista_line(trajectory, radius=.6, active_scalar='measured_depths')
plotter.add_mesh(tubes, cmap='cividis', clim=(0., 120.), lighting=False,
                 scalar_bar_args=depth_bar)
plotter.add_mesh(pv.PolyData(boreholes.collars.data.vertex), color='k', point_size=9,
                 render_points_as_spheres=True, label='collars')
plotter.add_mesh(fault, color='#333333', opacity=.15,
                 label='GemPy fault, translucent plane (x = 50 m)')
finish(plotter, 'Desurveyed trajectories, colored by depth along the hole', (.34, .1))

# %%
# The assays on the trajectories
# ------------------------------
# Each vertex carries the ``top``, ``base`` and values of the assay interval it lies
# in. Vertices at interval ends are flagged ``is_attr_point``. A segment therefore
# takes the values of its upper vertex, unless that vertex is the base of the last
# interval. We copy them to the segments, so each tube segment shows one interval
# colored by raw Cu. Unassayed intervals are gray. As a check, the colored segments
# must add up to the assayed length of the assay table.
# The color scale ends at the cap the CP sets on page 3 (``cap_pct``). The black
# outline is the fault-block boundary (x = 52 m).

# %%
cu_tubes = to_pyvista_line(trajectory, as_tube=False)
upper = trajectory.data.cells[:, 0]  # the upper vertex of each segment
base_of_interval = attrs['base'].to_numpy(float)[upper]
inside = md[upper] < base_of_interval  # False below the last interval
cu_tubes.cell_data['cu'] = np.where(inside, cu_tubes.point_data['cu'][upper], np.nan)

# %%
# The check, with the number of segments above the color scale:

# %%
segment_length = np.diff(md[trajectory.data.cells], axis=1).ravel()
assayed = np.isfinite(tables['assay']['cu'])
assay_length = (tables['assay']['to'] - tables['assay']['from'])[assayed].sum()
pd.Series({
    'colored segments (m)': segment_length[np.isfinite(cu_tubes.cell_data['cu'])].sum(),
    'assayed in the assay table (m)': assay_length,
    'Cu color scale ends at (%)': CHOICES['cap_pct'],
    'segments above it': int((cu_tubes.cell_data['cu'] > CHOICES['cap_pct']).sum()),
}, name='value').round(2).to_frame()

# %%

# sphinx_gallery_start_ignore
cu_bar = dict(title='raw Cu (%)', vertical=True, position_x=.87, position_y=.42,
              height=.46, fmt='%.1f')
boundary_shift = FAULT_BLOCK_BOUNDARY_X_M - 50.
# sphinx_gallery_end_ignore
plotter = pv.Plotter()
plotter.add_mesh(cu_tubes.tube(radius=.8), scalars='cu', preference='cell',
                 cmap='viridis', clim=(0., CHOICES['cap_pct']), nan_color='#bfbfbf',
                 lighting=False, scalar_bar_args=cu_bar)
plotter.add_mesh(fault, color='#333333', opacity=.15,
                 label='GemPy fault, translucent plane (x = 50 m)')
plotter.add_mesh(fault.translate((boundary_shift, 0., 0.)).extract_feature_edges(),
                 color='k', line_width=2,
                 label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")
finish(plotter, 'Drillholes colored by assayed Cu (gray: not assayed)', (.36, .1))

# %%
# The logged contacts
# -------------------
# The lithology table goes on a second survey. ``Survey.from_df`` with the
# lithology as ``attr_df`` puts a vertex at every logged contact.
# ``update_survey_with_lith`` then attaches the unit, as ``component lith`` (its name)
# and ``lith_ids`` (here the GemPy id). ``get_top_coords_for_each_lith`` returns, per
# unit, the first point of that unit in each hole: the logged top. Two holes log no
# top: ``A-DH009`` and ``A-DH010`` reach x = 100 m inside ``upper`` (figure below).
# First the two tables that ``subsurface`` takes:

# %%
units = project.units
survey_df = pd.DataFrame({
    'id': tables['survey']['hole_id'], 'md': tables['survey']['depth'],
    'azi': tables['survey']['azimuth'], 'inc': 90. - tables['survey']['dip'],
}).set_index('id')
lith_df = pd.DataFrame({
    'id': lithology['hole_id'], 'top': lithology['from'], 'base': lithology['to'],
    'component lith': [units[i - 1] for i in lithology['lith']],
    'lith_ids': lithology['lith'],
}).set_index('id')

# %%
# The second survey, and the first point of each unit in each hole:

# %%
lith_survey = Survey.from_df(survey_df, attr_df=lith_df, number_nodes=10)
lith_survey.update_survey_with_lith(lith_df)
logged = BoreholeSet(collars=boreholes.collars, survey=lith_survey,
                     merge_option=MergeOptions.INTERSECT)
tops = logged.get_top_coords_for_each_lith()  # GemPy unit id -> (holes reaching it, 3)

# %%
# The tops of the two units that the holes reach:

# %%
rows = {}
for unit_id in (3, 4):
    has_unit = set(map(str, lithology['hole_id'][lithology['lith'] == unit_id]))
    missing = sorted(set(map(str, lithology['hole_id'])) - has_unit)
    z = tops[unit_id][:, 2]
    rows[units[unit_id - 1]] = {
        'holes with a logged top': len(tops[unit_id]),
        'top z, lowest (m)': z.min().round(1), 'top z, highest (m)': z.max().round(1),
        'holes not reaching it': ', '.join(missing) or 'none',
    }
pd.DataFrame(rows).T

# %%
# The contacts should bound the units of the CP's GemPy model. We draw the model
# cells of the ``lower`` unit, translucent, with the logged tops as spheres. Tops of
# ``lower`` sit on the upper face of the unit and tops of ``basement`` on its base.
# First the model, its colors and the model cells as a grid:

# %%
geo_model = project.geo_model
resolution = tuple(int(n) for n in geo_model.grid.regular_grid.resolution)
lith_block = np.asarray(geo_model.solutions.raw_arrays.lith_block).reshape(resolution)
unit_colors = {e.name: e.color for e in geo_model.structural_frame.structural_elements}
shown = units[1:]  # upper, lower, basement: ids 2, 3, 4
lith_cmap = ListedColormap([unit_colors[u] for u in shown])
contact_colors = {3: SERIES_COLORS[7], 4: SERIES_COLORS[3]}
model_grid = pv.ImageData(dimensions=np.array(resolution) + 1, origin=extent[::2],
                          spacing=(extent[1::2] - extent[::2]) / resolution)
model_grid.cell_data['unit'] = lith_block.ravel(order='F')  # VTK wants x fastest

# %%
plotter = pv.Plotter()
lower_cells = model_grid.threshold((2.5, 3.5), scalars='unit')
lower_cells = lower_cells.extract_surface(algorithm='dataset_surface')
plotter.add_mesh(lower_cells, color=unit_colors['lower'], opacity=.35,
                 label='model cells of lower (translucent)')
plotter.add_mesh(to_pyvista_line(trajectory, as_tube=False), color='k',
                 line_width=1.5, label='hole trajectory')
for unit_id, color in contact_colors.items():
    plotter.add_mesh(pv.PolyData(tops[unit_id]), color=color, point_size=14,
                     render_points_as_spheres=True,
                     label=f'logged top of {units[unit_id - 1]}')
finish(plotter, 'Logged contacts from subsurface on the lower unit of the model',
       (.3, .18), [(230., -150., 200.), (50., 20., 42.), (0., 0., 1.)])

# %%
# The samples
# -----------
# ``DrillholeSamples.from_borehole_set`` reads one sample per assay interval from the
# trajectory. It places each midpoint along the trajectory between vertices.
# ``domain_column='lith'`` keeps the logged unit of each interval, which later breaks
# composites at contacts. We check it against ``DrillholeSamples.from_tables``, the
# plugin's own minimum-curvature desurvey of the same tables. The later pages build
# their samples with ``from_tables``, so this check ties them to the ``BoreholeSet``.

# %%
samples = DrillholeSamples.from_borehole_set(boreholes, domain_column='lith')
reference = DrillholeSamples.from_tables(
    tables['collar'], tables['survey'], tables['assay'], domain_column='lith',
)
cu = samples.variables['cu']

# %%
# What the samples hold:

# %%
pd.Series({
    'intervals': len(samples),
    'holes': len(samples.holes),
    'variables': ', '.join(sorted(samples.variables)),
    'desurvey': samples.metadata['desurvey'],
    'intervals assayed for Cu': int(np.isfinite(cu).sum()),
    'mean Cu (%)': np.nanmean(cu).round(2),
    'lowest Cu (%)': np.nanmin(cu).round(2),
    'highest Cu (%)': np.nanmax(cu).round(2),
}, name='value').to_frame()

# %%
# The check against ``from_tables``:

# %%
same_holes = np.array_equal(samples.hole_id.astype(str), reference.hole_id.astype(str))
same_intervals = (
    same_holes and np.allclose(samples.from_, reference.from_)
    and np.allclose(samples.to, reference.to)
)
same_values = (
    all(np.allclose(samples.variables[v], reference.variables[v], equal_nan=True)
        for v in ('cu', 'density'))
    and np.array_equal(samples.logged_domain.astype(float),
                       reference.logged_domain.astype(float))
)

# %%
# The three checks, and the largest difference between the midpoints:

# %%
pd.Series({
    'same holes and intervals as from_tables': same_intervals,
    'same Cu, density and logged unit': same_values,
    'largest midpoint difference (m)':
        f"{np.abs(samples.xyz_mid - reference.xyz_mid).max():.1e}",
}, name='check').to_frame()

# %%
# The holes in section, over the GemPy model
# ------------------------------------------
# The holes run east at constant y, so each lies in a vertical x-z section. We draw
# the GemPy lithology at y = 10 m and y = 30 m, with each hole on the nearer one.
# Dots are the sample midpoints colored by raw Cu, up to the cap. Triangles are the
# logged tops from ``subsurface``. Grades stop at the unit contacts and change across
# the fault-block boundary. The dotted line is the GemPy fault, 2 m west of it.
# One function draws the lithology and the holes of a section:

# %%
cell_y = (extent[3] - extent[2]) / resolution[1]


def draw_lithology(ax, y_section):
    """The model lithology at y, the fault lines and the holes nearest to it."""
    j = int(y_section // cell_y)
    ax.imshow(lith_block[:, j, :].T, origin='lower', extent=extent[[0, 1, 4, 5]],
              cmap=lith_cmap, vmin=1.5, vmax=4.5, interpolation='nearest')
    ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1)
    ax.axvline(50., color='k', ls=':', lw=1)
    for xyz in traces.values():
        if (10. if xyz[0, 1] < 20. else 30.) == y_section:  # the nearer section
            ax.plot(xyz[:, 0], xyz[:, 2], color='k', lw=.5)
    ax.set(xlabel='x (m)',
           title=f"Lithology at y = {j * cell_y + cell_y / 2:g} m with nearby holes")

# %%
# Another draws the sample midpoints, colored by Cu, and the logged tops:

# %%
def draw_samples(ax, y_section):
    """Sample midpoints colored by raw Cu and the logged tops near the section."""
    near = (np.abs(samples.xyz_mid[:, 1] - y_section) < 10.) & np.isfinite(cu)
    points = ax.scatter(samples.xyz_mid[near, 0], samples.xyz_mid[near, 2], c=cu[near],
                        s=22, cmap='viridis', vmin=0., vmax=CHOICES['cap_pct'],
                        edgecolors='k', linewidths=.3, zorder=3)
    for unit_id, color in contact_colors.items():
        top = tops[unit_id][np.abs(tops[unit_id][:, 1] - y_section) < 10.]
        ax.scatter(top[:, 0], top[:, 2], marker='v', s=40, color=color,
                   edgecolors='k', linewidths=.6, zorder=4)
    return points

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, y_section in zip(axes, (10., 30.)):
    draw_lithology(ax, y_section)
    points = draw_samples(ax, y_section)
axes[0].set_ylabel('z (m)')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 5.5)  # two square sections side by side
handles = [Patch(color=unit_colors[u], label=u) for u in shown]
handles += [plt.Line2D([], [], color=c, marker='v', ls='', mec='k', mew=.6,
                       label=f"logged top of {units[i - 1]}")
            for i, c in contact_colors.items()]
boundary_label = f'fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)'
handles += [plt.Line2D([], [], color='k', ls='--', label=boundary_label),
            plt.Line2D([], [], color='k', ls=':', label='GemPy fault (x = 50 m)'),
            plt.Line2D([], [], color='k', lw=.5, label='hole')]
# sphinx_gallery_end_ignore
fig.legend(handles=handles, loc='outside lower center', ncol=4)
fig.colorbar(points, ax=axes, shrink=.8, extend='max',
             label='raw Cu (%), sample midpoints (unassayed not drawn)')

# %%
# Down the hole: strip logs
# -------------------------
# A strip log puts the logged units beside the assays, by depth along the hole. Here
# the Cu curves are read back from the trajectory's interval points (``top``,
# ``base``, ``cu``), not from the assay table. ``A-DH003`` crosses the fault in the
# basement, ``B-DH003`` inside the mineralized unit, and ``A-DH007`` stays east of it.
# The red line marks the logged fault-block boundary. Cu takes the color of its domain.
# The logged runs of a hole, and the column of units:

# %%
def logged_runs(hole):
    """From, to, unit id and fault block of the logged runs of one hole."""
    runs = lithology['hole_id'] == hole
    return tuple(lithology[key][runs] for key in ('from', 'to', 'lith', 'fault_block'))


def draw_log(ax, hole):
    """The logged units down the hole, with W or E for the fault block."""
    starts, ends, unit_ids, blocks = logged_runs(hole)
    for top, bottom, unit_id, block in zip(starts, ends, unit_ids, blocks):
        ax.axhspan(top, bottom, color=unit_colors[units[unit_id - 1]])
        ax.text(.5, (top + bottom) / 2, 'WE'[block], ha='center', va='center',
                color='w')
    ax.set(xticks=[], xlim=(0, 1), title='unit')

# %%
# The Cu of the intervals on the trajectory, one curve per fault block:

# %%
def draw_cu(ax, hole):
    """Cu per assay interval on the trajectory, in the color of its domain."""
    _, ends, _, blocks = logged_runs(hole)
    rows = (well == well_number[hole]) & is_attr & (md == attrs['top'].to_numpy(float))
    top, base = attrs['top'][rows].to_numpy(float), attrs['base'][rows].to_numpy(float)
    block = blocks[np.searchsorted(ends, (top + base) / 2, side='right')]
    cu_all = attrs['cu'][rows].to_numpy(float)
    for block_id, domain in enumerate((WEST, EAST)):
        cu_block = np.where(block == block_id, cu_all, np.nan)
        ax.stairs(cu_block, np.append(top, base[-1]), orientation='horizontal',
                  color=DOMAIN_COLORS[domain], lw=1.5, baseline=None)
    ax.set(xlabel='Cu (%)', xlim=(0, 4.5), title=hole)
    ax.grid(alpha=.3)

# %%
strip_holes = ('A-DH003', 'B-DH003', 'A-DH007')
fig, axes = plt.subplots(1, 6, sharey=True, gridspec_kw=dict(width_ratios=[1, 3] * 3))
for k, hole in enumerate(strip_holes):
    log_ax, cu_ax = axes[2 * k], axes[2 * k + 1]
    draw_log(log_ax, hole)
    draw_cu(cu_ax, hole)
    _, ends, _, blocks = logged_runs(hole)
    for ax in (log_ax, cu_ax):
        for depth in ends[:-1][np.diff(blocks) != 0]:  # the fault-block boundary
            ax.axhline(depth, color='tab:red', lw=2.5, zorder=3)
axes[0].set(ylabel='depth along hole (m)', ylim=(110, 0))
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 5.5)  # three holes, a unit column and a Cu panel each
handles = [Patch(color=unit_colors[u], label=u) for u in shown]
handles += [plt.Line2D([], [], color=DOMAIN_COLORS[d], lw=1.5, label=f"Cu, {d}")
            for d in (WEST, EAST)]
handles += [plt.Line2D([], [], color='tab:red', lw=2, label='fault-block boundary')]
axes[-1].legend(handles=handles, loc='lower right', fontsize=8)  # a narrow panel
# sphinx_gallery_end_ignore
fig.suptitle('Strip logs: logged unit and fault block (W = west, E = east) '
             'beside the Cu on the trajectory')

# %%
# In ``B-DH003`` the grade steps down across the fault-block boundary. One hole is a
# weak guide, so we also compare all assayed ``lower`` intervals of each fault block,
# split at the logged boundary (x = 52 m). These are raw means, before compositing
# and declustering (page 3).

# %%
block = (samples.xyz_mid[:, 0] > FAULT_BLOCK_BOUNDARY_X_M).astype(int)  # 0 west, 1 east
in_lower = (samples.logged_domain.astype(float) == 3) & np.isfinite(cu)
rows = []
for block_id, domain in enumerate((WEST, EAST)):
    pick = in_lower & (block == block_id)
    in_hole = pick & (samples.hole_id == 'B-DH003')
    rows.append({
        'domain': domain,
        'B-DH003 mean Cu (%)': cu[in_hole].mean(), 'B-DH003 intervals': in_hole.sum(),
        'all holes mean Cu (%)': cu[pick].mean(), 'all holes intervals': pick.sum(),
    })
pd.DataFrame(rows).set_index('domain').round(2)

# %%
# The step in ``B-DH003`` is about 0.4 %; the two blocks differ by about 0.7 %.
# The two fault blocks are separate populations, so the next pages estimate each
# block of the ``lower`` unit as its own domain.

# %%
# Choices made here
# -----------------
# * The two campaigns, their spacing, hole direction, sample length and assay noise
#   come from ``CHOICES`` (CP-defined for this synthetic example).
# * Desurvey by minimum curvature in ``subsurface``; the tables give azimuth clockwise
#   from +y and dip negative down, converted to inclination ``90 - dip``.
# * Each segment of a trajectory takes the assay interval of its upper vertex.
# * The logged unit of each interval (``lith``) is kept as its domain label.

# %%
# With real data
# --------------
# * Tables arrive as CSV or database exports with typos, overlaps and gaps. Validate
#   them first: duplicate collars, ``from`` after ``to``, holes without survey.
# * Check the angle convention of every survey export. A hole whose only survey
#   station is at the collar makes ``subsurface`` raise ``ValueError: need at least
#   one array to concatenate``. Give straight holes a second station at their end.
# * Real holes deviate; downhole surveys have many stations and minimum curvature
#   matters. Collars come from a survey, not from the top of a model.
# * Logged contacts and assays come from different people and times; they disagree.
# * Assays carry QA/QC (standards, blanks, duplicates) that this page does not cover.

# %%
# Exercises
# ---------
# * Add a survey station at 50 m with dip -55 to one hole and rebuild the
#   ``BoreholeSet``. How far does the end of the hole move?
# * Pass ``number_nodes=5`` to ``borehole_set_from_tables``. Does the midpoint check
#   against ``from_tables`` still hold for these straight holes?
# * Count the assayed intervals per campaign. Which campaign dominates the samples
#   near x = 35 m, and why will that matter for declustering?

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
from pathlib import Path


def built_with(package, distribution):
    """The installed metadata version, and the version and folder of the module."""
    try:
        installed = version(distribution)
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
packages = {"gempy": "gempy", "gempy_engine": "gempy_engine",
            "gempy_plugins": "gempy_plugins", "subsurface": "subsurface-terra",
            "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib",
            "pyvista": "pyvista"}
pd.DataFrame({name: built_with(name, dist) for name, dist in packages.items()}).T

# sphinx_gallery_thumbnail_number = 4
