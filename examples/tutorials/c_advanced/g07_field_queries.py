"""
Querying Fields Without a New Solve
===================================

After ``gp.compute_model`` the interpolation weights are known.
``gp.prepare_field_evaluator`` keeps them and evaluates the fields at any points you
give it, without changing the grid or solving again. This page classifies drillhole
samples, a fine section and random points that way. It checks the answers against the
model and times them against a new solve.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-info:`beta` :bdg-secondary-line:`runs in about 25 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy pyvista matplotlib pandas

   **Beyond core GemPy:** ``pyvista`` (3D views), ``matplotlib`` (figures),
   ``pandas`` (the result tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the regular and
   custom grids.
   :ref:`sphx_glr_tutorials_d_meshing_d04_tetrahedral_volume_meshes.py` uses the same
   evaluator to cut tetrahedral meshes. :doc:`/meshing_and_field_queries` is the
   reference for every call used here.
"""

# %%
# A faulted model to query
# ------------------------
# The model is GemPy's ``ONE_FAULT`` example: one fault stack and one stratigraphic
# stack, two horizons cut by a normal fault. Its throw is measured on a queried
# section below.

# %%
import copy
import time

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from gempy.core.data.enumerators import ExampleModel
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

# %%
# Every choice of the page sits in one dictionary; the table lists them.

# %%
CHOICES = dict(
    model='ONE_FAULT', resolution=(64, 64, 64), section_cells=(400, 400),
    random_points=20_000, sample_step_m=1.0, seed=7,
)
pd.Series(CHOICES, name='value').astype(str).to_frame()

# %%
# Compute the model once, with its surface meshes, and time the solve.

# %%
model = gp.generate_example_model(ExampleModel.ONE_FAULT, compute_model=False)
start = time.perf_counter()
gp.compute_model(model)
t_compute = time.perf_counter() - start
grid = model.grid.regular_grid
print(f"compute_model on {np.prod(grid.resolution):,} cells (with meshes): "
      f"{t_compute:.2f} s")

# %%
# The elements of the structural frame, in the order that the page uses below.

# %%
elements = model.structural_frame.structural_elements
names, colors = [e.name for e in elements], [e.color for e in elements]
pd.DataFrame({'element': names, 'color': colors})

# %%
# Prepare the evaluator once
# --------------------------
# ``prepare_field_evaluator`` copies the compute-time inputs, options and transforms,
# and freezes the solved weights. It is cheap. Its metadata describes the stacks:
# which are faults, which faults offset which stack, and each stack's surface levels
# (isovalues).

# %%
start = time.perf_counter()
evaluator = gp.prepare_field_evaluator(model)
t_prepare = time.perf_counter() - start
print(f"prepared in {t_prepare * 1000:.0f} ms; fault stacks {evaluator.fault_stacks}")

# %%
# One row per stack of the structural frame.

# %%
groups = model.structural_frame.structural_groups
pd.DataFrame({
    'stack': [group.name for group in groups],
    'relation': [relation.name for relation in evaluator.stack_relations],
    'affected by stacks': [str(a) for a in evaluator.affected_by],
    'isovalues': [str(v.round(4)) for v in evaluator.stack_isovalues],
})

# %%
# From stack and interval to unit names
# -------------------------------------
# ``classify_units`` returns two integers per point, not GemPy element ids: the active
# stack and the interval inside it. Interval 0 lies above the stack's first surface.
# The unit is the element at the stack's offset plus the interval (no null-space
# stacks here).

# %%
offsets = np.cumsum([0] + [len(group.elements) for group in groups])


def unit_index(points, fault_sides=None):
    """Index into ``names`` of the unit at each point."""
    stack, interval = evaluator.classify_units(points, fault_sides=fault_sides)
    return offsets[stack] + interval


# %%
# Classify random points inside the model extent, and time the query.

# %%
rng = np.random.default_rng(CHOICES['seed'])
random_points = rng.uniform(
    grid.extent[::2], grid.extent[1::2], (CHOICES['random_points'], 3)
)
start = time.perf_counter()
random_units = unit_index(random_points)
t_query = time.perf_counter() - start
print(f"{len(random_points):,} random points classified in {t_query:.2f} s")

# %%
share = pd.Series(random_units).value_counts(normalize=True).sort_index()
pd.DataFrame({'unit': [names[k] for k in share.index],
              'share of points': share.round(3).values})

# %%
# Check against lith_block at the grid centers
# --------------------------------------------
# The grid centers are points too. Queried there, the evaluator must give the
# ``lith_block`` of the solve. GemPy's lithology ids are the element positions plus
# one. The sign of ``fault_values`` must give the fault block.

# %%
centers = grid.values
start = time.perf_counter()
center_units = unit_index(centers)
fault_side = evaluator.fault_values(centers)[0] > 0
t_centers = time.perf_counter() - start
raw = model.solutions.raw_arrays

# %%
lith_ok = center_units + 1 == raw.lith_block.astype(int)
block_ok = fault_side == (raw.fault_block.astype(int) == 1)
pd.DataFrame({'centers queried': len(centers),
              'unit agrees at': lith_ok.sum(),
              'fault block agrees at': block_ok.sum()}, index=['count'])

# %%
# A fine section from queries
# ---------------------------
# The model grid has cells of 15.6 m. A section of 400 x 400 points costs one query,
# not a new solve on a finer grid. The section passes through a row of cell centers,
# so the two panels show the same plane.

# %%
nx, ny, nz = grid.resolution
iy = ny // 2                                   # the middle row of cells in y
section_y = grid.values.reshape(nx, ny, nz, 3)[0, iy, 0, 1]
xs = np.linspace(grid.extent[0], grid.extent[1], CHOICES['section_cells'][0])
zs = np.linspace(grid.extent[4], grid.extent[5], CHOICES['section_cells'][1])
X, Z = np.meshgrid(xs, zs, indexing='xy')
section_points = np.column_stack([X.ravel(), np.full(X.size, section_y), Z.ravel()])

# %%
start = time.perf_counter()
section_units = unit_index(section_points).reshape(X.shape)
print(f"section y = {section_y:.1f} m, {len(section_points):,} points in "
      f"{time.perf_counter() - start:.2f} s")

# %%
# The contact between ``rock2`` and ``rock1`` on each side of the fault gives the
# vertical throw.

# %%
rock1 = names.index('rock1')
contact = {x: zs[section_units[:, np.abs(xs - x).argmin()] == rock1].max()
           for x in (100., 900.)}
pd.Series({'z at x = 100 m (m)': contact[100.],
           'z at x = 900 m (m)': contact[900.],
           'vertical throw (m)': contact[100.] - contact[900.]},
          name='rock2/rock1 contact').round(0).to_frame()

# %%
# The coarse ``lith_block`` section and the queried one, side by side, colored by
# the element colors.

# %%

# sphinx_gallery_start_ignore
cmap = ListedColormap(colors)
norm = BoundaryNorm(np.arange(len(names) + 1) - .5, len(names))
legend = [Patch(color=colors[k], label=names[k]) for k in range(1, len(names))]
extent_xz = (*grid.extent[:2], *grid.extent[4:])
# sphinx_gallery_end_ignore
coarse = (raw.lith_block.astype(int) - 1).reshape(nx, ny, nz)[:, iy, :].T
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, image, title in ((axes[0], coarse, f"lith_block, {nx} x {nz} cells"),
                         (axes[1], section_units, "queried, 400 x 400 points")):
    ax.imshow(image, origin='lower', extent=extent_xz, cmap=cmap, norm=norm,
              interpolation='nearest')
    ax.set(xlabel='x (m)', title=title)
axes[0].set_ylabel('z (m)')
axes[1].legend(handles=legend, loc='upper right', title='unit', frameon=True)
fig.suptitle(f"Section y = {section_y:.1f} m: the solved grid and a query")

# %%
# The section plane in 3D, as the south face of a cut-away box. Queries of 200 x 200
# points make its top (a map at z = 700 m) and its east face (x = 1000 m). No new
# solve. On each face, the fault trace is where ``fault_values`` changes sign.

# %%
def queried_face(x, y, z):
    """A plane of points (one argument is a number), queried."""
    face = pv.StructuredGrid(*np.meshgrid(x, y, z, indexing='ij'))
    face.point_data['unit'] = unit_index(face.points)
    face.point_data['fault'] = evaluator.fault_values(face.points)[0]
    return face


# %%
top, y_north = 700., np.linspace(section_y, grid.extent[3], 200)
faces = [queried_face(xs, section_y, np.linspace(0., top, 280)),      # south
         queried_face(np.linspace(0., 1000., 200), y_north, top),     # top
         queried_face(grid.extent[1], y_north, np.linspace(0., top, 200))]  # east

# %%
plotter = pv.Plotter()
for face in faces:
    plotter.add_mesh(face, scalars='unit', cmap=colors, clim=[-.5, len(names) - .5],
                     lighting=False, show_scalar_bar=False)
    trace = face.contour([0.], scalars='fault')
    if trace.n_points:       # the fault does not reach every face
        plotter.add_mesh(trace, color='k', line_width=4)
# sphinx_gallery_start_ignore
legend_3d = [[names[k], colors[k]] for k in range(1, len(names))]
legend_style = dict(bcolor='w', face='rectangle', size=(.18, .16), loc='lower right')
plotter.add_legend(legend_3d + [['fault trace', 'k']], **legend_style)
plotter.add_title(f"Queried faces of a box, y > {section_y:.0f} m, z < {top:.0f} m",
                  font_size=11)
plotter.show_bounds(bounds=grid.extent, xtitle='x (m)', ytitle='y (m)',
                    ztitle='z (m)', font_size=10, n_xlabels=3, n_ylabels=3,
                    n_zlabels=3, location='outer', fmt='%.0f')
plotter.camera_position = [(2800., -1650., 2515.), (500., 650., 330.), (0., 0., 1.)]
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Classified random points
# ------------------------
# Random points show the same model as a point cloud. Only the points south of the
# section are drawn, so the cut shows the fault offset. ``mesh_of`` reads the fault
# surface mesh of the solve, drawn with them.

# %%
def mesh_of(name):
    """The element's dual-contouring mesh as PyVista triangles."""
    element = elements[names.index(name)]
    triangles = np.hstack([np.full((len(element.edges), 1), 3), element.edges])
    return pv.PolyData(element.vertices, triangles.ravel())


# %%
front = random_points[:, 1] < section_y
plotter = pv.Plotter()
for k in np.unique(random_units):
    cloud = pv.PolyData(random_points[front & (random_units == k)])
    plotter.add_mesh(cloud, color=colors[k], point_size=4,
                     render_points_as_spheres=True, label=names[k])
plotter.add_mesh(mesh_of('fault').clip(normal='y', origin=(0, section_y, 0),
                                       invert=True),
                 color=colors[0], opacity=.5, label='fault surface')
# sphinx_gallery_start_ignore
plotter.add_legend(bcolor='w', face='circle', size=(.18, .16), loc='lower right')
plotter.add_text(f"{front.sum():,} random points south of y = {section_y:.0f} m, "
                 "by unit", position='upper_left', font_size=11)
plotter.show_bounds(bounds=(*grid.extent[:3], section_y, *grid.extent[4:]),
                    xtitle='x (m)', ytitle=f'y, 0 to {section_y:.0f} m', ztitle='z (m)',
                    font_size=10, n_xlabels=3, show_ylabels=False, n_zlabels=3,
                    location='outer', fmt='%.0f')   # no y labels: 0 would sit on x's 1000
plotter.camera_position = [(2450., -1860., 1590.), (450., 250., 420.), (0., 0., 1.)]
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Drillhole samples
# -----------------
# A drillhole is a line of points. Three synthetic holes are sampled every meter and
# classified. Unit changes along a hole give its contacts. A sign change of the fault
# value gives the fault crossing. The holes are chosen for this synthetic example.

# %%
HOLES = {'DH-1': ((150., 500., 1000.), 90., -90., 700.),  # collar, azimuth, dip, length
         'DH-2': ((100., 500., 1000.), 90., -45., 900.),
         'DH-3': ((850., 350., 1000.), 270., -75., 850.)}


def sample_hole(collar, azimuth, dip, length):
    """Depths, points, units and fault side along a hole, every ``sample_step_m``."""
    az, dp = np.radians(azimuth), np.radians(dip)
    direction = np.array([np.sin(az) * np.cos(dp), np.cos(az) * np.cos(dp), np.sin(dp)])
    depth = np.arange(0., length + 1e-9, CHOICES['sample_step_m'])
    xyz = np.asarray(collar) + depth[:, None] * direction
    return depth, xyz, unit_index(xyz), evaluator.fault_values(xyz)[0] > 0


hole_samples = {hole: sample_hole(*spec) for hole, spec in HOLES.items()}

# %%
# The events along each hole: unit changes and fault crossings, with their depth.

# %%
events = []
for hole, (depth, _, units, side) in hole_samples.items():
    for i in np.flatnonzero(np.diff(units)):
        change = f"{names[units[i]]} -> {names[units[i + 1]]}"
        events.append((hole, change, depth[i + 1]))
    for i in np.flatnonzero(np.diff(side)):
        events.append((hole, 'fault crossing', depth[i + 1]))
pd.DataFrame(events, columns=['hole', 'event', 'depth (m)']).round(0)

# %%
# Each hole as a log of units, with the fault crossings dashed.

# %%
fig, axes = plt.subplots(1, 3, sharey=True)
for ax, (hole, (depth, _, units, side)) in zip(axes, hole_samples.items()):
    ax.imshow(units[:, None], aspect='auto', cmap=cmap, norm=norm,
              extent=(0, 1, depth[-1], 0), interpolation='nearest')
    ax.hlines(depth[1:][np.diff(side)], 0, 1, color='k', ls='--', lw=1.5)
    ax.set(title=hole, xticks=[], xlabel=f"{depth[-1]:.0f} m long")
axes[0].set(ylabel='depth along hole (m)', ylim=(max(h[3] for h in HOLES.values()), 0))
fig.legend(handles=legend + [plt.Line2D([], [], color='k', ls='--',
                                        label='fault crossing')],
           loc='outside right center')
fig.suptitle('Drillhole logs classified by the evaluator (white: past the hole end)')

# %%
# The holes in 3D, as tubes colored by unit, seen along the strike of the fault. DH-2
# repeats ``rock2`` below the fault: the fault drops the east block.

# %%
plotter = pv.Plotter()
for hole, (depth, xyz, units, _) in hole_samples.items():
    breaks = np.r_[0, np.flatnonzero(np.diff(units)) + 1, len(units)]
    for a, b in zip(breaks[:-1], breaks[1:]):
        run = pv.lines_from_points(xyz[a:min(b + 1, len(units))]).tube(radius=12.)
        plotter.add_mesh(run, color=colors[units[a]])
    # sphinx_gallery_start_ignore
    shifts = {'DH-2': (60., 0., -50.), 'DH-3': (-60., 0., -50.)}
    shift = shifts.get(hole, (0., 0., -50.))
    plotter.add_point_labels([xyz[-1] + shift], [hole], font_size=12,
                             shape_opacity=.6, always_visible=True)
    # sphinx_gallery_end_ignore
plotter.add_mesh(mesh_of('fault'), color=colors[0], opacity=.35)
# sphinx_gallery_start_ignore
plotter.add_legend(legend_3d + [['fault surface', colors[0]]], **legend_style)
plotter.add_title('Classified drillholes, looking north (tube radius 12 m)',
                  font_size=11)
plotter.show_bounds(bounds=grid.extent, xtitle='x (m)', ztitle='z (m)', font_size=10,
                    n_xlabels=3, n_zlabels=3, location='outer', fmt='%.0f',
                    show_yaxis=False)
plotter.enable_parallel_projection()
plotter.camera_position = [(560., -3000., 470.), (560., 500., 470.), (0., 0., 1.)]
plotter.camera.parallel_scale = 740.
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Raw fields and stack isovalues
# ------------------------------
# Calling the evaluator returns the raw scalar field of every stack, shape
# (stacks, points). ``stacks=[1]`` selects one row. A surface is where a stack's field
# equals one of its ``stack_isovalues``; classification compares the field with them.

# %%
strat = evaluator(section_points, stacks=[1])[0].reshape(X.shape)
fig, ax = plt.subplots()
image = ax.imshow(strat, origin='lower', extent=extent_xz, cmap='viridis')
lines = ax.contour(X, Z, strat, levels=np.sort(evaluator.stack_isovalues[1]),
                   colors='w', linestyles='solid')
ax.clabel(lines, fmt='%.3f',
          manual=[(200, 800), (200, 600), (800, 400), (800, 200)])
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f"Raw field of stack 1 ({groups[1].name}), y = {section_y:.1f} m")
fig.colorbar(image, ax=ax, label='scalar field value (-)')
# sphinx_gallery_start_ignore
ax.text(.02, .96, "white: the isovalues (the two horizons); the jump is the fault",
        transform=ax.transAxes, color='w', va='top', fontsize=8)
# sphinx_gallery_end_ignore

# %%
# Fault values and fault sides
# ----------------------------
# ``fault_values`` is each fault's field minus its surface level, with opposite signs
# on the two sides. ``fault_sides`` (faults x points, entries -1 or +1) fixes the side
# for the stacks the fault offsets. A block's horizons then continue across the fault.

# %%
fault_value = evaluator.fault_values(section_points)[0].reshape(X.shape)
pd.Series({'minimum': fault_value.min(),
           'maximum': fault_value.max(),
           'median west of x = 200 m (so -1 is the west side)':
               np.median(fault_value[:, xs < 200])},
          name='fault value on the section').round(3).to_frame()

# %%
# The same section with the side taken from the point (production), and with every
# point forced onto the west (-1) or the east (+1) side. Every other point is queried,
# so 200 x 200.

# %%
half = section_points.reshape(*X.shape, 3)[::2, ::2].reshape(-1, 3)
panels = {'production (side from the point)': section_units}
for side, label in ((-1, 'west'), (1, 'east')):
    sides = np.full((1, len(half)), side)                  # shape (faults, points)
    panels[f"every point on the {side:+d} ({label}) side"] = (
        unit_index(half, sides).reshape(X[::2, ::2].shape))

# %%

# sphinx_gallery_start_ignore
three_panels = dict(figsize=(11, 4))        # wide enough for the panel titles
# sphinx_gallery_end_ignore
fig, axes = plt.subplots(1, 3, sharey=True, **three_panels)
for ax, (title, image) in zip(axes, panels.items()):
    ax.imshow(image, origin='lower', extent=extent_xz, cmap=cmap, norm=norm,
              interpolation='nearest')
    ax.contour(X, Z, fault_value, levels=[0.], colors='k', linestyles='--',
               linewidths=1.5)
    ax.set(xlabel='x (m)', title=title)
axes[0].set_ylabel('z (m)')
fig.legend(handles=legend + [plt.Line2D([], [], color='k', ls='--',
                                        label='fault value = 0')],
           loc='outside right center')
fig.suptitle(f"Units at y = {section_y:.1f} m with the fault side free or fixed")

# %%
# One-shot queries and a new solve
# --------------------------------
# ``gp.evaluate_fields(model, points)`` prepares an evaluator and calls it once; for
# repeated queries keep the evaluator. Without either, new points mean a custom grid
# and a new ``compute_model`` (here on a copy, on the random points only). The rates
# below are points per second. Per point, the evaluator is not faster than a solve on
# its own grid. Its gain is that new points need no grid change and no new solve.

# %%
start = time.perf_counter()
one_shot = gp.evaluate_fields(model, random_points)
t_one_shot = time.perf_counter() - start
difference = np.abs(one_shot - evaluator(random_points)).max()
print(f"evaluate_fields: shape {one_shot.shape}, {t_one_shot:.2f} s; "
      f"max difference to the evaluator {difference:.1e}")

# %%
solved = copy.deepcopy(model)
gp.set_custom_grid(solved.grid, random_points, reset=True)
start = time.perf_counter()
gp.compute_model(solved)
t_resolve = time.perf_counter() - start
custom_ids = solved.solutions.raw_arrays.custom.astype(int)
agree = (custom_ids == random_units + 1).sum()
print(f"new solve: {t_resolve:.2f} s; unit agrees at {agree:,} "
      f"of {len(random_points):,} points")

# %%
runs = (('evaluator, random points', len(random_points), t_query),
        ('evaluator, grid centers', len(centers), t_centers),
        ('compute_model, own grid', len(centers), t_compute),
        ('compute_model, custom grid', len(random_points), t_resolve))
pd.DataFrame([(label, n, t, n / t) for label, n, t in runs],
             columns=['run', 'points', 'time (s)', 'points per second']).round(2)

# %%
timings = {'prepare evaluator\n(once)': t_prepare,
           'classify with\nthe evaluator': t_query,
           'gp.evaluate_fields\n(one shot)': t_one_shot,
           'compute_model on\na custom grid': t_resolve}
fig, ax = plt.subplots()
bars = ax.bar(list(timings), list(timings.values()),
              color=['#9ecae1', '#3182bd', '#6baed6', '#e6550d'])
ax.bar_label(bars, fmt='%.2f s')
ax.set(ylabel='wall time (s)',
       title=f"Wall time for {len(random_points):,} new points, measured on this run")

# %%
# Diagnostics
# -----------
# ``diagnostics`` records how the evaluator was built: backend, origin of the weights,
# how fault drift is rebuilt and its error. Keep it with any result made from queries.

# %%
pd.Series(evaluator.diagnostics, name='value').astype(str).to_frame()

# %%
# Limits
# ------
# The evaluator is a snapshot of the last solve. An edit to the model is not seen
# until the model is recomputed. Some inputs cannot be queried; the table below shows
# what happens in each case. The backend must stay the one used to compute (documented
# in :doc:`/meshing_and_field_queries`, not run here). Other tools that refuse micro
# points are listed in :ref:`sphx_glr_tutorials_b_fundamentals_g07_micro_anisotropy.py`.

# %%
edited = copy.deepcopy(model)
rock2_z = edited.structural_frame.get_element_by_name('rock2').surface_points.data['Z']
gp.modify_surface_points(edited, elements_names=['rock2'], Z=rock2_z + 100.)
after_edit = gp.prepare_field_evaluator(edited)(random_points[:1000])
change = np.abs(after_edit - evaluator(random_points[:1000])).max()
print(f"edited, not recomputed: max change {change:.1e}")

# %%
# A model with one micro contact on ``rock2``, to show that micro points are refused.

# %%
micro, support = copy.deepcopy(model), np.eye(4)
support[:3, :3], support[:3, 3] = np.diag([150., 150., 50.]), (300., 500., 600.)
micro.structural_frame.get_element_by_name('rock2').micro_points = (
    gp.data.MicroPointsTable.from_transforms(
        support[None], names='rock2',
        name_id_map=micro.structural_frame.element_name_id_map))
micro.interpolation_options.micro_options.enabled = True
micro.interpolation_options.evaluation_options.mesh_extraction = False
micro.interpolation_options.evaluation_options.number_octree_levels = 1

# %%
cases = {'not computed yet': lambda: gp.prepare_field_evaluator(
             gp.generate_example_model(ExampleModel.ONE_FAULT, compute_model=False)),
         'points of shape (M, 2)': lambda: evaluator(random_points[:, :2]),
         'a NaN coordinate': lambda: evaluator(np.array([[np.nan, 0., 0.]])),
         'micro points enabled': lambda: (gp.compute_model(micro),
                                          gp.prepare_field_evaluator(micro))}
outcomes = {}
for label, call in cases.items():
    try:
        call()
        outcomes[label] = 'ran'
    except (ValueError, RuntimeError, NotImplementedError) as error:
        outcomes[label] = f"{type(error).__name__}: {str(error)[:80]}"
pd.Series(outcomes, name='outcome').to_frame()

# %%
# Choices made here
# -----------------
# * The model is GemPy's ``ONE_FAULT`` example on its 64 x 64 x 64 grid.
# * Units come from ``classify_units`` and the element order of the structural frame.
# * The section has 400 x 400 points. Drillholes (sampled every 1 m) and random points
#   are chosen for this synthetic example.

# %%
# With real data
# --------------
# * Query the logged sample midpoints to compare logged and modeled units hole by hole.
# * Keep ``diagnostics`` with every result. After an edit, recompute, then prepare
#   again.
# * A point on a surface can fall either side. Treat a mismatch there as a contact.
# * Dependent faults and external fields are not supported yet; see
#   :doc:`/meshing_and_field_queries`.

# %%
# Exercises
# ---------
# * Add a hole that ends exactly on the fault. What does ``fault_values`` return there?
# * Fix only half of the section to each fault side. Where do the horizons meet?
# * Time ``classify_units`` on 10 000, 100 000 and 1 000 000 points. Is the rate
#   constant?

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

rows = {}
for package in ("gempy", "gempy_engine", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, "__file__", None)
    imported = getattr(module, "__version__", "?") if module else "not imported"
    folder = str(Path(source).parent) if source else "no file"
    rows[package] = (installed, imported, folder)
pd.DataFrame(rows, index=["installed metadata", "imported", "folder"]).T

# sphinx_gallery_thumbnail_number = 3
