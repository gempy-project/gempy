"""
Finite Faults
=============

A GemPy fault normally cuts the whole model, with the same offset everywhere. Real faults
end: their throw dies out toward a tip line. This page builds one synthetic normal fault
twice, as an infinite and as a finite fault (``gp.data.FiniteFault``). It shows how the
offset fades, the taper options, the slip multiplier and the limits of the method.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 25 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy pyvista matplotlib pandas

   **Beyond core GemPy:** ``pyvista`` (3D views and mesh sections), ``matplotlib``
   (figures), ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` builds a model with groups and
   fault relations. :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py` explains the
   surface meshes used here to measure the throw.
"""

# %%
# A normal fault that dies out along strike
# -----------------------------------------
# The fault strikes north (+y), dips 80 degrees east and drops its east side. Two flat
# horizons, ``upper`` and ``lower``, are cut by it. The data are synthetic: the throw is
# largest at the fault center and zero beyond the tips.

# %%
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
from gempy_engine.modules.faults.finite_faults import get_local_frame
from matplotlib.collections import LineCollection

# sphinx_gallery_start_ignore
BAR = dict(vertical=True, height=.45, position_x=.86, position_y=.3,
           title_font_size=14, label_font_size=12)


def panels(ncols, size, **kwargs):
    """One row of ``ncols`` axes on a figure of ``size`` inches."""
    return plt.subplots(1, ncols, figsize=size, layout='constrained', **kwargs)
# sphinx_gallery_end_ignore

# %%
# The choices of this page, in one place:

# %%
CHOICES = dict(                      # all chosen for this synthetic example
    dip_deg=80., fault_x_at_center_m=500., center=(500., 500., 300.),
    max_throw_m=150., horizon_z_m={'upper': 420., 'lower': 260.},
    strike_radius_m=350., dip_radius_m=400., taper=gp.data.TaperType.CUBIC,
    data_y_m=(50., 200., 350., 500., 650., 800., 950.),
    data_offset_from_fault_m=60.)
pd.Series(CHOICES, name='value').astype(str).to_frame()

# %%
# The fault plane is fixed by its dip and center. Three small helpers use it: the x of the
# plane at any elevation, the projection of points onto the plane along its normal, as
# the engine does, and a ``FiniteFault`` built from the radii and taper of ``CHOICES``.

# %%
DIP = np.radians(CHOICES['dip_deg'])
POLE = np.array([np.sin(DIP), 0., np.cos(DIP)])     # fault normal, pointing up and east
CENTER = np.array(CHOICES['center'])


def fault_x(z):
    """x of the fault plane at elevation z (m)."""
    return CHOICES['fault_x_at_center_m'] + (CENTER[2] - z) / np.tan(DIP)


def onto_fault(pts):
    """Project points onto the fault plane along its normal, as the engine does."""
    return pts - ((pts - CENTER) @ POLE)[:, None] * POLE

# %%
# The third helper builds the true fault of the data. Its ``options`` override the
# radii or taper for the comparisons further down.

# %%
def finite_fault(**options):
    """A FiniteFault at CENTER with the radii and taper of CHOICES, or ``options``."""
    settings = dict(center=tuple(CENTER), strike_radius=CHOICES['strike_radius_m'],
                    dip_radius=CHOICES['dip_radius_m'], taper=CHOICES['taper'])
    return gp.data.FiniteFault(**(settings | options))


TRUE_FAULT = finite_fault()

# %%
# Each horizon gets points 60 m west and 60 m east of the fault, plus a far point on
# each side, at seven positions along strike. East-side points drop by the maximum
# throw times the slip multiplier of the true fault, so data and model agree.

# %%
DATA = {}
gap = CHOICES['data_offset_from_fault_m']
for name, z0 in CHOICES['horizon_z_m'].items():
    x = np.repeat([100., fault_x(z0) - gap, fault_x(z0) + gap, 900.],
                  len(CHOICES['data_y_m']))
    y = np.tile(CHOICES['data_y_m'], 4)
    on_plane = onto_fault(np.column_stack([x, y, np.full_like(x, z0)]))
    slip = TRUE_FAULT.calculate_slip(on_plane, POLE)
    multiplier = np.where(x > fault_x(z0), slip, 0.)
    z = z0 - CHOICES['max_throw_m'] * multiplier
    DATA[name] = np.column_stack([x, y, z, multiplier])

# %%
# The model has two groups: the fault series on top and the two horizons below, with
# one orientation per horizon and one for the fault.

# %%
model = gp.create_geomodel(
    project_name='finite_fault',
    extent=[0, 1000, 0, 1000, 0, 600],
    resolution=[50, 50, 30],
    refinement=4,
    structural_frame=gp.data.StructuralFrame.initialize_default_structure(),
)

# %%
horizons = []
for name, z0 in CHOICES['horizon_z_m'].items():
    x, y, z, _ = DATA[name].T
    horizons.append(gp.data.StructuralElement(
        name=name, color=next(model.structural_frame.color_generator),
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=x, y=y, z=z, names=name),
        orientations=gp.data.OrientationsTable.from_arrays(
            x=np.array([100.]), y=np.array([500.]), z=np.array([z0]),
            G_x=np.zeros(1), G_y=np.zeros(1), G_z=np.ones(1), names=name)))

# %%
# The fault: six points on its plane, at y = 200 and 800 m, and one orientation at the
# center, its pole.

# %%
fz = np.array([500., 300., 100., 500., 300., 100.])
fault = gp.data.StructuralElement(
    name='fault', color='#333333',
    surface_points=gp.data.SurfacePointsTable.from_arrays(
        x=fault_x(fz), y=np.repeat([200., 800.], 3), z=fz, names='fault'),
    orientations=gp.data.OrientationsTable.from_arrays(
        x=CENTER[[0]], y=CENTER[[1]], z=CENTER[[2]],
        G_x=POLE[[0]], G_y=POLE[[1]], G_z=POLE[[2]], names='fault'))

# %%
# The horizons fill the default group, the fault group goes on top, and the fault
# offsets the horizons.

# %%
model.structural_frame.structural_groups[0].elements[:] = horizons
model.structural_frame.insert_group(0, gp.data.StructuralGroup(
    name='fault_series', elements=[fault],
    structural_relation=gp.data.StackRelationType.FAULT))
model.structural_frame.fault_relations = np.array([[False, True], [False, False]])
# isotropic scaling; anisotropic raises an error
model.update_transform(gp.data.GlobalAnisotropy.NONE)
CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False)
COLORS = {h.name: h.color for h in horizons}

# %%
# The data in map view. Color is the drop of each east-side point; the throw is largest
# near y = 500 m and zero at both ends. ``upper`` lies further from the center along dip,
# so its drop is smaller. The drop is taken where each point projects onto the fault along
# its normal. For a dipping fault that spot moves with distance from the fault, so the far
# east points of ``upper`` drop more than the near ones. The slip multiplier section shows
# why.

# %%
fig, axes = panels(2, (10, 4.6), sharey=True)
for ax, (name, d) in zip(axes, DATA.items()):
    drop = CHOICES['max_throw_m'] * d[:, 3]
    sc = ax.scatter(d[:, 0], d[:, 1], c=drop, cmap='viridis', vmin=0,
                    vmax=CHOICES['max_throw_m'], s=40, edgecolors='k')
    z0 = CHOICES['horizon_z_m'][name]
    ax.plot([fault_x(z0)] * 2, [0, 1000], 'k-', lw=2)
    ax.set(xlim=(0, 1000), ylim=(0, 1000), xlabel='x (m)', aspect='equal',
           title=f'{name} horizon (z = {z0:g} m): data,\nfault trace as black line')
axes[0].set_ylabel('y, along strike (m)')
fig.colorbar(sc, ax=axes, label='drop of the east side (m)')
fig.suptitle('Synthetic data: the east side drops most at the fault center (y = 500 m)')

# %%
# Infinite and finite fault, same data
# ------------------------------------
# A ``FiniteFault`` gives the fault a center, two radii and a taper. ``set_finite_fault``
# attaches it to the fault group. ``disable_finite_fault`` and ``enable_finite_fault``
# switch between the infinite and finite versions without rebuilding the model.

# %%
fault_group = model.structural_frame.get_group_by_name('fault_series')
fault_group.set_finite_fault(TRUE_FAULT)
print(TRUE_FAULT)

# %%
# Two helpers read the result of a computation: ``surfaces`` returns the octree mesh of
# each surface, and ``grid_horizons`` contours the horizons from the regular-grid field.

# %%
def surfaces():
    """One PolyData per surface of the last computation (m)."""
    return {e.name: pv.PolyData(e.vertices, np.insert(e.edges, 0, 3, axis=1).ravel())
            for e in model.structural_frame.structural_elements
            if e.vertices is not None}


GRID = pv.ImageData(dimensions=(50, 50, 30), spacing=(20., 20., 20.),
                    origin=(10., 10., 10.))   # cell centers

# %%
def grid_horizons():
    """Horizons from the regular-grid field, minus 20 m each side of the fault."""
    grid = GRID.copy()
    field = model.solutions.raw_arrays.scalar_field_matrix[1]
    grid['field'] = field.reshape(50, 50, 30).ravel(order='F')
    levels = model.solutions.raw_arrays.scalar_field_at_surface_points[1]
    isos = [grid.contour([level], scalars='field') for level in levels]   # upper, lower
    west, east = CENTER - 20. * POLE, CENTER + 20. * POLE      # strip around the fault
    return {name: iso.clip(normal=POLE, origin=west)
            + iso.clip(normal=-POLE, origin=east)
            for name, iso in zip(COLORS, isos)}

# %%
# ``compute`` runs the model, records how long it took and returns the meshes.

# %%
TIMINGS = []


def compute(label):
    """Compute the model, record the time, return the surface meshes (m)."""
    start = time.perf_counter()
    gp.compute_model(model, CONFIG)
    TIMINGS.append({'run': label, 'fault type': fault_group.fault_type.value,
                    'time (s)': time.perf_counter() - start})
    return surfaces()

# %%
# Each version is computed in turn, and the timings are collected in a table.

# %%
MESH, GRID_HORIZONS = {}, {}
for case, switch in (('infinite', fault_group.disable_finite_fault),
                     ('finite', fault_group.enable_finite_fault)):
    switch()
    MESH[case], GRID_HORIZONS[case] = compute(f'{case} fault'), grid_horizons()
MULTIPLIER = model.solutions.raw_arrays.finite_fault_scalar_field_matrix[0]
MULTIPLIER = MULTIPLIER.reshape(50, 50, 30)
pd.DataFrame(TIMINGS).round(1)

# %%
# Sections across the fault at three positions along strike. Solid lines are the finite
# fault, dashed lines the infinite one. At y = 500 m both pass close to the data; the next
# section gives the numbers. Near the tip the infinite fault still offsets the horizons
# and bends them back to the data.

# %%
def trace(ax, mesh, y, **style):
    """Draw the section of a mesh at y as line segments in x-z (m)."""
    cut = mesh.slice(normal='y', origin=(0., y, 0.))
    segments = cut.points[cut.lines.reshape(-1, 3)[:, 1:]][:, :, [0, 2]]
    ax.add_collection(LineCollection(segments, **style))

# %%
# Each section draws both versions of the model and the data at that y.

# %%
fig, axes = panels(3, (13, 4.2), sharey=True)
for ax, y in zip(axes, (500., 800., 950.)):
    for case, ls in (('infinite', '--'), ('finite', '-')):
        for name, mesh in MESH[case].items():
            trace(ax, mesh, y, colors=COLORS.get(name, 'k'), linestyles=ls, lw=2)
    for name, d in DATA.items():
        here = d[d[:, 1] == y]
        ax.scatter(here[:, 0], here[:, 2], color=COLORS[name], edgecolors='k',
                   zorder=3, s=40)
    ax.set(xlim=(0, 1000), ylim=(0, 600), xlabel='x (m)', title=f'section y = {y:g} m')
axes[0].set_ylabel('z (m)')
# sphinx_gallery_start_ignore
handles = [plt.Line2D([], [], color='k', ls=ls, label=f'{case} fault')
           for case, ls in (('infinite', '--'), ('finite', '-'))]
handles += [plt.Line2D([], [], color=c, marker='o', ls='', mec='k', label=f'{n} data')
            for n, c in COLORS.items()]
axes[-1].legend(handles=handles, loc='lower left', fontsize=8)
# sphinx_gallery_end_ignore
fig.suptitle('East-west sections: near the tip the infinite fault leaves ripples, '
             'the finite one flat horizons')

# %%
# The throw along strike
# ----------------------
# The throw is the drop of a horizon across the fault. Here it is measured on the meshes,
# 70 m either side of the fault. The gray line is the throw the data were built with.

# %%
Y = np.linspace(20., 980., 97)


def horizon_z(mesh, x):
    """Elevation of a horizon mesh along the line x = const, sampled at Y (m)."""
    cut = mesh.slice(normal='x', origin=(x, 0., 0.)).points[:, 1:]
    return np.interp(Y, *cut[np.argsort(cut[:, 0])].T)


def throw(meshes, name):
    """Throw of a horizon along strike, west (x = 430 m) minus east (x = 570 m) (m)."""
    return horizon_z(meshes[name], 430.) - horizon_z(meshes[name], 570.)

# %%
# ``target`` gives the throw built into the data, and ``throw_row`` collects one row of
# the throw table below the figure.

# %%
def target(name):
    """Throw built into the data along strike, at x = 570 m (m)."""
    z = np.full_like(Y, CHOICES['horizon_z_m'][name])
    east = np.column_stack([np.full_like(Y, 570.), Y, z])
    return CHOICES['max_throw_m'] * TRUE_FAULT.calculate_slip(onto_fault(east), POLE)


def throw_row(name, case, t):
    """One row of the throw table: throws at y = 500 and 950 m, and the smallest."""
    return {'horizon': name, 'throw from': case,
            'at y = 500 m (m)': np.interp(500, Y, t),
            'at y = 950 m (m)': np.interp(950, Y, t),
            'smallest (m)': t.min(), 'at y (m)': Y[t.argmin()]}

# %%
# The throw of each horizon, for both faults, against the throw built into the data.

# %%
fig, axes = panels(2, (11, 4), sharey=True)
rows = []
for ax, name in zip(axes, COLORS):
    ax.plot(Y, target(name), color='0.6', lw=5, label='throw built into the data')
    rows.append(throw_row(name, 'built in', target(name)))
    for case, ls in (('infinite', '--'), ('finite', '-')):
        t = throw(MESH[case], name)
        ax.plot(Y, t, 'k', ls=ls, label=f'{case} fault')
        rows.append(throw_row(name, f'{case} fault', t))
    ax.axhline(0, color='k', lw=.5)
    ax.set(xlabel='y, along strike (m)', title=f'{name} horizon', xlim=(0, 1000))
axes[0].set_ylabel('throw, west minus east (m)')
axes[0].legend()
fig.suptitle('Throw along strike: the infinite fault reverses its throw near the tips')

# %%
# The same throws as numbers:

# %%
pd.DataFrame(rows).round(1)

# %%
# At y = 500 m both faults are within about 8 m of the built-in throw. The infinite fault
# adds the same jump along its whole length. Away from the center the data say there is no
# jump, so the interpolation cancels it with a bend. That leaves a reversed throw of
# 12 m (upper) and 15 m (lower) near the tips (y = 100 or 900 m). The finite fault's
# reversed throw stays under 2 m.
#
# The same comparison in 3D, horizons colored by elevation. The infinite fault leaves
# ripples along its whole length; the finite one leaves flat horizons beyond the tips.
# The horizons are contoured from the 20 m regular grid: the octree meshes of this model
# have small holes (:ref:`sphx_glr_tutorials_d_meshing_c03_watertight_and_joint_meshes.py`
# shows such holes). The grid field jumps across the fault, so a 20 m strip each side is
# cut out.

# %%

# sphinx_gallery_start_ignore
BOX = (0., 1000., 0., 1000., 0., 600.)
CAMERA = [(2520., -1180., 1500.), (620., 620., 250.), (0., 0., 1.)]  # clear of the bar


def dress_box(plotter, case):
    """Labels, title, axes and camera of one panel of the horizons scene."""
    plotter.add_mesh(pv.Box(BOX).outline(), color='k')
    plotter.add_point_labels([[500., 1000., 600.], [500., 0., 600.]], ['north', 'south'],
                             font_size=12, shape_opacity=.6, show_points=False)
    plotter.add_text(f'{case} fault: upper and lower horizons\nbox: 1000 x 1000 x 600 m',
                     font_size=11)
    plotter.show_bounds(bounds=BOX, xtitle='x (m)', ytitle='y, 0 to 1000 m',
                        ztitle='z (m)', font_size=12, location='outer', fmt='%.0f',
                        n_xlabels=3, show_ylabels=False, n_zlabels=3, color='k')
    plotter.camera_position = CAMERA
    plotter.camera.zoom(.85)
# sphinx_gallery_end_ignore
plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 640), border=False)
for col, case in enumerate(('infinite', 'finite')):
    plotter.subplot(0, col)
    for name in COLORS:
        surface = GRID_HORIZONS[case][name].copy()
        surface['elevation'] = surface.points[:, 2]
        plotter.add_mesh(surface, scalars='elevation', cmap='viridis', clim=(100, 450),
                         lighting=False, show_scalar_bar=col == 1,
                         scalar_bar_args=dict(title='elevation (m)', fmt='%.0f',
                                              n_labels=8, **BAR))
    plotter.add_mesh(MESH[case]['fault'], color='w', opacity=.25)
    dress_box(plotter, case)
# sphinx_gallery_start_ignore
plotter.scalar_bars['elevation (m)'].SetVerticalTitleSeparation(6)  # clear of top label
# sphinx_gallery_end_ignore
plotter.show()

# %%
# The slip multiplier
# -------------------
# The finite fault does not move points. It multiplies the fault's drift term, the jump
# the fault adds to the horizon field, by a number from 0 to 1. GemPy stores it on
# the regular grid in ``solutions.raw_arrays.finite_fault_scalar_field_matrix``.
#
# Each point is projected onto the fault along the normal. Its distance from the center is
# measured in the fault plane, in units of the radii: ``d = sqrt((s/strike_radius)^2 +
# (t/dip_radius)^2)``. The taper turns ``d`` into the multiplier, 0 from ``d = 1`` on.

# %%
xg, yg = np.linspace(10, 990, 50), np.linspace(10, 990, 50)    # cell centers
zg = np.linspace(10, 590, 30)
grid_points = model.grid.regular_grid.values
by_hand = TRUE_FAULT.calculate_slip(onto_fault(grid_points), POLE)
difference = np.abs(by_hand - MULTIPLIER.ravel()).max()
print(f'engine versus calculate_slip by hand: max difference {difference:.1e}')

# %%
fig, axes = panels(2, (12, 4.6))
iz = np.argmin(np.abs(zg - CENTER[2]))
im = axes[0].pcolormesh(xg, yg, MULTIPLIER[:, :, iz].T, cmap='magma', vmin=0, vmax=1)
axes[0].set(xlabel='x (m)', ylabel='y (m)', title=f'map at z = {zg[iz]:g} m',
            aspect='equal')
iy = np.argmin(np.abs(yg - CENTER[1]))
axes[1].pcolormesh(xg, zg, MULTIPLIER[:, iy, :].T, cmap='magma', vmin=0, vmax=1)
axes[1].plot(fault_x(np.array([0., 600.])), [0, 600], 'c-', lw=2, label='fault plane')
axes[1].set(xlabel='x (m)', ylabel='z (m)', title=f'section at y = {yg[iy]:g} m',
            aspect='equal')
axes[1].legend(loc='lower left')
fig.colorbar(im, ax=axes, label='slip multiplier (dimensionless)')
fig.suptitle('Slip multiplier on the regular grid: constant along the fault normal, '
             'far from the fault too')

# %%
# On the fault surface the multiplier draws the slip distribution. The cyan line is the
# tip line, ``d = 1``. The view has no perspective, so y reads true. The tip line reaches
# y = 150 and 850 m: the center plus and minus the 350 m strike radius. The 400 m dip
# radius reaches past the model top and bottom, so only the parts inside the model are
# drawn. The fault mesh itself is not trimmed: it crosses the model. The section above
# shows the multiplier as an elliptic cylinder normal to the fault, reaching the model
# edges.

# %%
u, v, _ = get_local_frame(POLE, 0.)
angle = np.linspace(0, 2 * np.pi, 121)
along_strike = np.outer(CHOICES['strike_radius_m'] * np.cos(angle), u)
along_dip = np.outer(CHOICES['dip_radius_m'] * np.sin(angle), v)
tip = CENTER + along_strike + along_dip                       # the d = 1 ellipse

# %%
# The fault mesh gets the multiplier of each vertex. The table gives the extents of
# the mesh and of the tip line.

# %%
fault_mesh = MESH['finite']['fault'].copy()
fault_mesh['slip multiplier'] = TRUE_FAULT.calculate_slip(fault_mesh.points, POLE)
pd.Series({
    'fault mesh spans y from (m)': fault_mesh.bounds[2],
    'fault mesh spans y to (m)': fault_mesh.bounds[3],
    'vertices with multiplier > 0 (fraction)':
        np.mean(fault_mesh['slip multiplier'] > 0),
    'tip line spans y from (m)': tip[:, 1].min(),
    'tip line spans y to (m)': tip[:, 1].max(),
    'tip line spans z from (m)': tip[:, 2].min(),
    'tip line spans z to (m)': tip[:, 2].max(),
}, name='value').round(2).to_frame()

# %%
# The model spans z = 0 to 600 m, so the tip line leaves the model at the top and at the
# bottom. The fault, its tip line and the hanging-wall horizons east of the fault:

# %%
plotter = pv.Plotter()
plotter.add_mesh(fault_mesh, scalars='slip multiplier', cmap='magma', clim=(0, 1),
                 lighting=False, scalar_bar_args=dict(
                     title='slip multiplier', n_labels=3, fmt='%.1f', **BAR))
plotter.add_mesh(pv.lines_from_points(tip + 5. * POLE).clip_box(BOX, invert=False),
                 color='cyan', line_width=4)
for name in COLORS:
    hanging_wall = GRID_HORIZONS['finite'][name].clip(
        'x', origin=(fault_x(CHOICES['horizon_z_m'][name]) + 40, 0, 0), invert=False)
    plotter.add_mesh(hanging_wall, color=COLORS[name], opacity=.35)
# sphinx_gallery_start_ignore
plotter.add_point_labels([[520., 940., 560.], [520., 60., 560.]],
                         ['north end', 'south end'], font_size=12, show_points=False)
plotter.add_text('View from the east. Fault colored by slip multiplier (dimensionless),\n'
                 'tip line in cyan (it leaves the model top, z = 600 m, and bottom, '
                 'z = 0 m),\nhanging-wall horizons east of the fault', font_size=11)
plotter.show_bounds(bounds=(fault_x(0.), fault_x(0.) + 1., 0., 1000., 0., 600.),
                    ytitle='y (m)', ztitle='z (m)', font_size=12, location='outer',
                    fmt='%.0f', show_xaxis=False, show_xlabels=False, n_ylabels=5,
                    n_zlabels=5, color='k')                    # axes at the foot of the fault
plotter.camera_position = [(2400., 540., 300.), (500., 540., 300.), (0., 0., 1.)]
plotter.enable_parallel_projection()                           # level: y and z read true
plotter.camera.parallel_scale = 450.
plotter.scalar_bars['slip multiplier'].SetVerticalTitleSeparation(6)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Taper options
# -------------
# ``TaperType`` chooses the profile from center to tip: ``CUBIC`` (``1 - 3d^2 + 2d^3``),
# ``QUADRATIC`` (``(1 - d^2)^2``) and ``SPLINE``. A spline uses default control points or
# your own ``spline_control_points``, pairs of (``d``, multiplier) from (0, ...) to (1, ...).

# %%
CUSTOM = ((0., 1.), (0.3, 0.97), (0.6, 0.75), (0.85, 0.2), (1., 0.))
TAPERS = {
    'cubic': dict(taper=gp.data.TaperType.CUBIC),
    'quadratic': dict(taper=gp.data.TaperType.QUADRATIC),
    'spline, default points': dict(taper=gp.data.TaperType.SPLINE),
    'spline, custom points': dict(taper=gp.data.TaperType.SPLINE,
                                  spline_control_points=CUSTOM),
}

# %%
# Each profile along strike, from the center to beyond the tip:

# %%
d = np.linspace(0, 1.2, 241)
line = CENTER + np.outer(d * CHOICES['strike_radius_m'], u)   # points along strike
fig, ax = plt.subplots(layout='constrained')
for label, options in TAPERS.items():
    curve = finite_fault(**options).calculate_slip(line, POLE)
    span = f'range {curve.min():.2f} to {curve.max():.2f}'
    ax.plot(d, curve, lw=2, label=f'{label} ({span})')
ax.scatter(*np.array(CUSTOM).T, color='k', zorder=3, label='custom control points')
ax.set(xlabel='normalized distance d from the center (dimensionless)',
       ylabel='slip multiplier (dimensionless)',
       title='The four taper profiles; all are 0 from d = 1 on')
ax.legend()

# %%
# The spline is not clipped: the default points dip slightly below 0 and above 1. Check
# the range of your own points; the custom set here stays within 0 to 1.
#
# Next, each taper is fitted to the same data, built with the cubic taper. The data are
# dense along strike, so they pin the throw and the tapers differ by a few meters only.
# The taper matters where data are sparse, between and beyond the data.

# %%
for label in ('quadratic', 'spline, custom points'):
    fault_group.set_finite_fault(finite_fault(**TAPERS[label]))
    MESH[label] = compute(f'finite fault, {label}')

# %%
fig, ax = plt.subplots(layout='constrained')
ax.plot(Y, target('lower'), color='0.6', lw=5,
        label='throw built into the data (cubic)')
cubic = throw(MESH['finite'], 'lower')
differences = []
for case, style in (('finite', 'k-'), ('quadratic', 'C0-'),
                    ('spline, custom points', 'C3-')):
    t = throw(MESH[case], 'lower')
    name = case if case != 'finite' else 'cubic'
    ax.plot(Y, t, style, label=name)
    differences.append({'taper': name,
                        'largest difference from cubic (m)': np.abs(t - cubic).max()})
ax.set(xlabel='y, along strike (m)', ylabel='throw, west minus east (m)',
       title='lower horizon: throw along strike for three tapers, same data')
ax.legend()
# sphinx_gallery_start_ignore
ax.set_xlim(0, 1000)
# sphinx_gallery_end_ignore

# %%
pd.DataFrame(differences).round(1)

# %%
# Radii, asymmetry and rotation
# -----------------------------
# Each radius can be a pair ``(positive side, negative side)``. ``rotation_deg`` turns the
# ellipse in the fault plane. The axes come from the fault normal at the point nearest the
# center: here positive strike points south and positive dip points down-dip. The panels
# use a 450 m by 200 m ellipse so the changes are easy to see.

# %%
print('strike axis u =', u.round(3), '| dip axis v =', v.round(3))

# %%
PLANE = pv.Plane(center=CENTER, direction=POLE, i_size=1400, j_size=1400,
                 i_resolution=200, j_resolution=200)
PLANE = PLANE.clip_box(BOX, invert=False)                      # fine fault plane
SHAPES = {
    '450 m by 200 m': {},
    'rotation_deg = 30': dict(rotation_deg=30.),
    'strike_radius = (450, 200)': dict(strike_radius=(450., 200.)),
    'dip_radius = (200, 100)': dict(dip_radius=(200., 100.)),
}

# %%
# Each panel colors the fault plane by the multiplier of one shape, seen along the
# fault normal from the east.

# %%

# sphinx_gallery_start_ignore
LABELS = {'north': (fault_x(300.), 950., 300.), 'south': (fault_x(300.), 50., 300.),
          'up-dip': (fault_x(560.), 500., 560.), 'down-dip': (fault_x(40.), 500., 40.)}


def dress_shape(plotter, label):
    """Direction labels, title and camera of one panel of the radii scene."""
    plotter.add_point_labels(np.array(list(LABELS.values())), list(LABELS),
                             font_size=12, shape_opacity=.6, show_points=False,
                             always_visible=True)
    plotter.add_text(f'{label}\nplane 1000 m by 610 m, multiplier dimensionless',
                     position=(.02, .86), viewport=True, font_size=10)
    plotter.camera_position = [tuple(CENTER + 2600 * POLE), tuple(CENTER), (0., 0., 1.)]
    plotter.camera.zoom(1.4)
# sphinx_gallery_end_ignore
plotter = pv.Plotter(shape=(2, 2), window_size=(1300, 800), border=False)
for i, (label, options) in enumerate(SHAPES.items()):
    shape = finite_fault(**(dict(strike_radius=450., dip_radius=200.) | options))
    mesh = PLANE.copy()
    mesh['slip multiplier'] = shape.calculate_slip(mesh.points, POLE)
    plotter.subplot(i // 2, i % 2)
    plotter.add_mesh(mesh, scalars='slip multiplier', cmap='magma', clim=(0, 1),
                     lighting=False, show_scalar_bar=i == 3,
                     scalar_bar_args=dict(title='slip multiplier', n_labels=3,
                                          fmt='%.1f', **BAR))
    dress_shape(plotter, label)
# sphinx_gallery_start_ignore
plotter.scalar_bars['slip multiplier'].SetVerticalTitleSeparation(6)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# The fault frame is taken from the model, so check it. A rotated, asymmetric fault is
# computed and its grid multiplier compared with ``calculate_slip`` using the pole of
# the fault's orientation, and using the opposite pole. The maps show the engine result
# and the opposite-pole result at z = 290 m.

# %%
ROTATED = finite_fault(strike_radius=(500., 200.), dip_radius=400., rotation_deg=30.)
fault_group.set_finite_fault(ROTATED)
compute('finite fault, rotated, asymmetric')
maps = {'engine': model.solutions.raw_arrays.finite_fault_scalar_field_matrix[0]}
for sign, label in ((1, 'orientation pole'), (-1, 'opposite pole')):
    maps[label] = ROTATED.calculate_slip(onto_fault(grid_points), sign * POLE)
fault_group.set_finite_fault(TRUE_FAULT)
pd.Series({f'{label}: max difference from the engine':
           np.abs(maps[label] - maps['engine']).max()
           for label in ('orientation pole', 'opposite pole')}, name='value').round(2)

# %%
fig, axes = panels(2, (10, 4.4), sharey=True)
for ax, label in zip(axes, ('engine', 'opposite pole')):
    grid_map = maps[label].reshape(50, 50, 30)[:, :, iz].T
    im = ax.pcolormesh(xg, yg, grid_map, cmap='magma', vmin=0, vmax=1)
    ax.set(xlabel='x (m)', title=f'{label}: map at z = {zg[iz]:g} m', aspect='equal')
axes[0].set_ylabel('y (m)')
fig.colorbar(im, ax=axes, label='slip multiplier (dimensionless)')
fig.suptitle('Rotated, asymmetric fault: the opposite pole mirrors the ellipse '
             'along strike')

# %%
# Limits
# ------
# * The fault surface and its fault blocks stay infinite. Only the offset is tapered.
# * The multiplier is constant along the fault normal, at any distance from the fault.
#   A gently dipping fault therefore tapers along a horizon as it moves away from it.
# * The method assumes a near-planar fault. Points are projected with one Newton step,
#   and one normal, taken near the center, sets the frame for the whole fault.
# * ``FiniteFault`` sets the shape of the throw, not its size; the data set the size.
# * A finite fault needs an isotropic, untilted model transform and a fault group with
#   exactly one surface; both are checked and raise an error.
# * The spline taper is not clipped to 0 to 1; check the range of your control points.
# * The positive sides of tuple radii and the sense of ``rotation_deg`` follow the fault
#   normal, taken from the fault field gradient. The opposite normal gives another result.
# * ``gp.set_is_finite_fault`` is a GemPy 2 leftover that raises ``NotImplementedError``.

# %%
# Choices made here
# -----------------
# * Fault geometry, throw, radii and data positions are in ``CHOICES`` and chosen for
#   this synthetic example. The data were built with the cubic taper.
# * Sections, throws (70 m either side of the fault) and the fault surface use the meshes
#   of the last of four octree levels: cells of 62.5 m in x and y, 37.5 m in z.
# * The 3D horizons are contoured from the 20 m regular grid, with a 20 m strip cut out
#   each side of the fault.

# %%
# With real data
# --------------
# * Tip lines are rarely seen. Fit the radii to where throw is observed to die out, for
#   example on throw-distance plots from seismic or mapping.
# * Real fault surfaces curve. Check the frame on a section before trusting the taper.
# * Put data on both sides of the fault near the tips, or nothing tests the taper.

# %%
# Exercises
# ---------
# * Set ``dip_radius=150`` and recompute. Which horizon loses its throw first, and why?
# * Change the fault dip to 60 degrees. How does the multiplier map at z = 300 m change?
# * Remove the data at y = 950 m and compare the infinite and finite throw there.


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

versions = {}
for package in ("gempy", "gempy_engine", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, "__file__", None)
    imported = getattr(module, "__version__", "?") if module else "not imported"
    folder = str(Path(source).parent) if source else "no file"
    versions[package] = (installed, imported, folder)
pd.DataFrame(versions, index=["installed metadata", "imported", "folder"]).T

# sphinx_gallery_thumbnail_number = 6
