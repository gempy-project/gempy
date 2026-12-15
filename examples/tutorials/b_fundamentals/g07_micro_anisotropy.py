"""
Micro-anisotropic surfaces
==========================

A drillhole can log a contact tens of metres away from the modelled surface. The engine's
*micro-anisotropic correction* bends the surfaces to such local contacts. Each contact has
a support: how far, and in which directions, it should reach. This page builds supports,
sweeps the options and states the current limits. It ends with the domain volumes of a
block model with and without the correction.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: the correction itself is core GemPy (engine, alpha);
                       ``gempy_plugins`` (``BlockModel`` for the volume comparison),
                       ``pyvista`` (3D figures), ``matplotlib`` (2D figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository for the ``BlockModel`` part, not core GemPy

.. admonition:: Before this page
   :class: tip

   You should know how GemPy computes surfaces from contacts and orientations.
   :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py` uses the
   layering in a different way, as a distance. The block model and its domain volumes
   come from :ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`.
"""

# %%
# A small layered model
# ---------------------
# Two flat contacts split the box into ``cover``, ``host`` and ``basement``. Six
# contacts and one orientation per surface keep the coarse (macro) model flat, so
# every bend on this page comes from the correction.

# %%
import sys
import time
import warnings

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

# CP-defined for this synthetic example: the box, the cells, the contacts and the colours.
EXTENT = [0., 1000., 0., 600., 0., 500.]
RESOLUTION = (50, 30, 50)            # cells of 20 m x 20 m x 10 m
BASES = {'cover': 350., 'host': 200.}  # z of the base of each unit (m)
COLORS = {'cover': '#e8c547', 'host': '#5b8c4a', 'basement': '#3b6ea5'}
ENGINE = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy)
MACRO_XY = np.array([(x, y) for y in (110., 490.) for x in (110., 510., 890.)])


def layered_model(fault=False):
    elements = []
    for name, z in BASES.items():
        points = gp.data.SurfacePointsTable.from_arrays(
            x=MACRO_XY[:, 0], y=MACRO_XY[:, 1], z=np.full(6, z), names=name)
        dip = gp.data.OrientationsTable.from_arrays(
            x=np.array([510.]), y=np.array([310.]), z=np.array([z]), G_x=np.zeros(1),
            G_y=np.zeros(1), G_z=np.ones(1), names=name)
        elements.append(gp.data.StructuralElement(name=name, color=COLORS[name],
                                                  surface_points=points, orientations=dip))
    groups = [gp.data.StructuralGroup(name='layers', elements=elements,
                                      structural_relation=gp.data.StackRelationType.ERODE)]
    if fault:     # only for the limits section: a vertical fault at x = 600 m
        points = gp.data.SurfacePointsTable.from_arrays(
            x=np.full(4, 600.), y=np.array([100., 500., 100., 500.]),
            z=np.array([100., 100., 400., 400.]), names='fault')
        dip = gp.data.OrientationsTable.from_arrays(
            x=np.array([600.]), y=np.array([310.]), z=np.array([250.]), G_x=np.ones(1),
            G_y=np.zeros(1), G_z=np.zeros(1), names='fault')
        groups.insert(0, gp.data.StructuralGroup(
            name='fault', structural_relation=gp.data.StackRelationType.FAULT,
            elements=[gp.data.StructuralElement(name='fault', color='#333333',
                                                surface_points=points, orientations=dip)]))
    frame = gp.data.StructuralFrame(structural_groups=groups, color_gen=gp.data.ColorsGenerator())
    if fault:
        frame.fault_relations = np.array([[0, 1], [0, 0]])
    model = gp.create_geomodel(project_name='layers', extent=EXTENT, resolution=list(RESOLUTION),
                               structural_frame=frame)
    model.structural_frame.structural_elements[-1].color = COLORS['basement']
    return model


start = time.perf_counter()
base = layered_model()
base.interpolation_options.evaluation_options.number_octree_levels = 5   # meshes for 3D
base.interpolation_options.evaluation_options.number_octree_levels_surface = 5
gp.compute_model(base, engine_config=ENGINE)
print(f"macro model: {time.perf_counter() - start:.2f} s")
print('EXTENT (m)  ', EXTENT, '\nRESOLUTION  ', RESOLUTION, '\nBASES (m)   ', BASES)
print('micro_options defaults:', base.interpolation_options.micro_options)

# %%
# Local contacts and their supports
# ---------------------------------
# A micro contact is one 4 x 4 matrix ``T``. Its last column is the contact (the
# centre). Its first three columns are the support's local axes, each scaled by a
# length in metres. The last row is ``0 0 0 1``. ``T`` maps the unit sphere onto the
# support ellipsoid.
#
# Contact A logs the base of ``host`` 40 m deep, along a channel trending 30 degrees
# from x. Contact B logs the base of ``cover`` 35 m high, with a round footprint.

# %%
def support(centre, lengths, azimuth=0., tilt=0.):
    """4 x 4 support: rotate about z by ``azimuth`` and about y by ``tilt`` (degrees)."""
    a, t = np.radians(azimuth), np.radians(tilt)
    rz = np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    ry = np.array([[np.cos(t), 0., np.sin(t)], [0., 1., 0.], [-np.sin(t), 0., np.cos(t)]])
    matrix = np.eye(4)
    matrix[:3, :3] = rz @ ry @ np.diag(lengths)
    matrix[:3, 3] = centre
    return matrix


def micro_supports(lz_a=60., lz_b=60., tilt_b=0.):
    return {'host': support((350., 310., 160.), (250., 80., lz_a), azimuth=30.),
            'cover': support((730., 310., 385.), (120., 120., lz_b), tilt=tilt_b)}


def attach(model, supports):
    name_id_map = model.structural_frame.element_name_id_map
    for element in model.structural_frame.structural_elements:
        if element.name in supports:
            element.micro_points = gp.data.MicroPointsTable.from_transforms(
                supports[element.name][None], names=element.name, name_id_map=name_id_map)


SUPPORTS = micro_supports()
with np.printoptions(precision=1, suppress=True):
    print("T of contact A (columns: x axis, y axis, z axis, centre):\n", SUPPORTS['host'])
    print("axis lengths (column norms, m):", np.linalg.norm(SUPPORTS['host'][:3, :3], axis=0))

# %%
# In 3D each support is the unit sphere moved by its ``T``; the black lines are its
# three scaled axes. The macro surfaces are still flat: the contacts sit 40 m below
# and 35 m above them.


# %%
def surfaces(model):
    """GemPy's dual-contouring meshes, back in model coordinates."""
    meshes = {}
    for element, mesh in zip(model.structural_frame.structural_elements, model.solutions.dc_meshes):
        faces = np.hstack([np.full((len(mesh.edges), 1), 3), mesh.edges]).ravel()
        meshes[element.name] = pv.PolyData(model.input_transform.apply_inverse(mesh.vertices), faces)
    return meshes


circle = np.c_[np.cos(np.linspace(0, 2 * np.pi, 90)), np.sin(np.linspace(0, 2 * np.pi, 90))]


def support_ellipsoid(T):
    return pv.Sphere(radius=1., theta_resolution=40, phi_resolution=20).transform(T, inplace=False)


def frame_3d(plotter, title, camera=(-700., -1300., 1100.), key=()):
    plotter.add_mesh(pv.Box(EXTENT).outline(), color='k')
    plotter.add_text(title, position='upper_left', font_size=10)
    for k, (text, color) in enumerate(key):    # a colour key under the title
        plotter.add_text(text, position=(10, 545 - 18 * k), font_size=7, color=color)
    plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=10, location='outer')
    plotter.camera_position = [camera, (500., 300., 200.), (0., 0., 1.)]
    plotter.camera.zoom(.95)


plotter = pv.Plotter(window_size=(900, 600))
for name, mesh in surfaces(base).items():
    plotter.add_mesh(mesh, color=COLORS[name], opacity=.35)
    T = SUPPORTS[name]
    plotter.add_mesh(support_ellipsoid(T), color=COLORS[name], opacity=.45, smooth_shading=True)
    for k in range(3):
        plotter.add_mesh(pv.Line(T[:3, 3], T[:3, 3] + T[:3, k]), color='k', line_width=3)
plotter.add_points(np.c_[MACRO_XY, np.full(6, 350.)], color='k', point_size=10, render_points_as_spheres=True)
plotter.add_points(np.c_[MACRO_XY, np.full(6, 200.)], color='k', point_size=10, render_points_as_spheres=True)
frame_3d(plotter, 'Supports (unit sphere mapped by T) over the flat macro surfaces',
         key=[('macro base of cover, support B (120 x 120 x 60 m)', '#b8941a'),
              ('macro base of host, support A (250 x 80 x 60 m)', COLORS['host']), ('black: macro contacts', 'k')])
plotter.show()

# %%
# Switching the correction on
# ---------------------------
# ``micro_options.enabled`` turns it on. The engine fits a small kernel model to the
# misfit at the micro contacts and adds it to the macro field. ``align_to_macro`` is off
# here; a later section explains it. The helper rebuilds the model on every run.


# %%
def run(meshes=False, fault=False, supports=None, overlap=None, **options):
    model = layered_model(fault)
    attach(model, SUPPORTS if supports is None else supports)
    evaluation = model.interpolation_options.evaluation_options
    evaluation.number_octree_levels = 5 if meshes else 1   # level 1: dense grid only, no meshes
    if meshes:
        evaluation.number_octree_levels_surface = 5
    evaluation.mesh_extraction = meshes
    evaluation.mesh_extraction_overlap = overlap
    settings = dict(enabled=True, align_to_macro=False) | options
    for key, value in settings.items():
        setattr(model.interpolation_options.micro_options, key, value)
    start = time.perf_counter()
    gp.compute_model(model, engine_config=ENGINE)
    return model, time.perf_counter() - start


grid = base.grid.dense_grid
centres = grid.values.reshape(*RESOLUTION, 3)
xc, yc, zc = centres[:, 0, 0, 0], centres[0, :, 0, 1], centres[0, 0, :, 2]
J = int(np.argmin(abs(yc - 310.)))             # the section through both contacts


def surface_z(model, name):
    """z (m) of a surface per (x, y) column, from the scalar field; the lowest crossing."""
    field = np.asarray(model.solutions.raw_arrays.scalar_field_matrix)[-1].reshape(RESOLUTION)
    isovalue = np.ravel(model.solutions.scalar_field_at_surface_points)[list(BASES).index(name)]
    d = field - isovalue
    crossing = np.sign(d[..., :-1]) != np.sign(d[..., 1:])
    k = np.argmax(crossing, axis=2)[..., None]
    d0, d1 = np.take_along_axis(d, k, 2)[..., 0], np.take_along_axis(d, k + 1, 2)[..., 0]
    z = zc[k[..., 0]] + (zc[1] - zc[0]) * d0 / (d0 - d1)
    return np.where(crossing.any(axis=2), z, np.nan)


corrected, seconds = run(meshes=True)
print(f"with the correction: {seconds:.2f} s")
for name, label, (x, y) in (('host', 'A', (350, 310)), ('cover', 'B', (730, 310))):
    i, j = np.argmin(abs(xc - x)), np.argmin(abs(yc - y))
    print(f"contact {label}: logged z {SUPPORTS[name][2, 3]:.0f} m, macro {surface_z(base, name)[i, j]:.1f} m, "
          f"corrected {surface_z(corrected, name)[i, j]:.1f} m")

# %%
# The section through both contacts compares the two models. In plan, the shift of
# each surface follows its support: an elongated trough at A, a round dome at B.

# %%
lith_cmap = ListedColormap(list(COLORS.values()))
lith = np.asarray(corrected.solutions.raw_arrays.lith_block).reshape(RESOLUTION)
fig = plt.figure(figsize=(10, 6.6), layout='constrained')
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
ax = top.subplots()
ax.imshow(lith[:, J].T, origin='lower', extent=EXTENT[:2] + EXTENT[4:], cmap=lith_cmap, vmin=1, vmax=3,
          alpha=.7, aspect='auto')
for model, style in ((base, '--'), (corrected, '-')):
    for name in BASES:
        ax.plot(xc, surface_z(model, name)[:, J], style, color='k', lw=1.5)
ax.plot([350, 730], [160, 385], 'r*', ms=14, label='micro contacts A and B')
ax.plot([], [], 'k--', label='macro surfaces')
ax.plot([], [], 'k-', label='corrected surfaces')
ax.legend(handles=ax.get_legend_handles_labels()[0] + [Patch(color=c, alpha=.7, label=n) for n, c in COLORS.items()],
          loc='upper left', fontsize=8, ncol=2)
ax.set(xlabel='x (m)', ylabel='z (m)', title=f'Section y = {yc[J]:.0f} m: units of the corrected model')
axes = bottom.subplots(1, 2)
for ax, name, label in zip(axes, ('host', 'cover'), ('A', 'B')):
    shift = surface_z(corrected, name) - BASES[name]
    image = ax.pcolormesh(xc, yc, shift.T, cmap='RdBu_r', vmin=-40, vmax=40)
    T = SUPPORTS[name]
    ax.plot(*(circle @ T[:2, :2].T + T[:2, 3]).T, 'k:', lw=1, label='support in plan')
    ax.legend(loc='lower right', fontsize=8)
    ax.set(aspect='equal', xlabel='x (m)', ylabel='y (m)', title=f'Shift of the base of {name} (contact {label})')
_ = bottom.colorbar(image, ax=axes, label='vertical shift of the surface (m)', shrink=.8)

# %%
# In 3D the corrected surfaces are coloured by the same shift and cut at the section.
# The cut edges are the solid lines of the section above.

# %%
plotter = pv.Plotter(window_size=(900, 600))
for name, mesh in surfaces(corrected).items():
    mesh['vertical shift (m)'] = mesh.points[:, 2] - BASES[name]
    plotter.add_mesh(mesh.clip(normal='-y', origin=(0., yc[J], 0.)), scalars='vertical shift (m)',
                     cmap='RdBu_r', clim=(-40, 40), scalar_bar_args=dict(
                         title='Vertical shift (m)', vertical=True, position_x=.86, position_y=.3, height=.5))
for mesh in surfaces(base).values():
    plotter.add_mesh(mesh.clip(normal='-y', origin=(0., yc[J], 0.)), color='grey', opacity=.35)
plotter.add_points(np.array([SUPPORTS[n][:3, 3] for n in BASES]), color='r', point_size=14,
                   render_points_as_spheres=True)
frame_3d(plotter, f'Surfaces cut at y = {yc[J]:.0f} m', camera=(-700., -1300., 750.),
         key=[('coloured: corrected, by vertical shift', 'k'), ('grey: macro (flat)', 'grey'),
              ('red: micro contacts', 'r')])
plotter.show()

# %%
# Options of the correction
# -------------------------
# Four settings shape the footprint. ``kernel_range`` multiplies every support length.
# ``kernel_type`` picks the decay. ``strength`` scales the correction. The vertical
# support length ``lz`` must exceed the offset, or the surface does not move as one.
# The footprint is the plan area where the base of ``host`` moves by more than 2 m.

# %%
sweeps = {'kernel_range': [.5, 1., 2.], 'kernel_type': ['exponential', 'matern_3_2', 'matern_5_2'],
          'strength': [.5, 1., 1.5], 'lz (m)': [20., 60., 120.]}
cell_area = (xc[1] - xc[0]) * (yc[1] - yc[0])
iA, jA = np.argmin(abs(xc - 350)), J
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained', sharex=True, sharey=True)
print(f"{'option':<13}{'value':>12}{'z at A (m)':>12}{'crossings':>11}{'footprint (ha)':>16}{'time (s)':>10}")
for ax, (option, values) in zip(axes.flat, sweeps.items()):
    for k, value in enumerate(values):
        if option == 'lz (m)':
            model, sec = run(supports=micro_supports(lz_a=value))   # A only; B keeps 60 m
        else:
            model, sec = run(**{option: value})
        z = surface_z(model, 'host')
        footprint = np.sum(abs(z - BASES['host']) > 2.) * cell_area / 1e4   # 2 m: a figure choice
        field = np.asarray(model.solutions.raw_arrays.scalar_field_matrix)[-1].reshape(RESOLUTION)
        iso = np.ravel(model.solutions.scalar_field_at_surface_points)[1]
        crossings = np.sum(np.diff(np.sign(field[iA, jA] - iso)) != 0)    # surface crossings in A's column
        print(f"{option:<13}{str(value):>12}{z[iA, jA]:>12.1f}{crossings:>11}{footprint:>16.1f}{sec:>10.2f}")
        if crossings > 1:      # a detached lens: draw every crossing
            ax.contour(xc, zc, field[:, J].T, levels=[iso], colors=f'C{k}', linestyles='solid')
            ax.plot([], [], f'C{k}', label=f'{value} (every crossing)')
        else:
            ax.plot(xc, z[:, J], f'C{k}', label=f'{value}')
    ax.plot(350, 160, 'r*', ms=12)
    ax.set(title=option, ylim=(140, 215), xlim=(0, 1000))
    ax.legend(title=option, fontsize=8)
for ax in axes[1]:
    ax.set_xlabel('x (m)')
for ax in axes[:, 0]:
    ax.set_ylabel('z of the base of host (m)')
_ = fig.suptitle(f'Base of host along y = {yc[J]:.0f} m, one option changed per panel (star: contact A)')
for lz_b in (60., 120.):   # B is a contact on the base of cover
    z = surface_z(run(supports=micro_supports(lz_b=lz_b))[0], 'host')
    print(f"B with lz = {lz_b:.0f} m: base of host under B at {z[np.argmin(abs(xc - 730.)), J]:.1f} m")
for label, supports in (('with B', SUPPORTS), ('A only', {'host': SUPPORTS['host']})):
    z = surface_z(run(supports=supports, kernel_range=2.)[0], 'host')
    print(f"kernel_range = 2, {label}: base of host at x = 870 m is {z[np.argmin(abs(xc - 870.)), J]:.1f} m")

# %%
# The fit honours contact A in almost every run. ``kernel_range`` and A's ``lz`` mainly
# change how far the trough reaches. ``strength`` below 1 stops short of the contact; above
# 1 it overshoots. The exponential kernel has a cusp at the contact, which 10 m cells
# smooth away. With ``lz`` = 20 m the correction is a closed bump of the field. A's column
# crosses the surface three times. The surface dips only 8 m, and a lens of host forms
# around the contact. The printed z is the base of that lens.
#
# All surfaces of a stack share one scalar field. A tall support on B, a cover contact,
# also lifts the base of ``host`` below it, as the two ``B with lz`` lines show. The
# ``kernel_range`` = 2 curve rises near x = 870 m for the same reason: it scales B too.
# Without B that bump drops from about 203 m to 200 m (last two lines).
#
# Aligning supports to the layering
# ---------------------------------
# ``align_to_macro`` (on by default) turns each support's z axis to the macro normal.
# It keeps the three lengths. Here contact B is authored tilted 35 degrees, as if read
# in a deviated hole's frame.

# %%
tilted = micro_supports(tilt_b=35.)
runs = {}
for align in (False, True):
    runs[align], sec = run(supports=tilted, align_to_macro=align)
    print(f"align_to_macro={align}: {sec:.2f} s")
with np.printoptions(precision=1, suppress=True):
    for name in BASES:
        element = next(e for e in runs[True].structural_frame.structural_elements if e.name == name)
        print(f"{name}: authored axes\n{tilted[name][:3, :3]}\n  after compute (written back)\n"
              f"{element.micro_points.support_transforms[0, :3, :3]}")

# %%
# Alignment writes the turned supports back into the model's tables. B's thin axis is
# vertical again, so its dome becomes symmetric. A's long axis no longer trends 30
# degrees: it now lies along y. Alignment does not keep an authored azimuth.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained', width_ratios=[1.1, 1, 1])
for align, style in ((False, '--'), (True, '-')):
    axes[0].plot(xc, surface_z(runs[align], 'cover')[:, J], style, label=f'align_to_macro={align}')
axes[0].plot(730, 385, 'r*', ms=12, label='contact B')
axes[0].set(xlabel='x (m)', ylabel='z of the base of cover (m)', xlim=(500, 950),
            title=f'Base of cover at y = {yc[J]:.0f} m')
axes[0].legend(fontsize=8)
for ax, align in zip(axes[1:], (False, True)):
    image = ax.pcolormesh(xc, yc, (surface_z(runs[align], 'host') - BASES['host']).T, cmap='RdBu_r',
                          vmin=-40, vmax=40)
    used = next(e for e in runs[align].structural_frame.structural_elements if e.name == 'host')
    T = used.micro_points.support_transforms[0]
    ax.plot(*(circle @ T[:2, :2].T + T[:2, 3]).T, 'k:', lw=1, label='support after compute')
    ax.set(aspect='equal', xlabel='x (m)', ylabel='y (m)', title=f'Base of host, align_to_macro={align}')
    ax.legend(loc='lower right', fontsize=8)
_ = fig.colorbar(image, ax=axes[1:], label='vertical shift of the surface (m)', shrink=.8)

# %%
# Keeping the macro contacts
# --------------------------
# With ``preserve_macro_points`` (default on) the fit also pins the correction to zero
# at the macro contacts. Off, a wide support drags those contacts too. Here A's support
# is doubled with ``kernel_range=2``.

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
row = int(np.argmin(abs(yc - 490.)))
columns = [int(np.argmin(abs(xc - x))) for x in (110., 510., 890.)]
for preserve, style in ((True, '-'), (False, '--')):
    model, _ = run(preserve_macro_points=preserve, kernel_range=2.)
    z = surface_z(model, 'host')
    print(f"preserve_macro_points={preserve}: base of host at the y = 490 m macro contacts",
          np.round(z[columns, row], 1), 'm')
    ax.plot(xc, z[:, row], style, label=f'preserve_macro_points={preserve}')
ax.plot([110, 510, 890], [200] * 3, 'ks', label='macro contacts (z = 200 m)')
ax.set(xlabel='x (m)', ylabel='z of the base of host (m)', title='Base of host along y = 490 m, kernel_range = 2')
_ = ax.legend(fontsize=8)

# %%
# Current limits
# --------------
# The correction lives in ``gp.compute_model`` only. Tools that re-evaluate the solved
# fields refuse it. Joint dual contouring with a fault stack refuses it too; without a
# fault it meshed the corrected field in our test. Each call below prints what happens.

# %%
def volume_mesh():
    from gempy_plugins.volume_mesh import compute_volume_mesh   # needs gempy_plugins[volume-mesh]
    compute_volume_mesh(corrected, cells=2000, remesh=False)


def joint_no_fault():
    host = surfaces(run(meshes=True, overlap=gp.data.DualContouringOverlap.joint)[0])['host']
    return f"ran; host mesh z from {host.points[:, 2].min():.1f} to {host.points[:, 2].max():.1f} m"


checks = {'gp.prepare_field_evaluator': lambda: gp.prepare_field_evaluator(corrected),
          'BlockModel supersample=2': lambda: BlockModel.from_geo_model(corrected, supersample=2),
          'compute_volume_mesh': volume_mesh,
          'joint DC, no fault': joint_no_fault,
          'joint DC with a fault': lambda: run(meshes=True, fault=True, overlap=gp.data.DualContouringOverlap.joint)}
for label, call in checks.items():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = call()
        print(f"{label:<28} {result if isinstance(result, str) else 'ran'}")
    except (NotImplementedError, RuntimeError, ImportError) as error:
        print(f"{label:<28} {type(error).__name__}: {str(error)[:90]}")

# %%
# Domain volumes with and without the correction
# ----------------------------------------------
# ``BlockModel.from_geo_model`` with ``supersample=1`` reads ``lith_block`` directly, so
# it works. Each cell then belongs wholly to one unit: volumes move in steps of one cell
# (4000 m3). The supersampled route is one of the limits above.

# %%
before, after = BlockModel.from_geo_model(base), BlockModel.from_geo_model(corrected)
print(f"cell volume {after.cell_volume:.0f} m3")
print(f"{'unit':<10}{'macro (m3)':>14}{'corrected (m3)':>16}{'change (m3)':>14}{'change (%)':>12}")
changes = {}
for lith_id, name in enumerate(COLORS, start=1):
    v0 = before.volume_fraction[(lith_id, 0)].sum() * before.cell_volume
    v1 = after.volume_fraction[(lith_id, 0)].sum() * after.cell_volume
    changes[name] = v1 - v0
    print(f"{name:<10}{v0:>14,.0f}{v1:>16,.0f}{v1 - v0:>+14,.0f}{100 * (v1 - v0) / v0:>+12.2f}")

fig, ax = plt.subplots(figsize=(7, 3.8), layout='constrained')
bars = ax.bar(list(changes), np.array(list(changes.values())) / 1e3, color=list(COLORS.values()))
ax.bar_label(bars, labels=[f'{v / after.cell_volume:+.0f} cells' for v in changes.values()], fontsize=8)
ax.axhline(0, color='k', lw=.8)
_ = ax.set(ylabel='volume change (thousand m3)', xlabel='unit',
           title='Volume change per unit from the micro correction (cells of 4000 m3)')

# %%
# Every changed cell becomes ``host``: basement in A's trough, cover under B's raised
# base. Both contacts thicken the host unit. Tonnes follow at the CP's density.

# %%
changed = before.lith != after.lith
print('units after, for the changed cells:', np.unique(after.lith[changed]))
cells = to_pyvista_grid(after, {'unit before': np.where(changed, before.lith, 0).astype(float)})
plotter = pv.Plotter(window_size=(900, 600))
cut = dict(normal='-y', origin=(0., yc[J], 0.))   # cells and surfaces cut at the same section
plotter.add_mesh(cells.threshold(.5, scalars='unit before').clip(crinkle=True, **cut), scalars='unit before',
                 show_edges=True,
                 cmap=list(COLORS.values()), clim=(.5, 3.5), show_scalar_bar=False)
for mesh in surfaces(corrected).values():
    plotter.add_mesh(mesh.clip(**cut), color='grey', opacity=.4, smooth_shading=True)
    edge = mesh.slice(normal='y', origin=cut['origin']).translate((0., -12., 0.))   # in front of the cut cells
    plotter.add_mesh(edge, color='k', line_width=3)
frame_3d(plotter, f'Cells that change unit (cut at y = {yc[J]:.0f} m), corrected surfaces grey',
         camera=(-600., -1400., 850.),
         key=[('was cover, now host', '#b8941a'), ('was basement, now host', COLORS['basement']),
              ('black: corrected surfaces at the cut', 'k')])
plotter.show()

# %%
# Choices made here
# -----------------
# * A flat three-unit model on 20 m x 20 m x 10 m cells: every bend is the correction.
# * Two micro contacts with lengths 250 x 80 x 60 m and 120 x 120 x 60 m.
# * ``align_to_macro=False`` for authored supports; default ``matern_3_2`` and
#   ``kernel_range=1``.
# * Footprint threshold 2 m and the 35 degree tilt are figure choices.
# * Block-model volumes at ``supersample=1``, the only route the correction allows.

# %%
# With real data
# --------------
# * A support is a CP's judgement of how far one log should reach. Record it.
# * Keep ``lz`` above the largest offset, or check sections for detached lenses.
# * A support reaches every surface of its stack. Check the other contacts near it.
# * With the default ``align_to_macro=True`` an elongated support loses its authored
#   trend. Set it to False for supports with a mapped azimuth.
# * Close contacts of different surfaces can make the fit spiky. The engine then warns
#   with ``micro_fit_spiky``; use a smaller support or fewer close contacts.
# * Aligned supports whose orientation varies inside one support can make the fit
#   invalid (``micro_fit_invalid``). Use round supports, a smaller radius or
#   ``align_to_macro=False``.
# * Field queries, supersampled volumes and volume meshes refuse a corrected model.
#   Plan the workflow around ``gp.compute_model`` outputs until that changes.

# %%
# Exercises
# ---------
# * Set ``nugget`` on contact A to 0.5 in ``from_transforms``. Does the trough still
#   reach 160 m?
# * Give contact B a 150 m vertical length and ``strength=0.5``. How much host volume
#   does B add now?
# * Plot every crossing of the ``lz`` = 20 m run in plan. How large is the lens?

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
