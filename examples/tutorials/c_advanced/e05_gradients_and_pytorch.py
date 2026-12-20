"""
Gradients with the PyTorch backend
==================================

GemPy can compute a model with PyTorch and return the derivatives of any result with
respect to the input data. This page computes the depth of a contact in a well. It finds
the input points that control it, and moves one so the contact meets a logged depth.
Gradients are the basis of model fitting, sensitivity studies and Bayesian inference.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install gempy torch pyvista``
   :Beyond core GemPy: ``torch`` (the PyTorch backend and automatic differentiation),
                       ``pyvista`` (3D views), ``matplotlib`` (figures)
   :Maturity: beta
   :Maintained in: core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` builds and computes a model.
   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the custom grid used
   here for the well. Surface meshes are explained in
   :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`.
"""

# %%
# A folded sandstone and a well
# -----------------------------
# A sandstone layer is folded into a gentle anticline under a shale cover. A vertical
# well W crosses the top of the sandstone between the input points. Figures need the
# regular grid and meshes. Gradients need only the well: a custom grid, one octree level.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
import torch

# This page changes global state; it saves it here and restores it in the last code cell.
SAVED_GRAD_MODE = torch.is_grad_enabled()
SAVED_TORCH = dict(vars(torch))           # the engine replaces some torch functions

import gempy as gp
import gempy_engine
import pyvista as pv
from gempy.modules.data_manipulation import interpolation_input_from_structural_frame
from gempy_engine.core.backend_tensor import BackendTensor

CHOICES = dict(well_xy_m=(380., 330.), well_step_m=2., target_contact_z_m=-200.,
               dtype='float32', descent_steps=6, learning_rate=1.)
print(CHOICES)

TOP_XY = np.array([[100, 200], [500, 200], [900, 200], [100, 800], [500, 800], [900, 800], [300, 500], [700, 500.]])
BASE_XY = np.array([[150, 350], [500, 450], [850, 350], [200, 650], [650, 700], [850, 900.]])
def fold_z(xy):
    return -250. + 90. * np.cos((xy[:, 0] - 500.) / 1000. * np.pi * 1.4) - .05 * (xy[:, 1] - 500.)

def element(name, xy, z, color):
    return gp.data.StructuralElement(
        name=name, color=color,
        surface_points=gp.data.SurfacePointsTable.from_arrays(x=xy[:, 0], y=xy[:, 1], z=z, names=name),
        orientations=gp.data.OrientationsTable.from_arrays(
            x=np.array([500.]), y=np.array([500.]), z=np.array([z.max()]),
            G_x=np.zeros(1), G_y=np.zeros(1), G_z=np.ones(1), names=name))

frame = gp.data.StructuralFrame(
    structural_groups=[gp.data.StructuralGroup(
        name='layers', structural_relation=gp.data.StackRelationType.ERODE,
        elements=[element('shale', TOP_XY, fold_z(TOP_XY), '#9aa5b1'),
                  element('sandstone', BASE_XY, fold_z(BASE_XY) - 120., '#e9c46a')])],
    color_gen=gp.data.ColorsGenerator())
model = gp.create_geomodel(project_name='gradients', extent=[0, 1000, 0, 1000, -600, 0],
                           resolution=[50, 40, 30], refinement=4, structural_frame=frame)
LABELS = [f'T{i}' for i in range(len(TOP_XY))] + [f'B{i}' for i in range(len(BASE_XY))]
WELL_Z = np.arange(-600., 0. + 1e-9, CHOICES['well_step_m'])
WELL = np.column_stack([np.full_like(WELL_Z, CHOICES['well_xy_m'][0]), np.full_like(WELL_Z, CHOICES['well_xy_m'][1]), WELL_Z])
print('a GemPy element is the unit above its surface: the shale points (T) lie on the top of the sandstone')

NUMPY = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy, dtype='float64')

def configure(for_gradients):
    gp.set_custom_grid(model.grid, WELL, reset=for_gradients)
    if not for_gradients:
        gp.set_active_grid(model.grid, [gp.data.Grid.GridTypes.DENSE])
    model.interpolation_options.number_octree_levels = 1 if for_gradients else 4
    model.interpolation_options.evaluation_options.mesh_extraction = not for_gradients

def mesh_of(name):
    e = model.structural_frame.get_element_by_name(name)
    return pv.PolyData(e.vertices.copy(), np.insert(e.edges, 0, 3, axis=1).ravel())

def set_z(k, z):
    """Set the z (m) of input point k (T0..T7, then B0..B5) in the model's tables."""
    group = int(k >= len(TOP_XY))
    model.structural_frame.structural_elements[group].surface_points.data['Z'][k - group * len(TOP_XY)] = z

configure(for_gradients=False)
gp.compute_model(model, NUMPY)
before = mesh_of('shale')

# %%
CAMERA = [(-1000., -1800., 1100.), (620., 420., -300.), (0., 0., 1.)]
sp_world = model.surface_points_copy.xyz
label_xyz = sp_world + np.where(np.arange(len(LABELS)) < len(TOP_XY), 40., -40.)[:, None] * [0, 0, 1]

def new_plotter(title):
    """A 3D view with well W, axes in meters, a title and the page's camera."""
    plotter = pv.Plotter(window_size=(900, 600))
    plotter.add_mesh(pv.Line(WELL[0], WELL[-1]).tube(radius=8), color='#2a9d8f', label='well W')
    plotter.show_grid(bounds=model.grid.extent, xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=10,
                      fmt='%.0f', n_xlabels=3, n_ylabels=3, n_zlabels=3, location='outer', color='grey')
    plotter.add_text(title, font_size=11)
    plotter.camera_position = CAMERA
    return plotter

plotter = new_plotter('Contacts, input points and well W (numpy, float64)')
plotter.add_mesh(before, color='#d1495b', opacity=.6, label='top of sandstone')
plotter.add_mesh(mesh_of('sandstone'), color='#1b6ca8', opacity=.6, label='base of sandstone')
plotter.add_points(sp_world, color='k', point_size=16, render_points_as_spheres=True, label='input points')
plotter.add_point_labels(label_xyz, LABELS, font_size=12, point_size=1, shape_opacity=.6, always_visible=True)
plotter.add_legend(bcolor='w', face='rectangle', size=(.25, .2), loc='lower right')
plotter.show()

# %%
# The PyTorch backend
# -------------------
# ``GemPyEngineConfig`` chooses the backend. With ``compute_grads=True`` PyTorch records
# every operation, so results carry a ``grad_fn``. Without it the engine runs under
# ``torch.no_grad()`` and nothing can be differentiated. The page uses float32: GPUs run
# it much faster than float64, and the check below shows it is accurate enough here.

# %%
def well_field(solution=None):
    """Scalar field along the well and the field value of each contact."""
    level = (solution or model.solutions).octrees_output[0]
    fields = level.last_output_center.exported_fields
    return fields.scalar_field[level.grid.custom_grid_slice], fields.scalar_field_at_surface_points

def crossing_z(phi, value):
    """z (m) where phi crosses value, by linear interpolation between well samples."""
    above = np.asarray((phi - value).detach() > 0 if torch.is_tensor(phi) else phi - value > 0)
    i = int(np.flatnonzero(above[1:] != above[:-1])[0])
    weight = (value - phi[i]) / (phi[i + 1] - phi[i])
    return float(WELL_Z[i]) + weight * float(WELL_Z[i + 1] - WELL_Z[i])

configure(for_gradients=True)
gp.compute_model(model, NUMPY)
phi_np, levels_np = well_field()
z_np = crossing_z(phi_np, levels_np[0])
TORCH32 = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.PYTORCH, dtype=CHOICES['dtype'], compute_grads=True)
gp.compute_model(model, TORCH32)
phi_t, levels_t = well_field()
print(f'backend {BackendTensor.engine_backend.name} {BackendTensor.dtype}, grad mode {torch.is_grad_enabled()}; '
      f'field: {phi_t.dtype}, requires_grad {phi_t.requires_grad}, grad_fn {type(phi_t.grad_fn).__name__}')
print(f'max |field float32 - field float64| along the well: {np.abs(phi_t.detach().numpy() - phi_np).max():.1e} '
      f'(field range {np.ptp(phi_np):.2f})')
print(f'top of sandstone at W: numpy float64 {z_np:.3f} m, PyTorch float32 {float(crossing_z(phi_t, levels_t[0]).detach()):.3f} m')

# %%
# The contact depths agree to the millimeter. On this unfaulted model float64 also runs;
# *With real data* gives a known limit that affects both.

# %%
# Gradients at chosen points
# --------------------------
# To differentiate, the surface point coordinates must be tensors with ``requires_grad``.
# We build the engine input from the model and replace its coordinates by our own leaf
# tensor in meters. The engine works in rescaled coordinates; the transform is a shift and
# one scale.

# %%
transform = model.input_transform
SHIFT, SCALE = torch.tensor(transform.position, dtype=torch.float32), float(transform.scale[0])
SP_M = torch.tensor(sp_world, dtype=torch.float32)        # engine order: T0..T7, then B0..B5
print('isotropic scale:', np.allclose(transform.scale, SCALE), '| rotation:', transform.rotation, '| our rescaling '
      'matches GemPy:', np.allclose(((SP_M + SHIFT) * SCALE).numpy(), model.surface_points_copy_transformed.xyz, atol=1e-6))

def run_engine(sp_m):
    """Compute with surface points sp_m (m); return the field along the well and at each contact."""
    engine_input = interpolation_input_from_structural_frame(model)
    engine_input.surface_points.sp_coords = (sp_m + SHIFT) * SCALE
    return well_field(gempy_engine.compute_model(interpolation_input=engine_input, options=model.interpolation_options,
                                                 data_descriptor=model.input_data_descriptor))

sp_m = SP_M.clone().requires_grad_(True)
phi, contact_values = run_engine(sp_m)
CHOSEN_Z = (-120., -180., -330.)          # three depths in the well
rows = [WELL_Z.tolist().index(z) for z in CHOSEN_Z]
jacobian = np.stack([torch.autograd.grad(phi[r], sp_m, retain_graph=True)[0][:, 2].numpy() for r in rows])

# %%
# Each row is the gradient of the field at one depth of W. The three rows look alike,
# and T6 matters most. Many points, such as T3, shift the field and the value of the
# contact together. Their effects cancel in the depth of the contact, computed next.

fig, ax = plt.subplots(figsize=(11, 3.4), layout='constrained')
limit = np.abs(jacobian).max()
image = ax.imshow(jacobian * 1e3, cmap='RdBu_r', vmin=-limit * 1e3, vmax=limit * 1e3, aspect='auto')
ax.set(xticks=range(len(LABELS)), xticklabels=LABELS, yticks=range(3),
       yticklabels=[f'z = {z:g} m' for z in CHOSEN_Z], xlabel='input point (T: top of sandstone, B: base)',
       ylabel='point in well W', title='Gradient of the scalar field at three depths of W with respect to point z')
fig.colorbar(image, ax=ax, label='d field / d z (10$^{-3}$ per m)')

# %%
# Depth of the contact at the well
# --------------------------------
# A field value is hard to interpret. The depth where the field along W crosses the
# value of the top of the sandstone is a geological quantity. Linear interpolation between
# samples keeps it differentiable: both the samples and the contact value depend on the
# inputs.

# %%
depth = crossing_z(phi, contact_values[0])
mesh_z = before.ray_trace(WELL[-1], WELL[0])[0][0, 2]
print(f'top of sandstone at W: {float(depth.detach()):.2f} m from the field; {mesh_z:.2f} m on the mesh (4 levels)')

fig, ax = plt.subplots(figsize=(6, 6.5), layout='constrained')
ax.plot(phi_np, WELL_Z, color='k', lw=2, label='scalar field along W (numpy)')
for value, z, name, color in ((levels_np[0], z_np, 'top', '#d1495b'), (levels_np[1], crossing_z(phi_np, levels_np[1]),
                                                                       'base', '#1b6ca8')):
    ax.axvline(value, color=color, ls='--', lw=1.2, label=f'field value of the {name} of sandstone')
    ax.plot(value, z, 'o', color=color, ms=9, label=f'{name} of sandstone: z = {z:.1f} m')
ax.scatter(phi_np[rows], CHOSEN_Z, marker='s', color='#2a9d8f', zorder=3, label='the three chosen depths')
ax.set(xlabel='scalar field (-)', ylabel='z (m)', title='Scalar field along well W')
ax.legend(loc='lower right', fontsize=9)

# %%
# Sensitivity of the depth to every input point
# ---------------------------------------------
# One backward pass gives the derivative of the depth with respect to all 42 coordinates.
# The scale is isotropic, so the derivatives are in meters per meter. A value of 0.5 means:
# raise the point 1 m, the contact at W rises 0.5 m.

# %%
sensitivity = torch.autograd.grad(depth, sp_m)[0].numpy()
order = np.argsort(-np.abs(sensitivity[:, 2]))
print('point   x (m)   y (m)   d depth/dx  d depth/dy  d depth/dz  (m per m)')
for k in order[:6]:
    print(f'{LABELS[k]:<6}{sp_world[k, 0]:>7.0f}{sp_world[k, 1]:>8.0f}' + ''.join(f'{v:>12.3f}' for v in sensitivity[k]))
print(f'sum of d depth/dz over all points: {sensitivity[:, 2].sum():.3f}')

# %%
# The sum is close to 1: raising every point by 1 m raises the contact by about 1 m. We
# check the two largest values with finite differences in numpy float64. Each moves the
# point 2 m up and down in the model and computes again.

# %%
def numpy_depth(k, dz):
    """Top of sandstone at W (m) with point k raised by dz (m), computed in numpy float64."""
    set_z(k, sp_world[k, 2] + dz)
    gp.compute_model(model, NUMPY)
    set_z(k, sp_world[k, 2])
    phi_k, values_k = well_field()
    return crossing_z(phi_k, values_k[0])

for k in order[:2]:
    finite = (numpy_depth(k, 2.) - numpy_depth(k, -2.)) / 4.
    print(f'{LABELS[k]}: autograd float32 {sensitivity[k, 2]:.4f}, finite difference float64 {finite:.4f}')

# %%
fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(13, 5.2), layout='constrained', width_ratios=(1, 1.3))
limit = np.abs(sensitivity[:, 2]).max()
dots = ax_map.scatter(*sp_world[:, :2].T, c=sensitivity[:, 2], cmap='RdBu_r', vmin=-limit, vmax=limit,
                      s=160, marker='o', edgecolors='k')
for (x, y), label in zip(sp_world[:, :2], LABELS):
    ax_map.annotate(label, (x, y), xytext=(8, 8), textcoords='offset points')
ax_map.plot(*CHOICES['well_xy_m'], '*', color='#2a9d8f', ms=18, mec='k', label='well W')
ax_map.set(xlim=(0, 1000), ylim=(0, 1000), aspect='equal', xlabel='x (m)', ylabel='y (m)',
           title='Input points colored by d depth / d z')
ax_map.legend(loc='lower center')
fig.colorbar(dots, ax=ax_map, label='d depth / d z (m per m)')
positions = np.arange(len(LABELS))
for offset, axis, color in ((-.25, 0, '#9aa5b1'), (0., 1, '#e9c46a'), (.25, 2, '#d1495b')):
    ax_bar.bar(positions + offset, sensitivity[:, axis], width=.25, color=color, label=f'd depth / d {"xyz"[axis]}')
ax_bar.axhline(0, color='k', lw=.8)
ax_bar.set(xticks=positions, xticklabels=LABELS, xlabel='input point', ylabel='derivative (m per m)',
           title='Every coordinate of every point')
ax_bar.legend(loc='upper right')
fig.suptitle(f'Sensitivity of the top of sandstone at W ({float(depth.detach()):.1f} m) to the input points')

# %%
# T6 and T1 dominate. B3 and T2 have negative values: raising them lowers the contact at
# W, through the shape of the fold. In 3D, the points colored by the same derivative.

# %%
plotter = new_plotter('Which points control the top of sandstone at W (green tube)')
plotter.add_mesh(before, color='#d1495b', style='wireframe', opacity=.3)
points = pv.PolyData(sp_world)
points['d depth / d z (m per m)'] = sensitivity[:, 2]
plotter.add_mesh(points.glyph(geom=pv.Sphere(radius=24), scale=False, orient=False), scalars='d depth / d z (m per m)',
                 cmap='RdBu_r', clim=(-limit, limit), ambient=.5, diffuse=.5,   # shaded: white spheres stay visible
                 scalar_bar_args=dict(vertical=True, position_x=.8, position_y=.2, fmt='%.2f'))
plotter.add_point_labels(label_xyz, LABELS, font_size=12, point_size=1, shape_opacity=.6, always_visible=True)
plotter.show()

# %%
# Moving one point to match the well
# ----------------------------------
# Suppose W logs the top of the sandstone at a depth the model misses. We move only the
# most sensitive point, and only in z. Each step computes the misfit squared, its
# gradient, and moves the point down that gradient.

# %%
gp.compute_model(model, TORCH32)     # the finite differences switched the engine to numpy
k = order[0]
z_k = SP_M[k, 2].clone().requires_grad_(True)
one_hot = torch.zeros_like(SP_M)
one_hot[k, 2] = 1.
history = []
for step in range(CHOICES['descent_steps'] + 1):
    phi, contact_values = run_engine(SP_M + one_hot * (z_k - SP_M[k, 2]))
    depth = crossing_z(phi, contact_values[0])
    misfit = (depth - CHOICES['target_contact_z_m']) ** 2
    history.append([float(t.detach()) for t in (z_k, depth, misfit)])
    if step < CHOICES['descent_steps']:
        (gradient,) = torch.autograd.grad(misfit, z_k)
        with torch.no_grad():
            z_k -= CHOICES['learning_rate'] * gradient
history = np.array(history)
print(f'moving {LABELS[k]}; target {CHOICES["target_contact_z_m"]:g} m\nstep  z of point (m)  contact at W (m)  misfit (m2)')
print('\n'.join(f'{step:>4}{z:>16.2f}{d:>18.2f}{m:>13.3f}' for step, (z, d, m) in enumerate(history)))

# %%
# One point did the work: T6 dropped about twice as far as the contact at W. Matching W
# this way bends the fold; real fits move many inputs a little each.
#
# The result goes back into the model as an ordinary number. A numpy float64 run checks
# it and draws the new surfaces. The rescaling stays as set when the model was created,
# until ``model.update_transform()`` is called.

# %%
old_z = sp_world[k, 2]
set_z(k, history[-1, 0])
configure(for_gradients=False)
gp.compute_model(model, NUMPY)
after = mesh_of('shale')
phi_check, values_check = well_field()
print(f'{LABELS[k]} moved from {old_z:.2f} m to {history[-1, 0]:.2f} m; numpy float64: top of sandstone at W '
      f'{crossing_z(phi_check, values_check[0]):.2f} m (target {CHOICES["target_contact_z_m"]:g} m)')

# %%
fig, (ax_steps, *axes) = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained', width_ratios=(.7, 1, 1))
ax_steps.plot(history[:, 1], 'o-', color='#d1495b', label='top of sandstone at W')
ax_steps.axhline(CHOICES['target_contact_z_m'], color='k', ls='--', label='target in W')
ax_steps.set(xlabel='gradient-descent step', ylabel='z (m)', title=f'Contact at W per step (learning rate {CHOICES["learning_rate"]:g})')
for ax, y, title in ((axes[0], CHOICES['well_xy_m'][1], 'through well W'), (axes[1], sp_world[k, 1], f'through {LABELS[k]}')):
    for mesh, style, label in ((before, '--', 'before'), (after, '-', 'after')):
        cut = mesh.slice(normal='y', origin=(0., y, 0.))
        for n, segment in enumerate(cut.points[cut.lines.reshape(-1, 3)[:, 1:]]):
            ax.plot(segment[:, 0], segment[:, 2], style, color='#d1495b', lw=2, label=f'top of sandstone, {label}' if n == 0 else None)
    ax.set(xlim=(0, 1000), ylim=(-340, -140), xlabel='x (m)', ylabel='z (m)', title=f'Section y = {y:g} m, {title}')
axes[0].axvline(CHOICES['well_xy_m'][0], color='#2a9d8f', lw=2, label='well W')
axes[0].plot(CHOICES['well_xy_m'][0], CHOICES['target_contact_z_m'], '*', color='k', ms=14, label='target in W')
axes[1].plot(sp_world[k, 0], old_z, 'o', mfc='w', mec='k', ms=9, label=f'{LABELS[k]} before')
axes[1].plot(sp_world[k, 0], history[-1, 0], 'o', color='k', ms=9, label=f'{LABELS[k]} after')
for ax, loc in ((ax_steps, 'upper right'), (axes[0], 'lower center'), (axes[1], 'lower center')):
    ax.legend(loc=loc, fontsize=9)
fig.suptitle(f'Top of the sandstone during and after {CHOICES["descent_steps"]} steps of gradient descent')

# %%
# In 3D, the surface after the change is colored by its distance to the surface before.

# %%
after['distance to before (m)'] = np.abs(after.compute_implicit_distance(before)['implicit_distance'])
plotter = new_plotter('Top of sandstone after the change (wireframe: before)')
plotter.add_mesh(before, color='grey', style='wireframe', opacity=.5, label='before')
plotter.add_mesh(after, scalars='distance to before (m)', cmap='viridis', lighting=False,
                 scalar_bar_args=dict(vertical=True, position_x=.8, position_y=.4, height=.45, fmt='%.0f'))
moved = np.array([[*sp_world[k, :2], old_z], [*sp_world[k, :2], history[-1, 0]]])
plotter.add_points(moved, color='k', point_size=16, render_points_as_spheres=True, label=f'{LABELS[k]}, moved')
plotter.add_points(np.array([[*CHOICES['well_xy_m'], CHOICES['target_contact_z_m']]]), color='#f2b705',
                   point_size=18, render_points_as_spheres=True, label='target in W')
plotter.add_legend(bcolor='w', face='rectangle', size=(.25, .18), loc='lower right')
plotter.show()

# %%
# Leaving GemPy as we found it
# ----------------------------
# The PyTorch backend changes global state: the engine backend, the torch grad mode and
# some functions of the ``torch`` module itself. Later code expects numpy and float64.

# %%
BackendTensor.change_backend_gempy(gp.data.AvailableBackends.numpy, dtype='float64')
torch.set_grad_enabled(SAVED_GRAD_MODE)
for name in set(vars(torch)) - set(SAVED_TORCH):
    if not isinstance(getattr(torch, name), type(torch)):
        delattr(torch, name)              # functions the engine added; keep submodules imported since
for name, value in SAVED_TORCH.items():
    setattr(torch, name, value)           # functions the engine replaced
print(f'backend {BackendTensor.engine_backend.name} {BackendTensor.dtype}, grad mode {torch.is_grad_enabled()}, '
      f'torch functions restored: {all(vars(torch).get(n) is v for n, v in SAVED_TORCH.items())}')

# %%
# Choices made here
# -----------------
# * A synthetic anticline with 8 points on the top and 6 on the base of the sandstone.
# * The contact depth comes from linear interpolation of the field between 2 m samples.
# * PyTorch in float32 for gradients; numpy in float64 for figures and checks.
# * Gradient descent moves one point in z, with learning rate 1 for 6 steps.

# %%
# With real data
# --------------
# * Many wells and many points call for an optimizer such as ``torch.optim.Adam`` and a
#   misfit summed over wells. Move several points, or orientations, together.
# * A good fit to a few wells is not a unique model. Bayesian inference gives the spread
#   of models that fit; it is the subject of
#   `gempy_probability <https://github.com/gempy-project/gempy_probability>`_, not this page.
# * In this engine version PyTorch can fail on a faulted model that already holds a
#   solution, in the warm start of the solver. This page's model has no faults.
# * Gradients are local. Large moves change which points matter; recompute them.

# %%
# Exercises
# ---------
# * Move the two most sensitive points together. Does the descent need fewer steps?
# * Differentiate the thickness of the sandstone at W. Which base points matter?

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

for package in ("gempy", "gempy_engine", "torch", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
