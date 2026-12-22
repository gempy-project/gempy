"""
Gradients with the PyTorch Backend
==================================

GemPy can compute a model with PyTorch and return the derivatives of any result with
respect to the input data. This page computes the depth of a contact in a well. It finds
the input points that control it, moves one so the contact meets a logged depth, and
ranks all inputs by how much of the depth uncertainty they cause.
Gradients are the basis of model fitting, sensitivity studies and Bayesian inference.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-info:`beta` :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy torch pyvista pandas

   **Beyond core GemPy:** ``torch`` (the PyTorch backend and automatic
   differentiation), ``pyvista`` (3D views), ``matplotlib`` (figures), ``pandas``
   (the result tables)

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
import numpy as np
import pandas as pd
import torch
# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt

# This page changes global state; it saves it here and restores it at the end, in
# *Leaving GemPy as we found it*.
SAVED_GRAD_MODE = torch.is_grad_enabled()
SAVED_TORCH = dict(vars(torch))           # the engine replaces some torch functions

import gempy as gp
import gempy_engine
import pyvista as pv
from gempy.modules.data_manipulation import interpolation_input_from_structural_frame
from gempy_engine.core.backend_tensor import BackendTensor

# %%
# Every choice of the page sits in one dictionary; the table lists them.

# %%
CHOICES = dict(
    well_xy_m=(380., 330.), well_step_m=2., target_contact_z_m=-200.,
    dtype='float32', descent_steps=6, learning_rate=1.,
)
pd.Series(CHOICES, name='value').to_frame()

# %%
# The input points: 8 on the top and 6 on the base of the sandstone. Both surfaces
# follow the same fold, ``fold_z``, and the base lies 120 m below the top.

# %%
TOP_XY = np.array(
    [[100, 200], [500, 200], [900, 200], [100, 800], [500, 800], [900, 800],
     [300, 500], [700, 500.]]
)
BASE_XY = np.array(
    [[150, 350], [500, 450], [850, 350], [200, 650], [650, 700], [850, 900.]]
)


def fold_z(xy):
    bend = 90. * np.cos((xy[:, 0] - 500.) / 1000. * np.pi * 1.4)
    return -250. + bend - .05 * (xy[:, 1] - 500.)

# %%
# ``element`` makes one structural element from its points and one orientation that
# points up.

# %%
def element(name, xy, z, color):
    surface_points = gp.data.SurfacePointsTable.from_arrays(
        x=xy[:, 0], y=xy[:, 1], z=z, names=name,
    )
    orientations = gp.data.OrientationsTable.from_arrays(
        x=np.array([500.]), y=np.array([500.]), z=np.array([z.max()]),
        G_x=np.zeros(1), G_y=np.zeros(1), G_z=np.ones(1), names=name,
    )
    return gp.data.StructuralElement(
        name=name, color=color,
        surface_points=surface_points, orientations=orientations,
    )

# %%
# Both elements go in one eroding group, and GemPy builds the model.

# %%
group = gp.data.StructuralGroup(
    name='layers',
    structural_relation=gp.data.StackRelationType.ERODE,
    elements=[
        element('shale', TOP_XY, fold_z(TOP_XY), '#9aa5b1'),
        element('sandstone', BASE_XY, fold_z(BASE_XY) - 120., '#e9c46a'),
    ],
)
frame = gp.data.StructuralFrame(
    structural_groups=[group], color_gen=gp.data.ColorsGenerator(),
)
model = gp.create_geomodel(
    project_name='gradients', extent=[0, 1000, 0, 1000, -600, 0],
    resolution=[50, 40, 30], refinement=4, structural_frame=frame,
)

# %%
# The well W is a vertical line of samples every 2 m. A GemPy element is the unit above
# its surface: the shale points (T) lie on the top of the sandstone.

# %%
LABELS = [f'T{i}' for i in range(len(TOP_XY))] + [f'B{i}' for i in range(len(BASE_XY))]
well_x, well_y = CHOICES['well_xy_m']
WELL_Z = np.arange(-600., 0. + 1e-9, CHOICES['well_step_m'])
WELL = np.column_stack(
    [np.full_like(WELL_Z, well_x), np.full_like(WELL_Z, well_y), WELL_Z]
)
NUMPY = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype='float64',
)

# %%
# ``configure`` switches the model between two set-ups: the regular grid with 4 octree
# levels and meshes for figures, and the well as custom grid with one level for
# gradients. ``mesh_of`` reads a surface mesh.

# %%
def configure(for_gradients):
    gp.set_custom_grid(model.grid, WELL, reset=for_gradients)
    if not for_gradients:
        gp.set_active_grid(model.grid, [gp.data.Grid.GridTypes.DENSE])
    model.interpolation_options.number_octree_levels = 1 if for_gradients else 4
    model.interpolation_options.evaluation_options.mesh_extraction = not for_gradients


def mesh_of(name):
    surface = model.structural_frame.get_element_by_name(name)
    return pv.PolyData(
        surface.vertices.copy(), np.insert(surface.edges, 0, 3, axis=1).ravel(),
    )


# %%
# ``set_z`` edits one input point in the model's tables.

# %%
def set_z(k, z):
    """Set the z (m) of input point k (T0..T7, then B0..B5) in the model's tables."""
    group = int(k >= len(TOP_XY))
    elements = model.structural_frame.structural_elements
    elements[group].surface_points.data['Z'][k - group * len(TOP_XY)] = z

# %%
# First, compute the model with numpy in float64 and keep the top of the sandstone as
# a mesh.

# %%
configure(for_gradients=False)
gp.compute_model(model, NUMPY)
before = mesh_of('shale')
sp_world = model.surface_points_copy.xyz     # input points in metres, T0..T7, B0..B5

# %%
# The figure shows both contacts, the 14 input points and the well.

# sphinx_gallery_start_ignore
CAMERA = [(-1000., -1800., 1100.), (620., 420., -300.), (0., 0., 1.)]
is_top = np.arange(len(LABELS)) < len(TOP_XY)
label_xyz = sp_world + np.where(is_top, 40., -40.)[:, None] * [0, 0, 1]


def new_plotter(title):
    """A 3D view with well W, axes in metres, a title and the page's camera."""
    plotter = pv.Plotter(window_size=(900, 600))
    plotter.add_mesh(pv.Line(WELL[0], WELL[-1]).tube(radius=8), color='#2a9d8f',
                     label='well W')
    plotter.show_grid(bounds=model.grid.extent, xtitle='x (m)', ytitle='y (m)',
                      ztitle='z (m)', font_size=10, fmt='%.0f', n_xlabels=3,
                      n_ylabels=3, n_zlabels=3, location='outer', color='grey')
    plotter.add_text(title, font_size=11)
    plotter.camera_position = CAMERA
    return plotter


def label_points(plotter):
    """Name the input points T0..T7 and B0..B5 in the 3D view."""
    plotter.add_point_labels(label_xyz, LABELS, font_size=12, point_size=1,
                             shape_opacity=.6, always_visible=True)


def scalar_bar(position_y, height=.5):
    """Placement of a vertical colorbar in the 3D view."""
    return dict(vertical=True, position_x=.8, position_y=position_y, height=height,
                fmt='%.2f' if height == .5 else '%.0f')


def panels(n, size, **kwargs):
    """A row of n panels at the given figure size (inches)."""
    return plt.subplots(1, n, figsize=size, **kwargs)
# sphinx_gallery_end_ignore

plotter = new_plotter('Contacts, input points and well W (numpy, float64)')
plotter.add_mesh(before, color='#d1495b', opacity=.6, label='top of sandstone')
plotter.add_mesh(mesh_of('sandstone'), color='#1b6ca8', opacity=.6,
                 label='base of sandstone')
plotter.add_points(sp_world, color='k', point_size=16, render_points_as_spheres=True,
                   label='input points')
label_points(plotter)
plotter.add_legend(bcolor='w', face='rectangle', size=(.25, .2), loc='lower right')
plotter.show()

# %%
# The PyTorch backend
# -------------------
# ``GemPyEngineConfig`` chooses the backend. With ``compute_grads=True`` PyTorch records
# every operation, so results carry a ``grad_fn``. Without it the engine runs under
# ``torch.no_grad()`` and nothing can be differentiated. The page uses float32: GPUs run
# it much faster than float64, and the check below shows it is accurate enough here.
#
# Two helpers read the result. ``well_field`` returns the scalar field along the well
# and the field value of each contact. ``crossing_z`` finds the depth where the field
# along the well reaches a value.

# %%
def well_field(solution=None):
    """Scalar field along the well and the field value of each contact."""
    level = (solution or model.solutions).octrees_output[0]
    fields = level.last_output_center.exported_fields
    slice_ = level.grid.custom_grid_slice
    return fields.scalar_field[slice_], fields.scalar_field_at_surface_points


def crossing_z(phi, value):
    """z (m) where phi crosses value, by linear interpolation between well samples."""
    difference = phi - value
    positive = difference > 0
    above = np.asarray(positive.detach().cpu() if torch.is_tensor(phi) else positive)
    i = int(np.flatnonzero(above[1:] != above[:-1])[0])
    weight = (value - phi[i]) / (phi[i + 1] - phi[i])
    return float(WELL_Z[i]) + weight * float(WELL_Z[i + 1] - WELL_Z[i])

# %%
# We compute the well twice: with numpy in float64 as reference, then with PyTorch in
# float32 with gradients.

# %%
configure(for_gradients=True)
gp.compute_model(model, NUMPY)
phi_np, levels_np = well_field()
z_np = crossing_z(phi_np, levels_np[0])

TORCH32 = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.PYTORCH,
    dtype=CHOICES['dtype'],
    compute_grads=True,
)
gp.compute_model(model, TORCH32)
phi_t, levels_t = well_field()

# %%
# The state of the engine and of the field after the PyTorch run.

# %%
pd.Series({
    'engine backend': BackendTensor.engine_backend.name,
    'engine dtype': str(BackendTensor.dtype),
    'torch grad mode': torch.is_grad_enabled(),
    'field dtype': str(phi_t.dtype),
    'field requires_grad': phi_t.requires_grad,
    'field grad_fn': type(phi_t.grad_fn).__name__,
}, name='value').to_frame()

# %%
# The two runs along the well: the largest difference of the field, and the depth of
# the top of the sandstone at W.

# %%
z_t = float(crossing_z(phi_t, levels_t[0]).detach())
pd.Series({
    'max |field float32 - field float64| along the well':
        f'{np.abs(phi_t.detach().cpu().numpy() - phi_np).max():.1e}',
    'field range (float64)': round(float(np.ptp(phi_np)), 2),
    'top of sandstone at W, numpy float64 (m)': round(z_np, 3),
    'top of sandstone at W, PyTorch float32 (m)': round(z_t, 3),
}, name='value').to_frame()

# %%
# The contact depths agree to the millimeter. On this unfaulted model float64 also runs;
# *With real data* gives a known limit that affects both.

# %%
# Gradients at chosen points
# --------------------------
# To differentiate, the surface point coordinates must be tensors with ``requires_grad``.
# We build the engine input from the model and replace its coordinates by our own leaf
# tensor in metres. The engine works in rescaled coordinates; the transform is a shift and
# one scale.

# %%
transform = model.input_transform
SHIFT = torch.tensor(transform.position, dtype=torch.float32)
SCALE = float(transform.scale[0])
SP_M = torch.tensor(sp_world, dtype=torch.float32)   # engine order: T0..T7, then B0..B5
rescaled = ((SP_M + SHIFT) * SCALE).cpu().numpy()
pd.Series({
    'isotropic scale': np.allclose(transform.scale, SCALE),
    'rotation': str(transform.rotation),
    'our rescaling matches GemPy': np.allclose(
        rescaled, model.surface_points_copy_transformed.xyz, atol=1e-6,
    ),
}, name='value').to_frame()

# %%
# ``run_engine`` computes the model from a tensor of points in metres and returns the
# field along the well and at each contact. Because ``sp_m`` is a leaf tensor with
# ``requires_grad``, the result can be differentiated with respect to it.

# %%
def run_engine(sp_m):
    """Compute with surface points sp_m (m); field along W and at each contact."""
    engine_input = interpolation_input_from_structural_frame(model)
    engine_input.surface_points.sp_coords = (sp_m + SHIFT) * SCALE
    solution = gempy_engine.compute_model(
        interpolation_input=engine_input,
        options=model.interpolation_options,
        data_descriptor=model.input_data_descriptor,
    )
    return well_field(solution)

# %%
# The gradient of the field at three depths of W, with respect to the z of every input
# point. Each depth takes one backward pass.

# %%
sp_m = SP_M.clone().requires_grad_(True)
phi, contact_values = run_engine(sp_m)
CHOSEN_Z = (-120., -180., -330.)          # three depths in the well
rows = [WELL_Z.tolist().index(z) for z in CHOSEN_Z]
jacobian = np.stack([
    torch.autograd.grad(phi[r], sp_m, retain_graph=True)[0][:, 2].cpu().numpy()
    for r in rows
])

# %%
# Each row is the gradient of the field at one depth of W. The three rows look alike,
# and T6 matters most. Many points, such as T3, shift the field and the value of the
# contact together. Their effects cancel in the depth of the contact, computed next.

fig, ax = plt.subplots()
limit = np.abs(jacobian).max()
image = ax.imshow(jacobian * 1e3, cmap='RdBu_r', vmin=-limit * 1e3, vmax=limit * 1e3,
                  aspect='auto')
ax.set(
    xticks=range(len(LABELS)), xticklabels=LABELS, yticks=range(3),
    yticklabels=[f'z = {z:g} m' for z in CHOSEN_Z],
    xlabel='input point (T: top of sandstone, B: base)',
    ylabel='point in well W',
    title='Gradient of the field at three depths of W, per input point z',
)
_ = fig.colorbar(image, ax=ax, label='d field / d z (10$^{-3}$ per m)')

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
pd.Series({
    'from the field (m)': round(float(depth.detach()), 2),
    'on the mesh, 4 octree levels (m)': round(float(mesh_z), 2),
}, name='top of sandstone at W').to_frame()

# %%
# The field along the well, the field values of the two contacts and the depths where
# the field reaches them.

# %%
fig, ax = plt.subplots()
ax.plot(phi_np, WELL_Z, color='k', lw=2, label='scalar field along W (numpy)')
for name, color, value in (('top', '#d1495b', levels_np[0]),
                           ('base', '#1b6ca8', levels_np[1])):
    z = crossing_z(phi_np, value)
    ax.axvline(value, color=color, ls='--', lw=1.2,
               label=f'field value of the {name} of sandstone')
    ax.plot(value, z, 'o', color=color, ms=9,
            label=f'{name} of sandstone: z = {z:.1f} m')
ax.scatter(phi_np[rows], CHOSEN_Z, marker='s', color='#2a9d8f', zorder=3,
           label='the three chosen depths')
ax.set(xlabel='scalar field (-)', ylabel='z (m)', title='Scalar field along well W')
_ = ax.legend(loc='lower right')

# %%
# Sensitivity of the depth to every input point
# ---------------------------------------------
# One backward pass gives the derivative of the depth with respect to all 42 coordinates.
# The scale is isotropic, so the derivatives are in metres per metre. A value of 0.5 means:
# raise the point 1 m, the contact at W rises 0.5 m.

# %%
sensitivity = torch.autograd.grad(depth, sp_m)[0].cpu().numpy()
order = np.argsort(-np.abs(sensitivity[:, 2]))
top6 = order[:6]
print(f'sum of d depth/dz over all points: {sensitivity[:, 2].sum():.3f}')
pd.DataFrame({
    'x (m)': sp_world[top6, 0],
    'y (m)': sp_world[top6, 1],
    'd depth / dx': sensitivity[top6, 0],
    'd depth / dy': sensitivity[top6, 1],
    'd depth / dz': sensitivity[top6, 2],
}, index=[LABELS[k] for k in top6]).rename_axis('point').round(3)

# %%
# The sum is close to 1: raising every point by 1 m raises the contact by about 1 m. We
# check the two largest values with finite differences in numpy float64. Each moves the
# point 2 m up and down in the model and computes again.

# %%
def numpy_depth(k, dz):
    """Top of sandstone at W (m) with point k raised by dz (m), numpy float64."""
    set_z(k, sp_world[k, 2] + dz)
    gp.compute_model(model, NUMPY)
    set_z(k, sp_world[k, 2])
    phi_k, values_k = well_field()
    return crossing_z(phi_k, values_k[0])


checks = []
for k in order[:2]:
    finite = (numpy_depth(k, 2.) - numpy_depth(k, -2.)) / 4.
    checks.append((LABELS[k], sensitivity[k, 2], finite))
pd.DataFrame(
    checks, columns=['point', 'autograd float32', 'finite difference float64'],
).set_index('point').round(4)

# %%
# The derivative of the depth with respect to the z of each point, on a map of the
# points and as bars for every coordinate.

# sphinx_gallery_start_ignore
def decorate_sensitivity(fig, ax_map, ax_bar, dots):
    """Labels, limits, legends, colorbar and title of the sensitivity figure."""
    for (x, y), label in zip(sp_world[:, :2], LABELS):
        ax_map.annotate(label, (x, y), xytext=(8, 8), textcoords='offset points')
    ax_map.set(xlim=(0, 1000), ylim=(0, 1000), aspect='equal', xlabel='x (m)',
               ylabel='y (m)', title='Input points colored by d depth / d z')
    ax_map.legend(loc='lower center')
    fig.colorbar(dots, ax=ax_map, label='d depth / d z (m per m)')
    ax_bar.set(xticks=positions, xticklabels=LABELS, xlabel='input point',
               ylabel='derivative (m per m)', title='Every coordinate of every point')
    ax_bar.legend(loc='upper right')
    fig.suptitle('Sensitivity of the top of sandstone at W '
                 f'({float(depth.detach()):.1f} m) to the input points')
# sphinx_gallery_end_ignore

fig, (ax_map, ax_bar) = panels(2, (11, 4.6), width_ratios=(1, 1.3))
limit = np.abs(sensitivity[:, 2]).max()
dots = ax_map.scatter(*sp_world[:, :2].T, c=sensitivity[:, 2], cmap='RdBu_r',
                      vmin=-limit, vmax=limit, s=160, edgecolors='k')
ax_map.plot(well_x, well_y, '*', color='#2a9d8f', ms=18, mec='k', label='well W')
positions = np.arange(len(LABELS))
for offset, axis, color in ((-.25, 0, '#9aa5b1'), (0., 1, '#e9c46a'),
                            (.25, 2, '#d1495b')):
    ax_bar.bar(positions + offset, sensitivity[:, axis], width=.25, color=color,
               label=f'd depth / d {"xyz"[axis]}')
ax_bar.axhline(0, color='k', lw=.8)
decorate_sensitivity(fig, ax_map, ax_bar, dots)

# %%
# T6 and T1 dominate. B3 and T2 have negative values: raising them lowers the contact at
# W, through the shape of the fold. In 3D, the points colored by the same derivative.

# %%
name = 'd depth / d z (m per m)'
plotter = new_plotter('Which points control the top of sandstone at W (green tube)')
plotter.add_mesh(before, color='#d1495b', style='wireframe', opacity=.3)
points = pv.PolyData(sp_world)
points[name] = sensitivity[:, 2]
spheres = points.glyph(geom=pv.Sphere(radius=24), scale=False, orient=False)
plotter.add_mesh(spheres, scalars=name, cmap='RdBu_r', clim=(-limit, limit),
                 ambient=.5, diffuse=.5,   # shaded: white spheres stay visible
                 scalar_bar_args=scalar_bar(position_y=.2))
label_points(plotter)
plotter.show()

# %%
# Moving one point to match the well
# ----------------------------------
# Suppose W logs the top of the sandstone at a depth the model misses. We move only the
# most sensitive point, and only in z. Each step computes the misfit squared, its
# gradient, and moves the point down that gradient. First, the variables of the descent.

# %%
gp.compute_model(model, TORCH32)     # the finite differences set the engine to numpy
k = order[0]
z_k = SP_M[k, 2].clone().requires_grad_(True)
one_hot = torch.zeros_like(SP_M)
one_hot[k, 2] = 1.
history = []
print(f'moving {LABELS[k]}; target {CHOICES["target_contact_z_m"]:g} m')

# %%
# Each step runs the model with the moved point, takes the depth of the contact at W,
# computes the misfit squared and its gradient, and updates the point.

# %%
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
pd.DataFrame(
    history, columns=['z of point (m)', 'contact at W (m)', 'misfit (m2)'],
).rename_axis('step').round(2)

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

# %%
pd.Series({
    f'{LABELS[k]} before (m)': round(float(old_z), 2),
    f'{LABELS[k]} after (m)': round(float(history[-1, 0]), 2),
    'top of sandstone at W, numpy float64 (m)': round(
        crossing_z(phi_check, values_check[0]), 2),
    'target in W (m)': CHOICES['target_contact_z_m'],
}, name='value').to_frame()

# %%
# The descent per step, and two sections of the top of the sandstone before and after:
# through the well and through the moved point.

# sphinx_gallery_start_ignore
def decorate_descent(fig, ax_steps, ax_well, ax_point):
    """Labels, limits, markers, legends and title of the descent figure."""
    ax_steps.set(xlabel='gradient-descent step', ylabel='z (m)',
                 title=f'Contact at W per step (learning rate {CHOICES["learning_rate"]:g})')
    for ax, y, title in ((ax_well, well_y, 'through well W'),
                         (ax_point, sp_world[k, 1], f'through {LABELS[k]}')):
        ax.set(xlim=(0, 1000), ylim=(-340, -140), xlabel='x (m)', ylabel='z (m)',
               title=f'Section y = {y:g} m, {title}')
    ax_well.axvline(well_x, color='#2a9d8f', lw=2, label='well W')
    ax_well.plot(well_x, CHOICES['target_contact_z_m'], '*', color='k', ms=14,
                 label='target in W')
    ax_point.plot(sp_world[k, 0], old_z, 'o', mfc='w', mec='k', mew=1.5, ms=9,
                  label=f'{LABELS[k]} before')
    ax_point.plot(sp_world[k, 0], history[-1, 0], 'o', color='k', ms=9,
                  label=f'{LABELS[k]} after')
    for ax, loc in ((ax_steps, 'upper right'), (ax_well, 'lower center'),
                    (ax_point, 'lower center')):
        ax.legend(loc=loc)
    fig.suptitle('Top of the sandstone during and after '
                 f'{CHOICES["descent_steps"]} steps of gradient descent')
# sphinx_gallery_end_ignore

fig, (ax_steps, ax_well, ax_point) = panels(3, (12, 4.2), width_ratios=(.7, 1, 1))
ax_steps.plot(history[:, 1], 'o-', color='#d1495b', label='top of sandstone at W')
ax_steps.axhline(CHOICES['target_contact_z_m'], color='k', ls='--', label='target in W')
for ax, y in ((ax_well, well_y), (ax_point, sp_world[k, 1])):
    for mesh, style, label in ((before, '--', 'before'), (after, '-', 'after')):
        cut = mesh.slice(normal='y', origin=(0., y, 0.))
        for n, segment in enumerate(cut.points[cut.lines.reshape(-1, 3)[:, 1:]]):
            ax.plot(segment[:, 0], segment[:, 2], style, color='#d1495b', lw=2,
                    label=f'top of sandstone, {label}' if n == 0 else None)
decorate_descent(fig, ax_steps, ax_well, ax_point)

# %%
# In 3D, the surface after the change is colored by its distance to the surface before.

# %%
distance = after.compute_implicit_distance(before)['implicit_distance']
after['distance to before (m)'] = np.abs(distance)
plotter = new_plotter('Top of sandstone after the change (wireframe: before)')
plotter.add_mesh(before, color='grey', style='wireframe', opacity=.5, label='before')
plotter.add_mesh(after, scalars='distance to before (m)', cmap='viridis',
                 lighting=False, scalar_bar_args=scalar_bar(.4, height=.45))
moved = np.array([[*sp_world[k, :2], old_z], [*sp_world[k, :2], history[-1, 0]]])
plotter.add_points(moved, color='k', point_size=16, render_points_as_spheres=True,
                   label=f'{LABELS[k]}, moved')
target = [[well_x, well_y, CHOICES['target_contact_z_m']]]
plotter.add_points(np.array(target), color='#f2b705', point_size=18,
                   render_points_as_spheres=True, label='target in W')
plotter.add_legend(bcolor='w', face='rectangle', size=(.25, .18), loc='lower right')
plotter.show()

# %%
# Which input matters most
# ------------------------
# A gradient says how much the depth moves per unit change of an input. It does not say
# which input to improve first: a point may be very influential and also well known. The
# first-order estimate multiplies each gradient by how wrong that input may be, and
# squares the product. For independent inputs the variance of the depth is
# the sum of these squares, and each term is that input's share. The section needs the
# PyTorch backend, so it comes before the engine is restored.
#
# The descent moved the point of T6 in the model's table. First we put it back and run
# the gradient set-up again.

# %%
set_z(k, old_z)
configure(for_gradients=True)
gp.compute_model(model, TORCH32)
phi_0, values_0 = well_field()
well_depth = float(crossing_z(phi_0, values_0[0]).detach())
print(f'top of sandstone at W, original inputs: {well_depth:.2f} m')

# %%
# The orientations are inputs too. The model has one per element, both pointing straight
# up. ``run_engine_all`` is ``run_engine`` with a second leaf tensor ``g``, the
# orientation vectors as the engine holds them. As with the points, the result can be
# differentiated with respect to both tensors.

# %%
G0 = torch.tensor(model.orientations_copy_transformed.grads, dtype=torch.float32)


def run_engine_all(sp_m, g):
    """Like run_engine, with the orientation vectors g (one row per orientation)."""
    engine_input = interpolation_input_from_structural_frame(model)
    engine_input.surface_points.sp_coords = (sp_m + SHIFT) * SCALE
    engine_input.orientations.dip_gradients = g
    solution = gempy_engine.compute_model(
        interpolation_input=engine_input,
        options=model.interpolation_options,
        data_descriptor=model.input_data_descriptor,
    )
    return well_field(solution)


# %%
# We differentiate the depth at W with respect to the points and the orientations in one
# call, and check that the point gradients are the ones found before.

# %%
sp_m = SP_M.clone().requires_grad_(True)
g = G0.clone().requires_grad_(True)
phi, contact_values = run_engine_all(sp_m, g)
depth = crossing_z(phi, contact_values[0])
d_sp, d_g = (t.cpu().numpy() for t in torch.autograd.grad(depth, [sp_m, g]))
pd.Series({
    'orientation vectors': G0.cpu().numpy().round(3).tolist(),
    'point gradients equal the earlier ones': np.allclose(d_sp, sensitivity, atol=1e-3),
}, name='value').to_frame()

# %%
# ``d_g`` holds the derivative of the depth with respect to the three components of
# each orientation vector. Both vectors are vertical, so tilting a pole by an angle
# theta (degrees) changes its horizontal components ``(G_x, G_y)`` by
# ``theta * pi / 180`` in the direction of the tilt, and the largest change of depth per
# degree is ``pi / 180`` times the length of ``(d depth / d G_x, d depth / d G_y)``. The
# derivative with respect to ``G_z`` is a change of the vector's length, not of its
# direction; a tilt of a unit vector leaves it unchanged to first order, so we ignore it.

# %%
per_degree = np.pi / 180. * np.linalg.norm(d_g[:, :2], axis=1)
pd.DataFrame({
    'd depth / d G_x': d_g[:, 0], 'd depth / d G_y': d_g[:, 1],
    'd depth / d G_z': d_g[:, 2], 'depth change per degree of tilt (m)': per_degree,
}, index=['shale (top)', 'sandstone (base)']).round(3)

# %%
# This holds for vertical orientations only; the page does not check other dips.
#
# Uncertainty of each input
# -------------------------
# The standard deviations below are assumptions, not measurements. Points on the top (T)
# are assumed well located; points on the base (B) were picked from a seismic-like
# image and are assumed poor. All errors are independent and normal. A tilt acts in a
# random direction.

# %%
SIGMA = dict(
    top_xy_m=5., top_z_m=2., base_xy_m=25., base_z_m=15., tilt_deg=5.,
)
pd.Series(SIGMA, name='assumed standard deviation').to_frame()

# %%
# For a point, the contribution is
# ``sqrt((d/dx * sigma_xy)**2 + (d/dy * sigma_xy)**2 + (d/dz * sigma_z)**2)``; for an
# orientation, the change per degree times ``tilt_deg / sqrt(2)``. A tilt of ``tilt_deg``
# in a random direction puts, on average, only ``tilt_deg / sqrt(2)`` along the direction
# the depth is most sensitive to; the other half of the variance goes into the direction
# it does not respond to. The table ranks the 16 inputs by their share of the variance
# of the depth.

# %%
def point_rows(sigma):
    """One row per surface point: gradient, assumed sigma and contribution."""
    rows = []
    for i, label in enumerate(LABELS):
        kind = 'top' if label.startswith('T') else 'base'
        s_xy, s_z = sigma[f'{kind}_xy_m'], sigma[f'{kind}_z_m']
        contribution = np.sqrt(((d_sp[i, :2] * s_xy) ** 2).sum() + (
            d_sp[i, 2] * s_z) ** 2)
        rows.append((label, f'{kind} point', np.linalg.norm(d_sp[i]), 'm per m',
                     f'{s_xy:g} m xy, {s_z:g} m z', contribution))
    return rows


# %%
# The two orientations get rows of the same form, with the change per degree of tilt as
# their gradient.

# %%
def orientation_rows(sigma):
    """One row per orientation."""
    rows = []
    for name, change in zip(('orientation shale', 'orientation sandstone'), per_degree):
        rows.append((name, 'orientation', change, 'm per degree',
                     f'{sigma["tilt_deg"]:g} deg',
                     change * sigma['tilt_deg'] / np.sqrt(2)))
    return rows


# %%
# Together they make the ranking. The variances of independent inputs add, so the root
# of the sum of squares is the standard deviation of the depth.

# %%
def ranking(sigma):
    """Inputs ranked by the first-order variance of the depth at W they contribute."""
    columns = ['input', 'type', 'gradient', 'unit', 'sigma', 'contribution (m)']
    table = pd.DataFrame(point_rows(sigma) + orientation_rows(sigma),
                         columns=columns).set_index('input')
    variance = table['contribution (m)'] ** 2
    table['share'] = variance / variance.sum()
    return table.sort_values('share', ascending=False)


ranked = ranking(SIGMA)
linear_std = float(np.sqrt((ranked['contribution (m)'] ** 2).sum()))
print(f'linearised standard deviation of the depth at W: {linear_std:.2f} m')
ranked.round(3)

# %%
# The shares of the variance, by input and by type of input.

# %%
colors = {'top point': '#9aa5b1', 'base point': '#e9c46a', 'orientation': '#d1495b'}
fig, ax = plt.subplots()
plot = ranked.iloc[::-1]
ax.barh(plot.index, plot['share'] * 100, color=[colors[t] for t in plot['type']])
ax.set(xlabel='share of the variance of the depth at W (%)', ylabel='input',
       title=f'Which input matters most (linearised std {linear_std:.1f} m)')
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
_ = ax.legend(handles, colors, loc='lower right')

# %%
by_type = ranked.groupby('type')['share'].sum().mul(100).round(1)
points = ranked[ranked['unit'] == 'm per m']
print(f'point with the largest gradient: {points["gradient"].idxmax()}; '
      f'point with the largest contribution: {points.index[0]}',
      f'share by type of input (%): {by_type.to_dict()}',
      sep='\n')

# %%
# The largest gradient is not always the largest contributor, because a contribution is
# the gradient times the uncertainty. Among the points, T6 has the largest gradient
# (0.54 m per m), but B3 contributes more (2.2 m against 1.3 m): its gradient is four
# times smaller and its sigma is several times larger. B3, the tilt of the shale
# orientation and B1 come out about equal, at roughly 29 %, 28 % and 25 % of the
# variance, and together they cause about 80 % of it. By type, the base points carry
# about 55 %, the orientations 31 % and the top points 14 %. In this model, the inputs to
# re-measure first are these three. The numbers hold for the sigmas assumed above, not
# for the data of a real project.

# %%
# Check with a Monte Carlo run
# ----------------------------
# The first-order estimate is linear. To check it, we draw 200 realisations of all inputs
# from the same distributions, compute each with numpy in float64 on the well grid, and
# read the depth. Points move with ``gp.modify_surface_points``; the orientations are
# set through their pole-vector components ``G_x``, ``G_y``, ``G_z`` in each element's
# table (the helper ``set_orientation`` below). A tilt ``t`` in direction ``a`` gives the unit vector
# ``(sin t cos a, sin t sin a, cos t)``.
# :ref:`sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py` shows the same
# method on a whole model.

# %%
rng = np.random.default_rng(7)
is_top_pt = np.arange(len(LABELS)) < len(TOP_XY)
sigma_xy = np.where(is_top_pt, SIGMA['top_xy_m'], SIGMA['base_xy_m'])
sigma_z = np.where(is_top_pt, SIGMA['top_z_m'], SIGMA['base_z_m'])
# shale and sandstone; the third element, the basement, has no orientation
elements = model.structural_frame.structural_elements[:2]


def set_orientation(element, tilt_deg, azimuth):
    """Set the orientation vector of an element to a tilt from vertical (degrees)."""
    t = np.radians(tilt_deg)
    for component, value in (('G_x', np.sin(t) * np.cos(azimuth)),
                             ('G_y', np.sin(t) * np.sin(azimuth)), ('G_z', np.cos(t))):
        element.orientations.data[component][0] = value


# %%
# One realisation moves every point and tilts both orientations.

# %%
def draw_inputs():
    """Write one random draw of all inputs into the model."""
    gp.modify_surface_points(
        model,
        X=sp_world[:, 0] + rng.normal(0, 1, len(LABELS)) * sigma_xy,
        Y=sp_world[:, 1] + rng.normal(0, 1, len(LABELS)) * sigma_xy,
        Z=sp_world[:, 2] + rng.normal(0, 1, len(LABELS)) * sigma_z,
    )
    for element_ in elements:
        set_orientation(element_, rng.normal(0, SIGMA['tilt_deg']),
                        rng.uniform(0, 2 * np.pi))


# %%
# Each of the 200 draws is computed and its depth at W is read. Afterwards the model
# gets its original inputs back.

# %%
mc_depth = []
for _ in range(200):
    draw_inputs()
    gp.compute_model(model, NUMPY)
    phi_r, values_r = well_field()
    mc_depth.append(crossing_z(phi_r, values_r[0]))
mc_depth = np.array(mc_depth)

# the inputs go back to their original values
gp.modify_surface_points(model, X=sp_world[:, 0], Y=sp_world[:, 1], Z=sp_world[:, 2])
for element_ in elements:
    set_orientation(element_, 0., 0.)

# %%
pd.Series({
    'linearised std (m)': round(linear_std, 2),
    'Monte Carlo std (m)': round(float(mc_depth.std(ddof=1)), 2),
    'Monte Carlo mean minus original depth (m)': round(float(
        mc_depth.mean() - well_depth), 2),
    'realisations': len(mc_depth),
}, name='depth at W').to_frame()

# %%
# The histogram of the 200 depths with the normal curve of the linear estimate.

# %%
fig, ax = plt.subplots()
ax.hist(mc_depth, bins=20, density=True, color='#9aa5b1', edgecolor='k',
        label='Monte Carlo (float64)')
x = np.linspace(mc_depth.min(), mc_depth.max(), 200)
ax.plot(x, np.exp(-.5 * ((x - well_depth) / linear_std) ** 2)
        / (linear_std * np.sqrt(2 * np.pi)), color='#d1495b', lw=2,
        label='linear estimate (float32 gradients)')
ax.axvline(well_depth, color='k', ls='--', label='original depth')
ax.set(xlabel='top of sandstone at W (m)', ylabel='density (1/m)',
       title='Depth at W under input uncertainty')
_ = ax.legend(loc='upper left')

# %%
# The linear estimate and the Monte Carlo run give 4.1 m and 4.2 m, which agree within
# the sampling error of about 5 % that 200 realisations leave in the Monte Carlo standard
# deviation. The Monte Carlo mean depth differs from the original depth by a small
# fraction of the 4 m spread, so the response is close to linear. Both halves use the same error model, a tilt of 5 degrees in a random
# direction. The gradients are float32 and taken at the original inputs, and the Monte
# Carlo run is float64, so no exact agreement is claimed. The ranking is what matters here.
#
# The linear estimate fails when the sigmas are large against the wavelength of the fold,
# because the gradients change over the range of the inputs, or when a contact lies near
# the end of the well: if a perturbed contact leaves the 0 to -600 m well, no crossing
# is found and ``crossing_z`` raises an ``IndexError``. Larger sigmas make this more likely.
#
# Gravity is different. With the PyTorch backend the gradients of ``sol.gravity`` exist
# with respect to the densities only: the voxel ids pass through a rounding that
# blocks the gradient, and ``torch.autograd.grad(..., allow_unused=True)`` returns
# ``None`` for the surface points. The sensitivity of the gravity to geometry needs forward
# runs of perturbed geometries; :ref:`sphx_glr_how_to_questions_d04_gravity_profile.py`
# compares two interpretations this way.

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
        delattr(torch, name)         # functions the engine added; keep submodules
for name, value in SAVED_TORCH.items():
    setattr(torch, name, value)      # functions the engine replaced
restored = all(vars(torch).get(n) is v for n, v in SAVED_TORCH.items())
pd.Series({
    'engine backend': BackendTensor.engine_backend.name,
    'engine dtype': str(BackendTensor.dtype),
    'torch grad mode': torch.is_grad_enabled(),
    'torch functions restored': restored,
}, name='value').to_frame()

# %%
# Choices made here
# -----------------
# * A synthetic anticline with 8 points on the top and 6 on the base of the sandstone.
# * The contact depth comes from linear interpolation of the field between 2 m samples.
# * PyTorch in float32 for gradients; numpy in float64 for figures and checks.
# * Gradient descent moves one point in z, with learning rate 1 for 6 steps.
# * Assumed standard deviations for the ranking: top points 5 m in x and y and 2 m in z;
#   base points 25 m in x and y and 15 m in z; both orientations 5 degrees of tilt. They
#   are invented for the example. The Monte Carlo check draws 200 realisations with a
#   fixed seed.

# %%
# With real data
# --------------
# * The sigmas come from the data: a measurement error of a compass, the positional error of
#   a pick on a map or section. Correlated errors, such as one wrong velocity model
#   shifting every pick, break the independence assumed in the ranking.
# * Many wells and many points call for an optimizer such as ``torch.optim.Adam`` and a
#   misfit summed over wells. Move several points, or orientations, together.
# * A good fit to a few wells is not a unique model. Bayesian inference gives the spread
#   of models that fit; it is the subject of
#   `gempy_probability <https://github.com/gempy-project/gempy_probability>`_, not this page.
# * In this engine version PyTorch can fail on a faulted model that already holds a
#   solution, in the warm start of the solver. This page's model has no faults.
# * Gradients are local. Large moves change which points matter; recompute them.
#
# For the same kind of uncertainty by sampling instead of gradients, see
# :ref:`sphx_glr_how_to_questions_g07_fault_crossing_probability.py`.

# %%
# Exercises
# ---------
# * Move the two most sensitive points together. Does the descent need fewer steps?
# * Differentiate the thickness of the sandstone at W. Which base points matter?
# * Make the B points as precise as the T points. Which input leads now?
# * Multiply all sigmas by 4. Does the Monte Carlo std still follow the linear estimate?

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
for package in ("gempy", "gempy_engine", "torch", "numpy", "matplotlib", "pyvista"):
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
