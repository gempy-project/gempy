"""
Gaussian simulation
===================

A Gaussian random field is a property that varies smoothly in space, with a chosen
covariance. This page draws unconditional Gaussian fields inside one unit of a GemPy
model. It covers the covariance model, its length scale and anisotropy, the finite
feature basis, seeds, and the statistics of many realizations. Simulations like these
carry the spatial uncertainty of grades, porosity or density into every later step.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the example model, the coordinates and
                       ``GaussianFieldSimulator``), ``torch`` (the simulator's arrays),
                       ``scipy`` (the graph behind the coordinates), ``matplotlib``
                       (2D figures), ``pyvista`` (3D figures)
   :Maturity: beta
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_f_interpolation_a01_kriging.py` fills the units of a model
   with GSTools. :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py`
   explains the geological distance used in the last section.
"""

# %%
# A folded unit to fill
# ---------------------
# The model is the small anticline of the geological-space pages: two horizons over a
# basement, 100 m by 40 m by 100 m. We fill the ``lower`` unit, 30 m thick. Small
# helpers draw x-z sections and 3D cell views. Simulated values come back on the full
# grid, in C order over ``(nx, ny, nz)``, with NaN outside the unit. The figure is the
# section at mid y: the ``lower`` unit in its color, the others faded, and the window of
# every later section dashed.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)

CHOICES = dict(
    resolution=(50, 12, 50), unit='lower',      # cells of 2 m x 3.3 m x 2 m
    length_scale_m=6.,          # L of the covariance, the page's main field
    n_frequencies=512,          # size of the finite feature basis
    basis_seed=0, seed=7,       # draw the basis frequencies, then the realizations
    realizations=200,           # for the statistics
    anisotropy_ratio=4,         # horizontal range / vertical range in the anisotropy section
)
print('\n'.join(f"{name:<18} {value}" for name, value in CHOICES.items()))
model = make_geological_model('folded', resolution=CHOICES['resolution'])
L, F, SEED, RATIO = (CHOICES[key] for key in ('length_scale_m', 'n_frequencies', 'seed', 'anisotropy_ratio'))
shape, extent = tuple(int(n) for n in model.grid.dense_grid.resolution), np.asarray(model.grid.dense_grid.extent)
spacing = (extent[1::2] - extent[::2]) / shape
J = shape[1] // 2                                    # the section of every 2D figure
y_section = extent[2] + (J + .5) * spacing[1]
XZ = extent[[0, 1, 4, 5]]


def show_section(ax, values, title, clim=(-2.5, 2.5), cmap='RdBu_r'):
    """The x-z section at y_section of a full-grid field, unit outline in black."""
    values = np.asarray(values, float).reshape(shape)[:, J, :].T
    image = ax.imshow(values, origin='lower', extent=XZ, cmap=cmap, vmin=clim[0], vmax=clim[1],
                      interpolation='nearest')
    ax.contour(np.isfinite(values), levels=[.5], origin='lower', extent=XZ, colors='k', linewidths=.8)
    ax.set(xlabel='x (m)', ylabel='z (m)', title=title, ylim=(26, 80), aspect='equal')
    return image


def panels(fields, titles, suptitle, rows=1):
    """Sections side by side (``rows`` rows) with one shared color bar."""
    cols = len(fields) // rows
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols + 1.2, 2.2 * rows + .6), sharex=True, sharey=True,
                             layout='constrained', squeeze=False)
    for ax, values, title in zip(axes.flat, fields, titles):
        image = show_section(ax, values, title)
        ax.label_outer()
    fig.colorbar(image, ax=axes, shrink=.8, label='simulated value (standard units)')
    fig.suptitle(suptitle)
    return axes


def cell_grid(values, offset=(0., 0., 0.)):
    """PyVista cells of the unit holding one field; other cells removed."""
    image = pv.ImageData(dimensions=np.array(shape) + 1, spacing=spacing, origin=extent[::2] + offset)
    image.cell_data['value'] = np.nan_to_num(np.asarray(values, float).reshape(shape), nan=-99.).ravel(order='F')
    return image.threshold(-98., scalars='value')


def finish(plotter, title, camera, focus):
    """Title, axes, an explicit camera, then show."""
    plotter.add_title(title, font_size=11)
    plotter.show_axes()
    plotter.camera_position = [camera, focus, (0, 0, 1)]
    plotter.show()


BAR = dict(title='Value (std. units)', vertical=True, position_x=.84, position_y=.25, width=.05, height=.5,
           fmt='%.1f', n_labels=3)
elements = model.structural_frame.structural_elements
lith = model.solutions.raw_arrays.lith_block.reshape(shape)[:, J, :].T        # unit ids 1, 2, 3 from the top
chosen = lith == 1 + [e.name for e in elements].index(CHOICES['unit'])
fig, ax = plt.subplots(figsize=(7.5, 5.4), layout='constrained')
ax.imshow(lith, origin='lower', extent=XZ, alpha=np.where(chosen, 1., .3), interpolation='nearest',
          cmap=matplotlib.colors.ListedColormap([e.color for e in elements]))
for e in elements:
    ax.fill([], [], color=e.color, alpha=1. if e.name == CHOICES['unit'] else .3, label=f"'{e.name}'")
ax.contour(chosen, levels=[.5], origin='lower', extent=XZ, colors='k', linewidths=.8)
ax.plot([0, 100, 100, 0, 0], [26, 26, 80, 80, 26], 'k--', lw=1, label='window of later sections')
ax.set(xlabel='x (m)', ylabel='z (m)', aspect='equal',
       title=f"The folded model, section y = {y_section:.1f} m, '{CHOICES['unit']}' unit highlighted")
_ = ax.legend(loc='lower right', fontsize=9)

# %%
# The covariance model
# --------------------
# ``GaussianCovariance`` is the Gaussian model ``C(h) = variance * exp(-h^2 / (2 L^2))``.
# ``L`` is a length scale, not a range: the covariance drops to 5 % at about
# ``2.45 L``. GSTools writes ``exp(-(pi/4) (h/len_scale)^2)``, so its ``len_scale``
# is ``1.25 L``. The fields here have mean 0 and variance 1; rescale them for a real property.

# %%
h = np.linspace(0., 40., 200)
fig, ax = plt.subplots(figsize=(7.5, 4.2), layout='constrained')
for scale, color in zip((3., L, 12.), ('tab:green', 'tab:blue', 'tab:purple')):
    ax.plot(h, GaussianCovariance(length_scale=scale)(h), color=color, label=f'L = {scale:g} m')
    ax.axvline(np.sqrt(2 * np.log(20)) * scale, color=color, ls=':', lw=1)
ax.axhline(.05, color='grey', ls='--', lw=.8, label='5 % of the variance')
ax.set(xlabel='separation h (m)', ylabel='covariance C(h) (standard units squared)',
       title='Gaussian covariance for three length scales (dotted: practical range)')
_ = ax.legend()

# %%
# Euclidean coordinates for the unit
# ----------------------------------
# The simulator draws values at a list of points, one per unit cell, given their
# coordinates. Here the coordinates are plain x, y, z in meters. With
# ``anisotropy_ratio=1`` the metric is isotropic, and ``from_constant_metric`` returns
# the cell centers, shifted to their mean. Distances in them are Euclidean.

# %%
metric = GeologicalMetricField.from_gempy(model, CHOICES['unit'], anisotropy_ratio=1)
graph = AnisotropicGraph.from_metric(metric)
euclidean = GeologicalEmbedding.from_constant_metric(graph)
print(f"{len(euclidean.coordinates)} unit cells, {len(np.unique(euclidean.component_ids))} connected piece(s), "
      f"coordinate span (m): {np.ptp(euclidean.coordinates, axis=0).round(1)}")
print("equal to centered cell centers:", np.allclose(
    euclidean.coordinates, graph.positions - graph.positions.mean(axis=0), atol=1e-4))

# %%
# One realization
# ---------------
# ``GaussianFieldSimulator`` takes the coordinates and the covariance. ``simulate``
# returns a ``torch`` tensor of shape ``(realizations, cells)``. ``to_grid`` puts one
# realization back on the model grid. The 3D view cuts the same realization open at the
# section: the field is continuous in all three directions, including y.

# %%
simulator = GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=L), n_frequencies=F,
                                   basis_seed=CHOICES['basis_seed'])
first = simulator.simulate(realizations=1, seed=SEED)
field = first.to_grid(0)
print(f"values: {tuple(first.values.shape)}, grid: {field.shape}, "
      f"range {np.nanmin(field):.2f} to {np.nanmax(field):.2f}")
fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
image = show_section(ax, field, f'One realization, L = {L:g} m, section y = {y_section:.1f} m')
_ = fig.colorbar(image, ax=ax, shrink=.8, label='simulated value (standard units)')
unit_cells = cell_grid(field)
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(unit_cells.clip(normal='y', origin=(0., 20., 0.), invert=False, crinkle=True),
                 scalars='value', cmap='RdBu_r', clim=(-2.5, 2.5), lighting=False,
                 scalar_bar_args=BAR)
plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=12, n_xlabels=3, n_ylabels=2,
                    n_zlabels=3, fmt='%.0f', location='outer')
finish(plotter, f"One realization in the '{CHOICES['unit']}' unit, cut at y = 20 m",
       (-75., -150., 140.), (50., 30., 50.))

# %%
# The length scale
# ----------------
# The basis frequencies are random draws divided by ``L``. With the same seeds, a
# larger ``L`` gives the same pattern stretched about the center of the unit. Only
# the size of the patches changes.

# %%
scales = (3., L, 12.)
_ = panels([GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=scale), n_frequencies=F)
            .simulate(seed=SEED).to_grid(0) for scale in scales], [f'L = {scale:g} m' for scale in scales],
           f'Same seeds, three length scales, section y = {y_section:.1f} m')

# %%
# Anisotropy
# ----------
# Anisotropy is a stretch of the coordinates. A metric with a vertical normal
# everywhere and ``anisotropy_ratio`` 4 divides x and y by 4. The covariance then
# reaches ``4 L`` horizontally and ``L`` vertically. This direction is fixed: it
# ignores the fold. In 3D, cells above one standard deviation form high-value bodies:
# compact when isotropic, flat sheets (long in x and y, thin in z) when anisotropic.

# %%
flat_metric = GeologicalMetricField.from_gradients(metric.positions, np.tile([0., 0., 1.], (len(metric.positions), 1)),
                                                   metric.active_mask.reshape(shape), anisotropy_ratio=RATIO)
flat = GeologicalEmbedding.from_constant_metric(AnisotropicGraph.from_metric(flat_metric))
print("coordinate span (m):", np.ptp(flat.coordinates, axis=0).round(1), "(x and y divided by", RATIO, ")")
flat_sim = GaussianFieldSimulator(flat, GaussianCovariance(length_scale=L), n_frequencies=F)
flat_field = flat_sim.simulate(seed=SEED).to_grid(0)
_ = panels([field, flat_field], ['isotropic', f'horizontal {RATIO}:1'],
           f'Isotropic against horizontal anisotropy, L = {L:g} m, same seeds')
plotter = pv.Plotter(window_size=(900, 600))
for values, dx, label in ((field, 0., 'isotropic'), (flat_field, 115., f'horizontal {RATIO}:1')):
    cells = cell_grid(values, offset=(dx, 0., 0.))
    plotter.add_mesh(cells.threshold(1., scalars='value'), color='#c0392b', show_edges=True, edge_color='#6e1f17',
                     label='cells above +1 (standard units)' if dx == 0. else None)
    plotter.add_mesh(cells.extract_surface(algorithm='dataset_surface'), color='grey', opacity=.12,
                     label="'lower' unit" if dx == 0. else None)
    plotter.add_point_labels([(50. + dx, 20., 84.)], [label], font_size=14, shape_opacity=.6, always_visible=True)
plotter.add_ruler((0., 0., 20.), (100., 0., 20.), title='x (m)', number_labels=3, label_format='%.0f')
plotter.add_legend(bcolor='white', border=True, face='rectangle', size=(.4, .1)).SetPosition(.56, .04)
finish(plotter, 'Cells above one standard deviation (each unit 100 m by 40 m)', (107., -250., 170.), (107., 20., 52.))

# %%
# The finite feature basis
# ------------------------
# The simulator sums ``n_frequencies`` cosine and sine waves with random directions
# and random weights. This is exact only for infinitely many waves. A small basis
# leaves visible stripes.

# %%
counts = (8, 64, 1024)
_ = panels([GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=L), n_frequencies=count)
            .simulate(seed=SEED).to_grid(0) for count in counts], [f'n_frequencies = {count}' for count in counts],
           f'Three basis sizes, L = {L:g} m, section y = {y_section:.1f} m')

# %%
# ``finite_covariance`` returns the covariance a given basis actually produces. It
# depends on the separation vector, direction included, so a finite basis is slightly
# anisotropic. That is the scatter at a fixed distance below. More frequencies shrink
# it; ``basis_seed`` moves it. The variance at zero separation is exactly 1 for every
# basis. Each four times more frequencies cut the RMS error by about 35 to 60 %.

# %%
center = int(np.argmin(np.linalg.norm(euclidean.coordinates, axis=1)))      # cell nearest the unit center
distance = np.linalg.norm(euclidean.coordinates - euclidean.coordinates[center], axis=1)
pick = np.flatnonzero(distance < 25.)
target = GaussianCovariance(length_scale=L)(distance[pick])
fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
print(f"{'n_frequencies':>14}{'basis_seed':>12}{'RMS error':>11}{'max |error|':>13}{'variance at h = 0':>19}")
for count, color in zip((32, 128, 512, 2048), ('tab:red', 'tab:orange', 'tab:blue', 'tab:green')):
    for basis_seed in (0, 1):
        sim = GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=L), n_frequencies=count,
                                     basis_seed=basis_seed, dtype='float64')
        actual = sim.finite_covariance(np.array([center]), pick).numpy()[0]
        print(f"{count:>14}{basis_seed:>12}{np.sqrt(np.mean((actual - target) ** 2)):>11.3f}"
              f"{np.abs(actual - target).max():>13.3f}{actual[distance[pick] == 0][0]:>19.3f}")
        if basis_seed == 0 and count in (32, 2048):
            ax.scatter(distance[pick], actual, s=3, color=color, alpha=.4, label=f'basis, n_frequencies = {count}')
ax.plot(h[h < 25], GaussianCovariance(length_scale=L)(h[h < 25]), 'k', lw=2, label='model C(h)')
ax.set(xlabel='separation from the center cell (m)', ylabel='covariance (standard units squared)',
       title=f'Covariance of a finite basis against the model, L = {L:g} m')
_ = ax.legend(markerscale=4)

# %%
# Seeds and realizations
# ----------------------
# Two seeds act separately. ``basis_seed`` fixes the frequencies, once per simulator.
# ``seed`` draws the weights of each realization. Each realization is keyed by
# ``(seed, piece, realization number)``, so batch sizes do not change results. The
# differences below are float32 rounding. The four realizations in 3D share the
# covariance and differ only in where the patches fall.

# %%
many = simulator.simulate(realizations=CHOICES['realizations'], seed=SEED).values.numpy()
three = simulator.simulate(realizations=3, seed=SEED).values.numpy()
other = simulator.simulate(realizations=1, seed=SEED + 1).values.numpy()
print(f"first 3 of 200 against a run of 3: max difference {np.abs(many[:3] - three).max():.1e}")
print(f"correlation with seed {SEED + 1}:         {np.corrcoef(many[0], other[0])[0, 1]:+.2f}")
grids = simulator.simulate(realizations=4, seed=SEED)          # four realizations side by side in 3D
plotter = pv.Plotter(window_size=(900, 600))
for r, (dx, dz) in enumerate(((0., 70.), (120., 70.), (0., 0.), (120., 0.))):
    cells = cell_grid(grids.to_grid(r), offset=(dx, 0., dz))
    plotter.add_mesh(cells.clip(normal='y', origin=(0., 20., 0.), invert=False, crinkle=True), scalars='value',
                     cmap='RdBu_r', clim=(-2.5, 2.5), lighting=False, scalar_bar_args=BAR)
    plotter.add_point_labels([(50. + dx, 40., 86. + dz)], [f'realization {r}'], font_size=12,
                             shape_opacity=.6, always_visible=True)
plotter.add_ruler((0., 20., 24.), (100., 20., 24.), title='x (m)', number_labels=3, label_format='%.0f')
finish(plotter, f'Four realizations, seed {SEED}, cut at y = 20 m (each unit 100 m long)',
       (-10., -310., 290.), (135., 30., 72.))

# %%
# Statistics over realizations
# ----------------------------
# Over many realizations, every cell should have mean 0 and variance 1. With 200
# realizations, Monte Carlo noise is about ``1/sqrt(200) = 0.07`` on a mean and
# ``sqrt(2/200) = 0.10`` on a variance. That noise is correlated over about one range,
# so it shows as patches, not speckle. One realization need not behave: the unit is
# only a few ranges wide, so its mean and variance scatter, more so for larger ``L``.

# %%
R = len(many)
mean_cell, var_cell = many.mean(axis=0), many.var(axis=0)
for name, values, noise in (('mean', mean_cell, 1 / np.sqrt(R)), ('variance', var_cell, np.sqrt(2 / R))):
    print(f"per-cell {name:<9} average {values.mean():+.3f}, std {values.std():.3f} (expected {noise:.3f})")
for scale in scales:        # 5th to 95th percentiles, over realizations, of the unit mean and variance
    draws = GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=scale), n_frequencies=F).simulate(
        realizations=R, seed=SEED).values.numpy()
    (m5, v5), (m95, v95) = np.percentile([draws.mean(1), draws.var(1)], [5, 95], axis=1)
    print(f"L = {scale:>4g} m: one realization's unit mean {m5:+.2f} to {m95:+.2f}, variance {v5:.2f} to {v95:.2f}")
on_grid = np.full(np.prod(shape), np.nan)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout='constrained')
for ax, values, title, center, label in (
        (axes[0], mean_cell, f'mean of {R} realizations', 0., 'mean (standard units)'),
        (axes[1], var_cell, f'variance of {R} realizations', 1., 'variance (standard units squared)')):
    on_grid[euclidean.node_indices] = values
    image = show_section(ax, on_grid, title, clim=(center - .4, center + .4), cmap='PuOr_r')
    fig.colorbar(image, ax=ax, shrink=.8, label=label)
_ = fig.suptitle(f'Ensemble statistics, L = {L:g} m, section y = {y_section:.1f} m')

# %%
# The experimental variogram
# --------------------------
# The variogram ``gamma(h) = variance - C(h)`` is the usual check. We pair unit cells
# along x up to 30 m apart, and along z up to 20 m (the unit is 30 m thick). Half the
# mean squared difference over all pairs and realizations is the experimental
# variogram. Dashed lines are the finite basis's own variogram, from ``finite_covariance``.
# The points follow the dashed curves, which sit close to the model. More realizations
# bring them to the dashed curves, not to the model; only more ``n_frequencies`` closes
# that gap. The isotropic x and z model curves coincide; anisotropic x rises four times slower.

# %%
def basis_variogram(sim, embedding, axis, lags):
    """1 - finite_covariance for one cell pair per lag (for a given basis it depends only on the lag)."""
    ijk = np.array(np.unravel_index(embedding.node_indices, shape)).T
    node_of, step = {tuple(v): n for n, v in enumerate(ijk)}, np.eye(3, dtype=int)[axis]
    pairs = [next((n, node_of[k]) for n, v in enumerate(ijk) if (k := tuple(v + lag * step)) in node_of)
             for lag in lags]
    return np.array([1. - float(sim.finite_covariance(np.array([a]), np.array([b]))[0, 0]) for a, b in pairs])


fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, layout='constrained')
for ax, sim, embedding, title, scales in ((axes[0], simulator, euclidean, 'isotropic', (L, L)),
                                          (axes[1], flat_sim, flat, f'horizontal {RATIO}:1', (RATIO * L, L))):
    result = sim.simulate(realizations=R, seed=SEED)
    grids = np.stack([result.to_grid(r) for r in range(R)])           # (realizations, nx, ny, nz)
    for axis, color, scale in ((0, 'tab:blue', scales[0]), (2, 'tab:red', scales[1])):
        name, lags = 'xyz'[axis], np.arange(1, 16 if axis == 0 else 11)     # the unit is 15 cells thick
        ax.plot(h[h < 31], 1 - GaussianCovariance(length_scale=scale)(h[h < 31]), color=color, lw=1.5,
                label=f"model along {name} (scale {scale:g} m)")
        ax.plot(lags * spacing[axis], basis_variogram(sim, embedding, axis, lags), '--', color=color, lw=1,
                label=f"finite basis along {name}")
        along = np.moveaxis(grids, axis + 1, -1)                      # this axis last
        experimental = [.5 * np.nanmean((along[..., lag:] - along[..., :-lag]) ** 2) for lag in lags]
        ax.plot(lags * spacing[axis], experimental, 'o', color=color, ms=4, label=f"experimental along {name}")
    ax.set(xlabel='lag (m)', title=title)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2)
axes[0].set_ylabel('semivariance (standard units squared)')
_ = fig.suptitle(f'Variograms of {CHOICES["realizations"]} realizations against the model, L = {L:g} m')

# %%
# The same field on geological coordinates
# ----------------------------------------
# The fixed horizontal stretch ignores the fold, so on the limbs it cuts across the
# beds. :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py` builds a
# distance that follows the bedding. ``GeologicalEmbedding.from_gempy`` turns it into
# coordinates for the same simulator. They have six dimensions, so the draws differ
# from the Euclidean ones, with the same covariance and seeds. Dotted lines are
# bedding form lines from the GemPy scalar field. On the right the patches bend with
# them; on the left they stay horizontal and cut across the dipping limbs.

# %%
geological = GeologicalEmbedding.from_gempy(model, CHOICES['unit'], anisotropy_ratio=RATIO, stencil_radius=3)
print(f"{geological.coordinates.shape[1]}-D coordinates; projection diagnostics:", geological.diagnostics)
geo_fields = GaussianFieldSimulator(geological, GaussianCovariance(length_scale=L),
                                    n_frequencies=F).simulate(realizations=2, seed=SEED)
flat_fields = flat_sim.simulate(realizations=2, seed=SEED)
output = model.solutions.octrees_output[0].outputs[0]                # the stratigraphic scalar field
scalar = output.exported_fields_dense_grid.scalar_field.reshape(shape)[:, J, :].T
form_lines = np.linspace(*np.sort(output.scalar_field_at_sp)[:2], 6)  # the two horizons and four between
axes = panels([f.to_grid(r) for r in range(2) for f in (flat_fields, geo_fields)],
              [f'{kind}, realization {r}' for r in range(2)
               for kind in (f'Euclidean, horizontal {RATIO}:1', f'geological, {RATIO}:1 along bedding')],
              f'Same covariance and seeds, L = {L:g} m, y = {y_section:.1f} m, dotted: bedding form lines', rows=2)
for ax in axes.flat:
    ax.contour(scalar, levels=form_lines, origin='lower', extent=XZ, colors='k', linewidths=.6, linestyles=':')

# %%
# Choices made here
# -----------------
# * The ``lower`` unit of the example fold, on a 50 x 12 x 50 grid.
# * Mean 0 and variance 1, a Gaussian covariance with ``L = 6 m``.
# * ``n_frequencies = 512`` from the basis check above; ``basis_seed = 0``, ``seed = 7``.
# * Anisotropy ratio 4, first as a fixed horizontal stretch, then along bedding.
# * 200 realizations; the section and the 3D threshold are figure choices.

# %%
# With real data
# --------------
# * Real properties are rarely Gaussian. Transform the data to normal scores, simulate,
#   then back-transform each realization.
# * The variogram, its range and its anisotropy come from the data, per domain. The
#   Gaussian model is the only one this simulator supports today.
# * Unconditional fields ignore the samples. Conditioning the simulator on them is the
#   next step: :ref:`sphx_glr_tutorials_f_interpolation_c03_conditional_simulation.py`.
# * Check the basis error at the lags that matter.

# %%
# Exercises
# ---------
# * Set ``n_frequencies = 16`` and redraw the variograms. Which lags go wrong?
# * Change ``basis_seed`` and keep ``seed``. Does the first realization change?
# * Set the anisotropy ratio to 10. How flat are the high-value bodies in 3D?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "torch", "numpy", "scipy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
