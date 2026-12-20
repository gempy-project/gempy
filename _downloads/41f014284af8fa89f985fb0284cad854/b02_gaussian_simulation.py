"""
Gaussian simulation
===================

A Gaussian random field is a property that varies smoothly in space, with a chosen
covariance. This page draws unconditional Gaussian fields inside one unit of a GemPy
model. It covers the covariance model, its length scale and anisotropy, the finite
feature basis, seeds, and the statistics of many realizations. Simulations like these
carry the spatial uncertainty of grades, porosity or density into every later step.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-info:`beta` :bdg-secondary-line:`runs in about 6 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the example model, the coordinates and
   ``GaussianFieldSimulator``), ``torch`` (the simulator's arrays), ``scipy`` (the
   graph behind the coordinates), ``matplotlib`` (2D figures), ``pyvista`` (3D
   figures), ``pandas`` (the result tables)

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
import numpy as np
import pandas as pd
# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import pyvista as pv
from matplotlib.colors import ListedColormap

from gempy_plugins.property_estimation.examples.geological_models import (
    make_geological_model,
)
from gempy_plugins.property_estimation.gaussian_fields import (
    GaussianCovariance, GaussianFieldSimulator,
)
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField,
)

# %%
# Every choice of the page sits in one dictionary; the table lists them.

# %%
CHOICES = dict(
    resolution=(50, 12, 50), unit='lower',      # cells of 2 m x 3.3 m x 2 m
    length_scale_m=6.,          # L of the covariance, the page's main field
    n_frequencies=512,          # size of the finite feature basis
    basis_seed=0, seed=7,       # draw the basis frequencies, then the realizations
    realizations=200,           # for the statistics
    anisotropy_ratio=4,  # horizontal range / vertical range in the anisotropy section
)
L, N_FREQ = CHOICES['length_scale_m'], CHOICES['n_frequencies']
SEED, RATIO = CHOICES['seed'], CHOICES['anisotropy_ratio']
pd.Series(CHOICES, name='value', dtype=object).to_frame()

# %%
# Build the model and read its grid: the shape, the extent and the cell size. ``J`` is
# the mid-y row of cells, the section of every 2D figure.

# %%
model = make_geological_model('folded', resolution=CHOICES['resolution'])
dense = model.grid.dense_grid
shape, extent = tuple(int(n) for n in dense.resolution), np.asarray(dense.extent)
spacing = (extent[1::2] - extent[::2]) / shape
J = shape[1] // 2                                    # the section of every 2D figure
y_section = extent[2] + (J + .5) * spacing[1]
XZ = extent[[0, 1, 4, 5]]

# %%
# ``cell_grid`` turns one full-grid field into PyVista cells of the unit, for the 3D
# views. The 2D helpers ``show_section`` (one x-z section with the unit outlined) and
# ``panels`` (sections side by side with one color bar), and the 3D ``finish`` (title,
# axes, camera), are hidden here and kept in the downloaded script.

# %%
def cell_grid(values, offset=(0., 0., 0.)):
    """PyVista cells of the unit holding one field; other cells removed."""
    image = pv.ImageData(dimensions=np.array(shape) + 1, spacing=spacing,
                         origin=extent[::2] + offset)
    values = np.nan_to_num(np.asarray(values, float).reshape(shape), nan=-99.)
    image.cell_data['value'] = values.ravel(order='F')
    return image.threshold(-98., scalars='value')


# sphinx_gallery_start_ignore
def show_section(ax, values, title, clim=(-2.5, 2.5), cmap='RdBu_r'):
    """The x-z section at y_section of a full-grid field, unit outline in black."""
    values = np.asarray(values, float).reshape(shape)[:, J, :].T
    image = ax.imshow(values, origin='lower', extent=XZ, cmap=cmap, vmin=clim[0],
                      vmax=clim[1], interpolation='nearest')
    ax.contour(np.isfinite(values), levels=[.5], origin='lower', extent=XZ, colors='k',
               linewidths=.8)
    ax.set(xlabel='x (m)', ylabel='z (m)', title=title, ylim=(26, 80), aspect='equal')
    return image


def panels(fields, titles, suptitle, rows=1):
    """Sections side by side (``rows`` rows) with one shared color bar."""
    cols = len(fields) // rows
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols + 1.2, 2.2 * rows + .6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, values, title in zip(axes.flat, fields, titles):
        image = show_section(ax, values, title)
        ax.label_outer()
    fig.colorbar(image, ax=axes, shrink=.8, label='simulated value (standard units)')
    fig.suptitle(suptitle)
    return axes


def finish(plotter, title, camera, focus):
    """Title, axes, an explicit camera, then show."""
    plotter.add_title(title, font_size=11)
    plotter.show_axes()
    plotter.camera_position = [camera, focus, (0, 0, 1)]
    plotter.show()


BAR = dict(title='Value (std. units)', vertical=True, position_x=.84, position_y=.25,
           width=.05, height=.5, fmt='%.1f', n_labels=3)
# sphinx_gallery_end_ignore


# %%
# The section of the model's lithology at mid y, with the ``lower`` unit picked out.

# %%
elements = model.structural_frame.structural_elements
lith_block = model.solutions.raw_arrays.lith_block.reshape(shape)
lith = lith_block[:, J, :].T                    # unit ids 1, 2, 3 from the top
chosen = lith == 1 + [element.name for element in elements].index(CHOICES['unit'])
fig, ax = plt.subplots()
ax.imshow(lith, origin='lower', extent=XZ, alpha=np.where(chosen, 1., .3),
          interpolation='nearest',
          cmap=ListedColormap([element.color for element in elements]))
ax.contour(chosen, levels=[.5], origin='lower', extent=XZ, colors='k', linewidths=.8)
ax.plot([0, 100, 100, 0, 0], [26, 26, 80, 80, 26], 'k--', lw=1,
        label='window of later sections')
ax.set(xlabel='x (m)', ylabel='z (m)', aspect='equal',
       title=f"The folded model, section y = {y_section:.1f} m, "
             f"'{CHOICES['unit']}' unit highlighted")
# sphinx_gallery_start_ignore
for element in elements:                        # legend patches, one per unit
    ax.fill([], [], color=element.color, label=f"'{element.name}'",
            alpha=1. if element.name == CHOICES['unit'] else .3)
_ = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
# sphinx_gallery_end_ignore

# %%
# The covariance model
# --------------------
# ``GaussianCovariance`` is the Gaussian model ``C(h) = variance * exp(-h^2 / (2 L^2))``.
# ``L`` is a length scale, not a range: the covariance drops to 5 % at about
# ``2.45 L``. GSTools writes ``exp(-(pi/4) (h/len_scale)^2)``, so its ``len_scale``
# is ``1.25 L``. The fields here have mean 0 and variance 1; rescale them for a real
# property.

# %%
h = np.linspace(0., 40., 200)
fig, ax = plt.subplots()
for scale, color in zip((3., L, 12.), ('C3', 'C0', 'C4')):
    ax.plot(h, GaussianCovariance(length_scale=scale)(h), color=color,
            label=f'L = {scale:g} m')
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
span = np.ptp(euclidean.coordinates, axis=0).round(1)
centered = graph.positions - graph.positions.mean(axis=0)
pd.Series({
    'unit cells': len(euclidean.coordinates),
    'connected piece(s)': len(np.unique(euclidean.component_ids)),
    'coordinate span x, y, z (m)': tuple(span),
    'equal to centered cell centers': np.allclose(euclidean.coordinates, centered,
                                                  atol=1e-4),
}, name='value', dtype=object).to_frame()

# %%
# One realization
# ---------------
# ``GaussianFieldSimulator`` takes the coordinates and the covariance. ``simulate``
# returns a ``torch`` tensor of shape ``(realizations, cells)``. ``to_grid`` puts one
# realization back on the model grid. The 3D view cuts the same realization open at the
# section: the field is continuous in all three directions, including y.

# %%
simulator = GaussianFieldSimulator(
    euclidean, GaussianCovariance(length_scale=L), n_frequencies=N_FREQ,
    basis_seed=CHOICES['basis_seed'],
)
first = simulator.simulate(realizations=1, seed=SEED)
field = first.to_grid(0)
pd.Series({
    'values': tuple(first.values.shape),
    'grid': field.shape,
    'range': f'{np.nanmin(field):.2f} to {np.nanmax(field):.2f}',
}, name='shape or value', dtype=object).to_frame()

# %%
# The realization on the section at mid y.

# %%
fig, ax = plt.subplots()
image = show_section(ax, field, f'One realization, L = {L:g} m, '
                                f'section y = {y_section:.1f} m')
_ = fig.colorbar(image, ax=ax, shrink=.8, label='simulated value (standard units)')

# %%
# The same realization in 3D, cut open at y = 20 m.

# %%
unit_cells = cell_grid(field)
plotter = pv.Plotter()
plotter.add_mesh(unit_cells.clip(normal='y', origin=(0., 20., 0.), invert=False,
                                 crinkle=True),
                 scalars='value', cmap='RdBu_r', clim=(-2.5, 2.5), lighting=False,
                 scalar_bar_args=BAR)
# sphinx_gallery_start_ignore
plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=12,
                    n_xlabels=3, n_ylabels=2, n_zlabels=3, fmt='%.0f', location='outer')
# sphinx_gallery_end_ignore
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
fields = [
    GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=scale),
                           n_frequencies=N_FREQ).simulate(seed=SEED).to_grid(0)
    for scale in scales
]
_ = panels(fields, [f'L = {scale:g} m' for scale in scales],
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
vertical = np.tile([0., 0., 1.], (len(metric.positions), 1))
flat_metric = GeologicalMetricField.from_gradients(
    metric.positions, vertical, metric.active_mask.reshape(shape),
    anisotropy_ratio=RATIO,
)
flat_graph = AnisotropicGraph.from_metric(flat_metric)
flat = GeologicalEmbedding.from_constant_metric(flat_graph)
pd.Series(np.ptp(flat.coordinates, axis=0).round(1), index=['x', 'y', 'z'],
          name=f'coordinate span (m), x and y divided by {RATIO}').to_frame()

# %%
# The same seeds on the stretched coordinates, against the isotropic field above.

# %%
flat_sim = GaussianFieldSimulator(flat, GaussianCovariance(length_scale=L),
                                  n_frequencies=N_FREQ)
flat_field = flat_sim.simulate(seed=SEED).to_grid(0)
_ = panels([field, flat_field], ['isotropic', f'horizontal {RATIO}:1'],
           f'Isotropic against horizontal anisotropy, L = {L:g} m, same seeds')

# %%
# In 3D, the cells above +1 of both fields, side by side (the anisotropic unit shifted
# 115 m in x), inside a faint shell of the unit.

# %%
plotter = pv.Plotter()
for values, dx, label in ((field, 0., 'isotropic'),
                          (flat_field, 115., f'horizontal {RATIO}:1')):
    cells = cell_grid(values, offset=(dx, 0., 0.))
    plotter.add_mesh(cells.threshold(1., scalars='value'), color='#c0392b',
                     show_edges=True, edge_color='#6e1f17',
                     label='cells above +1 (standard units)' if dx == 0. else None)
    plotter.add_mesh(cells.extract_surface(algorithm='dataset_surface'), color='grey',
                     opacity=.12, label="'lower' unit" if dx == 0. else None)
    # sphinx_gallery_start_ignore
    plotter.add_point_labels([(50. + dx, 20., 84.)], [label], font_size=14,
                             shape_opacity=.6, always_visible=True)
    # sphinx_gallery_end_ignore
# sphinx_gallery_start_ignore
plotter.add_ruler((0., 0., 20.), (100., 0., 20.), title='x (m)', number_labels=3,
                  label_format='%.0f')
plotter.add_legend(bcolor='white', border=True, face='rectangle',
                   size=(.4, .1)).SetPosition(.56, .04)
# sphinx_gallery_end_ignore
finish(plotter, 'Cells above one standard deviation (each unit 100 m by 40 m)',
       (107., -250., 170.), (107., 20., 52.))

# %%
# The finite feature basis
# ------------------------
# The simulator sums ``n_frequencies`` cosine and sine waves with random directions
# and random weights. This is exact only for infinitely many waves. A small basis
# leaves visible stripes.

# %%
counts = (8, 64, 1024)
fields = [
    GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=L),
                           n_frequencies=count).simulate(seed=SEED).to_grid(0)
    for count in counts
]
_ = panels(fields, [f'n_frequencies = {count}' for count in counts],
           f'Three basis sizes, L = {L:g} m, section y = {y_section:.1f} m')

# %%
# ``finite_covariance`` returns the covariance a given basis actually produces. It
# depends on the separation vector, direction included, so a finite basis is slightly
# anisotropic. That is the scatter at a fixed distance below. More frequencies shrink
# it; ``basis_seed`` moves it. The variance at zero separation is exactly 1 for every
# basis. Each four times more frequencies cut the RMS error by about 35 to 60 %.
#
# The check compares the covariance of the cell nearest the unit center with every cell
# within 25 m of it.

# %%
coords = euclidean.coordinates
center = int(np.argmin(np.linalg.norm(coords, axis=1)))  # cell nearest the unit center
distance = np.linalg.norm(coords - coords[center], axis=1)
pick = np.flatnonzero(distance < 25.)
target = GaussianCovariance(length_scale=L)(distance[pick])

# %%
# Four basis sizes, two basis seeds each, against the model covariance.

# %%
rows, actual = [], {}
for count in (32, 128, 512, 2048):
    for basis_seed in (0, 1):
        sim = GaussianFieldSimulator(
            euclidean, GaussianCovariance(length_scale=L), n_frequencies=count,
            basis_seed=basis_seed, dtype='float64',
        )
        basis = sim.finite_covariance(np.array([center]), pick).numpy()[0]
        actual[count, basis_seed], error = basis, basis - target
        rows.append({'n_frequencies': count, 'basis_seed': basis_seed,
                     'RMS error': np.sqrt(np.mean(error ** 2)),
                     'max |error|': np.abs(error).max(),
                     'variance at h = 0': basis[distance[pick] == 0][0]})
pd.DataFrame(rows).set_index(['n_frequencies', 'basis_seed']).round(3)

# %%
# The covariance of the smallest and the largest basis, cell by cell, against the
# model.

# %%
fig, ax = plt.subplots()
for count, color in ((32, 'C2'), (2048, 'C3')):
    ax.scatter(distance[pick], actual[count, 0], s=3, color=color, alpha=.4,
               label=f'basis, n_frequencies = {count}')
ax.plot(h[h < 25], GaussianCovariance(length_scale=L)(h[h < 25]), 'k', lw=2,
        label='model C(h)')
ax.set(xlabel='separation from the center cell (m)',
       ylabel='covariance (standard units squared)',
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
R = CHOICES['realizations']
many = simulator.simulate(realizations=R, seed=SEED).values.numpy()
three = simulator.simulate(realizations=3, seed=SEED).values.numpy()
other = simulator.simulate(realizations=1, seed=SEED + 1).values.numpy()
pd.Series({
    f'first 3 of {R} against a run of 3: max difference':
        f'{np.abs(many[:3] - three).max():.1e}',
    f'correlation with seed {SEED + 1}': f'{np.corrcoef(many[0], other[0])[0, 1]:+.2f}',
}, name='value').to_frame()

# %%
# Four realizations side by side in 3D, each cut open at y = 20 m.

# %%
grids = simulator.simulate(realizations=4, seed=SEED)
plotter = pv.Plotter()
for r, (dx, dz) in enumerate(((0., 70.), (120., 70.), (0., 0.), (120., 0.))):
    cells = cell_grid(grids.to_grid(r), offset=(dx, 0., dz))
    plotter.add_mesh(cells.clip(normal='y', origin=(0., 20., 0.), invert=False,
                                crinkle=True),
                     scalars='value', cmap='RdBu_r', clim=(-2.5, 2.5), lighting=False,
                     scalar_bar_args=BAR)
    # sphinx_gallery_start_ignore
    plotter.add_point_labels([(50. + dx, 40., 86. + dz)], [f'realization {r}'],
                             font_size=12, shape_opacity=.6, always_visible=True)
    # sphinx_gallery_end_ignore
# sphinx_gallery_start_ignore
plotter.add_ruler((120., 20., 24.), (220., 20., 24.), title='x (m)', number_labels=3,
                  label_format='%.0f')
# sphinx_gallery_end_ignore
finish(plotter, f'Four realizations, seed {SEED}, cut at y = 20 m '
                f'(each unit 100 m long)',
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
mean_cell, var_cell = many.mean(axis=0), many.var(axis=0)
pd.DataFrame({
    'average': [mean_cell.mean(), var_cell.mean()],
    'std over cells': [mean_cell.std(), var_cell.std()],
    'expected std': [1 / np.sqrt(R), np.sqrt(2 / R)],
}, index=pd.Index(['per-cell mean', 'per-cell variance'], name=f'{R} realizations'),
).round(3)

# %%
# One realization's unit mean and variance, 5th to 95th percentiles over the
# realizations, for the three length scales.

# %%
rows = {}
for scale in scales:
    sim = GaussianFieldSimulator(euclidean, GaussianCovariance(length_scale=scale),
                                 n_frequencies=N_FREQ)
    draws = sim.simulate(realizations=R, seed=SEED).values.numpy()
    (m5, v5), (m95, v95) = np.percentile([draws.mean(1), draws.var(1)], [5, 95], axis=1)
    rows[f'L = {scale:g} m'] = {'unit mean, 5 %': m5, 'unit mean, 95 %': m95,
                                'unit variance, 5 %': v5, 'unit variance, 95 %': v95}
pd.DataFrame(rows).T.round(2)

# %%
# The per-cell mean and variance on the section.

# %%
on_grid = np.full(np.prod(shape), np.nan)
fig, axes = plt.subplots(1, 2)
for ax, values, title, middle, label in (
        (axes[0], mean_cell, f'mean of {R} realizations', 0., 'mean (standard units)'),
        (axes[1], var_cell, f'variance of {R} realizations', 1.,
         'variance (standard units squared)')):
    on_grid[euclidean.node_indices] = values
    image = show_section(ax, on_grid, title, clim=(middle - .4, middle + .4),
                         cmap='PuOr_r')
    fig.colorbar(image, ax=ax, shrink=.8, label=label)
_ = fig.suptitle(f'Ensemble statistics, L = {L:g} m, section y = {y_section:.1f} m')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 3.6)
# sphinx_gallery_end_ignore

# %%
# The experimental variogram
# --------------------------
# The variogram ``gamma(h) = variance - C(h)`` is the usual check. We pair unit cells
# along x up to 30 m apart, and along z up to 20 m (the unit is 30 m thick). Half the
# mean squared difference over all pairs and realizations is the experimental
# variogram. Dashed lines are the finite basis's own variogram, from
# ``finite_covariance``. The points follow the dashed curves, which sit close to the
# model. More realizations bring them to the dashed curves, not to the model; only more
# ``n_frequencies`` closes that gap. The isotropic x and z model curves coincide;
# anisotropic x rises four times slower.
#
# ``basis_variogram`` evaluates the basis at one cell pair per lag.

# %%
def basis_variogram(sim, embedding, axis, lags):
    """1 - finite_covariance for one cell pair per lag (for a given basis it depends
    only on the lag)."""
    ijk = np.array(np.unravel_index(embedding.node_indices, shape)).T
    node_of, step = {tuple(v): n for n, v in enumerate(ijk)}, np.eye(3, dtype=int)[axis]
    pairs = [next((n, node_of[k]) for n, v in enumerate(ijk)
                  if (k := tuple(v + lag * step)) in node_of)
             for lag in lags]
    covariance = [sim.finite_covariance(np.array([a]), np.array([b]))[0, 0]
                  for a, b in pairs]
    return 1. - np.array([float(value) for value in covariance])


# %%
# ``experimental_variogram`` averages over all cell pairs of the realizations.

# %%
def experimental_variogram(grids, axis, lags):
    """Half the mean squared difference of cells ``lag`` apart along ``axis``."""
    along = np.moveaxis(grids, axis + 1, -1)                  # this axis last
    return np.array([.5 * np.nanmean((along[..., lag:] - along[..., :-lag]) ** 2)
                     for lag in lags])


# %%
# Both variograms for the isotropic and the anisotropic simulator, along x and z.

# %%
cases = {'isotropic': (simulator, euclidean, (L, L)),
         f'horizontal {RATIO}:1': (flat_sim, flat, (RATIO * L, L))}
LAGS = {0: np.arange(1, 16), 2: np.arange(1, 11)}       # the unit is 15 cells thick
curves = {}
for title, (sim, embedding, _) in cases.items():
    result = sim.simulate(realizations=R, seed=SEED)
    # (realizations, nx, ny, nz)
    grids = np.stack([result.to_grid(r) for r in range(R)])
    for axis, lags in LAGS.items():
        curves[title, axis] = (experimental_variogram(grids, axis, lags),
                               basis_variogram(sim, embedding, axis, lags))

# %%
# The model, the finite basis and the experimental points, per direction.

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, (title, (_, _, axis_scales)) in zip(axes, cases.items()):
    for (axis, lags), color, scale in zip(LAGS.items(), ('C0', 'C2'), axis_scales):
        name, experimental, basis = 'xyz'[axis], *curves[title, axis]
        model_gamma = 1 - GaussianCovariance(length_scale=scale)(h[h < 31])
        ax.plot(h[h < 31], model_gamma, color=color, lw=1.5,
                label=f'model along {name} (scale {scale:g} m)')
        ax.plot(lags * spacing[axis], basis, '--', color=color, lw=1,
                label=f'finite basis along {name}')
        ax.plot(lags * spacing[axis], experimental, 'o', color=color, ms=4,
                label=f'experimental along {name}')
    ax.set(xlabel='lag (m)', title=title)
axes[0].set_ylabel('semivariance (standard units squared)')
_ = fig.suptitle(f'Variograms of {R} realizations against the model, L = {L:g} m')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 5)
for ax in axes:
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2)
# sphinx_gallery_end_ignore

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
#
# The table holds the projection diagnostics, one row per connected piece.

# %%
geological = GeologicalEmbedding.from_gempy(model, CHOICES['unit'],
                                            anisotropy_ratio=RATIO, stencil_radius=3)
pd.DataFrame(geological.diagnostics).rename_axis('connected piece').round(3)

# %%
# Two realizations on each set of coordinates, and the form lines: the two horizons
# and four levels of the scalar field between them.

# %%
geo_sim = GaussianFieldSimulator(geological, GaussianCovariance(length_scale=L),
                                 n_frequencies=N_FREQ)
geo_fields = geo_sim.simulate(realizations=2, seed=SEED)
flat_fields = flat_sim.simulate(realizations=2, seed=SEED)
output = model.solutions.octrees_output[0].outputs[0]   # the stratigraphic scalar field
scalar = output.exported_fields_dense_grid.scalar_field.reshape(shape)[:, J, :].T
form_lines = np.linspace(*np.sort(output.scalar_field_at_sp)[:2], 6)

# %%
# Euclidean on the left, geological on the right, with the form lines dotted.

# %%
kinds = (f'Euclidean, horizontal {RATIO}:1', f'geological, {RATIO}:1 along bedding')
axes = panels([f.to_grid(r) for r in range(2) for f in (flat_fields, geo_fields)],
              [f'{kind}, realization {r}' for r in range(2) for kind in kinds],
              f'Same covariance and seeds, L = {L:g} m, y = {y_section:.1f} m, '
              f'dotted: bedding form lines', rows=2)
for ax in axes.flat:
    ax.contour(scalar, levels=form_lines, origin='lower', extent=XZ, colors='k',
               linewidths=.6, linestyles=':')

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


def package_row(package):
    """Installed metadata and imported module of one package."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = 'not installed'
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = 'not imported' if module is None else getattr(module, '__version__', '?')
    folder = str(Path(source).parent) if source else 'no file'
    return {'installed metadata': installed, 'imported': imported, 'folder': folder}


# %%
# One row per package.

# %%
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'torch', 'numpy', 'scipy',
            'pandas', 'matplotlib', 'pyvista')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 4
