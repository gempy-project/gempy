"""
Conditional simulation
======================

An unconditional Gaussian field has the right continuity but ignores the samples. This
page conditions such fields to drillhole data inside one unit of a GemPy model. It
compares the kriging mean with the realizations and shows the spread shrinking near the
data. It treats measurement error as noise and checks what the realizations reproduce.
Finally, a fault block stays closed to data from the other side.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-info:`beta` :bdg-secondary-line:`runs in about 7 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (geological coordinates,
   ``GaussianFieldSimulator``, ``ConditionalGaussianField`` and the small example
   models), ``torch`` (the spectral Gaussian-field engine), ``scipy`` (graph shortest
   paths), ``matplotlib`` and ``pyvista`` (2D and 3D figures), ``pandas`` (the result
   tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_f_interpolation_a01_kriging.py` introduces domains and
   kriging. :ref:`sphx_glr_tutorials_f_interpolation_b02_gaussian_simulation.py` builds
   the unconditional fields that this page conditions.
   :ref:`sphx_glr_tutorials_e_geological_space_c03_embeddings_and_tetrahedra.py` explains
   the graph and the embedding. The resource series applies the method to a deposit in
   :ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py`.
"""

# %%
# A folded unit and the choices of this page
# -------------------------------------------
# The model is a small anticline computed by GemPy; the next figure shows a section of
# it. The property is density (t/m3) in the unit ``lower``, on geological coordinates
# that follow the bedding. We build the graph ourselves (stencil radius 3 cells) and
# embed it with 32 landmarks in 3 dimensions, enough for one thin unit.
# :ref:`sphx_glr_tutorials_f_interpolation_b02_gaussian_simulation.py` used the 6-D
# ``from_gempy`` shortcut instead.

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
CHOICES = dict(  # all CP-defined for this synthetic example
    prior_mean=2.65, prior_sd=0.10,  # density (t/m3), the known mean of simple kriging
    length_scale_m=5., anisotropy_ratio=3.,  # across the bedding; 3 x longer along it
    embedding=dict(stencil_radius=3, landmarks=32, dimensions=3),
    n_frequencies=1024, realizations=64, seed=13, check_truths=20,
    holes_x=(16.25, 43.75, 66.25, 88.75), hole_y=22., every_nth_cell=2,
    measurement_sd=0.04, truth_seed=99,
)
MEAN, SD = CHOICES['prior_mean'], CHOICES['prior_sd']
pd.Series(CHOICES, name='value').to_frame()

# %%
# ``build`` turns a geometry into the GemPy model, the anisotropic graph of the unit
# ``lower``, its embedding and a Gaussian-field simulator on it.

# %%
def build(geometry):
    """GemPy model, graph and Gaussian-field simulator of the unit ``lower``."""
    model = make_geological_model(geometry, resolution=(40, 10, 40))
    emb = CHOICES['embedding']
    metric = GeologicalMetricField.from_gempy(
        model, 'lower', anisotropy_ratio=CHOICES['anisotropy_ratio'],
    )
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=emb['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(graph, landmarks=emb['landmarks'],
                                               dimensions=emb['dimensions'])
    covariance = GaussianCovariance(CHOICES['length_scale_m'], SD ** 2)
    simulator = GaussianFieldSimulator(
        embedding, covariance, n_frequencies=CHOICES['n_frequencies'], dtype='float64',
    )
    return model, graph, simulator


# %%
# Build the folded model and read the grid it was evaluated on.

# %%
model, graph, simulator = build('folded')
grid = model.grid.dense_grid
shape = tuple(int(n) for n in grid.resolution)
spacing = np.diff(grid.extent)[::2] / grid.resolution
J, EXTENT = shape[1] // 2, (0, 100, 0, 100)          # J: the section y = 22 m
print(f"{len(graph.node_indices)} unit cells of {spacing} m; "
      f"fault blocks {np.unique(graph.component_ids)}")

# %%
# A synthetic truth and four drillholes
# -------------------------------------
# Because the deposit is synthetic, we can draw a "true" density field and compare
# every result with it. The truth is one unconditional realization of the same model.
# Four vertical holes on the section y = 22 m sample every second cell (5 m). Each
# sample carries a measurement error of 0.04 t/m3.

# %%
truth = simulator.simulate(realizations=1, seed=CHOICES['truth_seed'], mean=MEAN)
truth = truth.values[0].numpy()
xyz = graph.positions                                 # centers of the unit cells (m)
on_section = np.isclose(xyz[:, 1], CHOICES['hole_y'])
obs = np.concatenate([
    np.flatnonzero(np.isclose(xyz[:, 0], hx) & on_section)[::CHOICES['every_nth_cell']]
    for hx in CHOICES['holes_x']
])
error = np.random.default_rng(1).normal(0., CHOICES['measurement_sd'], len(obs))
data = truth[obs] + error
print(f"{len(obs)} samples; data {data.min():.2f} to {data.max():.2f} t/m3, "
      f"mean {data.mean():.3f} t/m3")

# %%
# The model returns one value per unit cell. ``full`` puts them back on the grid, with
# NaN outside the unit, and ``show_section`` (a plotting helper hidden here, kept in the
# downloaded script) draws the section y = 22 m with the samples on the same color
# scale.

# %%
def full(values):
    """Flat per-node values -> (nx, ny, nz) grid, NaN outside the unit."""
    out = np.full(np.prod(shape), np.nan)
    out[graph.node_indices] = values
    return out.reshape(shape)


# sphinx_gallery_start_ignore
def show_section(ax, grid3d, title, cmap='viridis', clim=(2.35, 2.95), points='value'):
    """Section y = 22 m; samples colored by value, plain white, or not drawn (None)."""
    image = ax.imshow(grid3d[:, J, :].T, origin='lower', extent=EXTENT, cmap=cmap,
                      vmin=clim[0], vmax=clim[1])
    if points == 'value':
        ax.scatter(xyz[obs, 0], xyz[obs, 2], c=data, cmap='viridis', vmin=2.35, vmax=2.95,
                   s=34, edgecolors='w')
    elif points == 'white':
        ax.plot(xyz[obs, 0], xyz[obs, 2], 'wo', ms=5, mec='k', mew=.5)
    ax.set(xlabel='x (m)', ylabel='z (m)', ylim=(25, 85), title=title)
    return image
# sphinx_gallery_end_ignore


title = 'Synthetic truth, section y = 22 m, with the samples (same color scale)'
fig, ax = plt.subplots()
image = show_section(ax, full(truth), title)
_ = fig.colorbar(image, ax=ax, label='Density (t/m3)')

# %%
# Conditioning the simulator
# --------------------------
# ``simulator.condition`` returns a ``ConditionalGaussianField``. It takes the data
# locations (here cell indices; ``embedding.query`` gives off-grid ones), the values,
# the known mean and a noise variance per sample. Noise 0 means exact data. The
# diagnostics show how much of the finite spectral basis the data pin down.

# %%
exact = simulator.condition(obs, data, mean=MEAN, noise_variance=0.)
diagnostics = {key: round(value, 3) if isinstance(value, float) else value
               for key, value in exact.diagnostics[0].items()}
pd.Series(diagnostics, name=exact.estimation_method, dtype=object).to_frame()

# %%
# Prior and conditioned draws with the same seed
# ----------------------------------------------
# Conditioning keeps the random numbers of each realization. The conditioned draw is
# the prior draw plus a kriged correction of its misfit at the data. The correction is
# largest at the holes and fades with geological distance from them. The holes are
# about 25 m apart, so every cell of the section is near one and the draws differ
# everywhere. The fault section at the end shows a block where the correction is zero.

# %%
R, SEED = CHOICES['realizations'], CHOICES['seed']
prior = simulator.simulate(realizations=R, seed=SEED, mean=MEAN)
draws = exact.simulate(realizations=R, seed=SEED)
# geological distance to the nearest sample (m)
distance = graph.shortest_paths(obs).min(axis=0)
change = np.abs(draws.values.numpy() - prior.values.numpy()).mean(0)

# %%
# ``by_distance`` groups the unit cells into bands of geological distance to the nearest
# sample and averages a value per band; here the change made by conditioning.

# %%
def by_distance(values, edges, name):
    """Number of cells and mean of ``values`` per band of distance to the data."""
    labels = [f'{lo:g} to {hi:g}' for lo, hi in zip(edges[:-1], edges[1:])]
    band = pd.cut(distance, edges, right=False, labels=labels)
    groups = pd.Series(values).groupby(band, observed=False)
    table = pd.DataFrame({'cells': groups.size(), name: groups.mean().round(3)})
    return table.rename_axis('geological distance (m)')


by_distance(change, [0, 1, 4, 8, np.inf], 'mean |conditioned - prior| (t/m3)')

# %%
# The first two prior draws (top) and the same two after conditioning (bottom).

# %%
fig, axes = plt.subplots(2, 2, sharex=True, sharey=True)
for col in range(2):
    show_section(axes[0, col], prior.to_grid(col), f'Prior, realization {col + 1}',
                 points=None)
    image = show_section(axes[1, col], draws.to_grid(col),
                         f'Conditioned, realization {col + 1}, same seed')
fig.colorbar(image, ax=axes, label='Density (t/m3)')
_ = fig.suptitle(
    'Unconditional and conditional draws, section y = 22 m (dots: the samples)'
)
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 6)
for ax in axes[0]:
    ax.set_xlabel('')
# sphinx_gallery_end_ignore

# %%
# The same conditioned realization in 3D, cut open at y = 22 m. The cut face holds the
# four holes; the samples sit on it in their own colors, which match the field there.
# ``to_pv`` turns flat per-node arrays into a PyVista grid of the unit cells; the
# outline, title, camera and axes come from a hidden ``frame`` helper.

# %%
def to_pv(**arrays):
    """PyVista grid of the unit cells from flat per-node arrays."""
    volume = pv.ImageData(dimensions=np.add(shape, 1), spacing=spacing,
                          origin=np.asarray(grid.extent)[::2])
    for name, values in arrays.items():
        volume.cell_data[name] = full(values).ravel(order='F')
    return volume.extract_cells(np.flatnonzero(np.isfinite(volume.cell_data[name])))


# sphinx_gallery_start_ignore
BAR = dict(vertical=True, position_x=0.86, position_y=0.2, height=0.6, width=0.05,
           n_labels=3, title_font_size=14, label_font_size=12, fmt='%.2f')


def frame(plotter, title, mesh):
    """Outline, title, camera and axes of the 3D views."""
    plotter.add_mesh(mesh.outline(), color='#555555', line_width=1)
    plotter.add_title(title, font_size=11)
    plotter.camera_position = [(230, -170, 170), (50, 22, 52), (0, 0, 1)]
    plotter.camera.zoom(1.25)
    plotter.show_bounds(xtitle='x (m)', ytitle='y, 0 to 40 m', ztitle='z (m)',
                        font_size=12, location='outer', n_xlabels=3, show_ylabels=False,
                        n_zlabels=2, fmt='%.0f')
    for bar in plotter.scalar_bars.values():
        bar.SetVerticalTitleSeparation(8)      # keep the bar title clear of the top label


def sd_view(sd, nodes, title, fault=False):
    """Sd cut at y = 22 m, white samples and an optional fault plane."""
    mesh, plotter = to_pv(sd=sd), pv.Plotter()
    plotter.add_mesh(mesh.clip(normal='y', origin=(50, 22, 50), invert=False),
                     scalars='sd', cmap='magma', clim=(0, .1), lighting=False,
                     scalar_bar_args=dict(BAR, title='Std. dev. (t/m3)'))
    plotter.add_mesh(pv.PolyData(xyz[nodes] - [0, 1.5, 0]), color='w', point_size=11,
                     render_points_as_spheres=True)
    if fault:
        plane = pv.PolyData([(50., 22., 28.), (50., 40., 28.), (50., 40., 80.),
                             (50., 22., 80.)], faces=[4, 0, 1, 2, 3])
        plotter.add_mesh(plane, color='#4cc3ff', opacity=.35, lighting=False)
        plotter.add_mesh(plane.extract_feature_edges(), color='#1f8fcc', line_width=3)
    frame(plotter, title, mesh)
    return plotter
# sphinx_gallery_end_ignore


# %%
# Cut the first conditioned realization open and set the samples on the cut face as
# small spheres colored by their measured density.

# %%
layer = to_pv(realization=draws.values[0].numpy())
samples = pv.PolyData(xyz[obs] - [0, 1.5, 0])        # just in front of the cut face
samples['density'] = data
samples = samples.glyph(geom=pv.Sphere(radius=1.4), scale=False, orient=False)
plotter = pv.Plotter()
plotter.add_mesh(layer.clip(normal='y', origin=(50, 22, 50), invert=False),
                 scalars='realization', cmap='viridis', clim=(2.35, 2.95),
                 lighting=False, scalar_bar_args=dict(BAR, title='Density (t/m3)'))
plotter.add_mesh(samples, scalars='density', cmap='viridis', clim=(2.35, 2.95),
                 smooth_shading=True, ambient=.4, show_scalar_bar=False)
frame(plotter, 'Conditioned realization 1, cut at y = 22 m, with the samples', layer)
plotter.show()

# %%
# Honoring the data, and measurement error as noise
# -------------------------------------------------
# ``observation_values`` holds each draw at the sample locations. With noise 0 every
# draw passes through every value, measurement error included. Giving each sample its
# error variance (a nugget on the data only) lets the draws scatter around it.

# %%
noisy = simulator.condition(
    obs, data, mean=MEAN, noise_variance=CHOICES['measurement_sd'] ** 2,
)
draws_noisy = noisy.simulate(realizations=R, seed=SEED)
runs = {
    'exact (noise 0)': (exact, draws),
    f"noise sd {CHOICES['measurement_sd']} t/m3": (noisy, draws_noisy),
}
moments = {name: run.moments() for name, (run, _) in runs.items()}

# %%
# The two runs at the data, and the error of their kriging mean against the synthetic
# truth, at the samples and over the whole unit.

# %%
rows = {}
for name, (run, run_draws) in runs.items():
    at_data = run_draws.observation_values.numpy()
    mean_error = moments[name].mean.numpy() - truth   # truth: synthetic
    rows[name] = {
        'max |draw - datum| (t/m3)': f'{np.abs(at_data - data).max():.2e}',
        'sd at data (t/m3)': at_data.std(0).mean().round(4),
        'RMS error of mean, samples (t/m3)': np.sqrt(np.mean(mean_error[obs] ** 2)),
        'RMS error of mean, unit (t/m3)': np.sqrt(np.mean(mean_error ** 2)),
    }
pd.DataFrame(rows).T.rename_axis('run').infer_objects().round(4)

# %%
# Each panel plots every draw at every sample against the measured value.

# %%
fig, axes = plt.subplots(1, 2)
for ax, (name, (run, run_draws)) in zip(axes, runs.items()):
    simulated = run_draws.observation_values.numpy().T.ravel()
    ax.plot(np.repeat(data, R), simulated, '.', ms=3, alpha=.3,
            label='draws at a sample')
    ax.plot([2.4, 2.9], [2.4, 2.9], 'k--', lw=1, label='1:1')
    ax.set(xlabel='Measured density (t/m3)',
           ylabel='Simulated density at the sample (t/m3)',
           title=f'{name}: {R} draws at {len(obs)} samples', aspect='equal')
    ax.legend(loc='upper left')
_ = fig.suptitle('Data honored exactly, or within the measurement error')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 4.6)
# sphinx_gallery_end_ignore

# %%
# Down one hole the difference is clearer. The exact mean follows every wiggle of the
# noisy data and its band closes at each sample. The noisy mean smooths through them.
# At the samples it is closer to the truth here, and on average over 20 more truths
# (checked below). Over the whole unit the two means differ little.
#
# First the cells of the third hole and its samples.

# %%
hole_x = CHOICES['holes_x'][2]
hole = np.isclose(xyz[:, 0], hole_x) & on_section     # one column
z, at = xyz[hole, 2], np.isclose(xyz[obs, 0], hole_x)  # and its samples

# %%
# The kriging mean and its +/- 2 sd band down that hole, for both runs.

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, (name, m) in zip(axes, moments.items()):
    mean, sd = m.mean.numpy()[hole], np.sqrt(m.variance.numpy()[hole])
    ax.fill_betweenx(z, mean - 2 * sd, mean + 2 * sd,
                     color='C0', alpha=.25, label='kriging mean +/- 2 sd')
    ax.plot(mean, z, 'C0-', label='kriging mean')
    ax.plot(truth[hole], z, 'k:', label='truth (synthetic)')
    ax.plot(data[at], xyz[obs[at], 2], 'o', color='C2', label='samples')
    ax.set(xlabel='Density (t/m3)', title=f'{name}, hole x = {hole_x:g} m')
axes[0].set_ylabel('z (m)')
_ = fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=4)
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 4.8)
# sphinx_gallery_end_ignore

# %%
# The kriging mean versus the realizations
# ----------------------------------------
# ``moments()`` gives the kriging mean and variance in closed form, without sampling.
# The mean is the average of all possible realizations, so it is smooth. Each
# realization keeps the full variability of the model. We continue with the exact run.

# %%
exact_moments = moments['exact (noise 0)']
krig_mean, krig_var = exact_moments.mean.numpy(), exact_moments.variance.numpy()
values = draws.values.numpy()
pd.Series({
    f'max |average of {R} draws - kriging mean| (t/m3)':
        np.abs(values.mean(0) - krig_mean).max(),
    'variance of the draws / kriging variance':
        values.var(0, ddof=1).sum() / krig_var.sum(),
    'spread over the unit (sd, t/m3): kriging mean': krig_mean.std(),
    'spread over the unit (sd, t/m3): one realization': values[0].std(),
    'spread over the unit (sd, t/m3): truth': truth.std(),
}, name='value').round(4).to_frame()

# %%
# The kriging mean, the average of the realizations and the histograms over the unit.

# %%
fig, axes = plt.subplots(1, 3, width_ratios=(1, 1, .8))
show_section(axes[0], full(krig_mean), 'Kriging mean')
image = show_section(axes[1], full(values.mean(0)), f'Average of {R} realizations')
fig.colorbar(image, ax=axes[:2], label='Density (t/m3)')
bins = np.linspace(2.3, 3.0, 36)
for v, label in ((truth, 'truth (synthetic)'), (values[0], 'realization 1'),
                 (krig_mean, 'kriging mean')):
    axes[2].hist(v, bins, histtype='step', lw=1.8, density=True, label=label)
axes[2].set(xlabel='Density (t/m3)', ylabel='Probability density (1/(t/m3))',
            title='Values over the unit')
_ = axes[2].legend()
# sphinx_gallery_start_ignore
fig.set_size_inches(14, 3.8)
# sphinx_gallery_end_ignore

# %%
# The spread shrinks near the data
# --------------------------------
# The kriging standard deviation is zero at exact data and grows toward the prior
# 0.10 t/m3 away from them. "Away" is the graph distance from the nearest sample. It
# is in meters across the layering; steps along the bedding count a third.

# %%
krig_sd = np.sqrt(krig_var)
by_distance(krig_sd, [0, .1, 1, 2, 4, np.inf], 'mean sd (t/m3)')

# %%
# The standard deviation on the section, and against the distance to the data.

# %%
fig, axes = plt.subplots(1, 2, width_ratios=(1.6, 1))
image = show_section(axes[0], full(krig_sd), 'Kriging standard deviation',
                     cmap='magma', clim=(0, .1), points='white')
fig.colorbar(image, ax=axes[0], label='Standard deviation (t/m3)')
axes[1].plot(distance, krig_sd, '.', ms=3, alpha=.4, label='unit cells')
axes[1].axhline(SD, color='k', ls='--', lw=1, label='prior sd')
axes[1].axvline(CHOICES['length_scale_m'], color='C2', ls=':', label='length scale')
axes[1].set(xlabel='Geological distance to the nearest sample (m)',
            ylabel='Standard deviation (t/m3)', title='Spread against distance to data')
_ = axes[1].legend(loc='lower right')
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 3.8)
# sphinx_gallery_end_ignore

# %%
# In 3D, cut open at y = 22 m. On the section the low-spread zones are vertical bands,
# because each hole crosses the whole unit. They stretch along y (visible in 3D) and
# along the bedding between holes, where the length scale is three times longer.
# ``sd_view`` (hidden) draws a standard deviation cut at y = 22 m with the samples in
# white and, optionally, the fault plane.

# %%
sd_view(krig_sd, obs,
        'Kriging standard deviation, cut at y = 22 m (white: samples)').show()

# %%
# Checking what the realizations reproduce
# ----------------------------------------
# Realizations should reproduce the data (shown above), the model's histogram and an
# honest spread. Because the deposit is synthetic, we can count how often the truth
# falls inside each central interval of the draws. One truth is a single, spatially
# correlated test, so we repeat it on 20 more synthetic truths. Only the noisy run
# matches how the data were made; the exact run ignores the measurement error. The
# truths come from the same simulator, so this tests the conditioning, not the
# covariance model or the finite basis.

# %%
LEVELS = np.array([.2, .4, .5, .6, .8, .9, .95])


def coverage(run, truth_values):
    """Share of unit cells whose truth lies inside each central interval of the
    draws."""
    simulated = run.simulate(realizations=R, seed=SEED).values.numpy()
    lower = np.quantile(simulated, .5 - LEVELS / 2, axis=0)
    upper = np.quantile(simulated, .5 + LEVELS / 2, axis=0)
    return ((truth_values >= lower) & (truth_values <= upper)).mean(axis=1)


# %%
# Twenty more synthetic truths, each with its own noisy samples at the same locations,
# conditioned once without and once with the measurement error.

# %%
noise_variances = {'exact (noise 0)': 0., 'noisy': CHOICES['measurement_sd'] ** 2}
repeats = {name: [] for name in noise_variances}
errors = {name: [] for name in noise_variances}
for k in range(CHOICES['check_truths']):
    other = simulator.simulate(realizations=1, seed=1000 + k, mean=MEAN)
    other_truth = other.values[0].numpy()
    rng = np.random.default_rng(1000 + k)
    other_data = other_truth[obs] + rng.normal(0., CHOICES['measurement_sd'], len(obs))
    for name, noise_variance in noise_variances.items():
        run = simulator.condition(obs, other_data, mean=MEAN,
                                  noise_variance=noise_variance)
        repeats[name].append(coverage(run, other_truth))
        mean_error = run.moments().mean.numpy() - other_truth
        errors[name].append(np.sqrt(np.mean(mean_error[obs] ** 2)))

# %%
# The share of cells covered, per nominal central interval (columns).

# %%
page_coverage = coverage(noisy, truth)
# mean coverage of an interval between two of R ranked draws
expected = LEVELS * (R - 1) / (R + 1)
rows = {f'expected with {R} draws': expected, 'page truth, noisy run': page_coverage}
for name, per_truth in repeats.items():
    rows[f"{CHOICES['check_truths']} truths, {name}"] = np.mean(per_truth, axis=0)
pd.DataFrame(rows, index=pd.Index(LEVELS, name='nominal')).T.round(2)

# %%
# And the error of the kriging mean at the samples, averaged over the 20 truths.

# %%
rms = {name: np.mean(per_truth) for name, per_truth in errors.items()}
pd.Series(rms, name='RMS error of the mean at the samples (t/m3)').round(4).to_frame()

# %%
# The draws against the model histogram and the samples.

# %%
fig, ax = plt.subplots()
ax.hist(values.ravel(), bins, density=True, color='C0', alpha=.5,
        label=f'all {R} draws, all cells')
ax.hist(data, bins[::4], density=True, histtype='step', color='C2', lw=2,
        label='samples')
pdf = np.exp(-.5 * ((bins - MEAN) / SD) ** 2) / (SD * np.sqrt(2 * np.pi))
ax.plot(bins, pdf, 'k--', label='model N(2.65, 0.10)')
ax.set(xlabel='Density (t/m3)', ylabel='Probability density (1/(t/m3))',
       title='Histogram reproduction')
ax.legend(loc='upper left')
print(f"draws: mean {values.mean():.3f}, sd {values.std():.3f} t/m3 "
      f"(model {MEAN}, {SD})")

# %%
# The coverage of the intervals, against the nominal level.

# %%
fig, ax = plt.subplots()
for name, color in (('noisy', 'C0'), ('exact (noise 0)', 'C1')):
    per_truth = np.array(repeats[name])
    ax.fill_between(LEVELS, *np.percentile(per_truth, [10, 90], axis=0),
                    color=color, alpha=.2)
    ax.plot(LEVELS, per_truth.mean(0), 'o-', color=color,
            label=f'{name}, {len(per_truth)} truths (band 10-90 %)')
ax.plot(LEVELS, page_coverage, 'x', color='k', label='noisy, the page truth')
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='1:1')
ax.plot(LEVELS, expected, 'k:', lw=1.5, label=f'expected with {R} draws')
ax.set(xlabel='Nominal central interval (-)', ylabel='Fraction of cells covered (-)',
       title='Interval coverage of synthetic truths', xlim=(0, 1), ylim=(0, 1),
       aspect='equal')
_ = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))

# %%
# The draws reproduce the model histogram, not the 24 samples: the model's mean and sd
# are CP choices. Even a perfect model covers less than nominal with 64 draws (dotted
# line); the noisy run follows that line. The exact run covers less, because it
# treats the measurement error as signal.

# %%
# A domain-aware run across a fault
# ---------------------------------
# The faulted model has the same fold with a vertical fault at x = 50 m. The fault has
# no offset here, so the cells are identical and only connectivity changes. Each fault
# block is embedded on its own, so data never cross the fault. Only the unit ``lower``
# is simulated. We condition both models on the two western holes and compare the
# eastern cells.

# %%
f_model, f_graph, f_simulator = build('faulted')
assert np.allclose(f_graph.positions, xyz)  # same cells, same order: indices carry over
in_west = xyz[obs, 0] < 50                  # samples of the two western holes
east_cells = xyz[:, 0] > 50
west = obs[in_west]
print('fault blocks of the faulted unit:',
      np.unique(f_simulator.embedding.component_ids))

# %%
# Condition both models on the western samples and compare 8 conditioned draws in the
# eastern cells with the prior draws of the same seed.

# %%
rows, cases = {}, {}
for name, sim in (('no fault', simulator), ('fault at x = 50 m', f_simulator)):
    run = sim.condition(west, data[in_west], mean=MEAN)
    prior_draws = sim.simulate(realizations=8, seed=SEED, mean=MEAN).values.numpy()
    conditioned = run.simulate(realizations=8, seed=SEED).values.numpy()
    cases[name] = np.sqrt(run.moments().variance.numpy())
    gap = np.abs(conditioned - prior_draws)[:, east_cells].max()
    rows[name] = {
        'east cells: max |conditioned - prior draw| (t/m3)': f'{gap:.2e}',
        'east cells: min sd (t/m3)': f'{cases[name][east_cells].min():.3f}',
    }
pd.DataFrame(rows).T

# %%
# The kriging sd of both models on the section, with the western samples.

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, (name, sd) in zip(axes, cases.items()):
    image = show_section(ax, full(sd), f'Kriging sd, {name}', cmap='magma',
                         clim=(0, .1), points=None)
    ax.plot(xyz[west, 0], xyz[west, 2], 'wo', ms=5, mec='k', mew=.5,
            label='samples (west holes)')
    faulted = name != 'no fault'
    ax.axvline(50, color='#4cc3ff', lw=2, ls='-' if faulted else '--',
               label='fault at x = 50 m' if faulted else 'x = 50 m, no fault')
fig.legend(handles=[*axes[0].get_legend_handles_labels()[0], axes[1].get_lines()[-1]],
           loc='outside lower center', ncol=3)
_ = fig.colorbar(image, ax=axes, label='Standard deviation (t/m3)')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 3.8)
# sphinx_gallery_end_ignore

# %%
# Without the fault, the western data move the eastern draws by up to 0.3 t/m3. With
# it, the eastern draws equal the prior draws exactly, and their sd stays 0.10 t/m3.
# In 3D the eastern block keeps the prior spread right up to the fault plane.

# %%
sd_view(cases['fault at x = 50 m'], west,
        'Faulted model: kriging sd from the west holes only (blue: fault)',
        fault=True).show()

# %%
# Choices made here
# -----------------
# * Density with a known mean of 2.65 t/m3 and a prior sd of 0.10 t/m3 (simple kriging).
# * A Gaussian covariance of length scale 5 m across the bedding, ratio 3 along it.
# * 1024 frequencies, 64 realizations, seed 13; 20 extra truths for the coverage check.
# * Four vertical holes, every second cell; the noisy run uses the measurement sd
#   0.04 t/m3.

# %%
# With real data
# --------------
# * Samples sit off cell centers: ``embedding.query(graph, positions)`` embeds them
#   for ``condition``.
# * Densities and grades are rarely Gaussian. Transform them to normal scores first, as
#   :ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py` does.
# * The mean is rarely known: ``unknown_mean_variance`` approaches ordinary kriging.
# * Many exact samples load the finite basis and shrink the sd: watch
#   ``FiniteBasisWarning``.

# %%
# Exercises
# ---------
# * Set ``measurement_sd`` to 0.08 t/m3. How do the RMS errors and the hole band change?
# * Draw the 20 truths from a simulator with a length scale of 8 m and repeat the
#   coverage check. What does a wrong covariance do to the intervals?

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
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'torch', 'scipy', 'numpy',
            'pandas', 'matplotlib', 'pyvista')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 3
