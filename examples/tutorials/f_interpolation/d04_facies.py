"""
Facies
======

Facies are categories, not numbers: an average of shale and sandstone means nothing.
This page builds facies by truncating a Gaussian field: thresholds turn one latent
field into ordered facies with target proportions. It then conditions the facies to
drillhole logs and lets continuity vary in space. That last step is still
provisional, so this page is alpha while the Gaussian pages are beta.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (example model, geological metric, Gaussian
                       fields and truncated Gaussian facies), ``torch`` (the spectral
                       engine), ``scipy`` (graphs and normal quantiles),
                       ``matplotlib`` (2D figures), ``pyvista`` (3D figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   The metric, graph and embedding come from
   :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py` to
   :ref:`sphx_glr_tutorials_e_geological_space_c03_embeddings_and_tetrahedra.py`.
   Facies threshold the Gaussian fields of
   :ref:`sphx_glr_tutorials_f_interpolation_b02_gaussian_simulation.py` and are
   conditioned like :ref:`sphx_glr_tutorials_f_interpolation_c03_conditional_simulation.py`.
"""

# %%
# The model and the choices
# -------------------------
# We fill the ``lower`` unit of a folded model cut by a vertical fault at x = 50 m.
# The fault has no throw, so its two fault blocks hold the same number of cells.
# Facies never continue across it.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from scipy.stats import norm

from gempy_plugins.property_estimation.categorical_fields import TruncatedGaussianFacies, facies_diagnostics
from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
from gempy_plugins.property_estimation.geological_coordinates.diagnostics import embedding_quality

CHOICES = dict(                       # CP-defined for this synthetic example
    resolution=(32, 12, 32),          # cells in x, y, z (3.1 x 3.3 x 3.1 m)
    names=('shale', 'limestone', 'sandstone'), proportions=(.3, .4, .3),   # in this order
    anisotropy_ratio=5, length_scale_m=5.,   # ratio along / across bedding; length across bedding
    stencil_radius=3, landmarks=32, dimensions=3, n_frequencies=1024, realizations=128, seed=13,
    truth_seed=2024, holes_x_m=(14.1, 35.9),  # two vertical drillholes, both in the west block
    continuity_scale=(.6, 1.4), shown=7,   # length-scale multiplier west to east; realization 8 in figures
)
print('\n'.join(f"{key:<18} {value}" for key, value in CHOICES.items()))

model = make_geological_model('faulted', resolution=CHOICES['resolution'])
grid = model.grid.dense_grid
RES, EXTENT = np.asarray(grid.resolution), np.asarray(grid.extent)
CELL = (EXTENT[1::2] - EXTENT[::2]) / RES
J = 5                                 # the y index of the section (and of the holes)
Y_SECTION, R = grid.values.reshape(*RES, 3)[0, J, 0, 1], CHOICES['shown']
COLORS = ['#616b7b', '#86b6b0', '#edc66e']
FACIES = dict(cmap=ListedColormap(COLORS), norm=BoundaryNorm(np.arange(4) - .5, 3))
LEGEND = [Patch(color=c, label=n) for c, n in zip(COLORS, CHOICES['names'])]
CLIP = dict(normal='y', origin=(0, Y_SECTION, 0), invert=False, crinkle=True)   # keep whole cells north of the section


def build(continuity_scale=1.):
    """Metric, graph, embedding and spectral simulator for the lower unit."""
    metric = GeologicalMetricField.from_gempy(model, 'lower', anisotropy_ratio=CHOICES['anisotropy_ratio'],
                                              continuity_scale=continuity_scale)
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=CHOICES['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(graph, landmarks=CHOICES['landmarks'], dimensions=CHOICES['dimensions'])
    simulator = GaussianFieldSimulator(embedding, GaussianCovariance(CHOICES['length_scale_m']),
                                       n_frequencies=CHOICES['n_frequencies'], dtype='float64')
    return graph, embedding, simulator


def full(values, embedding):          # active-node values on the full grid, shaped (nx, ny, nz), NaN outside
    out = np.full(RES.prod(), np.nan)
    out[embedding.node_indices] = np.asarray(values)
    return out.reshape(RES)


def section(ax, array, title, **kw):  # draw the y = Y_SECTION slice of a full-grid array; NaN cells stay blank
    image = ax.imshow(np.ma.masked_invalid(array[:, J, :].T), origin='lower', extent=EXTENT[[0, 1, 4, 5]],
                      interpolation='nearest', **kw)
    ax.axvline(50., color='#c44343', lw=1.2)
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)', ylim=(25, 82))
    return image


def cells(array, name):               # PyVista grid of the unit's cells (the finite ones) with one cell array
    image = pv.ImageData(dimensions=RES + 1, spacing=CELL, origin=EXTENT[::2])
    image.cell_data[name] = array.ravel(order='F')       # VTK cells run with x fastest
    return image.extract_cells(np.flatnonzero(np.isfinite(image.cell_data[name])))


def frame(plotter, title):              # title, fault outline, axes (no y labels: they hit x = 0) and camera
    plotter.add_title(title, font_size=11)
    plotter.add_mesh(pv.Plane(center=(50, 20, 55), direction=(1, 0, 0), i_size=60, j_size=40).extract_feature_edges(),
                     color='#c44343', line_width=3)
    plotter.show_bounds(xtitle='x (m)', ytitle='y (north)', ztitle='z (m)', font_size=12, location='outer',
                        fmt='%.0f', n_xlabels=3, show_ylabels=False, n_zlabels=3)
    plotter.camera_position = [(-80., -150., 140.), (50., 20., 52.), (0., 0., 1.)]


graph, embedding, simulator = build()
print(f"{len(graph.node_indices)} cells in the lower unit, {np.bincount(graph.component_ids)} per fault block")

# %%
# Thresholds from target proportions
# ----------------------------------
# A truncated Gaussian model draws one standard Gaussian field and cuts it at
# thresholds. The thresholds are the normal quantiles of the cumulative proportions.
# A 30 % shale share puts the first cut where 30 % of a standard normal lies below it.

# %%
facies_model = TruncatedGaussianFacies(simulator, CHOICES['proportions'], names=CHOICES['names'])
print('thresholds (standard units):', np.round(facies_model.thresholds, 3))
print('check, norm.cdf of thresholds:', np.round(norm.cdf(facies_model.thresholds), 3))

z = np.linspace(-3.5, 3.5, 400)
cuts = np.r_[-np.inf, facies_model.thresholds, np.inf]
fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.plot(z, norm.pdf(z), color='k')
for code, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
    inside = (z >= lo) & (z < hi)
    ax.fill_between(z[inside], norm.pdf(z[inside]), color=COLORS[code],
                    label=f"{CHOICES['names'][code]}: {CHOICES['proportions'][code]:.0%} of the area")
for t in facies_model.thresholds:
    ax.axvline(t, color='k', ls='--', lw=1)
    ax.text(t, .42, f" {t:+.3f}", fontsize=10)
ax.set(title='Thresholds cut the standard normal density into the target proportions',
       xlabel='latent Gaussian value (standard units, -)', ylabel='probability density (-)', ylim=(0, .45))
ax.legend(loc='upper left', title='facies')

# %%
# One latent field, one facies realization
# ----------------------------------------
# The facies simulator calls the Gaussian simulator with a zero mean and cuts its
# values. With the same seed, the latent field and the facies are the same draw.
# The fold sets the orientation, so the facies bodies follow the bedding. In 3D the
# unit is clipped at the section, keeping whole cells north of the cut.

# %%
latent = simulator.simulate(realizations=CHOICES['realizations'], seed=CHOICES['seed']).values.numpy()
prior = facies_model.simulate(realizations=CHOICES['realizations'], seed=CHOICES['seed'])
codes = prior.values.numpy()
print('latent fields cut by hand equal the facies:', np.array_equal(np.digitize(latent, cuts[1:-1]), codes))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout='constrained', sharey=True)
image = section(axes[0], full(latent[R], embedding), 'Latent Gaussian field', cmap='RdBu_r', vmin=-2.5, vmax=2.5)
fig.colorbar(image, ax=axes[0], shrink=.8, label='latent value (standard units, -)')
section(axes[1], full(codes[R], embedding), 'Facies: the same field, cut at the thresholds', **FACIES)
axes[1].legend(handles=LEGEND, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
fig.suptitle(f'Realization {R + 1}, section y = {Y_SECTION:.1f} m (red line: fault)')

# %%
mesh = cells(full(codes[R], embedding), 'facies')
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(mesh.clip(**CLIP), scalars='facies', cmap=FACIES['cmap'], clim=(-.5, 2.5), n_colors=3, lighting=False,
                 show_scalar_bar=False)
plotter.add_legend(labels=list(zip(CHOICES['names'], COLORS)), face='rectangle', bcolor='w', size=(.18, .14),
                   loc='lower right')
frame(plotter, f'Facies realization {R + 1}, clipped at y = {Y_SECTION:.1f} m (red outline: fault)')
plotter.show()

# %%
# Proportions and contacts
# ------------------------
# The proportions are targets for the whole ensemble, not quotas for each draw. One
# realization holds only a few facies bodies, so its shares scatter widely.

# %%
share = np.stack([(codes == c).mean(axis=1) for c in range(3)], axis=1)
for c, name in enumerate(CHOICES['names']):
    s_c = share[:, c]
    print(f"{name:<10} target {CHOICES['proportions'][c]:.2f}  ensemble mean {s_c.mean():.3f} (standard error "
          f"{s_c.std(ddof=1) / np.sqrt(len(s_c)):.3f})  per realization {s_c.min():.2f} to {s_c.max():.2f}")

fig, ax = plt.subplots(figsize=(8, 4.4), layout='constrained')
for c, rng in enumerate(np.random.default_rng(0).spawn(3)):     # jitter the dots sideways
    ax.scatter(c + rng.uniform(-.18, .18, len(share)), share[:, c], s=12, color=COLORS[c], edgecolors='k', lw=.3)
    ax.hlines(CHOICES['proportions'][c], c - .3, c + .3, color='r', lw=2, label='target' if c == 0 else None)
    ax.hlines(share[:, c].mean(), c - .3, c + .3, color='k', lw=2, ls='--', label='ensemble mean' if c == 0 else None)
ax.set(xticks=range(3), xticklabels=CHOICES['names'], xlabel='facies', ylabel='share of the unit (-)',
       title=f"Facies share in each of {len(share)} realizations")
ax.legend(loc='upper right')

# %%
# ``facies_diagnostics`` counts contacts across cell faces and compares neighbors
# along and across bedding. One latent field orders the facies: shale touches
# sandstone only where a cell skips the limestone band between them.
report = facies_diagnostics(graph, prior)
contacts, names = np.asarray(report['undirected_contact_counts_upper']), CHOICES['names']
print('cell-face contacts per realization:',
      {f"{names[a]}-{names[b]}": round(contacts[a, b] / len(codes)) for a, b in ((0, 1), (1, 2), (0, 2))})
for direction, row in report['directional_agreement'].items():
    print(f"same facies across one cell face, {direction:<13} to bedding: {row['same_facies_probability']:.2f}")

# %%
# Conditioning to observed facies
# -------------------------------
# Two vertical holes in the west block log the facies of every cell they cross. The
# logged facies come from one extra realization, our synthetic truth. Each observed
# facies restricts the latent value at that cell to its threshold interval.

# %%
truth = facies_model.simulate(realizations=1, seed=CHOICES['truth_seed']).values[0].numpy()
pos, west, east = graph.positions, graph.component_ids == 0, graph.component_ids == 1
holes = [np.flatnonzero(np.isclose(pos[:, 0], x, atol=CELL[0] / 2) & np.isclose(pos[:, 1], Y_SECTION))
         for x in CHOICES['holes_x_m']]
observed, observed_codes = np.concatenate(holes), truth[np.concatenate(holes)]
print('logged codes, top down:', *[truth[hole][::-1] for hole in holes], '(0 shale, 1 limestone, 2 sandstone)')

# %%
# The default sampler, ``'rejection'``, draws latent values at the holes until all
# fall in their intervals. It is exact, but with many adjacent observations few
# proposals pass; we try 20000 proposals with eight seeds. The Gibbs sampler updates
# one observation at a time inside its interval. It is approximate after a finite
# burn-in, so we compare burn-ins 128 and 512, and two seeds at burn-in 512.

# %%
for s in range(1, 9):
    try:
        facies_model.condition(observed, observed_codes, sampler='rejection', max_proposals=20000).simulate(seed=s)
    except RuntimeError as error:
        print(f'rejection, seed {s}: failed,', str(error).split(';')[0])
    else:
        print(f'rejection, seed {s}: succeeded')
seed = CHOICES['seed']
runs = {(burn_in, s): facies_model.condition(observed, observed_codes, sampler='gibbs', burn_in=burn_in)
        .simulate(realizations=CHOICES['realizations'], seed=s)
        for burn_in, s in ((128, seed), (512, seed), (512, seed + 1))}
conditional = runs[512, seed]
p, post = conditional.probabilities().numpy(), conditional.values.numpy()
print('every realization honors every logged cell:', bool(np.all(post[:, observed] == observed_codes)))
for key, label in (((128, seed), 'burn-in 128, same seed'), ((512, seed + 1), 'burn-in 512, new seed ')):
    print(f"mean change of a facies probability against burn-in 512, {label}: "
          f"{np.abs(runs[key].probabilities().numpy() - p).mean():.3f}")
print('east-block cells unlike the prior draw (same seed):', np.count_nonzero(post[:, east] != codes[:, east]))

# %%
# The rejection sampler succeeds for only two of eight seeds. Each failure used all 20000
# proposals and stopped with an error rather than approximate. Changing the burn-in
# moves the probabilities less than a new seed does, so 512 is enough here. With the
# same seed, the east block repeats the prior draw exactly: the fault isolates it from
# the holes. Below, two conditioned realizations next to the truth. They match it
# along the holes and drift away from it with distance.

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.7), layout='constrained', sharey=True)
for ax, (array, title) in zip(axes, [(full(truth, embedding), 'Synthetic truth'),
                                     (full(conditional.values[0], embedding), 'Conditioned realization 1'),
                                     (full(conditional.values[1], embedding), 'Conditioned realization 2')]):
    section(ax, array, title, **FACIES)
    ax.scatter(pos[observed, 0], pos[observed, 2], c=[COLORS[c] for c in observed_codes], s=30, edgecolors='k')
axes[-1].legend(handles=LEGEND + [plt.Line2D([], [], marker='o', ls='', mfc='w', mec='k', label='logged cell')],
                loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
fig.suptitle(f'Facies conditioned to two drillholes, section y = {Y_SECTION:.1f} m (red line: fault)')

# %%
# Facies probability maps
# -----------------------
# The share of realizations holding each facies at a cell is its probability. Near
# the holes it is 0 or 1; far from them it returns to the target proportion.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), layout='constrained', sharey=True)
for c, ax in enumerate(axes):
    image = section(ax, full(p[c], embedding), f"P({CHOICES['names'][c]})", cmap='viridis', vmin=0, vmax=1)
    ax.scatter(pos[observed, 0], pos[observed, 2], c=[COLORS[k] for k in observed_codes], s=30, edgecolors='w')
fig.colorbar(image, ax=axes[-1], shrink=.8, label='probability over 128 realizations (-)')
fig.suptitle('Facies probabilities after conditioning; dots: logged cells in their facies color')

# %%
# Because the deposit is synthetic, we can score the most probable facies against
# the truth. Limestone, the most probable facies a priori, would score about 40 %.
best = p.argmax(axis=0)
distance = np.min([np.hypot(pos[:, 0] - hx, pos[:, 1] - Y_SECTION) for hx in CHOICES['holes_x_m']], axis=0)
for label, mask in [('west, within 6 m of a hole', west & (distance <= 6)),
                    ('west, farther than 6 m', west & (distance > 6)), ('east block (no data)', east)]:
    print(f"{label:<30} most probable facies equals the truth in {np.mean(best[mask] == truth[mask]):.0%} of cells")
print('posterior shares of the unit:', np.round([(post == c).mean() for c in range(3)], 3),
      'prior targets:', CHOICES['proportions'])

# %%
# The score is high within 6 m of a hole (about two cells, measured horizontally) and
# drops with distance. Conditioning also moves the shares of the unit away from the
# targets. The holes log mostly limestone, so limestone gains. No quota pulls them back.
#
# The sandstone probability in 3D, clipped at the hole plane. The tubes are the
# holes, colored by the logged facies.

# %%
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(cells(full(p[2], embedding), 'P').clip(**CLIP), scalars='P', cmap='viridis', clim=(0, 1),
                 lighting=False, scalar_bar_args=dict(title='P(sandstone) (-)', fmt='%.1f', n_labels=6, vertical=True,
                                                      position_x=.86, position_y=.2, height=.6))
for i in observed:
    plotter.add_mesh(pv.Cylinder(center=pos[i] - [0, CELL[1], 0], direction=(0, 0, 1), radius=1.8, height=CELL[2]),
                     color=COLORS[truth[i]], lighting=False)
plotter.add_legend(labels=[(f'logged {n}', c) for n, c in zip(CHOICES['names'], COLORS)], face='rectangle',
                   bcolor='w', size=(.26, .14), loc="lower left")
frame(plotter, 'Sandstone probability after conditioning, clipped at the hole plane')
plotter.show()

# %%
# Continuity that varies in space
# -------------------------------
# So far one length scale (not a practical range) applies everywhere. A ``continuity_scale``
# map multiplies it cell by cell, from 0.6 in the west to 1.4 in the east, smoothly.
# Bedding orientation and the 5:1 anisotropy stay the same.

# %%
t = np.clip((grid.values[:, 0] - 20) / 60, 0, 1)                 # 0 west of x = 20 m, 1 east of x = 80 m
scale = CHOICES['continuity_scale'][0] + np.diff(CHOICES['continuity_scale'])[0] * t * t * (3 - 2 * t)
graph_v, embedding_v, simulator_v = build(continuity_scale=scale)
facies_v = TruncatedGaussianFacies(simulator_v, CHOICES['proportions'], names=CHOICES['names'])
prior_v = facies_v.simulate(realizations=CHOICES['realizations'], seed=CHOICES['seed'])
parallel, perpendicular, L = *graph_v.metric.local_scales(), CHOICES['length_scale_m']
print(f"intended length scale along bedding {L * parallel.min():.0f} to {L * parallel.max():.0f} m, "
      f"across bedding {L * perpendicular.min():.0f} to {L * perpendicular.max():.0f} m")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained', sharey=True)
image = section(axes[0], full(L * parallel, embedding_v), 'Intended length scale along bedding', cmap='plasma')
fig.colorbar(image, ax=axes[0], shrink=.8, label='length scale along bedding (m)')
section(axes[1], full(prior_v.values[R], embedding_v), f'Facies, realization {R + 1}', **FACIES)
axes[1].legend(handles=LEGEND, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
fig.suptitle(f'Unconditional facies, section y = {Y_SECTION:.1f} m: short bodies west, long bodies east')


# %%
# A figure alone cannot show continuity, so we measure it. For cell pairs along y,
# which runs along bedding in this fold, we count how often both hold the same facies.
def same_facies(realizations, x_cells, max_lag=6):   # share of same-facies pairs lag = 1..max_lag cells apart in y
    grids = np.stack([realizations.to_grid(r) for r in range(len(realizations.values))])[:, x_cells]
    pairs = [(grids[:, :, :-lag], grids[:, :, lag:]) for lag in range(1, max_lag + 1)]
    return [np.mean(a[(a >= 0) & (b >= 0)] == b[(a >= 0) & (b >= 0)]) for a, b in pairs]


lags = CELL[1] * np.arange(1, 7)
fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
for label, ens, ls in (('one length scale', prior, '--'), ('continuity map', prior_v, '-')):
    curves = {'west': same_facies(ens, slice(0, int(30 / CELL[0]))),           # x < 30 m
              'east': same_facies(ens, slice(int(70 / CELL[0]), None))}         # x > 70 m
    for side, color in (('west', '#1f77b4'), ('east', '#d62728')):
        ax.plot(lags, curves[side], ls=ls, marker='o', color=color, label=f"{label}, {side}")
    print(f"{label:<16} same facies at {lags[1]:.1f} m: west {curves['west'][1]:.2f}, east {curves['east'][1]:.2f}")
ax.axhline(sum(q * q for q in CHOICES['proportions']), color='k', lw=.8, ls=':', label='no continuity')
ax.set(xlabel='separation along bedding (m)', ylabel='probability of the same facies (-)', ylim=(.3, 1),
       title=f"Continuity along bedding, {CHOICES['realizations']} unconditional realizations")
ax.legend(ncol=2, fontsize=9)

# %%
# With one length scale, west and east agree. With the map, the west loses continuity
# and the east gains it. In 3D, the sandstone of the same realization inside a
# translucent shell of the unit: small bodies west, long bodies east.

# %%
sand = cells(full(prior_v.values[R], embedding_v), 'facies')
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(sand.extract_surface(algorithm='dataset_surface'), color='#bbbbbb', opacity=.15)
plotter.add_mesh(sand.threshold((1.5, 2.5), scalars='facies'), color=COLORS[2], show_edges=True, edge_color='#8a6d2b')
plotter.add_legend(labels=[('sandstone', COLORS[2]), ('rest of the unit', '#bbbbbb')], face='rectangle', bcolor='w',
                   size=(.22, .1), loc='lower right').SetPosition(.74, .06)
frame(plotter, f'Sandstone, realization {R + 1}, continuity map: short west, long east')
plotter.show()

# %%
# **Provisional accuracy.** The continuity map enters the graph distances, then the
# embedding, which reproduces them only approximately. The plugin checks this against
# provisional targets: neighbor overlap at least 0.9, P90 distance error at most 0.15,
# P90 covariance error at most 0.05. Its own study (``GEOLOGICAL_SIMULATION.md``)
# found that such maps (its "range maps") missed at least one target in every setting
# tried. The west-east contrast is reproduced, but local length scales are not exact.
# Treat continuity maps as qualitative for now.

# %%
for label, g, e in (('one length scale', graph, embedding), ('continuity map', graph_v, embedding_v)):
    q = embedding_quality(g, e, length_scale=L)    # held-out cells vs graph distances
    print(f"{label:<16} overlap {q['neighbor_overlap']:.3f}  P90 distance error {q['distance_relative_p90']:.3f}  "
          f"P90 covariance error {q['covariance_absolute_p90']:.3f}  meets targets: {q['passes_provisional_targets']}")

# %%
# Choices made here
# -----------------
# * Three ordered facies with target shares 0.3, 0.4 and 0.3, one latent field.
# * Gaussian covariance, length scale 5 m across bedding and 25 m along it.
# * Facies are logged in every cell of two holes; Gibbs sampling with burn-in 512.
# * A continuity map from 0.6 to 1.4 times the length scale, smooth from x = 20 to 80 m.
# * Every value above is CP-defined for this synthetic example, not a default.

# %%
# With real data
# --------------
# * Target proportions come from logged facies, declustered, and may trend in space.
# * Facies codes must be ordered so neighbors in the order are neighbors in nature.
#   Other contact rules need plurigaussian or other categorical models.
# * Logs are intervals, not cells; composite them to the cell size before conditioning.
# * The indicator continuity of the logs should guide the length scale and its map.

# %%
# Exercises
# ---------
# * Swap the order to ``('shale', 'sandstone', 'limestone')``. Which contact counts change?
# * Log only every third cell of each hole. Does the rejection sampler succeed now?
# * Change the map to ``(0.8, 1.2)``. How do the west and east curves move?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
