"""
Local anisotropy maps
=====================

A single anisotropy ratio says grades run the same distance along the layering
everywhere. Real folds and faults change that from place to place. This page builds
full-grid maps of the anisotropy ratio and the continuity scale and passes them to the
geological metric. It then shows what they do to distances, simulated fields and
directional variograms: the distances that set an estimate's covariance and so its
kriging weights.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (geological metric, graph, embedding, Gaussian
                       fields, diagnostics and the small folded example model),
                       ``torch`` (the spectral Gaussian-field engine), ``scipy`` (sparse
                       graphs and shortest paths), ``matplotlib`` and ``pyvista`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py` builds the
   metric with one ratio. The resource pages use it the same way:
   :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py` (distance
   and variograms) and :ref:`sphx_glr_tutorials_g_resource_estimation_g07_simulation.py`
   (Gaussian fields on geological coordinates).
"""

# %%
# A folded layer and the choices of this page
# -------------------------------------------
# The model is a small anticline computed by GemPy, with its scalar-field gradient on a
# dense grid. We map the continuity of the layer ``lower``. The settings below are this
# page's own, not the series ``CHOICES`` (ratio 2, length scale 9 m, stencil radius 2).

# %%
import dataclasses
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.sparse import diags, triu

from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
from gempy_plugins.property_estimation.geological_coordinates.diagnostics import (
    directional_variograms, embedding_quality)

SETTINGS = dict(                   # all CP-defined for this synthetic example
    length_scale_m=5.,             # Gaussian length scale across the layering
    uniform_ratio=5.,              # the single ratio of the uniform case
    ratio_from_dip=(2., 8., 25.),  # ratio 2 where flat, 8 at dips of 25 degrees or more
    weak_zone=(62., 78., 0.5),     # continuity scale falls from 1 to 0.5 between these x (m)
    embedding=dict(stencil_radius=3, landmarks=32, dimensions=3),
    n_frequencies=1024, realizations=64, seed=13)
ZONES = {'left limb': (0., 25.), 'hinge': (40., 60.), 'weak zone': (78., 100.)}   # checks only
print(*(f"{key:<16} {value}" for key, value in SETTINGS.items()), sep='\n')

model = make_geological_model('folded', resolution=(40, 10, 40), compute_gradients=True)
grid = model.grid.dense_grid
shape, xyz = tuple(int(n) for n in grid.resolution), grid.values
spacing = np.diff(grid.extent)[::2] / shape   # 2.5 x 4 x 2.5 m cells
A, J, EXTENT = SETTINGS['length_scale_m'], shape[1] // 2, (0, 100, 0, 100)   # J: the section y = 22 m
print(f"grid {shape}, cells {spacing} m, section y = {xyz.reshape(*shape, 3)[0, J, 0, 1]:.0f} m")

# %%
# Bedding dip and the two maps
# ----------------------------
# The metric reads the bedding normal from the gradient of the GemPy scalar field; its
# angle to the vertical is the dip. A first, uniform metric supplies the normals, which
# do not depend on the ratio. Both arguments of ``GeologicalMetricField.from_gempy``
# accept one value per grid cell. The length scale across the layering is
# ``length_scale * continuity_scale``; along the layering it is that times the ratio.
# Here the CP assumes:
#
# * **Ratio map.** The hinge is fractured and short along the layering (ratio 2). The
#   straight limbs are long (ratio 8). The ratio follows the dip.
# * **Continuity map.** East of x = 62 m lies a weak zone, for example fractured rock
#   next to a fault. It halves both length scales; the ratio stays 5.
#
# The 3D view cuts the layer open at y = 22 m. The ratio follows the dip all along the
# fold axis; the weak zone is a slab across the east limb.

# %%
base = GeologicalMetricField.from_gempy(model, 'lower', anisotropy_ratio=SETTINGS['uniform_ratio'])
inside = base.active_mask.ravel()          # cells of the layer with a valid gradient
dip = np.where(inside, np.degrees(np.arccos(np.clip(np.abs(base.normals[:, 2]), 0, 1))), 0.)
lo, hi, full_dip = SETTINGS['ratio_from_dip']
ratio_map = lo + (hi - lo) * np.clip(dip / full_dip, 0, 1)
x0, x1, weak = SETTINGS['weak_zone']
t = np.clip((xyz[:, 0] - x0) / (x1 - x0), 0, 1)
scale_map = 1 - (1 - weak) * t * t * (3 - 2 * t)   # smooth step
CASES = {'uniform': (SETTINGS['uniform_ratio'], 1.), 'ratio map': (ratio_map, 1.),
         'continuity map': (SETTINGS['uniform_ratio'], scale_map)}
zone_of = {name: inside & (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) for name, (x0, x1) in ZONES.items()}
print(f"{inside.sum()} layer cells; dip {dip[inside].min():.1f} to {dip[inside].max():.1f} degrees")
print(f"{'length scale (m)':<16}" + ''.join(f"{z:>22}" for z in ZONES))
for case, (ratio, scale) in CASES.items():
    along, across = (A * np.broadcast_to(v, inside.shape) for v in (ratio * scale, scale))
    print(f"{case:<16}" + ''.join(f"{along[m].mean():>10.1f} along{across[m].mean():>4.1f} across"
                                  for m in zone_of.values()))


def section(values):
    """The y = 22 m section of a flat full-grid array, NaN outside the layer."""
    return np.where(inside, values, np.nan).reshape(shape)[:, J, :].T


def zone_lines(ax):
    """Grey bands and names of the zones checked below, at the top of a section."""
    for name, (x0, x1) in ZONES.items():
        ax.axvspan(x0, x1, ymin=0.9, color='0.3', alpha=0.25, lw=0)
        ax.text((x0 + x1) / 2, 0.95, name, ha='center', va='center', fontsize=8, transform=ax.get_xaxis_transform())
    ax.set(xlabel='x (m)', ylabel='z (m)', ylim=(25, 90))


fig, axes = plt.subplots(1, 3, figsize=(14, 3.3), layout='constrained')
for ax, values, label, cmap in ((axes[0], dip, 'Bedding dip (degrees)', 'cividis'),
                                (axes[1], ratio_map, 'Anisotropy ratio (-)', 'viridis'),
                                (axes[2], scale_map, 'Continuity scale (-)', 'magma')):
    fig.colorbar(ax.imshow(section(values), origin='lower', extent=EXTENT, cmap=cmap), ax=ax, label=label)
    zone_lines(ax)
    ax.set_title(label.split(' (')[0])
_ = fig.suptitle('Dip from the scalar-field gradient and the two maps, section y = 22 m (grey: zones checked below)')


def to_grid(arrays):
    """pyvista grid of the layer cells; arrays are flat (C order over x, y, z)."""
    volume = pv.ImageData(dimensions=np.add(shape, 1), spacing=spacing, origin=np.asarray(grid.extent)[::2])
    for name, values in arrays.items():
        volume.cell_data[name] = np.asarray(values, float).reshape(shape).ravel(order='F')
    return volume.extract_cells(np.flatnonzero(inside.reshape(shape).ravel(order='F')))


BAR = dict(vertical=True, position_x=0.89, position_y=0.2, height=0.6, width=0.05, n_labels=3,
           title_font_size=12, label_font_size=10, fmt='%.1f')   # right-hand scalar bar


def frame(plotter, title, zoom=1.2, z_axis=True):
    plotter.add_mesh(layer.outline(), color='#555555', line_width=1)
    plotter.add_text(title, font_size=10)
    plotter.camera_position = [(240, -180, 170), (60, 30, 52), (0, 0, 1)]
    plotter.camera.zoom(zoom)
    plotter.show_bounds(xtitle='x (m)', ytitle='y (m)', ztitle='z (m)' if z_axis else ' ', font_size=8, location='outer',
                        n_xlabels=3, n_ylabels=2, n_zlabels=2, fmt='%.0f', show_zaxis=z_axis, show_zlabels=z_axis)


def space_bar_titles(plotter):
    """Keep scalar-bar titles clear of the top label."""
    for bar in plotter.scalar_bars.values():
        bar.SetVerticalTitleSeparation(6)


layer = to_grid({'ratio': ratio_map, 'scale': scale_map})
plotter = pv.Plotter(shape=(1, 2), window_size=(1100, 500))
for k, (name, cmap, title) in enumerate((('ratio', 'viridis', 'Ratio'), ('scale', 'magma', 'Continuity'))):
    plotter.subplot(0, k)
    cut = layer.clip(normal='y', origin=(50, 22, 50), invert=False)   # a copy per panel, y > 22 m
    plotter.add_mesh(cut, scalars=name, cmap=cmap, ambient=0.35,
                     scalar_bar_args=dict(BAR, title=f'{name.capitalize()} (-)'))
    frame(plotter, f'{title} map, layer cut at y = 22 m')
space_bar_titles(plotter)
plotter.show()

# %%
# Passing the maps to the metric
# ------------------------------
# Each case builds a metric, a graph and an embedding as on the resource pages; only
# the two arguments change. The metric stores the full maps.

# %%
def build(case, ratio, scale, e=SETTINGS['embedding']):
    metric = GeologicalMetricField.from_gempy(model, 'lower', anisotropy_ratio=ratio, continuity_scale=scale)
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=e['stencil_radius'])
    print(f"{case:<15}", {k: v if isinstance(v, float) else f"map {v['minimum']:.2f} to {v['maximum']:.2f}"
                          for k, v in metric.scale_metadata.items()})
    return dict(graph=graph, embedding=GeologicalEmbedding.from_graph(graph, landmarks=e['landmarks'],
                                                                      dimensions=e['dimensions']))


built = {case: build(case, ratio, scale) for case, (ratio, scale) in CASES.items()}

# %%
# Distance from three samples
# ---------------------------
# Graph shortest paths give the geological distance from one cell to all others. We
# start from three samples, one per zone, and keep the nearest. Distances count metres
# across a layering of scale 1, so equal numbers mean equal correlation in every case.
# The white line is one length scale, 5 m, where the Gaussian correlation is still 0.61.
# The volume within it is the rock a sample informs strongly; through the covariance it
# shapes the kriging weights. In 3D, along the fold axis (y), the ratio map
# stretches the limb footprints and shrinks the hinge one. The continuity map shrinks
# only the eastern one.

# %%
targets = np.array([[12., 22., 50.], [50., 22., 62.], [88., 22., 50.]])   # figure choice
sources = np.array([np.argmin(np.linalg.norm(built['uniform']['graph'].positions - p, axis=1)) for p in targets])
distance, footprint = {}, {}
for case, b in built.items():
    paths = b['graph'].shortest_paths(sources)            # (3 sources, active nodes)
    distance[case] = np.full(inside.size, np.nan)
    distance[case][b['graph'].node_indices] = paths.min(axis=0)
    footprint[case] = (paths <= A).sum(axis=1) * np.prod(spacing)   # m3 within one length scale
print(f"{'m3 within 5 m':<16}" + ''.join(f"{z:>12}" for z in ZONES))
for case, volumes in footprint.items():
    print(f"{case:<16}" + ''.join(f"{v:>12,.0f}" for v in volumes))

fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), layout='constrained')
for ax, (case, full) in zip(axes, distance.items()):
    image = ax.imshow(section(full), origin='lower', extent=EXTENT, cmap='magma_r', vmin=0, vmax=20)
    ax.contour(section(full), levels=[A], origin='lower', extent=EXTENT, colors='w', linewidths=1.5)
    ax.plot(*targets[:, [0, 2]].T, 'c*', ms=13, mec='k', label='samples')
    zone_lines(ax)
    ax.set_title(case)
axes[0].legend(loc='lower left', fontsize=8)
fig.colorbar(image, ax=axes, label='Geological distance to\nnearest sample (m)')
_ = fig.suptitle('Geological distance from three samples, section y = 22 m; white: one length scale (5 m)')

# In 3D, seen from above: the cells within one length scale of the samples (y = 22 m).
# One scalar bar, on the last panel, serves all three (shared scale).
SHARED_DISTANCE = 'Distance (m),\nshared scale'
plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 500))
for k, case in enumerate(built):
    reach = to_grid({'distance': np.nan_to_num(distance[case], nan=1e9)})
    plotter.subplot(0, k)
    plotter.add_mesh(reach.threshold(A, scalars='distance', invert=True), scalars='distance',
                     cmap='magma_r', clim=(0, A), show_scalar_bar=k == 2,
                     scalar_bar_args=dict(BAR, title=SHARED_DISTANCE))
    plotter.add_mesh(layer.copy(), color=model.structural_frame.get_element_by_name('lower').color, opacity=0.1)
    frame(plotter, f'{case}: cells within 5 m of a sample', zoom=0.95, z_axis=False)   # z: seen from above
    plotter.camera.Elevation(30)
space_bar_titles(plotter)
plotter.show()

# %%
# Unconditional simulations
# -------------------------
# A Gaussian field on each embedding shows the continuity the maps imply. All three
# cases share the covariance, the number of frequencies and the seed; only the geometry
# differs. The ratio-map embedding stays close to the uniform one, so the same seed
# gives nearly the same pattern. The continuity-map embedding departs from it more.
# Compare the texture, not the values. The 3D view adds slices at
# x = 50 m (the hinge) and z = 45 m (a horizontal cut through both limbs). The weak
# zone of the continuity map has a clearly finer texture. The ratio map's change is
# subtle by eye; the variograms below measure it.

# %%
fields = {case: GaussianFieldSimulator(b['embedding'], GaussianCovariance(A), dtype='float64',
                                       n_frequencies=SETTINGS['n_frequencies'])
          .simulate(realizations=SETTINGS['realizations'], seed=SETTINGS['seed']) for case, b in built.items()}

fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), layout='constrained')
for ax, (case, field) in zip(axes, fields.items()):
    image = ax.imshow(field.to_grid(0)[:, J, :].T, origin='lower', extent=EXTENT, cmap='RdBu_r', vmin=-2.5, vmax=2.5)
    zone_lines(ax)
    ax.set_title(f'{case}, realization 1')
fig.colorbar(image, ax=axes, label='Gaussian value (standard units)')
_ = fig.suptitle('One unconditional realization per case, seed 13, section y = 22 m')

SHARED_VALUE = 'Value (-),\nshared scale'
plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 500))
for k, (case, field) in enumerate(fields.items()):
    plotter.subplot(0, k)
    slices = to_grid({'value': field.to_grid(0).ravel()}).slice_orthogonal(x=50, y=22, z=45).combine()
    plotter.add_mesh(slices, scalars='value', cmap='RdBu_r', clim=(-2.5, 2.5), lighting=False,
                     show_scalar_bar=k == 2, scalar_bar_args=dict(BAR, title=SHARED_VALUE))
    frame(plotter, f'{case}: realization 1, three slices', zoom=0.95)
space_bar_titles(plotter)
plotter.show()

# %%
# Directional variograms in each zone
# -----------------------------------
# ``directional_variograms`` pairs neighbouring cells along and across the layering and
# averages the semivariance over the 64 realizations. We restrict the graph to one zone
# at a time. All cases then use the same pairs, so their bars compare directly. Black
# ticks show the intended value: the Gaussian model on the local metric distance of the
# same candidate pairs.


def zone_variogram(graph, values, in_zone, max_separation):
    """Realised (library) and intended semivariance along and across the layering."""
    mask = diags(in_zone[graph.node_indices].astype(float))
    sub = dataclasses.replace(graph, adjacency=(mask @ graph.adjacency @ mask).tocsr())
    sub.adjacency.eliminate_zeros()
    result = directional_variograms(sub, values, max_separation=max_separation)
    start, end = triu(sub.adjacency, k=1).nonzero()
    delta = sub.positions[end] - sub.positions[start]
    length, normals = np.linalg.norm(delta, axis=1), graph.metric.normals[graph.node_indices]
    cosine = np.sqrt((np.sum(delta * normals[start], 1) ** 2 + np.sum(delta * normals[end], 1) ** 2) / 2) / length
    cost = graph.metric.edge_costs(graph.node_indices[start], graph.node_indices[end])
    for name, keep in (('parallel', cosine <= .25), ('perpendicular', cosine >= .9)):   # the library's split
        keep &= length <= max_separation
        result[name]['intended'] = float(np.mean(1 - np.exp(-0.5 * (cost[keep] / A) ** 2)))
    return result


MAX_SEPARATION = 13.   # m, reaches the stencil's longest edges along y
vario = {(case, z): zone_variogram(built[case]['graph'], fields[case].values.numpy(), m, MAX_SEPARATION)
         for case in built for z, m in zone_of.items()}
for (case, zone), r in vario.items():
    print(f"{case:<15} {zone:<10} along {r['parallel']['semivariance']:.3f} (intended {r['parallel']['intended']:.3f})"
          f"   across {r['perpendicular']['semivariance']:.3f} (intended {r['perpendicular']['intended']:.3f})")
gaps = [abs(r[d]['semivariance'] - r[d]['intended']) for r in vario.values() for d in ('parallel', 'perpendicular')]
print(f"|realised - intended|: median {np.median(gaps):.3f}, largest {max(gaps):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout='constrained', sharey=True)
colors = {'uniform': '0.6', 'ratio map': '#3b7dd8', 'continuity map': '#d8573b', 'both maps': '#8c5bb5'}
for ax, direction, label in ((axes[0], 'parallel', 'Along'), (axes[1], 'perpendicular', 'Across')):
    for i, zone in enumerate(ZONES):
        for k, case in enumerate(built):
            r, x = vario[case, zone][direction], i + (k - 1) * 0.27
            ax.bar(x, r['semivariance'], 0.25, color=colors[case], label=case if i == 0 else None)
            ax.plot([x - 0.12, x + 0.12], [r['intended']] * 2, 'k-', lw=2, label='intended' if i == k == 0 else None)
    n = vario['uniform', 'hinge'][direction]
    ax.set(xticks=range(3), xticklabels=list(ZONES), title=f'{label} the layering, separations up to 13 m',
           xlabel=f'Zone (hinge: {n["pairs"]} pairs, mean {n["mean_separation"]:.1f} m)')
axes[0].set(ylabel='Semivariance (standard units$^2$)', ylim=(0, 1))
axes[0].legend(loc='upper left', fontsize=8)
_ = fig.suptitle('Directional variograms of 64 realizations per zone; bars realised, ticks intended')

# %%
# The directions of change are as intended. The ratio map raises the along-layering
# semivariance in the hinge and lowers it on the limbs, leaving the across values
# alone. The continuity map raises both in the weak zone only. The sizes are not
# exact. Realised values miss the ticks by about 0.01 typically and by 0.08 at worst.
# The worst case is across the layering in the weak zone, whose 2.5 m length scale is
# one cell.

# %%
# How accurate is it?
# -------------------
# The simulator does not use graph distances directly but an embedding that
# approximates them. ``embedding_quality`` checks it against held-out graph distances.
# Its provisional targets: neighbour overlap at least 0.9, 90th-percentile distance
# error at most 0.15 and covariance error at most 0.05. A fourth case combines both maps.

# %%
built['both maps'] = build('both maps', ratio_map, scale_map)
quality = {case: embedding_quality(b['graph'], b['embedding'], length_scale=A) for case, b in built.items()}
for case, q in quality.items():
    print(f"{case:<15} overlap {q['neighbor_overlap']:.3f}  distance P90 {q['distance_relative_p90']:.3f}  "
          f"covariance P90 {q['covariance_absolute_p90']:.3f}  passes targets: {q['passes_provisional_targets']}")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout='constrained')
for ax, (key, target, label) in zip(axes, (('neighbor_overlap', 0.9, 'Neighbour overlap, target at least'),
                                           ('distance_relative_p90', 0.15, 'Distance error P90, target at most'),
                                           ('covariance_absolute_p90', 0.05, 'Covariance error P90, target at most'))):
    ax.bar(range(4), [quality[c][key] for c in quality], color=[colors[c] for c in quality])
    ax.axhline(target, color='k', ls='--', lw=1)
    ax.set(xticks=range(4), title=f'{label} {target}', ylabel=label.split(',')[0] + ' (-)')
    ax.set_xticklabels(list(quality), rotation=20, fontsize=8)
_ = fig.suptitle('Embedding quality against the provisional targets (dashed lines)')

# %%
# Only the uniform case meets all three targets. Each single map meets the distance
# target but misses the overlap and covariance targets; both maps together miss all
# three. The range and ratio maps in the plugin's design notes
# (``GEOLOGICAL_SIMULATION.md``) also miss. Their neighbour overlaps were 0.86 to 0.88
# and covariance errors 0.049 to 0.074; no tested setting passed all targets. The maps
# here are stronger (ratio 2 to 8, scale down to 0.5) and miss by more. **The
# accuracy of local maps is provisional.** Treat the direction of each effect as
# reliable and its size as approximate.

# %%
# Feeding the estimate
# --------------------
# The resource pages build ``GeologicalMetricField.from_gempy`` with one ratio per
# domain. Passing maps instead changes every downstream distance. That changes the
# covariance, and with it the kriging weights and the simulated fields. A sample in the
# hinge informs about a third of the volume it informs under the uniform ratio (printed
# above).
# :ref:`sphx_glr_tutorials_g_resource_estimation_p16_anisotropy_and_the_estimate.py`
# compares the estimates. Before using a map, print its ``embedding_quality`` as above.

# %%
# Choices made here
# -----------------
# * Length scale 5 m, uniform ratio 5 and a ratio of 2 to 8 following the dip.
# * A weak zone whose scale falls to 0.5 between x = 62 and 78 m.
# * All CP-defined for this synthetic example. Zones and samples are display choices.

# %%
# With real data
# --------------
# * Base each map on evidence: directional variograms per structural domain, mapped
#   fracture density or the CP's reading of the fold style. Keep maps smooth.
# * The resource series uses a global neighbourhood. If the CP restricts the search,
#   select the samples by the same geological distance.
# * Record the maps and their quality numbers with the continuity model of the
#   estimate (``T1-4.2(ii)``).

# %%
# Exercises
# ---------
# * Set the weak-zone scale to 0.8. Do the covariance errors meet the target?
# * Make the ratio grow in the hinge instead. How do the footprints change?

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
