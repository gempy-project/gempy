"""
Local anisotropy maps
=====================

A single anisotropy ratio says grades run the same distance along the layering
everywhere. Real folds and faults change that from place to place. This page builds
full-grid maps of the anisotropy ratio and the continuity scale and passes them to the
geological metric. It then shows what they do to distances, simulated fields and
directional variograms: the distances that set an estimate's covariance and so its
kriging weights.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 6 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (geological metric, graph, embedding,
   Gaussian fields, diagnostics and the small folded example model), ``torch`` (the
   spectral Gaussian-field engine), ``scipy`` (sparse graphs and shortest paths),
   ``matplotlib`` and ``pyvista`` (figures), ``pandas`` (the result tables)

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
# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.sparse import diags, triu

# %%
# The plugin pieces: the metric, the graph, the embedding, the Gaussian fields and the
# diagnostics.

# %%
from gempy_plugins.property_estimation.examples.geological_models import (
    make_geological_model,
)
from gempy_plugins.property_estimation.gaussian_fields import (
    GaussianCovariance, GaussianFieldSimulator,
)
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField,
)
from gempy_plugins.property_estimation.geological_coordinates.diagnostics import (
    directional_variograms, embedding_quality,
)

# %%
# Every setting of the page sits in one dictionary; the table lists them.

# %%
SETTINGS = dict(                   # all CP-defined for this synthetic example
    length_scale_m=5.,             # Gaussian length scale across the layering
    uniform_ratio=5.,              # the single ratio of the uniform case
    ratio_from_dip=(2., 8., 25.),  # ratio 2 if flat, 8 at dips of 25 degrees or more
    weak_zone=(62., 78., 0.5),     # scale falls from 1 to 0.5 between these x (m)
    embedding=dict(stencil_radius=3, landmarks=32, dimensions=3),
    n_frequencies=1024, realizations=64, seed=13,
)
ZONES = {   # checks only
    'left limb': (0., 25.), 'hinge': (40., 60.), 'weak zone': (78., 100.),
}
pd.Series(SETTINGS, name='value').to_frame()

# %%
# Build the folded model with its gradient and read the grid it was evaluated on.

# %%
model = make_geological_model('folded', resolution=(40, 10, 40), compute_gradients=True)
grid = model.grid.dense_grid
shape, xyz = tuple(int(n) for n in grid.resolution), grid.values
spacing = np.diff(grid.extent)[::2] / shape   # 2.5 x 4 x 2.5 m cells
LENGTH, EXTENT = SETTINGS['length_scale_m'], (0, 100, 0, 100)
J = shape[1] // 2   # J: the section y = 22 m
section_y = xyz.reshape(*shape, 3)[0, J, 0, 1]
print(f"grid {shape}, cells {spacing} m, section y = {section_y:.0f} m")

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
# First the dip, from the normals of a uniform metric.

# %%
base = GeologicalMetricField.from_gempy(
    model, 'lower', anisotropy_ratio=SETTINGS['uniform_ratio'],
)
inside = base.active_mask.ravel()          # cells of the layer with a valid gradient
vertical_part = np.clip(np.abs(base.normals[:, 2]), 0, 1)
dip = np.where(inside, np.degrees(np.arccos(vertical_part)), 0.)

# %%
# Then the ratio map, which rises with the dip, and the continuity map, a smooth step
# down to the weak-zone scale.

# %%
low, high, full_dip = SETTINGS['ratio_from_dip']
ratio_map = low + (high - low) * np.clip(dip / full_dip, 0, 1)
start, stop, weak = SETTINGS['weak_zone']
ramp = np.clip((xyz[:, 0] - start) / (stop - start), 0, 1)
scale_map = 1 - (1 - weak) * ramp * ramp * (3 - 2 * ramp)   # smooth step
CASES = {
    'uniform': (SETTINGS['uniform_ratio'], 1.),
    'ratio map': (ratio_map, 1.),
    'continuity map': (SETTINGS['uniform_ratio'], scale_map),
}

# %%
# The three cases as numbers: the mean length scale along and across the layering in
# each zone that we check later. First the cells of each zone, and the size and dip
# range of the layer.

# %%
zone_of = {
    name: inside & (xyz[:, 0] >= lo_x) & (xyz[:, 0] <= hi_x)
    for name, (lo_x, hi_x) in ZONES.items()
}
print(f"{inside.sum()} layer cells; dip {dip[inside].min():.1f} to "
      f"{dip[inside].max():.1f} degrees")

# %%
rows = {}
for case, (ratio, scale) in CASES.items():
    along, across = (
        LENGTH * np.broadcast_to(values, inside.shape)
        for values in (ratio * scale, scale)
    )
    rows[case] = {
        (zone, direction): values[mask].mean()
        for zone, mask in zone_of.items()
        for direction, values in (('along', along), ('across', across))
    }
pd.DataFrame(rows).T.round(1).rename_axis('length scale (m)')

# %%
# ``section`` cuts a flat full-grid array at y = 22 m, for the 2D figures.

# %%
def section(values):
    """The y = 22 m section of a flat full-grid array, NaN outside the layer."""
    return np.where(inside, values, np.nan).reshape(shape)[:, J, :].T


# %%
# The dip and the two maps on the section y = 22 m. The grey bands mark the three zones
# we check below.

# %%

# sphinx_gallery_start_ignore
def zone_lines(ax):
    """Grey bands and names of the zones checked below, at the top of a section."""
    for name, (lo_x, hi_x) in ZONES.items():
        ax.axvspan(lo_x, hi_x, ymin=0.9, color='0.3', alpha=0.25, lw=0)
        ax.text((lo_x + hi_x) / 2, 0.95, name, ha='center', va='center', fontsize=8,
                transform=ax.get_xaxis_transform())
    ax.set(xlabel='x (m)', ylabel='z (m)', ylim=(25, 90))
# sphinx_gallery_end_ignore


fig, axes = plt.subplots(1, 3)
panels = (
    (dip, 'Bedding dip (degrees)', 'cividis'),
    (ratio_map, 'Anisotropy ratio (-)', 'viridis'),
    (scale_map, 'Continuity scale (-)', 'magma'),
)
for ax, (values, label, cmap) in zip(axes, panels):
    image = ax.imshow(section(values), origin='lower', extent=EXTENT, cmap=cmap)
    fig.colorbar(image, ax=ax, label=label)
    zone_lines(ax)
    ax.set_title(label.split(' (')[0])
# sphinx_gallery_start_ignore
fig.suptitle('Dip from the scalar-field gradient and the two maps, section y = 22 m')
fig.set_size_inches(11, 3.6)
# sphinx_gallery_end_ignore

# %%
# ``to_grid`` turns a flat full-grid array into a PyVista grid of the layer cells. The
# outline, title, camera, axes and scalar bars come from hidden helpers.

# %%
def to_grid(arrays):
    """PyVista grid of the layer cells; arrays are flat (C order over x, y, z)."""
    origin = np.asarray(grid.extent)[::2]
    volume = pv.ImageData(dimensions=np.add(shape, 1), spacing=spacing, origin=origin)
    for name, values in arrays.items():
        cells = np.asarray(values, float).reshape(shape)
        volume.cell_data[name] = cells.ravel(order='F')
    keep = inside.reshape(shape).ravel(order='F')
    return volume.extract_cells(np.flatnonzero(keep))


# sphinx_gallery_start_ignore
BAR = dict(vertical=True, position_x=0.89, position_y=0.2, height=0.6, width=0.05,
           n_labels=3, title_font_size=12, label_font_size=10, fmt='%.1f')
LOWER_COLOR = model.structural_frame.get_element_by_name('lower').color


def new_plotter(columns):
    """A plotter with one panel per case, side by side."""
    return pv.Plotter(shape=(1, columns), window_size=(550 * columns, 500))


def frame(plotter, title, zoom=1.2, z_axis=True, elevation=0):
    """Outline, title, camera and axes of one 3D panel."""
    plotter.add_mesh(layer.outline(), color='#555555', line_width=1)
    plotter.add_text(title, font_size=10)
    plotter.camera_position = [(240, -180, 170), (60, 30, 52), (0, 0, 1)]
    plotter.camera.zoom(zoom)
    plotter.camera.Elevation(elevation)
    plotter.show_bounds(
        xtitle='x (m)', ytitle='y (m)', ztitle='z (m)' if z_axis else ' ', font_size=8,
        location='outer', n_xlabels=3, n_ylabels=2, n_zlabels=2, fmt='%.0f',
        show_zaxis=z_axis, show_zlabels=z_axis,
    )


def space_bar_titles(plotter):
    """Keep scalar-bar titles clear of the top label."""
    for bar in plotter.scalar_bars.values():
        bar.SetVerticalTitleSeparation(6)
# sphinx_gallery_end_ignore

# %%
# The layer cut open at y = 22 m, coloured by the ratio and by the continuity scale.

# %%
layer = to_grid({'ratio': ratio_map, 'scale': scale_map})
plotter = new_plotter(2)
maps = (('ratio', 'viridis', 'Ratio'), ('scale', 'magma', 'Continuity'))
for k, (name, cmap, title) in enumerate(maps):
    plotter.subplot(0, k)
    cut = layer.clip(normal='y', origin=(50, 22, 50), invert=False)   # y > 22 m
    plotter.add_mesh(
        cut, scalars=name, cmap=cmap, ambient=0.35,
        scalar_bar_args=dict(BAR, title=f'{name.capitalize()} (-)'),
    )
    frame(plotter, f'{title} map, layer cut at y = 22 m')
space_bar_titles(plotter)
plotter.show()

# %%
# Passing the maps to the metric
# ------------------------------
# Each case builds a metric, a graph and an embedding as on the resource pages; only
# the two arguments change. The metric stores the full maps.

# %%
def build(ratio, scale, emb=SETTINGS['embedding']):
    """Metric, graph and embedding of one case; the maps are the two arguments."""
    metric = GeologicalMetricField.from_gempy(
        model, 'lower', anisotropy_ratio=ratio, continuity_scale=scale,
    )
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=emb['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(
        graph, landmarks=emb['landmarks'], dimensions=emb['dimensions'],
    )
    return dict(graph=graph, embedding=embedding, scales=metric.scale_metadata)


# %%
# What each metric stores for its scales: one number, or the range of a map.

# %%
built = {case: build(ratio, scale) for case, (ratio, scale) in CASES.items()}


def scale_summary(case):
    """The stored scale metadata of one case: a number, or 'map minimum to maximum'."""
    return {
        key: value if isinstance(value, float)
        else f"map {value['minimum']:.2f} to {value['maximum']:.2f}"
        for key, value in built[case]['scales'].items()
    }


pd.DataFrame({case: scale_summary(case) for case in built}).T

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
# The samples are the cells nearest to three chosen points, one per zone.

# %%
targets = np.array([[12., 22., 50.], [50., 22., 62.], [88., 22., 50.]])  # figure choice
positions = built['uniform']['graph'].positions
sources = np.array([
    np.argmin(np.linalg.norm(positions - point, axis=1)) for point in targets
])

# %%
# For each case: the distance to the nearest sample, and the volume within one length
# scale of each sample.

# %%
distance, footprint = {}, {}
for case, pieces in built.items():
    graph = pieces['graph']
    paths = graph.shortest_paths(sources)            # (3 sources, active nodes)
    distance[case] = np.full(inside.size, np.nan)
    distance[case][graph.node_indices] = paths.min(axis=0)
    footprint[case] = (paths <= LENGTH).sum(axis=1) * np.prod(spacing)   # m3 within 5 m
pd.DataFrame(footprint, index=list(ZONES)).T.round(0).rename_axis(
    columns='m3 within 5 m'
)

# %%
# The distance on the section y = 22 m, with the white line at one length scale.

# %%
fig, axes = plt.subplots(1, 3)
for ax, (case, full) in zip(axes, distance.items()):
    image = ax.imshow(section(full), origin='lower', extent=EXTENT,
                      cmap='magma_r', vmin=0, vmax=20)
    ax.contour(section(full), levels=[LENGTH], origin='lower', extent=EXTENT,
               colors='w', linewidths=1.5)
    ax.plot(*targets[:, [0, 2]].T, 'c*', ms=13, mec='k', label='samples')
    zone_lines(ax)
    ax.set_title(case)
axes[0].legend(loc='lower center')   # under the arch, clear of the data
fig.colorbar(image, ax=axes, label='Geological distance to\nnearest sample (m)')
_ = fig.suptitle(
    'Geological distance from three samples, section y = 22 m; '
    'white: one length scale (5 m)'
)
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 3.8)
# sphinx_gallery_end_ignore

# %%
# In 3D, seen from above: the cells within one length scale of the samples (y = 22 m).
# One scalar bar, on the last panel, serves all three (shared scale).

# %%
plotter = new_plotter(3)
for k, case in enumerate(built):
    reach = to_grid({'distance': np.nan_to_num(distance[case], nan=1e9)})
    plotter.subplot(0, k)
    plotter.add_mesh(
        reach.threshold(LENGTH, scalars='distance', invert=True), scalars='distance',
        cmap='magma_r', clim=(0, LENGTH), show_scalar_bar=k == 2,
        scalar_bar_args=dict(BAR, title='Distance (m),\nshared scale'),
    )
    plotter.add_mesh(layer.copy(), color=LOWER_COLOR, opacity=0.1)
    frame(plotter, f'{case}: cells within 5 m of a sample',
          zoom=0.95, z_axis=False, elevation=30)   # z: seen from above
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
fields = {}
for case, pieces in built.items():
    simulator = GaussianFieldSimulator(
        pieces['embedding'], GaussianCovariance(LENGTH), dtype='float64',
        n_frequencies=SETTINGS['n_frequencies'],
    )
    fields[case] = simulator.simulate(
        realizations=SETTINGS['realizations'], seed=SETTINGS['seed'],
    )

# %%
# The first realization of each case on the section y = 22 m.

# %%
fig, axes = plt.subplots(1, 3)
for ax, (case, field) in zip(axes, fields.items()):
    image = ax.imshow(field.to_grid(0)[:, J, :].T, origin='lower', extent=EXTENT,
                      cmap='RdBu_r', vmin=-2.5, vmax=2.5)
    zone_lines(ax)
    ax.set_title(f'{case}, realization 1')
fig.colorbar(image, ax=axes, label='Gaussian value (standard units)')
_ = fig.suptitle('One unconditional realization per case, seed 13, section y = 22 m')
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 3.8)
# sphinx_gallery_end_ignore

# %%
# The same realizations in 3D, with the three slices.

# %%
plotter = new_plotter(3)
for k, (case, field) in enumerate(fields.items()):
    plotter.subplot(0, k)
    values = to_grid({'value': field.to_grid(0).ravel()})
    slices = values.slice_orthogonal(x=50, y=22, z=45).combine()
    plotter.add_mesh(
        slices, scalars='value', cmap='RdBu_r', clim=(-2.5, 2.5), lighting=False,
        show_scalar_bar=k == 2,
        scalar_bar_args=dict(BAR, title='Value (-),\nshared scale'),
    )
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

# %%
# ``restrict`` keeps only the graph edges whose two ends lie in the zone.

# %%
def restrict(graph, in_zone):
    """The graph with only the edges that stay inside the zone."""
    mask = diags(in_zone[graph.node_indices].astype(float))
    adjacency = (mask @ graph.adjacency @ mask).tocsr()
    sub = dataclasses.replace(graph, adjacency=adjacency)
    sub.adjacency.eliminate_zeros()
    return sub


# %%
# ``pair_geometry`` describes the candidate pairs of that graph: their length, the angle
# of the pair to the bedding normal (as a cosine) and their cost in the local metric.

# %%
def pair_geometry(graph, sub):
    """Length, cosine to the bedding normal and metric cost of each candidate pair."""
    first, second = triu(sub.adjacency, k=1).nonzero()
    delta = sub.positions[second] - sub.positions[first]
    length = np.linalg.norm(delta, axis=1)
    normals = graph.metric.normals[graph.node_indices]
    along_normal_1 = np.sum(delta * normals[first], 1)
    along_normal_2 = np.sum(delta * normals[second], 1)
    cosine = np.sqrt((along_normal_1 ** 2 + along_normal_2 ** 2) / 2) / length
    nodes = graph.node_indices
    cost = graph.metric.edge_costs(nodes[first], nodes[second])
    return length, cosine, cost


# %%
# ``zone_variogram`` returns the realised (library) and the intended semivariance along
# and across the layering.

# %%
def zone_variogram(graph, values, in_zone, max_separation):
    """Realised (library) and intended semivariance along and across the layering."""
    sub = restrict(graph, in_zone)
    result = directional_variograms(sub, values, max_separation=max_separation)
    length, cosine, cost = pair_geometry(graph, sub)
    # the library's split into pairs along and across the bedding
    splits = (('parallel', cosine <= .25), ('perpendicular', cosine >= .9))
    for name, keep in splits:
        keep &= length <= max_separation
        gauss = 1 - np.exp(-0.5 * (cost[keep] / LENGTH) ** 2)
        result[name]['intended'] = float(np.mean(gauss))
    return result


# %%
# Run it for every case in every zone.

# %%
MAX_SEPARATION = 13.   # m, reaches the stencil's longest edges along y
vario = {
    (case, zone): zone_variogram(
        built[case]['graph'], fields[case].values.numpy(), mask, MAX_SEPARATION,
    )
    for case in built for zone, mask in zone_of.items()
}

# %%
# The table gives realised and intended values; the print summarises how far apart they
# are.

# %%
table = pd.DataFrame({
    key: {
        'along': r['parallel']['semivariance'],
        'along intended': r['parallel']['intended'],
        'across': r['perpendicular']['semivariance'],
        'across intended': r['perpendicular']['intended'],
    }
    for key, r in vario.items()
}).T
gaps = pd.concat([
    (table['along'] - table['along intended']).abs(),
    (table['across'] - table['across intended']).abs(),
])
print(f"|realised - intended|: median {gaps.median():.3f}, largest {gaps.max():.3f}")
table.round(3).rename_axis(['case', 'zone'])

# %%
# Bars are the realised semivariance in each zone, black ticks the intended value.

# %%

# sphinx_gallery_start_ignore
COLORS = {'uniform': '0.6', 'ratio map': '#3b7dd8', 'continuity map': '#d8573b',
          'both maps': '#8c5bb5'}


def finish_variogram(fig, axes):
    """Labels, one legend entry per case and the title of the variogram figure."""
    for ax, label in zip(axes, ('Along', 'Across')):
        pairs = vario['uniform', 'hinge'][('parallel', 'perpendicular')[label == 'Across']]
        ax.set(xticks=range(3), xticklabels=list(ZONES),
               title=f'{label} the layering, separations up to 13 m',
               xlabel=f'Zone (hinge: {pairs["pairs"]} pairs, '
                      f'mean {pairs["mean_separation"]:.1f} m)')
    axes[0].set(ylabel='Semivariance (standard units$^2$)', ylim=(0, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    tick = plt.Line2D([], [], color='k', lw=2)
    axes[0].legend(handles + [tick], labels + ['intended'], loc='upper left', fontsize=8)
    fig.suptitle('Directional variograms of 64 realizations per zone; '
                 'bars realised, ticks intended')
    fig.set_size_inches(10, 4)
# sphinx_gallery_end_ignore


fig, axes = plt.subplots(1, 2, sharey=True)
for ax, direction in zip(axes, ('parallel', 'perpendicular')):
    for i, zone in enumerate(ZONES):
        for k, case in enumerate(built):
            result = vario[case, zone][direction]
            x = i + (k - 1) * 0.27   # three bars per zone
            ax.bar(x, result['semivariance'], 0.25, color=COLORS[case],
                   label=case if i == 0 else None)
            ax.plot([x - 0.12, x + 0.12], [result['intended']] * 2, 'k-', lw=2)
# sphinx_gallery_start_ignore
finish_variogram(fig, axes)
# sphinx_gallery_end_ignore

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
built['both maps'] = build(ratio_map, scale_map)
pd.DataFrame({'both maps': scale_summary('both maps')}).T

# %%
# The quality of each case against the three targets.

# %%
quality = {
    case: embedding_quality(pieces['graph'], pieces['embedding'], length_scale=LENGTH)
    for case, pieces in built.items()
}
names = {
    'neighbor_overlap': 'overlap',
    'distance_relative_p90': 'distance P90',
    'covariance_absolute_p90': 'covariance P90',
    'passes_provisional_targets': 'passes targets',
}
pd.DataFrame(quality).T[list(names)].rename(columns=names).infer_objects().round(3)

# %%
# The same three numbers as bars, with each target as a dashed line.

# %%
TARGETS = (
    ('neighbor_overlap', 0.9, 'Neighbour overlap, target at least'),
    ('distance_relative_p90', 0.15, 'Distance error P90, target at most'),
    ('covariance_absolute_p90', 0.05, 'Covariance error P90, target at most'),
)
fig, axes = plt.subplots(1, 3)
for ax, (key, target, label) in zip(axes, TARGETS):
    ax.bar(range(4), [quality[c][key] for c in quality],
           color=[COLORS[c] for c in quality])
    ax.axhline(target, color='k', ls='--', lw=1)
    ax.set(xticks=range(4), xticklabels=list(quality),
           title=f'{label} {target}', ylabel=label.split(',')[0] + ' (-)')
_ = fig.suptitle('Embedding quality against the provisional targets (dashed lines)')
# sphinx_gallery_start_ignore
for ax in axes:
    ax.tick_params(axis='x', labelrotation=20, labelsize=8)
    ax.title.set_fontsize(9)
fig.set_size_inches(12, 4)
# sphinx_gallery_end_ignore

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
# hinge informs about a third of the volume it informs under the uniform ratio (the
# footprint table above).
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
# row shows the installed metadata (``importlib.metadata``) and the module actually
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
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'numpy', 'scipy', 'torch',
            'pandas', 'matplotlib', 'pyvista')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 2
