"""
2. Domains and the block model
==============================

An estimate is made domain by domain: a volume whose samples belong to one population.
This page takes the domains from the CP's GemPy model and builds the block model that
carries them. It measures how much of each cell lies in each domain. It gives every
domain a density with a stated basis. Tonnes, and so every later number, depend on it.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the synthetic project, ``BlockModel``,
   domain assignment and tonnage), ``gempy_viewer`` (the GemPy section),
   ``matplotlib`` (figures), ``pyvista`` (the 3D view)

.. admonition:: So far
   :class: tip

   ``copper_project(upto='composites')`` rebuilds the drillhole tables and the
   desurveyed samples (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`)
   and the 5 m composites with capped Cu
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`).
   This page borrows the composites of page 3, which the reader has not met yet,
   because density needs them. Page 3 explains them; here they only supply density
   measurements and positions.
"""

# %%
# Domains come from the geological model
# --------------------------------------
# Copper sits in the ``lower`` unit, and a fault splits that unit into two fault blocks
# whose grades are not connected. A domain is therefore a pair ``(lith_id,
# fault_block_id)``: a unit of the GemPy model on one side of the faults.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy_viewer as gpv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.tonnage import cell_tonnes
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, WEST,
    copper_project,
)
from gempy_plugins.resource_reporting.plotting import section_slice

project = copper_project(upto='composites')
geo_model, composites = project.geo_model, project.composites
# sphinx_gallery_start_ignore
from matplotlib.patches import Patch

FAULT_PLANE = plt.Line2D([], [], color='k', ls=':',
                         label='GemPy fault plane (x = 50 m)')
BOUNDARY = plt.Line2D(
    [], [], color='k', ls='--',
    label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)",
)
# sphinx_gallery_end_ignore

# %%
# The choices this page reads. The composite length and the cap describe the borrowed
# composites; ``SUPERSAMPLE`` is set here.

# %%
SUPERSAMPLE = 3  # CP-defined for this synthetic example (the series keeps 1)

pd.DataFrame(
    [(CHOICES['resolution'], 'cells of the block model (nx, ny, nz)'),
     (CHOICES['composite_length_m'], 'describes the borrowed composites'),
     (CHOICES['cap_pct'], 'describes the borrowed composites'),
     (SECTION, 'the figure section of the series'),
     (SAMPLE_WINDOW_M, 'composites drawn within this distance of the section'),
     (SUPERSAMPLE, 'compared below; the series keeps 1')],
    index=['resolution', 'composite_length_m', 'cap_pct', 'SECTION',
           'SAMPLE_WINDOW_M', 'SUPERSAMPLE'],
    columns=['value', 'note'],
)

# %%
# The CP's GemPy model
# --------------------
# The CP's model comes from logged contacts and mapping. Here, for brevity, it is the
# GemPy model that generated the synthetic truth, so it has no geological error (page 8
# returns to that). GemPy draws its inputs and the computed lithology in the section.
# The vertical fault at x = 50 m (its inputs are the dark points and arrow) has no
# vertical offset in this model. It still matters: grade continuity stops at it. The
# dashed line is the fault-block boundary of the block model, at x = 52 m. The domain
# section below explains the 2 m shift.

# %%
extent_y = geo_model.grid.regular_grid.extent[2:4]
cell_y = (extent_y[1] - extent_y[0]) / CHOICES['resolution'][1]
plot = gpv.plot_2d(geo_model, direction='y', cell_number=int(SECTION[1] // cell_y),
                   show_boundaries=False, show=False)
ax = plot.axes[0]
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1.2)
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f"GemPy section y = {SECTION[1]:g} m: inputs and lithology")
# sphinx_gallery_start_ignore
ax.legend(handles=[BOUNDARY], loc='upper left', bbox_to_anchor=(1.02, 1.))
# sphinx_gallery_end_ignore

# %%
# The domain keys of this model. GemPy counts the fault as the first element, so the
# unit ids start at 2. The fault block id is 0 west of the fault and 1 east of it.

# %%
unit_ids = {i + 1: unit for i, unit in enumerate(project.units) if unit != 'fault'}
pd.Series(unit_ids, name='unit').rename_axis('lith id').to_frame()

# %%
# The two mineralised domains, as ``(lith_id, fault_block_id)`` keys:

# %%
pd.Series(project.domains, name='domain key').to_frame()

# %%
# The block model
# ---------------
# ``BlockModel.from_geo_model`` reads the model's regular grid. Every per-cell array
# is flat, in the grid's order: C order over ``(nx, ny, nz)``, x slowest and z fastest.
# Coordinates are in m, volumes in m3, density in t/m3. The block model keeps every
# domain, waste included: later steps need the tonnes of waste too.

# %%
block_model = BlockModel.from_geo_model(geo_model)
nx, ny, nz = block_model.resolution
extent = np.asarray(block_model.extent)
size = (extent[1::2] - extent[::2]) / block_model.resolution
pd.Series({
    'cells': block_model.n_cells,
    'cell size (m)': size,
    'cell volume (m3)': block_model.cell_volume,
    'cell order': block_model.metadata['cell_order'],
}, dtype=object).to_frame('value')

# %%
# A cell picked by its ``(i, j, k)`` indices along x, y and z, and its position in
# every flat array. ``reshape`` gives the same cell back as a 3D array.

# %%
i, j, k = 3, 5, 20
flat = (i * ny + j) * nz + k
pd.Series({
    'cell (i, j, k)': (i, j, k),
    'flat cell': flat,
    'centre (m)': block_model.cell_centers[flat],
    'reshape agrees': block_model.reshape(block_model.lith)[i, j, k]
                      == block_model.lith[flat],
}, dtype=object).to_frame('value')

# %%
# Each domain key holds a ``volume_fraction`` array: the share of each cell inside
# that domain. With the default ``supersample=1`` it is 0 or 1, read from the cell
# centre. The volumes per domain follow:

# %%
unit_of = {key: f"{project.units[key[0] - 1]}, {'west' if key[1] == 0 else 'east'}"
           for key in sorted(block_model.volume_fraction)}
volumes = pd.DataFrame({
    'unit, block': unit_of,
    'cells': {key: int(block_model.volume_fraction[key].sum()) for key in unit_of},
    'volume (m3)': {key: block_model.volume_fraction[key].sum()
                    * block_model.cell_volume for key in unit_of},
})
volumes.index = volumes.index.map(str).rename('domain')
volumes.round(0)

# %%
# Composites take the domain of their cell
# ----------------------------------------
# Each composite gets the domain of the cell that holds it (``nearest_cell``). A
# composite that straddles the fault takes the block of its midpoint. Only the
# capped Cu of the ``lower`` unit is carried forward.

# %%
data = composites.to_conditioning_data('cu_cap')
raw = geo_model.solutions.raw_arrays
data.assign_domains(geo_model, raw.lith_block, raw.fault_block)

rows = {}
for label, key in project.domains.items():
    inside = (data.lith_id == key[0]) & (data.fault_id == key[1])
    rows[label] = {'composites': inside.sum(),
                   'holes': len(np.unique(data.hole_id[inside])),
                   'mean capped Cu (%)': data.values[inside].mean()}
pd.DataFrame(rows).T.round(2)

# %%
# The domains in section. Composites within ``SAMPLE_WINDOW_M`` of the section are
# drawn in the colour of their domain. The two mineralised domains are the ones the
# next pages estimate. The other units keep their GemPy colours; the dashed line
# splits each of them into its west and east domain.
#
# **Why the fault-block boundary is at x = 52 m.** The GemPy fault is the plane
# x = 50 m. The cells are 4 m wide, so the column from x = 48 to 52 m has its centre on
# that plane. With ``supersample=1`` that column goes to the west block. The fault
# blocks of the block model therefore meet at the cell face x = 52 m. Composites, logged
# crossings and the synthetic truth follow the same cells. Every page of the series
# draws this line, ``FAULT_BLOCK_BOUNDARY_X_M``, as the fault-block boundary.

# %%
x_cells = block_model.cell_centers[:, 0]
boundary = .5 * (x_cells[block_model.fault == 0].max()
                 + x_cells[block_model.fault == 1].min())
print(f"fault blocks of the block model meet at x = {boundary:g} m "
      f"(FAULT_BLOCK_BOUNDARY_X_M = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")

# %%
# Each domain gets an integer code, for the cells and for the composites, and a colour:
# the series colours for the two mineralised domains, GemPy's colours for the others.

# %%
keys = list(unit_of)
domain_code = np.full(block_model.n_cells, np.nan)
for code, key in enumerate(keys):
    domain_code[block_model.volume_fraction[key] > 0] = code
sample_code = np.array([keys.index((int(lith), int(block)))
                        for lith, block in zip(data.lith_id, data.fault_id)])

unit_color = {e.name: e.color for e in geo_model.structural_frame.structural_elements}
by_domain = {key: label for label, key in project.domains.items()}  # key -> WEST/EAST
colors = [DOMAIN_COLORS[by_domain[key]] if key in by_domain  # mineralised domains
          else unit_color[project.units[key[0] - 1]]  # other units: GemPy colour
          for key in keys]

# %%
# The section, with the composites near it:

# %%
array, cut = section_slice(block_model, domain_code, SECTION)
near = np.abs(data.xyz[:, cut.axis] - cut.coordinate) <= SAMPLE_WINDOW_M

fig, ax = plt.subplots()
ax.imshow(array, origin='lower', extent=cut.extent, cmap=ListedColormap(colors),
          norm=BoundaryNorm(np.arange(len(keys) + 1) - .5, len(keys)),
          interpolation='nearest')
ax.scatter(data.x[near], data.z[near], c=[colors[c] for c in sample_code[near]],
           s=30, edgecolors='k', linewidths=.8, zorder=3)
ax.axvline(50., color='k', ls=':', lw=1.2)
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1.2)
ax.set(xlabel='x (m)', ylabel='z (m)', title=f"Block-model domains, {cut.label}")
# sphinx_gallery_start_ignore
entries = {}  # one entry per mineralised domain, one per waste unit (both blocks)
for key, color in zip(keys, colors):
    if key in by_domain:
        entries[key] = Patch(color=color, label=f"{key} {unit_of[key]}")
    else:
        name = project.units[key[0] - 1]
        entries[name] = Patch(color=color,
                              label=f"{(key[0], 0)} and {(key[0], 1)} {name}, "
                                    "west and east")
dots = plt.Line2D([], [], ls='none', marker='o', markersize=6, mfc='w', mec='k', mew=.8,
                  label=f"composites within {SAMPLE_WINDOW_M:g} m,\ncoloured by domain")
ax.legend(handles=[*entries.values(), dots, FAULT_PLANE, BOUNDARY],
          loc='upper left', bbox_to_anchor=(1.02, 1.),
          title='domain (lith id, fault block id)')
# sphinx_gallery_end_ignore

# %%
# The same domains in 3D. ``to_pyvista_grid`` turns the block model into a PyVista
# grid with the domain code as cell data; ``threshold`` picks one domain at a time.
# Every domain is clipped at the section (y = 22 m), keeping whole cells north of it
# (``crinkle``); waste is translucent. The dots are the composites south of the cut, in
# the colour of their domain.
# :ref:`Page 15 <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>`
# explains each PyVista call.

# %%
import pyvista as pv

from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

grid = to_pyvista_grid(block_model, {'domain': domain_code})
domain_cells = [
    grid.threshold((code - .5, code + .5), scalars='domain').clip(
        normal='y', origin=(0., SECTION[1], 0.), invert=False, crinkle=True)
    for code in range(len(keys))
]
front = data.y < SECTION[1]                       # composites south of the cut
composite_points = [pv.PolyData(data.xyz[front & (sample_code == code)])
                    for code in range(len(keys))]
boundary = pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.),
                    i_size=100., j_size=40.).extract_feature_edges()

# %%
# Then one scene: mineralised domains opaque with their cell edges, waste translucent,
# the composites south of the cut and the fault-block boundary:

# %%
plotter = pv.Plotter()
for cells, points, key, color in zip(domain_cells, composite_points, keys, colors):
    mineralised = key in by_domain
    plotter.add_mesh(cells, color=color, opacity=1. if mineralised else .35,
                     show_edges=mineralised, edge_color='#4d4d4d',
                     label=f"{key} {by_domain[key]}" if mineralised else None)
    if points.n_points:
        plotter.add_mesh(points, color=color, point_size=11,
                         render_points_as_spheres=True)
plotter.add_mesh(boundary, color='k', line_width=2, label='fault-block boundary')
plotter.add_title('Domains clipped at y = 22 m (waste translucent), with composites',
                  font_size=11)
# sphinx_gallery_start_ignore
legend = plotter.add_legend(bcolor='w', face='rectangle', loc='lower left',
                            size=(.42, .11))
legend.SetPosition(.01, .8)  # top left, clear of the axes and the title
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]
# sphinx_gallery_end_ignore
plotter.show_axes()
plotter.show()

# %%
# Volume fractions at contacts
# ----------------------------
# A cell crossed by a contact holds two domains. With ``supersample=1`` the whole cell
# goes to the unit at its centre, so contacts are stair steps. ``supersample=3``
# evaluates the model at 3 x 3 x 3 points per cell, with no new solve, and keeps the
# share of each domain. It costs about 3 s here.

# %%
fine = BlockModel.from_geo_model(geo_model, supersample=SUPERSAMPLE)
lower_group = project.lower_group
west = project.domains[WEST]

# %%
# The lower unit (both blocks) and its west block, for the two block models. The
# dotted line is the GemPy fault plane (x = 50 m); the dashed line is the fault-block
# boundary of the block model (x = 52 m).

# %%
fig, axes = plt.subplots(2, 2, sharex=True, sharey=True)
for col, model in enumerate((block_model, fine)):
    for row, (group, what) in enumerate(((lower_group, 'both blocks'),
                                         (west, 'west block'))):
        array, cut = section_slice(model, model.domain_volume_fraction(group), SECTION)
        ax = axes[row, col]
        image = ax.imshow(array, origin='lower', extent=cut.extent, cmap='viridis',
                          vmin=0., vmax=1., interpolation='nearest')
        ax.axvline(50., color='w', ls=':', lw=1.2)
        ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='w', ls='--', lw=1.2)
        ax.set_title(f"{what}, supersample={model.metadata['supersample']}")
fig.colorbar(image, ax=axes, shrink=.6,
             label='volume fraction of the cell in the domain (-)')
fig.suptitle(f"Volume fractions of the lower unit, {cut.label}")
# sphinx_gallery_start_ignore
fig.set_size_inches(8, 7.5)  # four square sections need a taller figure
for ax in axes[-1]:
    ax.set_xlabel('x (m)')
for ax in axes[:, 0]:
    ax.set_ylabel('z (m)')
fig.legend(handles=[FAULT_PLANE, BOUNDARY], loc='outside lower center', ncol=2)
# sphinx_gallery_end_ignore

# %%
# Two effects show. At the curved contacts, cells hold partial fractions. At the
# fault, the column of cells between x = 48 and 52 m has its centre on the fault plane.
# With ``supersample=1`` it all goes to the west block. With 3 x 3 x 3 points, the
# middle points still lie on the plane, so the west block keeps two thirds of it.
# The volumes per domain:

# %%
groups = {**project.domains, 'lower unit, both blocks': lower_group}
compared = pd.DataFrame({
    f"supersample={model.metadata['supersample']} (m3)": {
        label: model.domain_volume_fraction(key).sum() * model.cell_volume
        for label, key in groups.items()}
    for model in (block_model, fine)
}).rename_axis('domain')
compared['change (%)'] = 100 * (compared.iloc[:, 1] / compared.iloc[:, 0] - 1)
compared.round(1)

# %%
# The unit volume changes little; the split between the blocks changes more. The
# series keeps ``supersample=1``, a CP choice for this synthetic example, so every page
# shares one block model. A real study would weigh this difference against the run time.

# %%
# Density with a recorded basis
# -----------------------------
# Tonnes are volume times density, so density needs as much care as grade. There is
# no default density and no default basis (dry or wet). Here density is the mean
# measured dry density of the composites in each logged unit (``T1-3.7(i)``,
# ``T1-3.7(iv)``).

# %%
logged = composites.logged_domain.astype(int)
measured = composites.variables['density']
density = pd.DataFrame({
    project.units[lith - 1]: {
        'lith id': lith,
        'composites': np.isfinite(measured[logged == lith]).sum(),
        'mean (t/m3)': np.nanmean(measured[logged == lith]),
        'std (t/m3)': np.nanstd(measured[logged == lith]),
    } for lith in np.unique(block_model.lith).astype(int)
}).T.rename_axis('unit')
density.round(3)

# %%
# Every domain of a unit gets the unit's value. ``set_density`` records the basis
# with the values:

# %%
density_by_unit = dict(zip(density['lith id'].astype(int), density['mean (t/m3)']))
block_model.set_density(
    {key: density_by_unit[key[0]] for key in block_model.volume_fraction}, basis='dry')
recorded = block_model.metadata['density']
pd.Series({k: v for k, v in recorded.items() if k != 'mapping'}, dtype=object).to_frame(
    'recorded')

# %%
# With volume and density in place, the block model gives tonnes per domain before
# any grade is estimated:

# %%
tonnes = {label: np.nansum(cell_tonnes(block_model, domain=key))
          for label, key in project.domains.items()}
tonnes['all material'] = np.nansum(cell_tonnes(block_model))
pd.Series(tonnes, name='tonnes (t, dry)').rename_axis('domain').to_frame().round(0)

# %%
# Choices made here
# -----------------
# * Domains are the two fault blocks of the ``lower`` unit of the CP's GemPy model.
# * The block model uses the model's 4 m grid and ``supersample=1`` (stair-step
#   contacts); ``supersample=3`` was compared, not adopted.
# * Composites take the domain of the cell holding their midpoint.
# * Density is the mean measured dry density per logged unit, applied to each domain
#   of that unit, with the basis ``'dry'`` recorded.

# %%
# With real data
# --------------
# * The CP's model is interpolated from logged contacts and differs from reality; its
#   assumptions are a CP note (``T1-4.1(i)``).
# * Faults have throw, and domains may also follow grade shells or alteration.
# * Density comes from dedicated measurements (with their method and moisture), not
#   from every assay interval, and may vary within a unit.
# * Cell size follows the drill spacing and the mining selectivity, not only the model
#   grid.

# %%
# Exercises
# ---------
# * Build the block model with ``supersample=2``. With an even number of points per
#   cell none lies on the fault plane: how do the west and east volumes compare?
# * Give the ``lower`` unit a density 0.1 t/m3 higher. By how many tonnes does each
#   mineralised domain change?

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


def built_with(package):
    """The installed metadata version, and the version and folder of the module."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = getattr(module, '__version__', '?') if module else 'not imported'
    return {'installed metadata': installed, 'imported': imported,
            'imported from': str(Path(source).parent) if source else 'no file'}


# %%
# One row per package:

# %%
packages = ["gempy", "gempy_engine", "gempy_plugins", "gempy_viewer", "numpy", "pandas",
            "matplotlib", "pyvista"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 3
