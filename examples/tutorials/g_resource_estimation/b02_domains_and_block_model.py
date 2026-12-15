"""
2. Domains and the block model
==============================

An estimate is made domain by domain: a volume whose samples belong to one population.
This page takes the domains from the CP's GemPy model and builds the block model that
carries them. It measures how much of each cell lies in each domain. It gives every
domain a density with a stated basis. Tonnes, and so every later number, depend on it.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the synthetic project, ``BlockModel``, domain
                       assignment and tonnage), ``gempy_viewer`` (the GemPy section),
                       ``matplotlib`` (figures), ``pyvista`` (the 3D view)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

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
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy_viewer as gpv      # sets its own matplotlib style on import; restored after its figure
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.tonnage import cell_tonnes
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, FAULT_BLOCK_BOUNDARY_X_M, SAMPLE_WINDOW_M, SECTION, WEST, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice

project = copper_project(upto='composites')
geo_model, composites = project.geo_model, project.composites
for name in ('resolution', 'composite_length_m', 'cap_pct'):    # the last two describe the borrowed composites
    print(f"{name:<20} {CHOICES[name]}")
print(f"{'SECTION':<20} {SECTION}  (the figure section of the series)")
print(f"{'SAMPLE_WINDOW_M':<20} {SAMPLE_WINDOW_M}  (composites drawn within this distance of the section)")
SUPERSAMPLE = 3           # CP-defined for this synthetic example (compared below; the series keeps 1)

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
plot = gpv.plot_2d(geo_model, direction='y', cell_number=int(SECTION[1] // cell_y), show_boundaries=False,
                   show=False)
plot.axes[0].axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1.2)
plot.axes[0].legend(handles=[plt.Line2D([], [], color='k', ls='--',
                                        label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")],
                    loc='upper left', fontsize=10, frameon=True, facecolor='w', framealpha=.9)
plot.axes[0].set(xlabel='x (m)', ylabel='z (m)',
                 title=f"GemPy section y = {SECTION[1]:g} m: surface points, orientations, lithology")
plt.style.use('default')    # back to matplotlib's style for the figures below

# %%
# The domain keys of this model. GemPy counts the fault as the first element, so the
# unit ids start at 2. The fault block id is 0 west of the fault and 1 east of it.

# %%
print('unit ids:', {i + 1: unit for i, unit in enumerate(project.units) if unit != 'fault'})
print('mineralised domains:', project.domains)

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
size = (np.asarray(block_model.extent[1::2]) - block_model.extent[::2]) / block_model.resolution
print(f"{block_model.n_cells} cells of {size} m ({block_model.cell_volume:g} m3); "
      f"cell order: {block_model.metadata['cell_order']}")
i, j, k = 3, 5, 20                                         # a cell picked by its (x, y, z) indices
flat = (i * ny + j) * nz + k                               # its position in every flat array
print(f"cell (i, j, k) = {(i, j, k)} is flat cell {flat}, centre {block_model.cell_centers[flat]} m; "
      f"reshape agrees: {block_model.reshape(block_model.lith)[i, j, k] == block_model.lith[flat]}")

# %%
# Each domain key holds a ``volume_fraction`` array: the share of each cell inside
# that domain. With the default ``supersample=1`` it is 0 or 1, read from the cell
# centre. The volumes per domain follow:

# %%
unit_of = {key: f"{project.units[key[0] - 1]}, {'west' if key[1] == 0 else 'east'}"
           for key in sorted(block_model.volume_fraction)}
print(f"{'domain':<10}{'unit, block':<18}{'cells':>8}{'volume (m3)':>14}")
for key, label in unit_of.items():
    fraction = block_model.volume_fraction[key]
    print(f"{key!s:<10}{label:<18}{int(fraction.sum()):>8}{fraction.sum() * block_model.cell_volume:>14,.0f}")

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
for label, key in project.domains.items():
    inside = (data.lith_id == key[0]) & (data.fault_id == key[1])
    print(f"{label}: {inside.sum()} composites in {len(np.unique(data.hole_id[inside]))} holes, "
          f"mean capped Cu {data.values[inside].mean():.2f} %")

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
boundary = .5 * (x_cells[block_model.fault == 0].max() + x_cells[block_model.fault == 1].min())
print(f"fault blocks of the block model meet at x = {boundary:g} m "
      f"(FAULT_BLOCK_BOUNDARY_X_M = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")

keys = list(unit_of)
domain_code = np.full(block_model.n_cells, np.nan)
for code, key in enumerate(keys):
    domain_code[block_model.volume_fraction[key] > 0] = code
unit_color = {e.name: e.color for e in geo_model.structural_frame.structural_elements}   # GemPy's colours
by_domain = {key: label for label, key in project.domains.items()}    # (lith id, fault block id) -> WEST / EAST
colors = [DOMAIN_COLORS[by_domain[key]] if key in by_domain else      # mineralised domains: the series colours
          unit_color[project.units[key[0] - 1]] for key in keys]      # other units: their GemPy colour
array, s = section_slice(block_model, domain_code, SECTION)
near = np.abs(data.xyz[:, s.axis] - s.coordinate) <= SAMPLE_WINDOW_M

fig, ax = plt.subplots(figsize=(8, 7.5), layout='constrained')
ax.imshow(array, origin='lower', extent=s.extent, cmap=ListedColormap(colors),
          norm=BoundaryNorm(np.arange(len(keys) + 1) - .5, len(keys)), interpolation='nearest')
sample_code = np.array([keys.index((int(l), int(f))) for l, f in zip(data.lith_id, data.fault_id)])
ax.scatter(data.x[near], data.z[near], c=[colors[c] for c in sample_code[near]], s=30, edgecolors='k',
           linewidths=.8, zorder=3)
ax.axvline(50., color='k', ls=':', lw=1.2)
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1.2)
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f"Block-model domains, {s.label}\ndots: composites within {SAMPLE_WINDOW_M:g} m, coloured by domain")
units_legend = {}                                                     # one entry per waste unit, both blocks
for key, c in zip(keys, colors):
    if key in by_domain:
        units_legend[key] = Patch(color=c, label=f"{key} {unit_of[key]}")
    else:
        name = project.units[key[0] - 1]
        units_legend[name] = Patch(color=c, label=f"{(key[0], 0)} and {(key[0], 1)} {name}, west and east")
ax.legend(handles=list(units_legend.values()) +
          [plt.Line2D([], [], color='k', ls=':', label='GemPy fault plane (x = 50 m)'),
           plt.Line2D([], [], color='k', ls='--', label=f"fault-block boundary (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")],
          loc='upper center', bbox_to_anchor=(.5, -.1), ncol=2, title='domain (lith id, fault block id)')

# %%
# The same domains in 3D. ``to_pyvista_grid`` turns the block model into a PyVista
# grid with the domain code as cell data; ``threshold`` picks one domain at a time.
# Every domain is clipped at the section (y = 22 m), keeping whole cells north of it
# (``crinkle``); waste is translucent. The dots are the composites south of the cut, in
# the colour of their domain.
# :ref:`Page 15 <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>` explains each PyVista call.

# %%
import pyvista as pv

from gempy_plugins.resource_reporting.plotting import to_pyvista_grid

grid = to_pyvista_grid(block_model, {'domain': domain_code})
plotter = pv.Plotter(window_size=(900, 600))
for code, (key, color) in enumerate(zip(keys, colors)):
    cells = grid.threshold((code - .5, code + .5), scalars='domain').clip(
        normal='y', origin=(0., SECTION[1], 0.), invert=False, crinkle=True)
    mineralised = key in by_domain
    plotter.add_mesh(cells, color=color, opacity=1. if mineralised else .35, show_edges=mineralised,
                     edge_color='#4d4d4d', label=f"{key} {by_domain[key]}" if mineralised else None)
    front = (sample_code == code) & (data.y < SECTION[1])
    if front.any():
        plotter.add_mesh(pv.PolyData(data.xyz[front]), color=color, point_size=11, render_points_as_spheres=True)
plotter.add_mesh(pv.Plane(center=(FAULT_BLOCK_BOUNDARY_X_M, 20., 50.), direction=(1., 0., 0.), i_size=100.,
                          j_size=40.).extract_feature_edges(), color='k', line_width=2, label='fault-block boundary')
plotter.add_legend(bcolor='w', face='rectangle', loc='upper left', size=(.36, .13)).SetPosition(.01, .78)
plotter.add_title('Domains clipped at y = 22 m (waste translucent), with composites', font_size=11)
plotter.show_axes()
plotter.camera_position = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]   # position, focal point, up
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

fig, axes = plt.subplots(2, 2, figsize=(10, 9.5), layout='constrained', sharex=True, sharey=True)
for col, model in enumerate((block_model, fine)):
    for row, (group, what) in enumerate(((lower_group, 'lower unit, both blocks'), (west, 'lower unit, west block'))):
        array, s = section_slice(model, model.domain_volume_fraction(group), SECTION)
        image = axes[row, col].imshow(array, origin='lower', extent=s.extent, cmap='viridis', vmin=0., vmax=1.,
                                      interpolation='nearest')
        axes[row, col].axvline(50., color='w', ls=':', lw=1.2)
        axes[row, col].axvline(FAULT_BLOCK_BOUNDARY_X_M, color='w', ls='--', lw=1.2)
        axes[row, col].set_title(f"{what}, supersample={model.metadata['supersample']}", fontsize=10)
for ax in axes[-1]:
    ax.set_xlabel('x (m)')
for ax in axes[:, 0]:
    ax.set_ylabel('z (m)')
fig.colorbar(image, ax=axes, shrink=.6, label='volume fraction of the cell in the domain (-)')
fig.suptitle(f"Volume fractions, {s.label}\ndotted: GemPy fault plane (x = 50 m); "
             f"dashed: fault-block boundary of the block model (x = {FAULT_BLOCK_BOUNDARY_X_M:g} m)")

# %%
# Two effects show. At the curved contacts, cells hold partial fractions. At the
# fault, the column of cells between x = 48 and 52 m has its centre on the fault plane.
# With ``supersample=1`` it all goes to the west block. With 3 x 3 x 3 points, the
# middle points still lie on the plane, so the west block keeps two thirds of it.
# The volumes per domain:

# %%
print(f"{'domain':<24}{'supersample=1 (m3)':>20}{f'supersample={SUPERSAMPLE} (m3)':>20}{'change':>9}")
for label, key in [*project.domains.items(), ('lower unit, both blocks', lower_group)]:
    coarse_v, fine_v = (model.domain_volume_fraction(key).sum() * model.cell_volume for model in (block_model, fine))
    print(f"{label:<24}{coarse_v:>20,.0f}{fine_v:>20,.0f}{100 * (fine_v / coarse_v - 1):>8.1f}%")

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
# ``T1-3.7(iv)``). Every domain of a unit gets the unit's value.

# %%
logged = composites.logged_domain.astype(int)
measured = composites.variables['density']
density_by_unit = {int(lith): float(np.nanmean(measured[logged == lith])) for lith in np.unique(block_model.lith)}
print(f"{'unit':<10}{'lith id':>8}{'composites':>12}{'mean (t/m3)':>13}{'std (t/m3)':>12}")
for lith, rho in density_by_unit.items():
    values = measured[logged == lith]
    print(f"{project.units[lith - 1]:<10}{lith:>8}{np.isfinite(values).sum():>12}{rho:>13.3f}"
          f"{np.nanstd(values):>12.3f}")
block_model.set_density({key: density_by_unit[key[0]] for key in block_model.volume_fraction}, basis='dry')
print('recorded:', {k: v for k, v in block_model.metadata['density'].items() if k != 'mapping'})

# %%
# With volume and density in place, the block model gives tonnes per domain before
# any grade is estimated:

# %%
for label, key in project.domains.items():
    print(f"{label}: {np.nansum(cell_tonnes(block_model, domain=key)):,.0f} t (dry)")
print(f"all material: {np.nansum(cell_tonnes(block_model)):,.0f} t (dry)")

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
# * Cell size follows the drill spacing and the mining selectivity, not only the model grid.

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
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for package in ("gempy", "gempy_engine", "gempy_plugins", "gempy_viewer", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
