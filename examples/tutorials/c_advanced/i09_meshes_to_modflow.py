"""
From a GemPy model to a MODFLOW 6 simulation
============================================

A groundwater model needs the geology of every cell. This page turns a small faulted GemPy
model into a steady-state MODFLOW 6 simulation with ``flopy``, runs it, and reads heads and
flow. It shows how the throw of a fault controls the flow across it, and exports a
tetrahedral mesh of the model for unstructured simulators.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[volume-mesh]" gempy_viewer flopy pyvista``, plus the
             ``mf6`` program (``python -m flopy.utils.get_modflow :flopy``)
   :Beyond core GemPy: ``flopy`` (writes MODFLOW 6 input, reads its output), ``mf6`` (the
                       MODFLOW 6 program; without it the page only writes the input),
                       ``gempy_plugins`` (``volume_mesh``, the tetrahedral mesh), ``gempy_viewer``
                       (the GemPy section), ``pyvista`` (3D views), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` (a faulted model),
   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` (the regular grid) and
   :ref:`sphx_glr_tutorials_d_meshing_d04_tetrahedral_volume_meshes.py` (tetrahedral meshes).
"""

# %%
# A layered aquifer cut by a normal fault
# ---------------------------------------
# Three flat units lie on a basement: ``clay`` on top, a ``sand`` aquifer 40 m thick and
# ``silt``. A normal fault dipping 70 degrees east drops the east side by a chosen throw.

# %%
import os
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

RC, PATH = matplotlib.rcParams.copy(), os.environ.get('PATH', '')   # restored below
if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import flopy
import gempy as gp
import gempy_viewer as gpv      # sets its own matplotlib style on import; RC restores it below
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap, LogNorm

from gempy_plugins.volume_mesh import compute_volume_mesh, to_pyvista

os.environ['PATH'] = PATH       # flopy appends its own bin folder to PATH on import
matplotlib.rcParams.update(RC)  # back to the style the page started with

# Every value below is a modeling choice for this synthetic example, not a default.
CHOICES = {
    'extent (m)': [0., 2000., 0., 1000., 0., 200.],
    'resolution (columns, rows, layers)': (50, 20, 40),        # cells of 40 m x 50 m x 5 m
    'unit bases west of the fault (m)': {'clay': 150., 'sand': 110., 'silt': 60.},
    'fault': 'x = 1000 m at z = 100 m, dip 70 deg east, east side down',
    'hydraulic conductivity K (m/d)': {'clay': 1e-3, 'sand': 10., 'silt': 5e-2},
    'inactive units (idomain = 0)': ['basement'],
    'constant heads in the sand, west / east edge (m)': (205., 200.),
    'flow': 'steady state, confined layers (icelltype = 0), isotropic K',
    'fault zone': 'no K of its own: it acts only by moving units',
    'reference throw (m)': 50.,
    'throws compared (m)': (0., 10., 20., 30., 35., 40., 50., 60.),
}
for key, value in CHOICES.items():
    print(f"{key:<48} {value}")
EXTENT, (NX, NY, NZ) = CHOICES['extent (m)'], CHOICES['resolution (columns, rows, layers)']
BASES, K = CHOICES['unit bases west of the fault (m)'], CHOICES['hydraulic conductivity K (m/d)']
H_WEST, H_EAST = CHOICES['constant heads in the sand, west / east edge (m)']
DX, DY, DZ = ((EXTENT[2 * i + 1] - EXTENT[2 * i]) / n for i, n in enumerate((NX, NY, NZ)))
COLORS = {'clay': '#8c6d46', 'sand': '#f2c94c', 'silt': '#7fa37a', 'basement': '#6b6b8f'}
FAULT_X, DIP, VE = 1000., 70., 4.          # VE: vertical exaggeration of every figure
WORKSPACE = Path(tempfile.mkdtemp())       # every file of this page goes here

# %%
# The geological model
# --------------------
# Each unit base has eight points, four on each side of the fault; the east ones sit
# ``throw`` m lower. The fault is the first group, so it offsets the layers. GemPy then
# draws the inputs and the lithology in one row of cells, at y = 525 m. With 50 m of
# throw, the western sand ends against clay; the eastern sand faces silt.

# %%
def element(name, x, y, z, at, normal, color):
    """A surface: its points (m) and one orientation at ``at`` with the given normal."""
    return gp.data.StructuralElement(
        name=name, color=color, surface_points=gp.data.SurfacePointsTable.from_arrays(x, y, z, names=name),
        orientations=gp.data.OrientationsTable.from_arrays(*(np.array([v]) for v in (*at, *normal)), names=name))


def geological_model(throw):
    x, y = np.array([(x, y) for x in (200., 700., 1300., 1800.) for y in (200., 800.)]).T
    layers = [element(name, x, y, np.where(x > FAULT_X, z - throw, z), (450., 500., z), (0., 0., 1.), COLORS[name])
              for name, z in BASES.items()]
    z_fault, dip = np.array([20., 180., 20., 180.]), np.radians(DIP)
    fault = element('fault', FAULT_X + (100. - z_fault) / np.tan(dip), np.array([200., 200., 800., 800.]), z_fault,
                    (FAULT_X, 500., 100.), (np.sin(dip), 0., np.cos(dip)), '#222222')
    frame = gp.data.StructuralFrame(color_gen=gp.data.ColorsGenerator(), structural_groups=[
        gp.data.StructuralGroup(name='fault', elements=[fault], structural_relation=gp.data.StackRelationType.FAULT),
        gp.data.StructuralGroup(name='layers', elements=layers, structural_relation=gp.data.StackRelationType.ERODE)])
    frame.fault_relations = np.array([[0, 1], [0, 0]])          # the fault offsets the layers
    frame.basement_color = COLORS['basement']
    model = gp.create_geomodel(project_name=f'throw_{throw:g}', extent=EXTENT, resolution=[NX, NY, NZ],
                               structural_frame=frame)
    gp.compute_model(model, gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy))
    return model


geo_model = geological_model(CHOICES['reference throw (m)'])
UNIT_ID = {e.name: i + 1 for i, e in enumerate(geo_model.structural_frame.structural_elements)}
lith = np.rint(geo_model.solutions.raw_arrays.lith_block).astype(int)
print('unit ids:', UNIT_ID, '\ncells per unit:', {n: int((lith == i).sum()) for n, i in UNIT_ID.items() if i > 1})
SECTION_CELL, SECTION_Y = NY // 2, EXTENT[2] + (NY // 2 + .5) * DY      # GemPy counts cells from the south
plot = gpv.plot_2d(geo_model, direction='y', cell_number=SECTION_CELL, ve=VE, show_boundaries=False,
                   show=False, figsize=(10, 4))
ax = plot.axes[0]                     # gempy_viewer sets large fonts itself: use the page's sizes
ax.set_title(f"GemPy section y = {SECTION_Y:g} m (vertical exaggeration {VE:g})", fontsize=12)
ax.set_xlabel('x (m)', fontsize=10), ax.set_ylabel('z (m)', fontsize=10), ax.tick_params(labelsize=10, rotation=0)
old = ax.get_legend()                 # GemPy's legend of the inputs, moved off the section
ax.legend(old.legend_handles, [t.get_text() for t in old.get_texts()], loc='upper left',
          bbox_to_anchor=(1.01, 1.), title='input points', fontsize=10, title_fontsize=10)

# %%
# From GemPy cells to MODFLOW cells
# ---------------------------------
# The regular grid and MODFLOW's structured grid have the same cells but count them
# differently. GemPy stores a flat array in C order over ``(x, y, z)``, with z rising.
# MODFLOW wants ``(layer, row, column)``: layer 0 at the top and row 0 at the north
# (largest y). So the array is transposed, then flipped in z and in y. Each unit then
# gets its K from ``CHOICES``. ``idomain = 0`` makes the basement cells inactive: no water
# enters or leaves them. The figure draws one row both ways: GemPy's z index rises, the
# MODFLOW layer falls (right axes). The y flip is checked by cell centers further down.

# %%
def to_modflow(values):
    """Flat GemPy-grid array -> MODFLOW (layer, row, column) array."""
    return values.reshape(NX, NY, NZ).transpose(2, 1, 0)[::-1, ::-1, :]


def hydraulic_arrays(units):
    k = np.select([units == UNIT_ID[n] for n in K], list(K.values()), 1.)   # 1: inactive cells, ignored
    idomain = np.isin(units, [UNIT_ID[n] for n in CHOICES['inactive units (idomain = 0)']], invert=True)
    return k, idomain.astype(int)


units = to_modflow(lith)
SECTION_ROW = NY - 1 - SECTION_CELL                  # MODFLOW counts rows from the north
k, idomain = hydraulic_arrays(units)
print(f"GemPy y cell {SECTION_CELL} is MODFLOW row {SECTION_ROW}; active cells {idomain.sum()} of {idomain.size}; "
      f"K values (m/d): {sorted(set(k[idomain == 1].tolist()))}")
modelgrid = flopy.discretization.StructuredGrid(   # flopy's grid alone: no simulation, no mf6 needed
    delc=np.full(NY, DY), delr=np.full(NX, DX), top=np.full((NY, NX), EXTENT[5]), idomain=idomain, xoff=EXTENT[0],
    yoff=EXTENT[2], botm=np.ones((NZ, NY, NX)) * (EXTENT[5] - DZ * np.arange(1, NZ + 1))[:, None, None])
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.5), layout='constrained', sharex=True)
image = top.imshow(lith.reshape(NX, NY, NZ)[:, SECTION_CELL, :].T, origin='lower', interpolation='nearest',
                   extent=(*EXTENT[:2], *EXTENT[4:]), vmin=1.5, vmax=5.5, cmap=ListedColormap(list(COLORS.values())))
fig.colorbar(image, ax=top, ticks=range(2, 6), label='unit (lith_block id)').ax.set_yticklabels(list(COLORS))
section = flopy.plot.PlotCrossSection(modelgrid=modelgrid, ax=bottom, line={'row': SECTION_ROW})
fig.colorbar(section.plot_array(np.where(idomain, k, np.nan), norm=LogNorm()), ax=bottom, label='K (m/d)')
section.plot_inactive(color_noflow='#bbbbbb')
for ax, index, (to_index, to_z), what in (
        (top, 'GemPy z index', (lambda z: z / DZ - .5, lambda i: (i + .5) * DZ),
         f'GemPy lith_block.reshape(NX, NY, NZ)[:, {SECTION_CELL}, :]'),
        (bottom, 'MODFLOW layer', (lambda z: (EXTENT[5] - z) / DZ - .5, lambda i: EXTENT[5] - (i + .5) * DZ),
         f'MODFLOW K[:, {SECTION_ROW}, :] after to_modflow; gray: inactive (idomain = 0)')):
    ax.set(ylabel='z (m)', xlim=EXTENT[:2], ylim=EXTENT[4:], aspect=VE, title=what)
    ax.secondary_yaxis('right', functions=(to_index, to_z)).set(ylabel=index, yticks=[0, 10, 20, 30, 39])
bottom.set_xlabel('x (m)')
fig.suptitle(f"One row of cells in both orders, y = {SECTION_Y:g} m (z stretched x{VE:g})")

# %%
# The MODFLOW 6 simulation
# ------------------------
# ``flopy`` writes one file per package. The model has one steady-state stress period:
#
# * ``DIS``: the regular grid, layer bottoms every 5 m, and ``idomain``;
# * ``NPF``: K per cell, confined, saving specific discharge;
# * ``IC``: a starting head; ``CHD``: constant heads in the sand at the west and east edges;
# * ``OC``: save heads and the cell-by-cell budget.
#
# The last line checks the reordering: ``flopy`` computes the cell centers from ``DIS``.

# %%
def build_simulation(name, units):
    k, idomain = hydraulic_arrays(units)
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=WORKSPACE / name, exe_name=MF6 or 'mf6')
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1., 1, 1.)])
    flopy.mf6.ModflowIms(sim, complexity='simple')
    gwf = flopy.mf6.ModflowGwf(sim, modelname=name, save_flows=True)
    flopy.mf6.ModflowGwfdis(gwf, nlay=NZ, nrow=NY, ncol=NX, delr=DX, delc=DY, top=EXTENT[5],
                            botm=EXTENT[5] - DZ * np.arange(1, NZ + 1), idomain=idomain,
                            xorigin=EXTENT[0], yorigin=EXTENT[2], length_units='meters')
    flopy.mf6.ModflowGwfnpf(gwf, k=k, icelltype=0, save_specific_discharge=True)
    flopy.mf6.ModflowGwfic(gwf, strt=.5 * (H_WEST + H_EAST))
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[
        ((lay, r, c), head) for c, head in ((0, H_WEST), (NX - 1, H_EAST))
        for lay in range(NZ) for r in range(NY) if units[lay, r, c] == UNIT_ID['sand']])
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord=f'{name}.hds', budget_filerecord=f'{name}.cbc',
                           saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    sim.write_simulation(silent=True)
    return sim, gwf


SEARCH = [PATH, flopy.mbase.flopy_bin, str(Path.home() / '.local' / 'bin')]   # PATH, then two install folders
MF6 = shutil.which('mf6', path=os.pathsep.join(SEARCH))
sim, gwf = build_simulation('reference', units)
print('mf6 program', 'found' if MF6 else 'not found', '| written:', sorted(f.name for f in sim.sim_path.iterdir()))
gempy_centers = [to_modflow(geo_model.grid.regular_grid.values[:, i]) for i in range(3)]   # check the reordering
error = max(np.abs(a - np.broadcast_to(b, a.shape)).max() for a, b in zip(gempy_centers, gwf.modelgrid.xyzcellcenters))
print(f"largest difference between GemPy and flopy's cell centers: {error:.2e} m")

# %%
# Running MODFLOW 6
# -----------------
# ``run_simulation`` calls the ``mf6`` program in the simulation folder. Without it, the
# input above is complete and can be run elsewhere; the results below are then skipped.

# %%
def run(sim, gwf):
    """Run mf6; return heads (m, NaN where inactive), (qx, qy, qz) in m/d and the inflow (m3/d)."""
    success, _ = sim.run_simulation(silent=True)
    if not success:
        raise RuntimeError('mf6 did not finish; see the .lst file in ' + str(sim.sim_path))
    head = np.ma.masked_greater(gwf.output.head().get_data(), 1e29).filled(np.nan)   # inactive cells hold 1e30
    budget = gwf.output.budget()
    q = flopy.utils.postprocessing.get_specific_discharge(budget.get_data(text='DATA-SPDIS')[0], gwf)
    chd = budget.get_data(text='CHD')[0]['q']
    return head, q, chd[chd > 0].sum()


def fault_drop(head, units):
    """Head drop (m) across the fault: sand 100 m west of it minus sand 100 m east of it."""
    sand_head = [head[:, SECTION_ROW, c][units[:, SECTION_ROW, c] == UNIT_ID['sand']].mean()
                 for c in (int((FAULT_X + dx - EXTENT[0]) // DX) for dx in (-100., 100.))]
    return sand_head[0] - sand_head[1]


if MF6:
    head, (qx, qy, qz), inflow = run(sim, gwf)
    print(f"heads {np.nanmin(head):.2f} to {np.nanmax(head):.2f} m; inflow (west boundary) {inflow:.1f} m3/d")
    print(f"head drop across the fault {fault_drop(head, units):.2f} m of {H_WEST - H_EAST:g} m")
else:
    print(f"mf6 not found: the input files are in {WORKSPACE / 'reference'}")

# %%
# Heads and flow in section
# -------------------------
# Given the model, ``PlotCrossSection`` also draws the constant-head cells. Arrow length is
# proportional to specific discharge. Water flows along the western sand, down into the
# silt and across the fault into the eastern sand, losing 4 m of head there.

# %%
if MF6:
    fig, ax = plt.subplots(figsize=(10, 3.7), layout='constrained')
    section = flopy.plot.PlotCrossSection(model=gwf, ax=ax, line={'row': SECTION_ROW})
    fig.colorbar(section.plot_array(head, cmap='coolwarm', vmin=H_EAST, vmax=H_WEST), ax=ax, label='head (m)')
    section.contour_array(head, levels=np.arange(200.5, 205., .5), colors='k', linewidths=.6)
    section.plot_vector(qx, qy, qz, hstep=2, kstep=2, color='k', scale=.5, width=.002)
    section.plot_inactive(color_noflow='#bbbbbb'), section.plot_bc('CHD', color='tab:green')
    ax.set(xlabel='x (m)', ylabel='z (m)', xlim=EXTENT[:2], ylim=EXTENT[4:], aspect=VE,
           title=f"Heads at throw {CHOICES['reference throw (m)']:g} m, y = {SECTION_Y:g} m (z stretched x{VE:g})\n"
                 "contours every 0.5 m; arrows: specific discharge; green: constant head; gray: inactive")

# %%
# Heads in 3D
# -----------
# A ``pyvista`` grid with the same cells carries the heads, cut away south of y = 500 m.
# The black line is GemPy's fault at y = 499 m, 1 m in front of the cut face. Every 3D
# view stretches z by ``VE``; the axis labels give true coordinates. The heads on each
# side of the fault are nearly level; the step between them is the fault's resistance.

# %%
def grid(**arrays):
    """MODFLOW (layer, row, column) arrays as cell data of a pyvista grid (x fastest, z up)."""
    image = pv.ImageData(dimensions=(NX + 1, NY + 1, NZ + 1), spacing=(DX, DY, DZ * VE),
                         origin=(EXTENT[0], EXTENT[2], EXTENT[4] * VE))
    for name, array in arrays.items():
        image.cell_data[name] = np.ascontiguousarray(array[::-1, ::-1, :]).ravel()
    return image


def fault_mesh(model, box):
    fault = model.structural_frame.structural_elements[0]
    mesh = pv.PolyData(fault.vertices * [1., 1., VE], np.insert(fault.edges, 0, 3, axis=1).ravel())
    return mesh.clip_box([*box, EXTENT[4] * VE, EXTENT[5] * VE], invert=False)


def frame(plotter, title, box=(*EXTENT[:2], 500., EXTENT[3]), zoom=1.1):
    """Title, axes in true coordinates over ``box`` (x and y range), and one view direction."""
    plotter.add_title(title, font_size=11)
    plotter.add_text(f'vertical exaggeration {VE:g}', position='lower_left', font_size=9)
    shown = [*box, *EXTENT[4:]]
    plotter.show_bounds(bounds=[*box, EXTENT[4] * VE, EXTENT[5] * VE], axes_ranges=shown, fmt='%.0f',
                        xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=10, n_xlabels=3, n_ylabels=2,
                        n_zlabels=3, location='outer')
    plotter.view_vector((-.8, -1.5, 1.), viewup=(0., 0., 1.))   # looking north-east and down
    plotter.camera.zoom(zoom)


BAR = dict(vertical=True, height=.45, position_x=.86, position_y=.3, title_font_size=14, label_font_size=12)
if MF6:
    plotter = pv.Plotter(window_size=(900, 600))
    cells = grid(head=np.nan_to_num(head, nan=-1.), idomain=idomain).extract_subset((0, NX, NY // 2, NY, 0, NZ))
    plotter.add_mesh(cells.threshold(.5, scalars='idomain'), scalars='head', cmap='coolwarm', lighting=False,
                     scalar_bar_args=dict(title='head (m)', fmt='%.1f', **BAR))       # cells with y > 500 m
    plotter.add_mesh(fault_mesh(geo_model, EXTENT[:4]).slice(normal='y', origin=(0., 499., 0.)), color='k',
                     line_width=4)                                      # the fault just in front of the cut
    frame(plotter, 'Steady-state heads, cut at y = 500 m')
    plotter.show()

# %%
# Flow across the fault
# ---------------------
# Arrows of one length in the sand and silt near the fault, on two rows (y = 275 and
# 775 m), show the direction of specific discharge; color is its size. The flow turns
# down into the silt west of the fault and crosses it into the eastern sand.

# %%
if MF6:
    box, columns = (600., 1400., EXTENT[2], EXTENT[3]), (15, 35)       # 400 m on each side of the fault
    pick = np.zeros((NZ, NY, NX))
    pick[::2, [4, 14], columns[0]:columns[1]:2] = 1.                   # every other layer and column, 2 rows
    pick *= np.isin(units, [UNIT_ID['sand'], UNIT_ID['silt']])
    cells = grid(speed=np.sqrt(qx ** 2 + qy ** 2 + qz ** 2), sand=(units == UNIT_ID['sand']) * 1., pick=pick,
                 qx=qx, qy=qy, qz=qz * VE)                             # qz stretched like the view
    arrows = cells.cell_centers().extract_points(cells['pick'] > 0, adjacent_cells=False)
    arrows['q'] = np.column_stack([arrows[c] for c in ('qx', 'qy', 'qz')])   # scale=False: direction only
    plotter = pv.Plotter(window_size=(900, 600))
    plotter.add_mesh(arrows.glyph(orient='q', scale=False, factor=70.), scalars='speed', log_scale=True,
                     clim=(1e-5, 1e-2), cmap=ListedColormap(plt.cm.plasma(np.linspace(.1, .85, 256))),
                     scalar_bar_args=dict(title='q (m/d)', fmt='%.0e', n_labels=4, **BAR))
    sand = cells.extract_subset((*columns, 0, NY, 0, NZ)).threshold(.5, scalars='sand')
    plotter.add_mesh(sand.extract_surface(algorithm=None).extract_feature_edges(), color='#bbbbbb', line_width=1)
    plotter.add_mesh(fault_mesh(geo_model, box).extract_feature_edges(feature_edges=False, manifold_edges=False,
                                                                       non_manifold_edges=False),
                     color='k', line_width=2)
    frame(plotter, 'Specific discharge near the fault (gray: sand outline; black: fault outline)', box, zoom=.9)
    plotter.show()

# %%
# The fault offset controls the flow
# ----------------------------------
# The same steps run for each throw in ``CHOICES``; K, the boundaries and the grid stay
# fixed. While some sand faces sand, the inflow stays above 87 %. At 40 m, the sand
# thickness, that window closes. The inflow falls to about a quarter; 4 of the 5 m of
# head drop sit at the fault. Water still leaks through the silt. Without throw, 0.5 m
# falls between the columns compared, as on any 200 m of sand. The right panel is the
# head along z = 127.5 m; east of the fault it lies in clay once the throw passes 22.5 m.

# %%
results = {}
if MF6:
    for throw in CHOICES['throws compared (m)']:
        units_t = to_modflow(np.rint(geological_model(throw).solutions.raw_arrays.lith_block).astype(int))
        results[throw] = run(*build_simulation(f'throw_{throw:g}', units_t)) + (units_t,)
    print(f"{'throw (m)':>9}{'sand faces sand (m)':>21}{'inflow (m3/d)':>15}{'of throw 0':>12}{'fault drop (m)':>16}")
    for throw, (head_t, _, inflow_t, units_t) in results.items():
        print(f"{throw:>9g}{max(0., 40. - throw):>21g}{inflow_t:>15.1f}{inflow_t / results[0.][2]:>12.1%}"
              f"{fault_drop(head_t, units_t):>16.2f}")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    left.plot(list(results), [r[2] for r in results.values()], 'o-', color='k')
    left.axvline(40., color='tab:orange', ls='--', label='throw = sand thickness (40 m)')
    left.set(xlabel='fault throw (m)', ylabel='inflow through the west boundary (m3/d)', ylim=(0., None),
             title='Flow through the model against throw')
    left.legend(loc='lower left')
    lay, x = int((EXTENT[5] - 130.) // DZ), EXTENT[0] + (np.arange(NX) + .5) * DX
    for throw, color in zip(results, plt.cm.viridis(np.linspace(0., .9, len(results)))):
        right.plot(x, results[throw][0][lay, SECTION_ROW], color=color, label=f'{throw:g} m')
    right.axvline(FAULT_X, color='k', ls=':', label='fault at z = 100 m')
    right.set(xlabel='x (m)', ylabel='head (m)', title=f'Head along z = {EXTENT[5] - (lay + .5) * DZ:g} m, '
              f'y = {SECTION_Y:g} m')
    right.legend(title='throw', fontsize=9)

# %%
# A tetrahedral mesh for unstructured simulators
# ----------------------------------------------
# Unstructured simulators (finite-element codes, for example) need tetrahedra that follow
# the contacts and the fault. ``compute_volume_mesh`` from ``gempy_plugins.volume_mesh``
# cuts them from the model's fields; each gets the K of its unit and is written to ``.vtu``.
# The view hides clay and basement and keeps x = 700 to 1300 m. The top of the sand and the
# fault are faces of the mesh, not stair steps. With VE = 4 tetrahedra look 4 times taller.

# %%
mesh = compute_volume_mesh(geo_model, cells=4000, remesh=False)
tets, _ = to_pyvista(mesh)
tets.cell_data['K'] = [K.get(mesh.unit_names[u], np.nan) for u in tets['unit']]   # NaN: basement, left out
path = WORKSPACE / 'reference_tetrahedra.vtu'
tets.save(path)
back = pv.read(path)
print(f"{back.n_cells} tetrahedra; written {path.name} "
      f"({path.stat().st_size / 1e6:.1f} MB) with cell arrays {list(back.cell_data)}")
print('tetrahedra per unit:', dict(zip(mesh.unit_names, np.bincount(tets['unit']).tolist())))
plotter = pv.Plotter(window_size=(900, 600))
box = (700., 1300., *EXTENT[2:4])
cut = back.threshold(2 * K['clay'], scalars='K').clip_box([*box, *EXTENT[4:]], invert=False, crinkle=True)
plotter.add_mesh(cut.scale([1., 1., VE]), scalars='K', log_scale=True, cmap='viridis', lighting=False,
                 show_edges=True, edge_color='#333333', line_width=.5,
                 clim=(K['clay'], K['sand']), scalar_bar_args=dict(title='K (m/d)', fmt='%.0e', **BAR))
frame(plotter, 'Tetrahedra of sand and silt near the fault (clay and basement hidden)', box, zoom=.9)
plotter.show()

# %%
# Choices made here
# -----------------
# * One K per unit, isotropic, from ``CHOICES``; the basement is inactive.
# * Steady state, confined layers, constant heads in the sand at the west and east edges.
# * The fault has no K of its own: it changes the flow only by moving the units.
# * The MODFLOW grid is GemPy's regular grid, so contacts are stair steps of 5 m.

# %%
# With real data
# --------------
# * K comes from pumping tests, varies within a unit and is often anisotropic (``k33``).
# * Faults may seal or conduct. Give the cells near them their own K, or use ``HFB``.
# * Boundaries come from rivers, recharge and wells, not two fixed heads.
# * Large models use layers whose tops and bottoms follow the contacts (per-cell ``botm``
#   in ``DIS``, or ``DISV``/``DISU``), not a fine regular grid.

# %%
# Exercises
# ---------
# * Give the cells next to the fault a K of 1e-4 m/d. How does the inflow change at 0 m throw?
# * Set ``k33`` to a tenth of ``k`` in every unit. Which throw is affected most?
# * Refine the grid to 2.5 m layers. Does the inflow at a throw of 30 m change?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "gempy_viewer", "flopy", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
