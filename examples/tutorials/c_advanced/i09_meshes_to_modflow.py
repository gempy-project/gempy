"""
From a GemPy Model to a MODFLOW 6 Simulation
============================================

A groundwater model needs the geology of every cell. This page turns a small faulted
GemPy model into a steady-state MODFLOW 6 simulation with ``flopy``, runs it, and reads
heads and flow. It shows how the throw of a fault controls the flow across it, then
adds what juxtaposition alone cannot give: a horizontal and a vertical K per unit, and
the fault as a hydraulic barrier (the ``HFB`` package) built from GemPy's fault-side
array. Finally it exports a tetrahedral mesh of the model for unstructured simulators.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 25 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[volume-mesh]" gempy_viewer flopy pyvista pandas
      python -m flopy.utils.get_modflow :flopy   # installs the mf6 program

   **Beyond core GemPy:** ``flopy`` (writes MODFLOW 6 input, reads its output), ``mf6``
   (the MODFLOW 6 program; without it the page only writes the input), ``gempy_plugins``
   (``volume_mesh``, the tetrahedral mesh), ``gempy_viewer`` (the GemPy section),
   ``pyvista`` (3D views), ``matplotlib`` (figures), ``pandas`` (the result tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` (a faulted model),
   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` (the regular grid) and
   :ref:`sphx_glr_tutorials_d_meshing_d04_tetrahedral_volume_meshes.py` (tetrahedral
   meshes). :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py` explains how a fault is
   built. Terms are collected in :doc:`/guides/glossary`.
"""

# %%
# A layered aquifer cut by a normal fault
# ---------------------------------------
# Three flat units lie on a basement: ``clay`` on top, a ``sand`` aquifer 40 m thick
# and ``silt``. A normal fault dipping 70 degrees east drops the east side by a chosen
# throw.

# %%
import os
import shutil
import tempfile
from pathlib import Path

# sphinx_gallery_start_ignore
import sys

import matplotlib

RC, PATH = matplotlib.rcParams.copy(), os.environ.get('PATH', '')   # restored below
if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import flopy
import gempy as gp
import gempy_viewer as gpv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.colors import ListedColormap, LogNorm

from gempy_plugins.volume_mesh import compute_volume_mesh, to_pyvista

# sphinx_gallery_start_ignore
os.environ['PATH'] = PATH       # flopy appends its own bin folder to PATH on import
matplotlib.rcParams.update(RC)  # gempy_viewer sets its own style on import: undo it
# sphinx_gallery_end_ignore

# %%
# Every value below is a modeling choice for this synthetic example, not a default; the
# table lists them.

# %%
CHOICES = {
    'extent (m)': [0., 2000., 0., 1000., 0., 200.],
    'resolution (columns, rows, layers)': (50, 20, 40),   # cells of 40 m x 50 m x 5 m
    'unit bases west of the fault (m)': {'clay': 150., 'sand': 110., 'silt': 60.},
    'fault': 'x = 1000 m at z = 100 m, dip 70 deg east, east side down',
    'hydraulic conductivity K (m/d)': {'clay': 1e-3, 'sand': 10., 'silt': 5e-2},
    'inactive units (idomain = 0)': ['basement'],
    'constant heads in the sand, west / east edge (m)': (205., 200.),
    'vertical anisotropy kv/kh': {'clay': 0.1, 'sand': 0.1, 'silt': 0.1},
    'flow': 'steady state, confined layers (icelltype = 0)',
    'reference run and throw sweep': 'isotropic K, fault with no K of its own',
    'fault rock (HFB): K (m/d), width (m)': (1e-5, 1.), 'reference throw (m)': 50.,
    'throws compared (m)': (0., 10., 20., 30., 35., 40., 50., 60.),
}

# %%
pd.Series(CHOICES, name='value').to_frame()

# %%
# The constants derived from them: the grid spacing, unit colors and the fault.

# %%
EXTENT = CHOICES['extent (m)']
NX, NY, NZ = CHOICES['resolution (columns, rows, layers)']
BASES = CHOICES['unit bases west of the fault (m)']
K = CHOICES['hydraulic conductivity K (m/d)']
KV_KH = CHOICES['vertical anisotropy kv/kh']
K_FAULT, FAULT_WIDTH = CHOICES['fault rock (HFB): K (m/d), width (m)']
H_WEST, H_EAST = CHOICES['constant heads in the sand, west / east edge (m)']
DX, DY, DZ = ((EXTENT[2*i + 1] - EXTENT[2*i]) / n for i, n in enumerate((NX, NY, NZ)))
COLORS = {'clay': '#8c6d46', 'sand': '#f2c94c', 'silt': '#7fa37a',
          'basement': '#6b6b8f'}
FAULT_X, DIP, VE = 1000., 70., 4.      # VE: vertical exaggeration of every figure
WORKSPACE = Path(tempfile.mkdtemp())   # every file of this page goes here

# sphinx_gallery_start_ignore
def bar(title, **kwargs):
    """Arguments of a vertical PyVista scalar bar on the right of the scene."""
    return dict(vertical=True, height=.45, position_x=.86, position_y=.3, title=title,
                title_font_size=14, label_font_size=12, **kwargs)


def finish_scene(plotter, title, box=(*EXTENT[:2], 500., EXTENT[3]), zoom=1.1):
    """Title, axes in true coordinates over ``box`` (x and y range) and the camera."""
    plotter.add_title(title, font_size=11)
    plotter.add_text(f'vertical exaggeration {VE:g}', position='lower_left',
                     font_size=9)
    plotter.show_bounds(
        bounds=[*box, EXTENT[4] * VE, EXTENT[5] * VE], axes_ranges=[*box, *EXTENT[4:]],
        fmt='%.0f', xtitle='x (m)', ytitle='y (m)', ztitle='z (m)', font_size=10,
        n_xlabels=3, n_ylabels=2, n_zlabels=3, location='outer',
    )
    plotter.view_vector((-.8, -1.5, 1.), viewup=(0., 0., 1.))   # north-east and down
    plotter.camera.zoom(zoom)
# sphinx_gallery_end_ignore

# %%
# The geological model
# --------------------
# Each unit base has eight points, four on each side of the fault; the east ones sit
# ``throw`` m lower. The fault is the first group, so it offsets the layers. GemPy then
# draws the inputs and the lithology in one row of cells, at y = 525 m. With 50 m of
# throw, the western sand ends against clay; the eastern sand faces silt.

# %%
# ``element`` builds one surface: its points and one orientation.

# %%
def element(name, x, y, z, at, normal, color):
    """A surface: its points (m) and one orientation at ``at`` with the given normal."""
    orientation = (np.array([v]) for v in (*at, *normal))
    return gp.data.StructuralElement(
        name=name,
        color=color,
        surface_points=gp.data.SurfacePointsTable.from_arrays(x, y, z, names=name),
        orientations=gp.data.OrientationsTable.from_arrays(*orientation, names=name),
    )


# %%
# The three unit bases, and the fault plane through x = 1000 m at z = 100 m.

# %%
def layer_elements(throw):
    """The unit bases: 8 points each, the east ones ``throw`` m lower."""
    xs = (200., 700., 1300., 1800.)
    x, y = np.array([(x, y) for x in xs for y in (200., 800.)]).T
    return [
        element(name, x, y, np.where(x > FAULT_X, z - throw, z), (450., 500., z),
                (0., 0., 1.), COLORS[name])
        for name, z in BASES.items()
    ]


def fault_element():
    """The fault: four points on a plane dipping east, one orientation."""
    z, dip = np.array([20., 180., 20., 180.]), np.radians(DIP)
    x = FAULT_X + (100. - z) / np.tan(dip)
    return element('fault', x, np.array([200., 200., 800., 800.]), z,
                   (FAULT_X, 500., 100.), (np.sin(dip), 0., np.cos(dip)), '#222222')


# %%
# ``structural_frame`` puts them in a frame, with the fault first, so that it offsets
# the layers.

# %%
def structural_frame(throw):
    """The fault group and the layer group of the model for one throw (m)."""
    relation = gp.data.StackRelationType
    frame = gp.data.StructuralFrame(
        color_gen=gp.data.ColorsGenerator(),
        structural_groups=[
            gp.data.StructuralGroup(name='fault', elements=[fault_element()],
                                    structural_relation=relation.FAULT),
            gp.data.StructuralGroup(name='layers', elements=layer_elements(throw),
                                    structural_relation=relation.ERODE),
        ],
    )
    frame.fault_relations = np.array([[0, 1], [0, 0]])   # the fault offsets the layers
    frame.basement_color = COLORS['basement']
    return frame


# %%
# ``geological_model`` creates the model on the regular grid and computes it.

# %%
def geological_model(throw):
    """The faulted model for one throw (m), computed on the regular grid."""
    model = gp.create_geomodel(project_name=f'throw_{throw:g}', extent=EXTENT,
                               resolution=[NX, NY, NZ],
                               structural_frame=structural_frame(throw))
    config = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy)
    gp.compute_model(model, config)
    return model


# %%
# Compute the reference model and count the cells of each unit. The fault has an id but
# no cells of its own: it only offsets the units.

# %%
geo_model = geological_model(CHOICES['reference throw (m)'])
elements = geo_model.structural_frame.structural_elements
UNIT_ID = {e.name: i + 1 for i, e in enumerate(elements)}
lith = np.rint(geo_model.solutions.raw_arrays.lith_block).astype(int)
pd.DataFrame({
    'unit id': UNIT_ID,
    'cells': {name: int((lith == i).sum()) for name, i in UNIT_ID.items()},
})

# %%
# The section of the inputs and of the lithology, at the middle row of cells.

# %%
SECTION_CELL = NY // 2                       # GemPy counts cells from the south
SECTION_Y = EXTENT[2] + (SECTION_CELL + .5) * DY
plot = gpv.plot_2d(geo_model, direction='y', cell_number=SECTION_CELL, ve=VE,
                   show_boundaries=False, show=False)
ax = plot.axes[0]
ax.set_title(f"GemPy section y = {SECTION_Y:g} m (vertical exaggeration {VE:g})")
# sphinx_gallery_start_ignore
ax.set_xlabel('x (m)'), ax.set_ylabel('z (m)'), ax.tick_params(rotation=0)
# GemPy's legend of the inputs, moved off the section
old = ax.get_legend()
ax.legend(old.legend_handles, [t.get_text() for t in old.get_texts()], loc='upper left',
          bbox_to_anchor=(1.01, 1.), title='input points')
# sphinx_gallery_end_ignore

# %%
# From GemPy cells to MODFLOW cells
# ---------------------------------
# The regular grid and MODFLOW's structured grid have the same cells but count them
# differently. GemPy stores a flat array in C order over ``(x, y, z)``, with z rising.
# MODFLOW wants ``(layer, row, column)``: layer 0 at the top and row 0 at the north
# (largest y). So the array is transposed, then flipped in z and in y. Each unit then
# gets its K from ``CHOICES``. ``idomain = 0`` makes the basement cells inactive: no
# water enters or leaves them. The figure draws one row both ways: GemPy's z index
# rises, the MODFLOW layer falls (right axes). The y flip is checked by cell centers
# further down.

# %%
def to_modflow(values):
    """Flat GemPy-grid array -> MODFLOW (layer, row, column) array."""
    return values.reshape(NX, NY, NZ).transpose(2, 1, 0)[::-1, ::-1, :]


def hydraulic_arrays(units):
    """K per cell and ``idomain`` (0 where the unit is inactive)."""
    k = np.select([units == UNIT_ID[n] for n in K], list(K.values()), 1.)  # 1: inactive
    inactive = [UNIT_ID[n] for n in CHOICES['inactive units (idomain = 0)']]
    return k, np.isin(units, inactive, invert=True).astype(int)


def vertical_k(units, k):
    """``k33`` (absolute, m/d) per cell: ``k`` times the kv/kh of the unit."""
    ratio = np.select([units == UNIT_ID[n] for n in KV_KH], list(KV_KH.values()), 1.)
    return k * ratio


# %%
# Reorder the lithology and give each cell its K. The table summarizes the result.

# %%
units = to_modflow(lith)
SECTION_ROW = NY - 1 - SECTION_CELL        # MODFLOW counts rows from the north
k, idomain = hydraulic_arrays(units)
pd.Series({
    'GemPy y cell': SECTION_CELL,
    'MODFLOW row': SECTION_ROW,
    'active cells': int(idomain.sum()),
    'cells': idomain.size,
    'K values (m/d)': sorted(set(k[idomain == 1].tolist())),
}, name='value').to_frame()

# %%
# ``flopy``'s grid alone, with no simulation and no ``mf6`` needed, lets
# ``PlotCrossSection`` draw the MODFLOW order.

# %%
bottoms = EXTENT[5] - DZ * np.arange(1, NZ + 1)
modelgrid = flopy.discretization.StructuredGrid(
    delc=np.full(NY, DY), delr=np.full(NX, DX), top=np.full((NY, NX), EXTENT[5]),
    botm=np.ones((NZ, NY, NX)) * bottoms[:, None, None], idomain=idomain,
    xoff=EXTENT[0], yoff=EXTENT[2],
)

# %%
# Top: GemPy's lithology row. Bottom: the same row in MODFLOW order, colored by K.

# %%
fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
row = lith.reshape(NX, NY, NZ)[:, SECTION_CELL, :].T
image = top.imshow(row, origin='lower', interpolation='nearest', vmin=1.5, vmax=5.5,
                   extent=(*EXTENT[:2], *EXTENT[4:]),
                   cmap=ListedColormap(list(COLORS.values())))
cbar = fig.colorbar(image, ax=top, ticks=range(2, 6), label='unit (lith_block id)')
cbar.ax.set_yticklabels(list(COLORS))
section = flopy.plot.PlotCrossSection(modelgrid=modelgrid, ax=bottom,
                                      line={'row': SECTION_ROW})
image = section.plot_array(np.where(idomain, k, np.nan), norm=LogNorm())
fig.colorbar(image, ax=bottom, label='K (m/d)')
section.plot_inactive(color_noflow='#bbbbbb')
top.set_title(f'GemPy: lith_block reshaped, [:, {SECTION_CELL}, :]; z index rises')
bottom.set_title(f'MODFLOW: K[:, {SECTION_ROW}, :] after to_modflow; layer falls; '
                 'gray: inactive')
# sphinx_gallery_start_ignore
fig.set_size_inches(8, 7)   # two stacked panels
for ax, index, (to_index, to_z) in (
        (top, 'GemPy z index', (lambda z: z / DZ - .5, lambda i: (i + .5) * DZ)),
        (bottom, 'MODFLOW layer', (lambda z: (EXTENT[5] - z) / DZ - .5,
                                   lambda i: EXTENT[5] - (i + .5) * DZ))):
    ax.set(ylabel='z (m)', xlim=EXTENT[:2], ylim=EXTENT[4:], aspect=VE)
    ax.secondary_yaxis('right', functions=(to_index, to_z)).set(
        ylabel=index, yticks=[0, 10, 20, 30, 39])
bottom.set_xlabel('x (m)')
fig.suptitle(f'One row of cells in both orders, y = {SECTION_Y:g} m '
             f'(z stretched x{VE:g})')
# sphinx_gallery_end_ignore

# %%
# The MODFLOW 6 simulation
# ------------------------
# ``flopy`` writes one file per package. The model has one steady-state stress period:
#
# * ``DIS``: the regular grid, layer bottoms every 5 m, and ``idomain``;
# * ``NPF``: K per cell, confined, saving specific discharge;
# * ``IC``: a starting head; ``CHD``: constant heads in the sand at the west and east
#   edges;
# * ``OC``: save heads and the cell-by-cell budget.
#
# The last cell of this section checks the reordering: ``flopy`` computes the cell
# centers from ``DIS``.

# %%
# The first three packages: the grid, K and a starting head.

# %%
def add_flow_packages(gwf, units, anisotropy=False, sealed=None):
    """DIS, NPF and IC of the flow model. ``anisotropy`` adds ``k33``; ``sealed`` (a
    boolean array) sets K to the fault rock's in those cells."""
    k, idomain = hydraulic_arrays(units)
    if sealed is not None:
        k = np.where(sealed, K_FAULT, k)
    k33 = vertical_k(units, k) if anisotropy else None
    flopy.mf6.ModflowGwfdis(gwf, nlay=NZ, nrow=NY, ncol=NX, delr=DX, delc=DY,
                            top=EXTENT[5], botm=EXTENT[5] - DZ * np.arange(1, NZ + 1),
                            idomain=idomain, xorigin=EXTENT[0], yorigin=EXTENT[2],
                            length_units='meters')
    flopy.mf6.ModflowGwfnpf(gwf, k=k, k33=k33, icelltype=0,
                            save_specific_discharge=True)
    flopy.mf6.ModflowGwfic(gwf, strt=.5 * (H_WEST + H_EAST))


# %%
# The constant heads and the output control.

# %%
def add_boundaries(gwf, name, units):
    """CHD in the sand at the west and east edges, and OC."""
    sand = [(lay, r, c) for c in (0, NX - 1) for lay in range(NZ) for r in range(NY)
            if units[lay, r, c] == UNIT_ID['sand']]
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[
        (cell, H_WEST if cell[2] == 0 else H_EAST) for cell in sand])
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord=f'{name}.hds',
                           budget_filerecord=f'{name}.cbc',
                           saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])


# %%
# The whole simulation: time, solver, model, packages, and the written files.

# %%
def build_simulation(name, units, hfb=None, **options):
    """Write the MODFLOW 6 input of ``units``; return the simulation and the model.
    ``hfb``: optional list of barrier faces (see below); ``options``: see
    ``add_flow_packages``."""
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=WORKSPACE / name,
                                 exe_name=MF6 or 'mf6')
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1., 1, 1.)])
    flopy.mf6.ModflowIms(sim, complexity='simple')
    gwf = flopy.mf6.ModflowGwf(sim, modelname=name, save_flows=True)
    add_flow_packages(gwf, units, **options)
    add_boundaries(gwf, name, units)
    if hfb is not None:
        flopy.mf6.ModflowGwfhfb(gwf, maxhfb=len(hfb), stress_period_data={0: hfb})
    sim.write_simulation(silent=True)
    return sim, gwf


# %%
# Look for the ``mf6`` program, write the reference input and list the files.

# %%
SEARCH = [os.environ['PATH'], flopy.mbase.flopy_bin,
          str(Path.home() / '.local' / 'bin')]   # PATH, then two install folders
MF6 = shutil.which('mf6', path=os.pathsep.join(SEARCH))
sim, gwf = build_simulation('reference', units)
pd.Series({
    'mf6 program': 'found' if MF6 else 'not found',
    'files written': ', '.join(sorted(f.name for f in sim.sim_path.iterdir())),
}, name='value').to_frame()

# %%
# Compare the cell centers of GemPy, reordered, with those ``flopy`` computes.

# %%
gempy_centers = [to_modflow(geo_model.grid.regular_grid.values[:, i]) for i in range(3)]
error = max(np.abs(a - np.broadcast_to(b, a.shape)).max()
            for a, b in zip(gempy_centers, gwf.modelgrid.xyzcellcenters))
print(f"largest difference between GemPy and flopy's cell centers: {error:.2e} m")

# %%
# Running MODFLOW 6
# -----------------
# ``run_simulation`` calls the ``mf6`` program in the simulation folder. Without it, the
# input above is complete and can be run elsewhere; the results below are then skipped.

# %%
def run(sim, gwf):
    """Run mf6; return heads (m, NaN where inactive), q = (qx, qy, qz) (m/d) and the
    inflow (m3/d)."""
    success, _ = sim.run_simulation(silent=True)
    if not success:
        raise RuntimeError(f'mf6 did not finish; see the .lst file in {sim.sim_path}')
    head = np.ma.masked_greater(gwf.output.head().get_data(), 1e29).filled(np.nan)
    budget = gwf.output.budget()    # inactive cells hold 1e30 in the head file
    flows = budget.get_data(text='DATA-SPDIS')[0]
    q = flopy.utils.postprocessing.get_specific_discharge(flows, gwf)
    chd = budget.get_data(text='CHD')[0]['q']
    return head, q, chd[chd > 0].sum()


# %%
# ``fault_drop`` is the head lost across the fault along the section.

# %%
def fault_drop(head, units):
    """Head drop (m) across the fault: sand 100 m west of it minus 100 m east of it."""
    columns = [int((FAULT_X + dx - EXTENT[0]) // DX) for dx in (-100., 100.)]
    is_sand = units[:, SECTION_ROW] == UNIT_ID['sand']
    sand_head = [head[:, SECTION_ROW, c][is_sand[:, c]].mean() for c in columns]
    return sand_head[0] - sand_head[1]


# %%
# Run the reference simulation. The table has its heads, inflow through the west
# boundary and the head drop across the fault.

# %%
if MF6:
    head, (qx, qy, qz), inflow = run(sim, gwf)
    summary = {
        'lowest head (m)': np.nanmin(head),
        'highest head (m)': np.nanmax(head),
        'inflow, west boundary (m3/d)': inflow,
        'head drop across the fault (m)': fault_drop(head, units),
        'head drop, west to east edge (m)': H_WEST - H_EAST,
    }
    summary = {key: round(float(value), 2) for key, value in summary.items()}
else:
    summary = {'mf6 not found: the input files are in': str(WORKSPACE / 'reference')}
pd.Series(summary, name='reference run').to_frame()

# %%
# Heads and flow in section
# -------------------------
# Given the model, ``PlotCrossSection`` also draws the constant-head cells. Arrow length
# is proportional to specific discharge. Water flows along the western sand, down into
# the silt and across the fault into the eastern sand, losing 4 m of head there.

# %%
if MF6:
    fig, ax = plt.subplots()
    section = flopy.plot.PlotCrossSection(model=gwf, ax=ax, line={'row': SECTION_ROW})
    fig.colorbar(section.plot_array(head, cmap='coolwarm', vmin=H_EAST, vmax=H_WEST),
                 ax=ax, label='head (m)')
    levels = np.arange(200.5, 205., .5)
    section.contour_array(head, levels=levels, colors='k', linewidths=.6)
    section.plot_vector(qx, qy, qz, hstep=2, kstep=2, color='k', scale=.5, width=.002)
    section.plot_inactive(color_noflow='#bbbbbb')
    section.plot_bc('CHD', color='tab:green')
    ax.set(xlabel='x (m)', ylabel='z (m)', xlim=EXTENT[:2], ylim=EXTENT[4:], aspect=VE)
    ax.set_title(f"Heads at throw {CHOICES['reference throw (m)']:g} m, "
                 f"y = {SECTION_Y:g} m (z stretched x{VE:g})\n"
                 "contours every 0.5 m; arrows: specific discharge;\n"
                 "green: constant head; gray: inactive")

# %%
# Heads in 3D
# -----------
# A ``pyvista`` grid with the same cells carries the heads, cut away south of y = 500 m.
# The black line is GemPy's fault at y = 499 m, 1 m in front of the cut face. Every 3D
# view stretches z by ``VE``; the axis labels give true coordinates. The heads on each
# side of the fault are nearly level; the step between them is the fault's resistance.

# %%
# Two helpers: ``grid`` puts MODFLOW arrays on a PyVista grid and ``fault_mesh`` takes
# GemPy's fault surface, stretched like the view. The title, axes and camera of every
# scene come from a hidden ``finish_scene`` helper.

# %%
def grid(**arrays):
    """MODFLOW (layer, row, column) arrays as pyvista cell data (x fastest, z up)."""
    image = pv.ImageData(dimensions=(NX + 1, NY + 1, NZ + 1), spacing=(DX, DY, DZ * VE),
                         origin=(EXTENT[0], EXTENT[2], EXTENT[4] * VE))
    for name, array in arrays.items():
        image.cell_data[name] = np.ascontiguousarray(array[::-1, ::-1, :]).ravel()
    return image


def fault_mesh(model, box):
    """GemPy's fault surface, z stretched by ``VE`` and clipped to ``box`` (x, y)."""
    fault = model.structural_frame.structural_elements[0]
    faces = np.insert(fault.edges, 0, 3, axis=1).ravel()
    mesh = pv.PolyData(fault.vertices * [1., 1., VE], faces)
    return mesh.clip_box([*box, EXTENT[4] * VE, EXTENT[5] * VE], invert=False)


# %%
if MF6:
    plotter = pv.Plotter()
    cells = grid(head=np.nan_to_num(head, nan=-1.), idomain=idomain)
    cells = cells.extract_subset((0, NX, NY // 2, NY, 0, NZ))     # cells with y > 500 m
    plotter.add_mesh(cells.threshold(.5, scalars='idomain'), scalars='head',
                     cmap='coolwarm', lighting=False,
                     scalar_bar_args=bar('head (m)', fmt='%.1f'))
    front = fault_mesh(geo_model, EXTENT[:4]).slice(normal='y', origin=(0., 499., 0.))
    plotter.add_mesh(front, color='k', line_width=4)   # the fault in front of the cut
    finish_scene(plotter, 'Steady-state heads, cut at y = 500 m')
    plotter.show()

# %%
# Flow across the fault
# ---------------------
# Arrows of one length in the sand and silt near the fault, on two rows (y = 275 and
# 775 m), show the direction of specific discharge; color is its size. The flow turns
# down into the silt west of the fault and crosses it into the eastern sand.

# %%
# First pick the cells that carry an arrow: every other layer and column, on two rows.

# %%
if MF6:
    box, columns = (600., 1400., EXTENT[2], EXTENT[3]), (15, 35)   # 400 m each side
    pick = np.zeros((NZ, NY, NX))
    pick[::2, [4, 14], columns[0]:columns[1]:2] = 1.
    pick *= np.isin(units, [UNIT_ID['sand'], UNIT_ID['silt']])
    speed = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)
    cells = grid(speed=speed, sand=(units == UNIT_ID['sand']) * 1., pick=pick,
                 qx=qx, qy=qy, qz=qz * VE)                  # qz stretched like the view
    centers = cells.cell_centers()
    arrows = centers.extract_points(cells['pick'] > 0, adjacent_cells=False)
    arrows['q'] = np.column_stack([arrows[c] for c in ('qx', 'qy', 'qz')])

# %%
# Then draw them with one length (``scale=False``), colored by speed, over the outline
# of the sand and the fault.

# %%
if MF6:
    plotter = pv.Plotter()
    colors = ListedColormap(plt.cm.plasma(np.linspace(.1, .85, 256)))
    plotter.add_mesh(arrows.glyph(orient='q', scale=False, factor=70.), scalars='speed',
                     log_scale=True, clim=(1e-5, 1e-2), cmap=colors,
                     scalar_bar_args=bar('q (m/d)', fmt='%.0e', n_labels=4))
    sand = cells.extract_subset((*columns, 0, NY, 0, NZ)).threshold(.5, scalars='sand')
    outline = sand.extract_surface(algorithm=None).extract_feature_edges()
    plotter.add_mesh(outline, color='#bbbbbb', line_width=1)
    fault = fault_mesh(geo_model, box).extract_feature_edges(
        feature_edges=False, manifold_edges=False, non_manifold_edges=False)
    plotter.add_mesh(fault, color='k', line_width=2)
    finish_scene(plotter, 'Specific discharge near the fault '
                 '(gray: sand outline; black: fault outline)', box, zoom=.9)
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
# Build, run and keep each throw: heads, flow, inflow and the reordered units. The side
# of the fault of each cell is kept too; the new sections below use it.

# %%
results, sides = {}, {}
if MF6:
    for throw in CHOICES['throws compared (m)']:
        model_t = geological_model(throw)
        sides[throw] = to_modflow(
            np.rint(model_t.solutions.raw_arrays.fault_block).astype(int))
        lith_t = np.rint(model_t.solutions.raw_arrays.lith_block).astype(int)
        units_t = to_modflow(lith_t)
        sim_t = build_simulation(f'throw_{throw:g}', units_t)
        results[throw] = run(*sim_t) + (units_t,)

# %%
# One row per throw. ``sand faces sand`` is what is left of the 40 m of sand across the
# fault.

# %%
inflow_0 = results[0.][2] if results else np.nan
sweep = pd.DataFrame({
    'sand faces sand (m)': [max(0., 40. - t) for t in results],
    'inflow (m3/d)': [r[2] for r in results.values()],
    'of throw 0 (%)': [100 * r[2] / inflow_0 for r in results.values()],
    'fault drop (m)': [fault_drop(r[0], r[3]) for r in results.values()],
}, index=pd.Index(list(results), name='throw (m)'))
sweep.round({'inflow (m3/d)': 1, 'of throw 0 (%)': 1, 'fault drop (m)': 2})

# %%
# Left: the inflow against the throw. Right: the head along one level for every throw.

# %%
if MF6:
    fig, (left, right) = plt.subplots(1, 2)
    left.plot(sweep.index, sweep['inflow (m3/d)'], 'o-', color='k')
    left.axvline(40., color='tab:orange', ls='--',
                 label='throw = sand thickness (40 m)')
    left.set(xlabel='fault throw (m)', ylabel='inflow, west boundary (m3/d)',
             ylim=(0., None), title='Flow through the model against throw')
    lay, x = int((EXTENT[5] - 130.) // DZ), EXTENT[0] + (np.arange(NX) + .5) * DX
    for throw, color in zip(results, plt.cm.viridis(np.linspace(0., .9, len(results)))):
        right.plot(x, results[throw][0][lay, SECTION_ROW], color=color,
                   label=f'{throw:g} m')
    right.axvline(FAULT_X, color='k', ls=':', label='fault at z = 100 m')
    right.set(xlabel='x (m)', ylabel='head (m)',
              title=f'Head along z = {EXTENT[5] - (lay + .5) * DZ:g} m, '
                    f'y = {SECTION_Y:g} m')
    # sphinx_gallery_start_ignore
    fig.set_size_inches(10, 4.5)   # two panels side by side
    left.legend(loc='lower left'), right.legend(title='throw', fontsize=8)
    # sphinx_gallery_end_ignore

# %%
# Properties per unit: horizontal and vertical K
# ----------------------------------------------
# Sediments conduct water better along the bedding than across it. MODFLOW takes the
# horizontal K as ``k`` and the vertical one as ``k33``; the units here are flat, so
# "vertical" is the z axis. ``k33`` is absolute (m/d) unless ``k33overk=True`` makes it a
# ratio. ``CHOICES`` gives kv/kh = 0.1 in every unit, an illustrative value: take yours
# from tests on your own units. The table lists, per unit, its ``lith_block`` id and
# both K.

# %%
pd.DataFrame({
    'lith_block id': UNIT_ID,
    'kh (m/d)': {**K, 'basement': np.nan},
    'kv (m/d)': {n: K[n] * KV_KH[n] if n in K else np.nan for n in UNIT_ID},
}).rename_axis('unit')

# %%
# The array form: ``vertical_k`` repeats the ``np.select`` of ``hydraulic_arrays``, and
# ``add_flow_packages`` passes it as ``k33`` when ``anisotropy=True``. A check on the
# reference cells:

# %%
k33 = vertical_k(units, k)
print('largest |k33 / k - 0.1| over active cells:',
      f'{np.abs(k33[idomain == 1] / k[idomain == 1] - KV_KH["sand"]).max():.1e}')

# %%
# The fault as a barrier: which side is a cell on?
# ------------------------------------------------
# Juxtaposition changes which units touch across the fault. Fault rock (gouge, clay
# smear) can seal it further, and a MODFLOW 6 *horizontal flow barrier* (``HFB``)
# models this: a thin resistance on the face between two cells. To place it we need the
# side of the fault of every cell. GemPy stores that in
# ``solutions.raw_arrays.fault_block``: one value per cell, different on each side of
# the fault. On this model 0 is the west (footwall) and 1 the east (hanging wall) side;
# for another model, check which is which. A second way, not used here, is the scalar
# field of the fault group:
# ``scalar_field_matrix[0] > float(np.ravel(scalar_field_at_surface_points[0])[0])``
# (``scalar_field_at_surface_points`` is ragged: one array per group). The cell below
# checks the side against the plane that built the model.

# %%
side = to_modflow(np.rint(geo_model.solutions.raw_arrays.fault_block).astype(int))
x_centers, z_centers = gwf.modelgrid.xcellcenters[None], gwf.modelgrid.zcellcenters
# x of the plane, per cell
plane_x = FAULT_X + (100. - z_centers) / np.tan(np.radians(DIP))
analytic = np.broadcast_to(x_centers > plane_x, side.shape)
values, counts = np.unique(side, return_counts=True)
print(f'fault_block values: {values.tolist()}  cells: {counts.tolist()}',
      'cells where the side agrees with the fault plane: '
      f'{(side == analytic).mean():.1%}', sep='\n')

# %%
# Two helpers. ``hfb_faces`` lists the faces between active cells whose side differs,
# along columns and along rows, as ``HFB`` pairs.

# %%
def hfb_faces(side, idomain, hydchr):
    """``HFB`` entries ``(cell, neighbour, hydchr)``, cells as (layer, row, column)."""
    faces = []
    # neighbours in the next column, then in the next row
    for axis, step in ((2, (0, 0, 1)), (1, (0, 1, 0))):
        a = tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))
        b = tuple(slice(1, None) if i == axis else slice(None) for i in range(3))
        differ = (idomain[a] == 1) & (idomain[b] == 1) & (side[a] != side[b])
        faces += [(tuple(cell), tuple(np.add(cell, step)), hydchr)
                  for cell in np.argwhere(differ).tolist()]
    return faces


# %%
# ``vertical_links`` finds the same kind of pairs between layers, which the barrier
# cannot hold (see the pitfall below).

# %%
def vertical_links(side, idomain):
    """Boolean array of the cells with an active neighbor above or below on the other
    side of the fault, and the number of such neighbor pairs."""
    differ = (idomain[:-1] == 1) & (idomain[1:] == 1) & (side[:-1] != side[1:])
    linked = np.zeros(side.shape, bool)
    linked[:-1] |= differ
    linked[1:] |= differ
    return linked, int(differ.sum())


# %%
# One section row: the side of every active cell, GemPy's fault in black and, in red,
# the cell faces that will carry the barrier. The fault is a plane; the cells on each
# side of it form a stair step.

# %%
HYDCHR = K_FAULT / FAULT_WIDTH           # 1/d: hydraulic characteristic of the barrier
faces = hfb_faces(side, idomain, HYDCHR)
fault_line = fault_mesh(geo_model, EXTENT[:4]).slice(normal='y',
                                                     origin=(0., SECTION_Y, 0.))
trace = fault_line.points[np.argsort(fault_line.points[:, 2])] / [1., 1., VE]
in_row = [f for f in faces if f[0][1] == SECTION_ROW and f[1][1] == SECTION_ROW]
layers = np.array([f[0][0] for f in in_row])
face_cols = np.array([f[0][2] for f in in_row])

# %%
# The barrier entries in this row are drawn on the right-hand face of their first cell.

# %%
fig, ax = plt.subplots()
ax.imshow(np.where(idomain[:, SECTION_ROW] == 1, side[:, SECTION_ROW], np.nan),
          extent=(*EXTENT[:2], *EXTENT[4:]),
          cmap=ListedColormap(['#9ecae1', '#fdae6b']),
          vmin=-.5, vmax=1.5, aspect=VE, interpolation='nearest')
ax.vlines(EXTENT[0] + (face_cols + 1) * DX, EXTENT[5] - (layers + 1) * DZ,
          EXTENT[5] - layers * DZ, color='tab:red', lw=4,
          label='cell faces with an HFB')
ax.plot(trace[:, 0], trace[:, 2], 'k-', lw=1.5, label='fault in GemPy')
ax.set(xlabel='x (m)', ylabel='z (m)', xlim=(600., 1400.), ylim=EXTENT[4:],
       title=f'Side of the fault (fault_block), y = {SECTION_Y:g} m\n'
             'blue: 0, west; orange: 1, east; white: basement (inactive)')
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.))

# %%
# The horizontal flow barrier
# ---------------------------
# MODFLOW 6 reads the ``HFB`` package as a list of cell pairs with a *hydraulic
# characteristic* ``hydchr`` (1/d): the K of the barrier divided by its width. The fault
# rock of ``CHOICES`` has K = 1e-5 m/d and 1 m of width, so ``hydchr`` = 1e-5 1/d,
# against K = 10 m/d in the sand. ``build_simulation(..., hfb=faces)`` writes the pairs
# with ``ModflowGwfhfb``; the input, with its ``.hfb`` file, is written even without
# ``mf6``.

# %%
sim_hfb, gwf_hfb = build_simulation('ref_hfb', units, hfb=faces)
pd.Series({
    'faces in the HFB package': len(faces),
    'hydchr (1/d)': HYDCHR,
    'files written': ', '.join(sorted(f.name for f in sim_hfb.sim_path.iterdir())),
}, name='value').to_frame()

# %%
# A pitfall: the barrier is horizontal only
# -----------------------------------------
# ``HFB`` acts on connections between cells of the same layer. A dipping fault on a
# regular grid also crosses *vertical* connections, between a cell and the one above or
# below, where the sides differ. These stay open to flow. The next cells count them and,
# at the reference throw, run the barrier model twice: as it is, and with K = 1e-5 m/d
# in the cells of those connections.

# %%
linked, n_vertical = vertical_links(side, idomain)
print('active vertical connections across the fault:', n_vertical)

# %%
# The two runs differ only in those cells, so the difference in inflow is the leak
# through the open vertical connections.

# %%
if MF6:
    run_hfb = run(*build_simulation('ref_hfb_run', units, hfb=faces))
    run_leak = run(*build_simulation('ref_hfb_leak', units, hfb=faces, sealed=linked))
    print(f'inflow with HFB: {run_hfb[2]:.2f} m3/d; '
          f'with HFB and those cells at 1e-5 m/d: {run_leak[2]:.2f} m3/d')

# %%
# Four models and a sweep
# -----------------------
# Four cases at throws 0 and 50 m: isotropic without barrier (the runs of the sweep
# above), anisotropic (``k33``), barrier only, and both. The loop over all throws then
# gives the curve "with a sealing fault".

# %%
def barrier_faces(throw):
    """HFB pairs of one throw, from its fault side and its lithology."""
    units_t = results[throw][3]
    return hfb_faces(sides[throw], hydraulic_arrays(units_t)[1], HYDCHR)


# %%
# The isotropic run without barrier is already in ``results``; ``four_cases`` adds the
# other three.

# %%
def four_cases(throw):
    """(inflow, fault drop) of the four cases of one throw."""
    units_t, faces_t = results[throw][3], barrier_faces(throw)
    head, _, inflow, _ = results[throw]
    out = {'isotropic, no barrier': (inflow, fault_drop(head, units_t))}
    cases = {'anisotropic (k33)': dict(anisotropy=True),
             'barrier only': dict(hfb=faces_t),
             'anisotropic and barrier': dict(hfb=faces_t, anisotropy=True)}
    for label, options in cases.items():
        name = f'case_{throw:g}_{len(out)}'
        head, _, inflow = run(*build_simulation(name, units_t, **options))
        out[label] = (inflow, fault_drop(head, units_t))
    return out


# %%
# The sweep with the sealing fault runs the barrier model once per throw.

# %%
if MF6:
    sealed_sweep = {throw: run(*build_simulation(
        f'sealed_{throw:g}', results[throw][3], hfb=barrier_faces(throw)))[2]
        for throw in results}

# %%
# The table compares the four cases at both throws, each against the isotropic run of
# the same throw.

# %%
if MF6:
    table = {}
    for throw in (0., 50.):
        for label, (inflow, drop) in four_cases(throw).items():
            table[(throw, label)] = {
                'inflow (m3/d)': inflow,
                'of isotropic, no barrier (%)': 100 * inflow / results[throw][2],
                'fault drop (m)': drop}
    comparison = pd.DataFrame(table).T.rename_axis(['throw (m)', 'case']).round(
        {'inflow (m3/d)': 2, 'of isotropic, no barrier (%)': 1, 'fault drop (m)': 2})
else:
    comparison = pd.DataFrame({'mf6 program': ['not found']})
comparison

# %%
# Inflow against throw with and without the barrier, on a logarithmic axis.

# %%
if MF6:
    fig, ax = plt.subplots()
    ax.semilogy(sweep.index, sweep['inflow (m3/d)'], 'o-', color='k',
                label='juxtaposition only (no fault rock)')
    ax.semilogy(list(sealed_sweep), list(sealed_sweep.values()), 's-', color='tab:red',
                label='with a sealing fault (HFB)')
    ax.axvline(40., color='tab:orange', ls='--', label='throw = sand thickness (40 m)')
    ax.set(xlabel='fault throw (m)', ylabel='inflow, west boundary (m3/d)',
           title='Two ways a fault reduces the flow')
    ax.legend()

# %%
# Reading the results
# -------------------
# * **Anisotropy** matters only when water must move vertically. At throw 0 the flow
#   stays in the sand and ``k33`` changes the inflow by less than 0.1 %. At 50 m the
#   water has to go down through the silt to reach the eastern sand, and the inflow
#   falls from 226.67 to 104.54 m3/d, to 46 % of the isotropic run.
# * **The barrier** cuts the inflow at any throw: at 0 m, where juxtaposition does
#   nothing (the sand faces sand), from 1026.82 to 7.58 m3/d (0.7 %), and at 50 m from
#   226.67 to 5.62 m3/d (2.5 %). The head drop across the fault is then 4.97 m of the
#   5 m available, against 0.51 m and 4.01 m without it.
# * **Both together** give the lowest inflows, 5.31 m3/d at 0 m and 3.82 m3/d at 50 m.
# * **How much comes from where.** In the sweep without fault rock the inflow falls
#   from 1026.82 to 226.67 m3/d between 0 and 50 m: that is the juxtaposition seal,
#   which GemPy's geometry predicts. With the fault rock of ``CHOICES`` the inflow is
#   already 7.58 m3/d at 0 m and only falls to 5.62 m3/d at 50 m, so most of the
#   reduction at any throw comes from the fault rock, and the throw adds little. The
#   fault rock's K and width are the inputs that decide this. GemPy gives the geometry
#   and the side of every cell; it does not give the K of the fault rock.
# * **The pitfall**: the 20 vertical connections left open, sealed in the run above,
#   lower the inflow from 5.62 to 4.46 m3/d at 50 m. The error is small next to the
#   barrier's effect, but it is not zero: up to about a fifth of the cross-fault flow.

# %%
# A tetrahedral mesh for unstructured simulators
# ----------------------------------------------
# Unstructured simulators (finite-element codes, for example) need tetrahedra that
# follow the contacts and the fault. ``compute_volume_mesh`` from
# ``gempy_plugins.volume_mesh`` cuts them from the model's fields; each gets the K of
# its unit and is written to ``.vtu``. The view hides clay and basement and keeps
# x = 700 to 1300 m. The top of the sand and the fault are faces of the mesh, not stair
# steps. With VE = 4 tetrahedra look 4 times taller.

# %%
# Cut the tetrahedra, give each the K of its unit, write them and read the file back.

# %%
mesh = compute_volume_mesh(geo_model, cells=4000, remesh=False)
tets, _ = to_pyvista(mesh)
tets.cell_data['K'] = [K.get(mesh.unit_names[u], np.nan)    # NaN: basement
                       for u in tets['unit']]
path = WORKSPACE / 'reference_tetrahedra.vtu'
tets.save(path)
back = pv.read(path)
pd.Series({
    'tetrahedra': back.n_cells,
    'file': path.name,
    'size (MB)': round(path.stat().st_size / 1e6, 1),
    'cell arrays': ', '.join(back.cell_data),
}, name='value').to_frame()

# %%
# The tetrahedra of each unit.

# %%
per_unit = np.bincount(tets['unit']).tolist()
pd.Series(dict(zip(mesh.unit_names, per_unit)), name='tetrahedra').to_frame()

# %%
plotter = pv.Plotter()
box = (700., 1300., *EXTENT[2:4])
cut = back.threshold(2 * K['clay'], scalars='K')
cut = cut.clip_box([*box, *EXTENT[4:]], invert=False, crinkle=True)
plotter.add_mesh(cut.scale([1., 1., VE]), scalars='K', log_scale=True, cmap='viridis',
                 lighting=False, show_edges=True, edge_color='#333333', line_width=.5,
                 clim=(K['clay'], K['sand']),
                 scalar_bar_args=bar('K (m/d)', fmt='%.0e'))
title = 'Tetrahedra of sand and silt near the fault (clay and basement hidden)'
finish_scene(plotter, title, box, zoom=.9)
plotter.show()

# %%
# Choices made here
# -----------------
# * One horizontal K per unit from ``CHOICES``, and kv/kh = 0.1 in the anisotropic runs;
#   the basement is inactive.
# * Steady state, confined layers, constant heads in the sand at the west and east edges.
# * In the reference run and the sweep the fault has no K of its own: it changes the flow
#   only by moving the units. The barrier runs add fault rock of K = 1e-5 m/d, 1 m wide.
# * The MODFLOW grid is GemPy's regular grid, so contacts are stair steps of 5 m.

# %%
# With real data
# --------------
# * K comes from pumping tests, varies within a unit and is often anisotropic (``k33``).
# * Faults may seal or conduct. Give the cells near them their own K, or use ``HFB`` as
#   in `The horizontal flow barrier`_ above. ``hydchr`` is usually estimated from the
#   fault-rock permeability (for example from shale gouge ratio relations) and the
#   fault-zone thickness, often about 1/100 of the throw. See also the MODFLOW 6
#   documentation of ``HFB`` and ``NPF`` (https://modflow6.readthedocs.io).
# * Boundaries come from rivers, recharge and wells, not two fixed heads.
# * Large models use layers whose tops and bottoms follow the contacts (per-cell
#   ``botm`` in ``DIS``, or ``DISV``/``DISU``), not a fine regular grid.

# %%
# See also
# --------
# * :ref:`sphx_glr_tutorials_c_advanced_j10_export_to_moose.py`: the same idea for MOOSE.
# * :ref:`sphx_glr_how_to_outputs_e05_export_formats.py`: other file formats.
# * :ref:`sphx_glr_how_to_outputs_d04_volumes_per_fault_block.py`: volumes on
#   each side of a fault.

# %%
# Exercises
# ---------
# * Set the width of the fault rock to 10 m at the same K, so ``hydchr`` falls tenfold.
#   How do the inflows at 0 and 50 m throw change?
# * The anisotropic runs above cover throws 0 and 50 m. Run the whole sweep with
#   ``anisotropy=True``: which throw is affected most?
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
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'gempy_viewer', 'flopy', 'numpy',
            'pandas', 'matplotlib', 'pyvista')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 4
