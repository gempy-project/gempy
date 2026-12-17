"""
Data exchange with subsurface
=============================

GemPy reads drillholes and writes results through ``subsurface``, a library of geoscience
data structures. This page takes logged drillholes to a GemPy model and out to files that
other tools open. It reads each file back, so you see what survives the round trip.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-info:`beta` :bdg-secondary-line:`runs in about 2 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[property-estimation-drillholes,resource-reporting,resource-reporting-viz]"
      pip install netCDF4 omf omfvista

   **Beyond core GemPy:** ``gempy_plugins`` (copper tables,
   ``borehole_set_from_tables``), ``subsurface-terra`` (boreholes, meshes, grids,
   readers and writers), ``pyvista`` (3D views, VTK files), ``omf`` and ``omfvista``
   (OMF files), ``netCDF4`` (NetCDF), ``pandas`` (tables), ``matplotlib`` (figures)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py` introduces the
   drillhole tables used here. :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`
   explains the surface meshes that are exported.
"""

# %%
# Drillhole logs in, model files out
# ----------------------------------
# The collar, survey and lithology tables of 16 copper series holes alone make a GemPy
# model. We export its surfaces and lithology grid, and read every file back.

# %%
import io
import json
import os
import tempfile
from pathlib import Path

# sphinx_gallery_start_ignore
import sys

import matplotlib

ENV = {k: os.environ.get(k) for k in ('KMP_DUPLICATE_LIB_OK', 'HDF5_PLUGIN_PATH')}
if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import omf
import pandas as pd
import pyvista as pv

# %%
# The subsurface readers and the plugin that turns tables into boreholes.

# %%
import subsurface as ss
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from subsurface.api import OMF_stream_to_unstruc, VTK_stream_to_struct
from subsurface.modules.visualization import (
    to_pyvista_grid, to_pyvista_line, to_pyvista_mesh,
)

from gempy_plugins.property_estimation.drillholes import borehole_set_from_tables
from gempy_plugins.resource_reporting.examples.tutorial_project import copper_project

# %%
# Every choice of the page sits in one dictionary; the table lists them.

# %%
CHOICES = {
    'unit colors': {'upper': '#e6c06e', 'lower': '#748da6', 'basement': '#9c7a6b'},
    'model extent (m)': [0, 100, 0, 40, 0, 100], 'model cells': [25, 10, 25],
    'orientations': 'one plane fitted to the contacts of each surface',
    'section y (m)': 10., 'UTM-sized offset (m)': (500000., 6000000., 0.),
}
pd.Series(CHOICES, name='value').to_frame()

# %%
# The unit colors are used in every figure. Every file of this page goes to a
# temporary folder, not into the docs.

# %%
COLORS = CHOICES['unit colors']
OUT = Path(tempfile.mkdtemp())
# sphinx_gallery_start_ignore
CAMERA = [(-120., -160., 95.), (50., 20., 42.), (0., 0., 1.)]
# sphinx_gallery_end_ignore

# %%
# The drillhole tables
# --------------------
# Holes dip -70 degrees to the east (azimuth 90), so each one runs in an x-z plane.
# The lithology log stores the unit id of every run (2 = upper, 3 = lower,
# 4 = basement). In the copper series model
# (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`)
# id 1 is a vertical fault at x = 50 m without throw.

# %%
project = copper_project(upto='tables')
tables = project.tables
logs = pd.DataFrame(tables['lithology'])
UNITS = {2: 'upper', 3: 'lower', 4: 'basement'}
logs.head(4).round(2)

# %%
# A BoreholeSet from the tables
# -----------------------------
# ``borehole_set_from_tables`` renames the columns to subsurface's and converts dip to
# inclination (``inc = 90 - dip``). subsurface then desurveys each hole by minimum
# curvature. It adds a trajectory node at every logged depth, so contacts fall on nodes.

# %%
log = {
    'hole_id': logs['hole_id'], 'from': logs['from'], 'to': logs['to'],
    'lith_ids': logs['lith'].astype(float),
}
boreholes = borehole_set_from_tables(tables['collar'], tables['survey'], log)
trajectory = boreholes.combined_trajectory          # a subsurface LineSet
nodes, xyz = trajectory.data.points_attributes, trajectory.data.vertex
print(f"{len(boreholes.collars.ids)} holes, {trajectory.data.n_points} nodes; "
      "the first nodes and their attributes:")
nodes.head(3).round(2)

# %%
# Each hole runs in an x-z plane, so an x-z view shows every trajectory node. The color
# is the logged unit of the node. Most holes cross both contacts; the two collared
# near x = 90 m stop at the east edge (x = 100 m) while still in ``upper``.

# %%
fig, ax = plt.subplots(layout='constrained')
for well in np.unique(nodes['well_id']):
    hole = xyz[(nodes['well_id'] == well).to_numpy()]
    ax.plot(hole[:, 0], hole[:, 2], color='0.75', lw=.8, zorder=1)
for lith_id, name in UNITS.items():
    on_unit = (nodes['lith_ids'] == lith_id).to_numpy()
    ax.scatter(xyz[on_unit, 0], xyz[on_unit, 2], s=8, color=COLORS[name],
               label=f'node in {name} (id {lith_id})')
n_holes = len(boreholes.collars.ids)
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f'Trajectory nodes of the {n_holes} holes, seen along y')
# sphinx_gallery_start_ignore
ax.set_aspect('equal')
fig.legend(loc='outside lower center', ncols=3, markerscale=2)
# sphinx_gallery_end_ignore

# %%
# Logged contacts
# ---------------
# ``get_top_coords_for_each_lith`` returns, per unit, the first node of that unit in
# each hole; ``get_bottom_coords_for_each_lith`` the last, one node short of the
# contact. A GemPy surface is the base of the unit named after it. So ``upper`` is the
# top of ``lower`` (id 3), and ``lower`` the top of ``basement`` (id 4). Core GemPy's
# ``gp.structural_elements_from_borehole_set`` uses bottoms. We use tops, which sit on
# the logged depth.

# %%
tops = boreholes.get_top_coords_for_each_lith()
bottoms = boreholes.get_bottom_coords_for_each_lith()
wells = {i: np.unique(nodes.loc[nodes['lith_ids'] == i, 'well_id']) for i in UNITS}
names = [boreholes.survey.id_to_well_id[w] for w in wells[3]]   # row order of tops

# %%
# The logged depth of the first ``lower`` run, turned into a z with the dip of each
# hole. The holes are straight, so one dip per hole is enough.

# %%
collar_z = pd.DataFrame(tables['collar']).set_index('hole_id')['z'][names].to_numpy()
dip = pd.DataFrame(tables['survey']).groupby('hole_id')['dip'].agg(['min', 'max'])
dip = dip.loc[names]
first_lower = logs[logs['lith'] == 3].groupby('hole_id')['from'].first()
first_from = first_lower[names].to_numpy()
logged_z = collar_z + first_from * np.sin(np.radians(dip['min'].to_numpy()))
print(f"one dip per hole in the survey: {dip['min'].equals(dip['max'])}")

# %%
# ``distance_range`` compares matching rows of two coordinate arrays. The table shows
# that the tops sit on the logged contact, and the bottoms one node short of it.

# %%
def distance_range(label, a, b):
    """Row of a table: the range of distances (m) between matching rows of a and b."""
    d = np.linalg.norm(a - b, axis=1)
    return {'comparison': label, 'smallest (m)': d.min(), 'largest (m)': d.max()}


rows = [
    distance_range('top of upper vs collar', tops[2], boreholes.collars.data.vertex),
    distance_range('top of lower vs logged depth (z)', tops[3][:, 2:],
                   logged_z[:, None]),
]
for i in (2, 3):
    order = np.searchsorted(wells[i], wells[i + 1])
    rows.append(distance_range(f'bottom of id {i} vs top of id {i + 1}',
                               bottoms[i][order], tops[i + 1]))
pd.DataFrame(rows).set_index('comparison').map('{:.1e}'.format)

# %%
# Holes that enter a unit twice give only their first entry as a top.

# %%
runs = logs.groupby('hole_id')['lith'].apply(
    lambda s: s[s.ne(s.shift())].duplicated().any())
print(f"holes that enter a unit twice: {runs.sum()} ({', '.join(runs.index[runs])}); "
      "only the first is a top")

# %%
# The zoom on the first hole: nodes of each unit, the logged contact, and the top and
# bottom that subsurface returns around it.

# %%
on = (nodes['well_id'] == 0).to_numpy()
md, z = nodes['measured_depths'].to_numpy()[on], xyz[on, 2]
unit = nodes['lith_ids'].to_numpy()[on]

# %%
fig, ax = plt.subplots(layout='constrained')
ax.plot(md, z, color='0.6', lw=1)
for lith_id in (2, 3):
    ax.scatter(md[unit == lith_id], z[unit == lith_id], s=30, zorder=2,
               color=COLORS[UNITS[lith_id]], label=f'node in {UNITS[lith_id]}')
ax.axvline(first_from[0], color='k', ls='--', lw=1,
           label=f'logged contact, {first_from[0]:.2f} m')
ax.scatter(first_from[0], tops[3][0, 2], s=160, facecolor='none', edgecolor='k', lw=2,
           label='top of lower')
ax.scatter(md[unit == 2][-1], bottoms[2][0, 2], marker='s', s=160, facecolor='none',
           edgecolor='#d1495b', lw=2, label='bottom of upper')
ax.set(xlabel='measured depth (m)', ylabel='z (m)',
       title=f'Hole {names[0]} at the upper/lower contact')
# sphinx_gallery_start_ignore
ax.set(xlim=(first_from[0] - 15, first_from[0] + 15),
       ylim=(tops[3][0, 2] - 16, tops[3][0, 2] + 16))
ax.legend(loc='upper right')
# sphinx_gallery_end_ignore

# %%
# Orientations from a plane fit
# -----------------------------
# GemPy needs at least one orientation per surface. Logs give none, so we fit a
# plane to the contacts of each surface and put its normal at their centroid. The
# misfit shows the surfaces are folded; the contacts carry the fold.

# %%
def fit_plane(points):
    """Centroid, upward normal, dip (degrees) and rms misfit (m) of a plane fit."""
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center)[2][2]
    normal *= np.sign(normal[2])                    # pointing up: younger rock above
    misfit = np.sqrt(np.mean(((points - center) @ normal) ** 2))
    return center, normal, np.degrees(np.arccos(normal[2])), misfit


# %%
# One structural element per surface, with its contacts and its fitted orientation.
# The table lists the dip and the rms distance of the contacts to the plane.

# %%
elements, fits = [], {}
for name, lith_id in (('upper', 3), ('lower', 4)):
    center, normal, dip_deg, misfit = fit_plane(tops[lith_id])
    fits[name] = {'dip (degrees)': dip_deg, 'rms distance to the plane (m)': misfit}
    elements.append(gp.data.StructuralElement(
        name=name, color=COLORS[name],
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            *tops[lith_id].T, names=name),
        orientations=gp.data.OrientationsTable.from_arrays(
            *center[:, None], *normal[:, None], names=name),
    ))
pd.DataFrame(fits).T.round(2)

# %%
# Computing the GemPy model
# -------------------------
# One stack, no fault: in the copper series model the fault has no throw, so the
# contacts do not see it. GemPy numbers the units 1 to 3 (upper, lower, basement).
# The deposit is synthetic, so we can compare with the model that made the logs. The
# truth confirms there is no throw. The section shows where the two models differ.

# %%
group = gp.data.StructuralGroup(
    name='stratigraphy', elements=elements,
    structural_relation=gp.data.StackRelationType.ERODE,
)
frame = gp.data.StructuralFrame(
    structural_groups=[group], color_gen=gp.data.ColorsGenerator(),
)
model = gp.create_geomodel(
    project_name='from_logs', extent=CHOICES['model extent (m)'],
    resolution=CHOICES['model cells'], structural_frame=frame,
)
model.update_transform(gp.data.GlobalAnisotropy.NONE)
gp.compute_model(model, engine_config=gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False))

# %%
# The lithology block of the model and of the true model, with the fault id dropped
# from the truth.

# %%
grid, raw = model.grid.regular_grid, model.solutions.raw_arrays
lith = raw.lith_block.reshape(grid.resolution)
truth_raw = project.geo_model.solutions.raw_arrays
truth = truth_raw.lith_block.reshape(grid.resolution) - 1
counts = np.bincount(lith.ravel())[1:]
pd.Series(counts, index=list(COLORS), name='cells per unit').to_frame()

# %%
# The truth has no throw at the fault: the columns one cell either side of x = 50 m
# hold the same unit in every cell (a throw would offset one side). The table then
# gives the share of cells with the same unit as the truth.

# %%
west, east = np.searchsorted(grid.x_coord, [50. - grid.dx, 50. + grid.dx])
iy = int(np.argmin(np.abs(grid.y_coord - CHOICES['section y (m)'])))
y_section = grid.y_coord[iy]
print(f"truth, columns at x = {grid.x_coord[west]:g} and {grid.x_coord[east]:g} m: "
      f"same unit in every cell: {np.array_equal(truth[west], truth[east])}")
agreement = {
    'all cells': np.mean(lith == truth),
    f'section y = {y_section:g} m': np.mean(lith[:, iy] == truth[:, iy]),
}
pd.Series(agreement, name='same unit as the truth').map('{:.1%}'.format).to_frame()

# %%
# The section: the model colors, the truth contacts as dashed lines, the cells that
# differ from the truth as crosses and the logged contacts near the section as dots.

# %%
x_edges, z_edges = (np.linspace(*grid.extent[k:k + 2], grid.resolution[k // 2] + 1)
                    for k in (0, 4))
xx, zz = np.meshgrid(grid.x_coord, grid.z_coord, indexing='ij')
wrong = lith[:, iy] != truth[:, iy]

# %%
fig, ax = plt.subplots(layout='constrained')
norm = BoundaryNorm([.5, 1.5, 2.5, 3.5], 3)
ax.pcolormesh(x_edges, z_edges, lith[:, iy].T, norm=norm,
              cmap=ListedColormap(list(COLORS.values())))
ax.contour(grid.x_coord, grid.z_coord, truth[:, iy].T, levels=[1.5, 2.5], colors='k',
           linestyles='--')
ax.scatter(xx[wrong], zz[wrong], marker='x', s=40, color='#d1495b', lw=2, zorder=3)
for lith_id in (3, 4):
    near = tops[lith_id][np.abs(tops[lith_id][:, 1] - y_section) < grid.dy / 2]
    ax.scatter(near[:, 0], near[:, 2], s=70, color='w', edgecolor='k', zorder=3)
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f'GemPy model from logs, cells of 4 m crossing y = {y_section:g} m')
# sphinx_gallery_start_ignore
ax.set_aspect('equal')
ax.legend(handles=[Patch(color=c, label=f'model: {n}') for n, c in COLORS.items()] + [
    plt.Line2D([], [], color='k', ls='--', label='truth contacts'),
    plt.Line2D([], [], marker='x', ls='', color='#d1495b', mew=2,
               label='cell differs from truth'),
    plt.Line2D([], [], marker='o', ls='', mfc='w', mec='k', mew=1.2,
               label=f'logged contacts, |y - {y_section:g}| < 2 m'),
], loc='center left', bbox_to_anchor=(1.02, .5))
# sphinx_gallery_end_ignore

# %%
# Surfaces as a subsurface TriSurf
# --------------------------------
# ``raw_arrays.meshes_to_subsurface`` packs the GemPy surfaces into one
# ``UnstructuredData``: vertices in m, triangles, and an ``id`` per triangle and vertex
# (1 = upper, 2 = lower). ``TriSurf`` marks it as a triangle mesh. In 3D,
# ``to_pyvista_line`` draws the holes as tubes. Red points are the logged contacts.

# %%
meshes = raw.meshes_to_subsurface(input_transform=model.input_transform)
surfaces = ss.TriSurf(mesh=meshes)
print(f"{meshes.n_points} vertices, {meshes.n_elements} triangles; triangles per id:")
meshes.attributes['id'].value_counts().sort_index().rename('triangles').to_frame()

# %%
# The surfaces in 3D, with the holes colored by their logged unit and the logged
# contacts as red points.

# %%

# sphinx_gallery_start_ignore
def framed(plotter, title, entries=None, pan_x=0.):
    """Title, legend, model-extent axes and the page camera, moved pan_x m along x."""
    plotter.add_text(title, font_size=11)
    if entries:
        plotter.add_legend(entries, bcolor='w', face='rectangle',
                           size=(.3, .032 * len(entries)),
                           loc='lower left').GetEntryTextProperty().BoldOn()
    plotter.show_bounds(
        bounds=CHOICES['model extent (m)'], xtitle='x (m)', ytitle='y, 0 to 40 m',
        ztitle='z (m)', n_xlabels=3, n_zlabels=3, show_ylabels=False, font_size=12,
        color='k', fmt='%.0f', location='outer')   # no y labels: 0 would sit on x's 0
    shift = (pan_x, 0, 0)
    plotter.camera_position = [np.add(CAMERA[0], shift), np.add(CAMERA[1], shift),
                               CAMERA[2]]
    plotter.camera.zoom(.85)


LOGGED = [[f'logged {n}', c] for n, c in COLORS.items()]
# sphinx_gallery_end_ignore
plotter = pv.Plotter()
line = to_pyvista_line(trajectory, radius=.8, active_scalar='lith_ids')
for lith_id, name in UNITS.items():           # one threshold, so one color, per unit
    unit_line = line.threshold((lith_id - .5, lith_id + .5), scalars='lith_ids')
    plotter.add_mesh(unit_line, color=COLORS[name], smooth_shading=True, ambient=.35)
plotter.add_mesh(to_pyvista_mesh(surfaces), scalars='id', preference='cell',
                 cmap=list(COLORS.values())[:2], opacity=.8, show_scalar_bar=False,
                 lighting=False)              # flat colors: no dark limbs
plotter.add_mesh(pv.PolyData(np.vstack([tops[3], tops[4]])), color='#d1495b',
                 point_size=12, render_points_as_spheres=True)
framed(plotter, 'GemPy surfaces from the logged contacts (TriSurf)\n'
                'upper (yellow) and lower (blue)',
       LOGGED + [['logged contact (top)', '#d1495b']], pan_x=-20.)
plotter.show()

# %%
# The lithology grid as StructuredData
# ------------------------------------
# ``StructuredData`` stores a gridded array with its coordinates in an xarray
# Dataset. GemPy's grid is C-ordered over (x, y, z); the coordinates are cell centers.
# ``to_pyvista_grid`` puts each value on a grid point at the cell center. We draw
# every point as a 4 m cube, so each cell shows its own unit. The cut-away removes
# y > 20 m and the upper unit.

# %%
centers = dict(zip('xyz', (grid.x_coord, grid.y_coord, grid.z_coord)))
volume = ss.StructuredData.from_numpy(lith, coords=centers, data_array_name='lith_id')
print(f"values of type {volume.values.dtype}; the coordinates of the grid:")
pd.DataFrame({
    'cells': [len(centers[a]) for a in 'xyz'],
    'first center (m)': [centers[a][0] for a in 'xyz'],
    'last center (m)': [centers[a][-1] for a in 'xyz'],
}, index=list('xyz')).round(2)

# %%
# Each value becomes a point at its cell center. Keeping the points with y < 20 m and a
# unit above ``upper`` leaves the cut-away; the glyph filter draws each as a cube.

# %%
points_grid = to_pyvista_grid(ss.StructuredGrid(volume))
keep = (points_grid.points[:, 1] < 20.) & (points_grid['lith_id'] > 1)
cell_cube = pv.Cube(x_length=grid.dx, y_length=grid.dy, z_length=grid.dz)
cubes = points_grid.extract_points(keep, adjacent_cells=False).glyph(
    geom=cell_cube, scale=False, orient=False)

# %%
plotter = pv.Plotter()
plotter.add_mesh(cubes, scalars='lith_id', cmap=list(COLORS.values()), clim=[.5, 3.5],
                 n_colors=3, lighting=False, show_scalar_bar=False)
plotter.add_mesh(to_pyvista_mesh(surfaces), color='#555555', style='wireframe',
                 line_width=.4, opacity=.25)
framed(plotter, f'StructuredData lithology grid: {points_grid.n_points} cell-center '
                'values\n(upper unit and y > 20 m removed; GemPy surfaces as '
                'wireframe)',
       [[f'lith_id {i}: {n}', COLORS[n]] for i, n in ((2, 'lower'), (3, 'basement'))] +
       [['GemPy surfaces', '#555555']], pan_x=-25.)
plotter.show()

# %%
# Writing and reading back the surfaces
# -------------------------------------
# subsurface writes its own ``.le`` binary (a JSON header and raw arrays).
# ``to_pyvista_mesh`` leads to VTK. subsurface reads OMF but does not write it, so the
# ``omf`` package writes that file. All three keep the triangles. ``.le`` stores
# vertices as float32 (shown in 3D below). OMF renames ``id`` to ``Block id`` from 0.

# %%
(OUT / 'surfaces.le').write_bytes(meshes.to_binary())
to_pyvista_mesh(surfaces).save(OUT / 'surfaces.vtp')
project_omf = omf.Project(name='surfaces from logs')
project_omf.elements = [
    omf.SurfaceElement(name=element.name, geometry=omf.SurfaceGeometry(
        vertices=element.vertices, triangles=element.edges))
    for element in model.structural_frame.structural_elements
    if element.vertices is not None
]
omf.OMFWriter(project_omf, str(OUT / 'surfaces.omf'))

# %%
# Each file is read back by its own reader, and its vertices and triangles are
# compared with the ones written. ``changes`` collects the largest coordinate change of
# every round trip for the chart at the end.

# %%
omf_bytes = io.BytesIO((OUT / 'surfaces.omf').read_bytes())
reread = {
    '.le': ss.UnstructuredData.from_binary_le(str(OUT / 'surfaces.le')),
    'VTK': pv.read(OUT / 'surfaces.vtp'),
    'OMF': OMF_stream_to_unstruc(omf_bytes)[0],
}

# %%
# The VTK mesh and the subsurface ones name their parts differently. ``mesh_parts``
# returns the vertices, the triangles and the names of the cell attributes of either.

# %%
def mesh_parts(mesh):
    """Vertices, triangles and cell attribute names of a VTK or subsurface mesh."""
    if isinstance(mesh, pv.PolyData):
        return mesh.points, mesh.regular_faces, list(mesh.cell_data)
    return mesh.vertex, mesh.cells, list(mesh.attributes.columns)


# %%
# The table lists the size of each file, whether the triangles are equal, the largest
# vertex change and the cell attributes each reader returns.

# %%
changes, rows = {}, []
for (label, mesh), suffix in zip(reread.items(), ('le', 'vtp', 'omf')):
    vertices, cells, attributes = mesh_parts(mesh)
    change = float(np.abs(np.asarray(vertices, dtype=float) - meshes.vertex).max())
    changes[f'surfaces {label}'] = change
    rows.append({
        'file': f'surfaces.{suffix}',
        'bytes': (OUT / f'surfaces.{suffix}').stat().st_size,
        'same triangles': np.array_equal(cells, meshes.cells),
        'largest vertex change (m)': f'{change:.1e}',
        'cell attributes': ', '.join(attributes),
    })
print('OMF block ids:', np.unique(reread['OMF'].attributes['Block id']).tolist())
pd.DataFrame(rows).set_index('file')

# %%
# Writing and reading back the lithology grid
# -------------------------------------------
# ``StructuredData`` writes grids to ``.le`` and NetCDF. subsurface 2026.2.3 has no
# grid ``.le`` reader, so the check parses that file by hand (header length, JSON
# header, values). The first table row names the reader that ran.

# %%
blob = volume.to_binary()
(OUT / 'lithology.le').write_bytes(blob)
size = int.from_bytes(blob[:4], 'little')
header = json.loads(blob[4:4 + size])
has_reader = hasattr(ss.StructuredData, 'from_binary_le')      # False in 2026.2.3
if has_reader:
    values = ss.StructuredData.from_binary_le(OUT / 'lithology.le').values
else:
    values = np.frombuffer(blob[4 + size:], dtype=header['dtype']).reshape(
        header['data_shape'], order='F')

# %%
# The table compares the values read with the lithology written.

# %%
pd.Series({
    '.le read': 'by StructuredData.from_binary_le' if has_reader else 'by hand',
    'values equal': np.array_equal(values, lith),
    'stored as': header['dtype'],
    'written from': str(lith.dtype),
}, name='lithology.le').to_frame()

# %%
# The same grid as NetCDF and as a VTK image. VTK images run x fastest, so the values
# are written in Fortran order. pyvista writes the VTK file.

# %%
volume.to_netcdf(OUT / 'lithology.nc')
image = pv.ImageData(dimensions=np.array(grid.resolution) + 1, spacing=grid.dx_dy_dz,
                     origin=grid.extent[::2])
image.cell_data['lith_id'] = lith.ravel(order='F')
image.save(OUT / 'lithology.vtk')

# %%
# Both files are read back and compared with the written grid: the values, the largest
# change in the coordinates and the first x.

# %%
CORNERS = 'grid VTK (reader convention)'
vtk_bytes = io.BytesIO((OUT / 'lithology.vtk').read_bytes())
vtk_back = VTK_stream_to_struct(vtk_bytes, 'lith_id')[0]
netcdf_back = ss.StructuredData.from_netcdf(OUT / 'lithology.nc')

# %%
# The table lists, per file, whether the values are equal, the largest coordinate
# change and the first three x coordinates.

# %%
rows = []
for key, back in (('grid NetCDF', netcdf_back), (CORNERS, vtk_back)):
    changes[key] = max(float(np.abs(back.data[a].values - volume.data[a].values).max())
                       for a in 'xyz')
    rows.append({
        'file': key.split(' (')[0], 'values equal': np.array_equal(back.values, lith),
        'largest coordinate change (m)': changes[key],
        'first x (m)': ', '.join(f'{x:g}' for x in back.data['x'].values[:3]),
    })
print('VTK coordinates plus half a cell equal the written centers:',
      all(np.allclose(vtk_back.data[a].values + d / 2, centers[a])
          for a, d in zip('xyz', grid.dx_dy_dz)))
pd.DataFrame(rows).set_index('file')

# %%
# ``.le`` stores the unit ids as float32: read them back as integers. NetCDF returns
# the grid unchanged. The VTK file stores origin and spacing exactly, but subsurface's
# reader labels each cell with its lower corner. Add half a cell (2 m) before use.

# %%
# Boreholes and large coordinates
# -------------------------------
# ``BoreholeSet.to_binary`` writes the collars and the trajectory as two ``.le``
# files. The same reader opens them. float32 keeps about 7 significant digits, and
# real projects sit at UTM coordinates of millions of meters. So we also write the
# surfaces with a UTM-sized offset.

# %%
boreholes.to_binary(str(OUT / 'holes'))
holes_back = ss.UnstructuredData.from_binary_le(str(OUT / 'holes_trajectory.le'))
changes['trajectory .le'] = float(np.abs(holes_back.vertex - xyz).max())
same_units = np.array_equal(holes_back.points_attributes['lith_ids'], nodes['lith_ids'])
pd.Series({
    'nodes': holes_back.n_points,
    'largest vertex change (m)': f"{changes['trajectory .le']:.1e}",
    'logged units equal': same_units,
    'hole names kept': 'well_id_mapper' in holes_back.data.attrs,
}, name='trajectory .le').to_frame()

# %%
# The surfaces again, shifted by the UTM-sized offset, written and read back.

# %%
offset = np.array(CHOICES['UTM-sized offset (m)'])
far = ss.UnstructuredData.from_array(vertex=meshes.vertex + offset, cells=meshes.cells)
(OUT / 'surfaces_utm.le').write_bytes(far.to_binary())
far_back = ss.UnstructuredData.from_binary_le(str(OUT / 'surfaces_utm.le'))
changes['surfaces .le, UTM'] = float(np.abs(far_back.vertex - far.vertex).max())
print(f"largest vertex change at UTM coordinates: {changes['surfaces .le, UTM']:.3f} m")

# %%
# Each vertex of the reread ``.le`` surfaces, colored by its distance from the
# original. Left: model coordinates, in micrometers. Right: the UTM-sized file,
# shifted back, in meters. The rounding steps of float32 show as bands.

# %%
panels = [
    (reread['.le'].vertex, meshes.vertex, 1e6, 'micrometers', 'model'),
    (far_back.vertex, far.vertex, 1., 'm', 'UTM-sized'),
]
# sphinx_gallery_start_ignore
BAR = dict(vertical=True, position_x=.86, position_y=.3, height=.45, width=.06,
           fmt='%.2g', n_labels=3)
# sphinx_gallery_end_ignore

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(1400, 600), border=False)  # 2 panels
for col, (back, ref, scale, unit_name, where) in enumerate(panels):
    plotter.subplot(0, col)
    mesh = to_pyvista_mesh(surfaces)
    distance = np.linalg.norm(np.asarray(back, dtype=float) - ref, axis=1)
    mesh['displacement'] = distance * scale
    largest = mesh['displacement'].max()
    plotter.add_mesh(mesh, scalars='displacement', cmap='viridis', lighting=False,
                     clim=(0, largest),
                     scalar_bar_args=dict(BAR, title=f'displacement\n({unit_name})'))
    framed(plotter, f".le file at {where} coordinates\n"
                    f"largest displacement {largest:.2g} {unit_name}")
plotter.show()

# %%
# The chart collects the largest coordinate change of every round trip on this page.
# Blue is a loss up to 1 mm, red a loss above 1 mm, and gray the VTK grid reader's
# corner convention, which is not a loss.

# %%
kind = {'loss up to 1 mm': '#1b6ca8', 'loss above 1 mm': '#d1495b',
        'reader convention, not a loss': '#8c8c8c'}
shades = [kind['reader convention, not a loss'] if key == CORNERS else
          kind['loss above 1 mm'] if value > 1e-3 else kind['loss up to 1 mm']
          for key, value in changes.items()]
shown = [max(value, 1e-9) for value in changes.values()]

# %%
fig, ax = plt.subplots(layout='constrained')
ax.barh(list(changes), shown, color=shades)
for k, (value, width) in enumerate(zip(changes.values(), shown)):
    ax.text(width * 1.5, k, 'exact' if value == 0 else f'{value:.1e} m', va='center')
ax.set(xscale='log', xlim=(1e-9, 1e2),
       xlabel='largest coordinate change after the round trip (m, 0 drawn at 1e-9)',
       title='Largest coordinate change after each round trip')
# sphinx_gallery_start_ignore
ax.legend(handles=[Patch(color=c, label=n) for n, c in kind.items()], loc='upper right')
ax.invert_yaxis()
# sphinx_gallery_end_ignore

# %%
# subsurface (through threadpoolctl) and netCDF4 set two environment variables on
# import. We put them back as they were, so later pages run unchanged.

# %%
for key, value in ENV.items():
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value

# %%
# Choices made here
# -----------------
# * Contacts are the tops of ``lower`` and ``basement``; bottoms sit one node short.
# * One plane-fit orientation per surface; one stack and no fault (no throw); cells of
#   4 m, as in the copper series. Files go to a temporary folder.

# %%
# With real data
# --------------
# * Subtract a project origin before writing ``.le`` files: at UTM coordinates,
#   float32 moved vertices by 0.25 m here.
# * Read a hole's repeated units from the log itself: tops give only the first entry.
# * subsurface 2026.2.3 drops hole names from the trajectory ``.le`` file (see the
#   ``hole names kept`` row for your release). Keep your own table of names.
# * Faults need their own contacts or mapped traces; drillhole logs rarely constrain them.

# %%
# Exercises
# ---------
# * Build the model from ``gp.structural_elements_from_borehole_set`` (bottoms) and the
#   same orientations. How much does the agreement with the truth change?
# * Fit one plane per side of the fold crest. Do two orientations per surface help?
# * Write the UTM-sized surfaces with the model origin subtracted. What is the largest
#   vertex change after reading them back?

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

DISTRIBUTIONS = {'subsurface': 'subsurface-terra'}


def package_row(package):
    """Installed metadata and imported module of one package."""
    try:
        installed = version(DISTRIBUTIONS.get(package, package))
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
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'subsurface', 'pyvista', 'omf',
            'omfvista', 'netCDF4', 'pandas', 'numpy', 'matplotlib')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 3
