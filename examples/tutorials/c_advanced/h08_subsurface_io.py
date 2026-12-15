"""
Data exchange with subsurface
=============================

GemPy reads drillholes and writes results through ``subsurface``, a library of geoscience
data structures. This page takes logged drillholes to a GemPy model and out to files that
other tools open. It reads each file back, so you see what survives the round trip.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[property-estimation-drillholes,resource-reporting,resource-reporting-viz]"``
             and ``pip install netCDF4 omf omfvista``
   :Beyond core GemPy: ``gempy_plugins`` (copper tables, ``borehole_set_from_tables``),
                       ``subsurface-terra`` (boreholes, meshes, grids, readers and writers),
                       ``pyvista`` (3D views, VTK files), ``omf`` and ``omfvista`` (OMF files),
                       ``netCDF4`` (NetCDF), ``pandas`` (tables), ``matplotlib`` (figures)
   :Maturity: beta
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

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
import sys
import tempfile
from pathlib import Path

import matplotlib

ENV = {k: os.environ.get(k) for k in ('KMP_DUPLICATE_LIB_OK', 'HDF5_PLUGIN_PATH')}   # restored at the end
if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import omf
import pandas as pd
import pyvista as pv
import subsurface as ss
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from subsurface.api import OMF_stream_to_unstruc, VTK_stream_to_struct
from subsurface.modules.visualization import to_pyvista_grid, to_pyvista_line, to_pyvista_mesh

from gempy_plugins.property_estimation.drillholes import borehole_set_from_tables
from gempy_plugins.resource_reporting.examples.tutorial_project import copper_project

CHOICES = {'unit colors': {'upper': '#e6c06e', 'lower': '#748da6', 'basement': '#9c7a6b'},
           'model extent (m)': [0, 100, 0, 40, 0, 100], 'model cells': [25, 10, 25],
           'orientations': 'one plane fitted to the contacts of each surface',
           'section y (m)': 10., 'UTM-sized offset (m)': (500000., 6000000., 0.)}
for key, value in CHOICES.items():
    print(f"{key:<22} {value}")
COLORS = CHOICES['unit colors']
OUT = Path(tempfile.mkdtemp())      # every file of this page goes here, not into the docs
CAMERA = [(-120., -160., 95.), (50., 20., 42.), (0., 0., 1.)]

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
print(logs.head(4).round(2).to_string(index=False))

# %%
# A BoreholeSet from the tables
# -----------------------------
# ``borehole_set_from_tables`` renames the columns to subsurface's and converts dip to
# inclination (``inc = 90 - dip``). subsurface then desurveys each hole by minimum
# curvature. It adds a trajectory node at every logged depth, so contacts fall on nodes.

# %%
log = {'hole_id': logs['hole_id'], 'from': logs['from'], 'to': logs['to'], 'lith_ids': logs['lith'].astype(float)}
boreholes = borehole_set_from_tables(tables['collar'], tables['survey'], log)
trajectory = boreholes.combined_trajectory          # a subsurface LineSet
nodes, xyz = trajectory.data.points_attributes, trajectory.data.vertex
print(f"{len(boreholes.collars.ids)} holes, {trajectory.data.n_points} nodes; "
      f"node attributes {list(nodes.columns)}")

# %%
# Each hole runs in an x-z plane, so an x-z view shows every trajectory node. The color
# is the logged unit of the node. Most holes cross both contacts; the two collared
# near x = 90 m stop at the east edge (x = 100 m) while still in ``upper``.

# %%
fig, ax = plt.subplots(figsize=(7, 6.5), layout='constrained')
for well in np.unique(nodes['well_id']):
    ax.plot(*xyz[(nodes['well_id'] == well).to_numpy()][:, [0, 2]].T, color='0.75', lw=.8, zorder=1)
for lith_id, name in UNITS.items():
    on_unit = (nodes['lith_ids'] == lith_id).to_numpy()
    ax.scatter(xyz[on_unit, 0], xyz[on_unit, 2], s=8, color=COLORS[name], label=f'node in {name} (id {lith_id})')
ax.set(xlabel='x (m)', ylabel='z (m)', aspect='equal',
       title=f'Trajectory nodes of the {len(boreholes.collars.ids)} holes, seen along y')
fig.legend(loc='outside lower center', ncols=3, markerscale=2)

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
def distances(label, a, b):
    """Print the range of distances (m) between matching rows of ``a`` and ``b``."""
    d = np.linalg.norm(a - b, axis=1)
    print(f"{label:<40} {d.min():.1e} to {d.max():.1e} m")


tops, bottoms = boreholes.get_top_coords_for_each_lith(), boreholes.get_bottom_coords_for_each_lith()
wells = {i: np.unique(nodes.loc[nodes['lith_ids'] == i, 'well_id']) for i in UNITS}  # row order of tops
names = [boreholes.survey.id_to_well_id[w] for w in wells[3]]
collar_z = pd.DataFrame(tables['collar']).set_index('hole_id')['z'][names].to_numpy()
dip = pd.DataFrame(tables['survey']).groupby('hole_id')['dip'].agg(['min', 'max']).loc[names]
first_from = logs[logs['lith'] == 3].groupby('hole_id')['from'].first()[names].to_numpy()
logged_z = collar_z + first_from * np.sin(np.radians(dip['min'].to_numpy()))   # straight holes
print(f"one dip per hole in the survey: {dip['min'].equals(dip['max'])}")
distances('top of upper vs collar', tops[2], boreholes.collars.data.vertex)
distances('top of lower vs logged depth (z)', tops[3][:, 2:], logged_z[:, None])
for i in (2, 3):
    distances(f'bottom of id {i} vs top of id {i + 1}', bottoms[i][np.searchsorted(wells[i], wells[i + 1])],
              tops[i + 1])
runs = logs.groupby('hole_id')['lith'].apply(lambda s: s[s.ne(s.shift())].duplicated().any())
print(f"holes that enter a unit twice: {runs.sum()} ({', '.join(runs.index[runs])}); only the first is a top")

# %%
# The zoom on the first hole: nodes of each unit, the logged contact, and the top and
# bottom that subsurface returns around it.

# %%
on = (nodes['well_id'] == 0).to_numpy()
md, z, unit = nodes['measured_depths'].to_numpy()[on], xyz[on, 2], nodes['lith_ids'].to_numpy()[on]
fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
ax.plot(md, z, color='0.6', lw=1)
for lith_id in (2, 3):
    ax.scatter(md[unit == lith_id], z[unit == lith_id], s=30, color=COLORS[UNITS[lith_id]],
               label=f'node in {UNITS[lith_id]}', zorder=2)
ax.axvline(first_from[0], color='k', ls='--', lw=1, label=f'logged contact, {first_from[0]:.2f} m')
ax.scatter(first_from[0], tops[3][0, 2], s=160, facecolor='none', edgecolor='k', lw=2, label='top of lower')
ax.scatter(md[unit == 2][-1], bottoms[2][0, 2], marker='s', s=160, facecolor='none', edgecolor='#d1495b',
           lw=2, label='bottom of upper')
ax.set(xlim=(first_from[0] - 15, first_from[0] + 15), ylim=(tops[3][0, 2] - 16, tops[3][0, 2] + 16),
       xlabel='measured depth (m)', ylabel='z (m)', title=f'Hole {names[0]} at the upper/lower contact')
ax.legend(loc='upper right')

# %%
# Orientations from a plane fit
# -----------------------------
# GemPy needs at least one orientation per surface. Logs give none, so we fit a
# plane to the contacts of each surface and put its normal at their centroid. The
# misfit shows the surfaces are folded; the contacts carry the fold.

# %%
elements = []
for name, lith_id in (('upper', 3), ('lower', 4)):
    points = tops[lith_id]
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center)[2][2]
    normal *= np.sign(normal[2])                                  # pointing up: younger rock above
    print(f"{name:<6} dip {np.degrees(np.arccos(normal[2])):4.1f} deg; rms distance of contacts to the "
          f"plane {np.sqrt(np.mean(((points - center) @ normal) ** 2)):.2f} m")
    elements.append(gp.data.StructuralElement(
        name=name, color=COLORS[name],
        surface_points=gp.data.SurfacePointsTable.from_arrays(*points.T, names=name),
        orientations=gp.data.OrientationsTable.from_arrays(*center[:, None], *normal[:, None], names=name)))

# %%
# Computing the GemPy model
# -------------------------
# One stack, no fault: in the copper series model the fault has no throw, so the
# contacts do not see it. GemPy numbers the units 1 to 3 (upper, lower, basement).
# The deposit is synthetic, so we can compare with the model that made the logs. The
# truth confirms there is no throw. The section shows where the two models differ.

# %%
frame = gp.data.StructuralFrame(structural_groups=[gp.data.StructuralGroup(
    name='stratigraphy', elements=elements, structural_relation=gp.data.StackRelationType.ERODE)],
    color_gen=gp.data.ColorsGenerator())
model = gp.create_geomodel(project_name='from_logs', extent=CHOICES['model extent (m)'],
                           resolution=CHOICES['model cells'], structural_frame=frame)
model.update_transform(gp.data.GlobalAnisotropy.NONE)
gp.compute_model(model, engine_config=gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False))
grid, raw = model.grid.regular_grid, model.solutions.raw_arrays
lith = raw.lith_block.reshape(grid.resolution)
truth = project.geo_model.solutions.raw_arrays.lith_block.reshape(grid.resolution) - 1   # drop the fault id
print('cells per unit:', dict(zip(COLORS, np.bincount(lith.ravel())[1:].tolist())))
west, east = np.searchsorted(grid.x_coord, [50. - grid.dx, 50. + grid.dx])     # one cell from the fault
print(f"truth, columns at x = {grid.x_coord[west]:g} and {grid.x_coord[east]:g} m: same unit in every cell: "
      f"{np.array_equal(truth[west], truth[east])} (a throw would offset one side)")
j = int(np.argmin(np.abs(grid.y_coord - CHOICES['section y (m)'])))
y_j = grid.y_coord[j]
print(f"cells with the same unit as the truth: {np.mean(lith == truth):.1%}; at y = {y_j:g} m: "
      f"{np.mean(lith[:, j] == truth[:, j]):.1%}")
fig, ax = plt.subplots(figsize=(8, 7.5), layout='constrained')
ax.pcolormesh(*(np.linspace(*grid.extent[k:k + 2], grid.resolution[k // 2] + 1) for k in (0, 4)), lith[:, j].T,
              cmap=ListedColormap(list(COLORS.values())), norm=BoundaryNorm([.5, 1.5, 2.5, 3.5], 3))
ax.contour(grid.x_coord, grid.z_coord, truth[:, j].T, levels=[1.5, 2.5], colors='k', linestyles='--')
xx, zz = np.meshgrid(grid.x_coord, grid.z_coord, indexing='ij')
wrong = lith[:, j] != truth[:, j]
ax.scatter(xx[wrong], zz[wrong], marker='x', s=40, color='#d1495b', lw=2, zorder=3)
for lith_id in (3, 4):
    near = tops[lith_id][np.abs(tops[lith_id][:, 1] - y_j) < grid.dy / 2]
    ax.scatter(near[:, 0], near[:, 2], s=70, color='w', edgecolor='k', zorder=3)
ax.set(xlabel='x (m)', ylabel='z (m)', aspect='equal',
       title=f'GemPy model from logs, cells of 4 m crossing y = {y_j:g} m')
ax.legend(handles=[Patch(color=c, label=f'model: {n}') for n, c in COLORS.items()] +
          [plt.Line2D([], [], color='k', ls='--', label='truth contacts'),
           plt.Line2D([], [], marker='x', ls='', color='#d1495b', mew=2, label='cell differs from truth'),
           plt.Line2D([], [], marker='o', ls='', mfc='w', mec='k', label=f'logged contacts, |y - {y_j:g}| < 2 m')],
          loc='lower left', framealpha=.95)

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
print(f"{meshes.n_points} vertices, {meshes.n_elements} triangles; triangles per id:",
      meshes.attributes['id'].value_counts().sort_index().to_dict())

def framed(plotter, title, entries=None, pan_x=0.):
    """Title, legend, model-extent axes and the page camera, moved ``pan_x`` m along x."""
    plotter.add_text(title, font_size=11)
    if entries:
        plotter.add_legend(entries, bcolor='w', face='rectangle', size=(.3, .032 * len(entries)),
                           loc='lower left').GetEntryTextProperty().BoldOn()
    plotter.show_bounds(bounds=CHOICES['model extent (m)'], xtitle='x (m)', ytitle='y, 0 to 40 m', ztitle='z (m)',
                        n_xlabels=3, n_zlabels=3, show_ylabels=False, font_size=12, color='k', fmt='%.0f',
                        location='outer')       # no y labels: their 0 would sit on the 0 of x
    plotter.camera_position = [np.add(CAMERA[0], (pan_x, 0, 0)), np.add(CAMERA[1], (pan_x, 0, 0)), CAMERA[2]]
    plotter.camera.zoom(.85)

plotter = pv.Plotter(window_size=(900, 600))
line = to_pyvista_line(trajectory, radius=.8, active_scalar='lith_ids')
for lith_id, name in UNITS.items():                               # one threshold, so one color, per unit
    plotter.add_mesh(line.threshold((lith_id - .5, lith_id + .5), scalars='lith_ids'), color=COLORS[name],
                     smooth_shading=True, ambient=.35)
plotter.add_mesh(to_pyvista_mesh(surfaces), scalars='id', preference='cell', cmap=list(COLORS.values())[:2], opacity=.8,
                 show_scalar_bar=False, lighting=False)          # flat colors: no dark limbs
plotter.add_mesh(pv.PolyData(np.vstack([tops[3], tops[4]])), color='#d1495b', point_size=12,
                 render_points_as_spheres=True)
framed(plotter, 'GemPy surfaces from the logged contacts (TriSurf)\nupper (yellow) and lower (blue)',
       [[f'logged {n}', c] for n, c in COLORS.items()] + [['logged contact (top)', '#d1495b']], pan_x=-20.)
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
print(volume.data)
points_grid = to_pyvista_grid(ss.StructuredGrid(volume))
keep = (points_grid.points[:, 1] < 20.) & (points_grid['lith_id'] > 1)
cubes = points_grid.extract_points(keep, adjacent_cells=False).glyph(
    geom=pv.Cube(x_length=grid.dx, y_length=grid.dy, z_length=grid.dz), scale=False, orient=False)
plotter = pv.Plotter(window_size=(900, 600))
plotter.add_mesh(cubes, scalars='lith_id', cmap=list(COLORS.values()), clim=[.5, 3.5], n_colors=3,
                 lighting=False, show_scalar_bar=False)
plotter.add_mesh(to_pyvista_mesh(surfaces), color='#555555', style='wireframe', line_width=.4, opacity=.25)
framed(plotter, f'StructuredData lithology grid: {points_grid.n_points} cell-center values\n'
                '(upper unit and y > 20 m removed; GemPy surfaces as wireframe)',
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
    omf.SurfaceElement(name=e.name, geometry=omf.SurfaceGeometry(vertices=e.vertices, triangles=e.edges))
    for e in model.structural_frame.structural_elements if e.vertices is not None]
omf.OMFWriter(project_omf, str(OUT / 'surfaces.omf'))
reread = {'.le': ss.UnstructuredData.from_binary_le(str(OUT / 'surfaces.le')), 'VTK': pv.read(OUT / 'surfaces.vtp'),
          'OMF': OMF_stream_to_unstruc(io.BytesIO((OUT / 'surfaces.omf').read_bytes()))[0]}
changes = {}
for (label, mesh), suffix in zip(reread.items(), ('le', 'vtp', 'omf')):
    is_vtk = label == 'VTK'
    vertices, cells = (mesh.points, mesh.regular_faces) if is_vtk else (mesh.vertex, mesh.cells)
    changes[f'surfaces {label}'] = float(np.abs(np.asarray(vertices, dtype=float) - meshes.vertex).max())
    print(f"surfaces.{suffix:<4}{(OUT / f'surfaces.{suffix}').stat().st_size:>7} bytes; same triangles: "
          f"{np.array_equal(cells, meshes.cells)}; largest vertex change {changes[f'surfaces {label}']:.1e} m;"
          f" cell attributes {list(mesh.cell_data) if is_vtk else list(mesh.attributes.columns)}")
print('OMF block ids:', np.unique(reread['OMF'].attributes['Block id']).tolist())

# %%
# Writing and reading back the lithology grid
# -------------------------------------------
# ``StructuredData`` writes grids to ``.le`` and NetCDF. subsurface 2026.2.3 has no
# grid ``.le`` reader, so the check parses that file by hand (header length, JSON
# header, values). The first printed line names the reader that ran.

# %%
blob = volume.to_binary()
(OUT / 'lithology.le').write_bytes(blob)
header = json.loads(blob[4:4 + (size := int.from_bytes(blob[:4], 'little'))])
has_reader = hasattr(ss.StructuredData, 'from_binary_le')      # False in subsurface 2026.2.3
values = (ss.StructuredData.from_binary_le(OUT / 'lithology.le').values if has_reader else
          np.frombuffer(blob[4 + size:], dtype=header['dtype']).reshape(header['data_shape'], order='F'))
print(f".le read {'by StructuredData.from_binary_le' if has_reader else 'by hand (no grid .le reader)'}; "
      f"values equal: {np.array_equal(values, lith)}; stored as {header['dtype']}, written from {lith.dtype}")

volume.to_netcdf(OUT / 'lithology.nc')                           # pyvista writes the VTK file
image = pv.ImageData(dimensions=np.array(grid.resolution) + 1, spacing=grid.dx_dy_dz, origin=grid.extent[::2])
image.cell_data['lith_id'] = lith.ravel(order='F')                # VTK images run x fastest
image.save(OUT / 'lithology.vtk')
CORNERS = 'grid VTK (corner convention of the reader, not a loss)'
vtk_back = VTK_stream_to_struct(io.BytesIO((OUT / 'lithology.vtk').read_bytes()), 'lith_id')[0]
for key, back in (('grid NetCDF', ss.StructuredData.from_netcdf(OUT / 'lithology.nc')), (CORNERS, vtk_back)):
    changes[key] = max(float(np.abs(back.data[a].values - volume.data[a].values).max()) for a in 'xyz')
    print(f"{key.split(' (')[0]:<11} values equal: {np.array_equal(back.values, lith)}; largest coordinate "
          f"change {changes[key]:g} m; first x {back.data['x'].values[:3]} m")
print('VTK coordinates plus half a cell equal the written centers:',
      all(np.allclose(vtk_back.data[a].values + d / 2, centers[a]) for a, d in zip('xyz', grid.dx_dy_dz)))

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
print(f"trajectory: {holes_back.n_points} nodes, change {changes['trajectory .le']:.1e} m; logged units "
      f"equal: {np.array_equal(holes_back.points_attributes['lith_ids'], nodes['lith_ids'])}; "
      f"hole names kept: {'well_id_mapper' in holes_back.data.attrs}")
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
plotter = pv.Plotter(shape=(1, 2), window_size=(1400, 600), border=False)
for col, (back, ref, scale, unit) in enumerate(((reread['.le'].vertex, meshes.vertex, 1e6, 'micrometers'),
                                                (far_back.vertex, far.vertex, 1., 'm'))):
    plotter.subplot(0, col)
    mesh = to_pyvista_mesh(surfaces)
    mesh['displacement'] = np.linalg.norm(np.asarray(back, dtype=float) - ref, axis=1) * scale
    plotter.add_mesh(mesh, scalars='displacement', cmap='viridis', lighting=False,
                     clim=(0, mesh['displacement'].max()), scalar_bar_args=dict(
        title=f'displacement\n({unit})', fmt='%.2g', n_labels=3, vertical=True, position_x=.86, position_y=.3,
        height=.45, width=.06))
    framed(plotter, f".le file at {'UTM-sized' if col else 'model'} coordinates\n"
                    f"largest displacement {mesh['displacement'].max():.2g} {unit}")
plotter.show()

# %%
# The chart collects the largest coordinate change of every round trip on this page.
# Blue is a loss up to 1 mm, red a loss above 1 mm, and gray the VTK grid reader's
# corner convention, which is not a loss.

# %%
fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
kind = {'loss up to 1 mm': '#1b6ca8', 'loss above 1 mm': '#d1495b', 'reader convention, not a loss': '#8c8c8c'}
ax.barh(list(changes), [max(v, 1e-9) for v in changes.values()], color=[list(kind.values())[
    2 if k == CORNERS else int(v > 1e-3)] for k, v in changes.items()])
for k, v in enumerate(changes.values()):
    ax.text(max(v, 1e-9) * 1.5, k, 'exact' if v == 0 else f'{v:.1e} m', va='center')
ax.set(xscale='log', xlim=(1e-9, 1e2), xlabel='largest coordinate change after the round trip (m, 0 drawn at 1e-9)',
       title='Largest coordinate change after each round trip')
ax.legend(handles=[Patch(color=c, label=n) for n, c in kind.items()], loc='upper right')
ax.invert_yaxis()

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
#   printed ``hole names kept`` line for your release). Keep your own table of names.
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
from pathlib import Path

DISTRIBUTIONS = {'subsurface': 'subsurface-terra'}
for package in ("gempy", "gempy_engine", "gempy_plugins", "subsurface", "pyvista", "omf", "omfvista",
                "netCDF4", "pandas", "numpy", "matplotlib"):
    try:
        installed = version(DISTRIBUTIONS.get(package, package))
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
