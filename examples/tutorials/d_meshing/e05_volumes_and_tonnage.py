"""
Volumes and tonnage
===================

Tonnes are volume times density, so every resource number starts from a volume.
This page measures the volume of each unit of the synthetic copper project on two
supports, tetrahedra and block-model cells, with closed shells as a closure check.
It shows where the cell volumes differ and how large that difference is in tonnes
and contained Cu above the CP's cut-off.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 30 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install \\
        "gempy_plugins[volume-mesh,resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the synthetic project, the tetrahedral
   mesh, ``BlockModel`` and tonnage), ``torch`` (the project's Cu estimate),
   ``scipy`` (nearest-cell search), ``pyvista`` (3D views), ``matplotlib`` (figures)

.. admonition:: Before this page
   :class: tip

   Surfaces: :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`, closed in
   :ref:`sphx_glr_tutorials_d_meshing_c03_watertight_and_joint_meshes.py` and filled
   with tetrahedra in
   :ref:`sphx_glr_tutorials_d_meshing_d04_tetrahedral_volume_meshes.py`. Block model:
   :ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`.
   Cu estimate: :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py`.
   Cut-off: :ref:`sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py`.
"""

# %%
# One deposit, two supports and a closure check
# ---------------------------------------------
# We rebuild the copper project up to its Cu estimate. Every number below compares
# supports of the same GemPy model: no geology changes on this page.

# %%
import time

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree

# %%
# The plugin pieces: the synthetic project, the block model, the tonnage sums and the
# tetrahedral mesher.

# %%
from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.tonnage import cell_tonnes, tonnage_grade
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES,
    DOMAIN_COLORS,
    EAST,
    FAULT_BLOCK_BOUNDARY_X_M,
    SECTION,
    WEST,
    copper_project,
)
from gempy_plugins.resource_reporting.plotting import section_slice, to_pyvista_grid
from gempy_plugins.volume_mesh import compute_volume_mesh, to_pyvista

# %%
# The project, and the choices this page compares:

# %%
project = copper_project(upto='estimate')
geo_model, block_model = project.geo_model, project.block_model
SUPERSAMPLES = (1, 2, 3, 4)  # sub-points per cell edge, compared below
MESH_CELLS = (5_000, 20_000)  # background cubes of the tetrahedral meshes
SNAPS = (.05, .15)  # small snap for the reference, and the mesher's default
SNAP = SNAPS[0]
CUTOFF = CHOICES['cutoff_pct']
elements = geo_model.structural_frame.structural_elements
unit_color = {element.name: element.color for element in elements}
# sphinx_gallery_start_ignore
# Plumbing for the figures below; it runs but is not shown on the page.
BAR_AT_RIGHT = dict(vertical=True, position_x=.84, position_y=.25, height=.5)


def finish_scene(plotter, legend_size, view, axes=True, loc='lower left'):
    """Legend, the x-y-z marker and the camera of this page's 3D views."""
    legend = plotter.add_legend(bcolor='w', face='rectangle', size=legend_size, loc=loc)
    if loc == 'upper right':  # pyvista offsets x by the height; keep the box in view
        legend.SetPosition(.98 - legend_size[0], .98 - legend_size[1])
    if axes:
        plotter.add_axes(xlabel='x', ylabel='y', zlabel='z', viewport=(.85, 0., 1., .2))
    plotter.camera_position = 'xz'
    plotter.camera.elevation, plotter.camera.azimuth = view


def shell_part_style(label, color):
    """Edges, line width and opacity that tell the parts of a shell apart."""
    box, step = label == 'model box face', label == 'fault step'
    return dict(show_edges=not box, edge_color=color if step else '#444444',
                line_width=4. if step else .5, style='wireframe' if step else 'surface',
                opacity=.6 if box else 1.)


def mesh_line_style(cells, snap):
    """Dark for the small snap, solid for the 20k mesh."""
    return dict(color='0.25' if snap == SNAP else '0.65',
                ls='-' if cells == MESH_CELLS[-1] else '--', lw=1.5)
# sphinx_gallery_end_ignore

# %%
# The choices, in one table:

# %%
pd.Series({
    'resolution': CHOICES['resolution'],
    'cutoff_pct': CUTOFF,
    'supersample': SUPERSAMPLES,
    'mesh cubes': MESH_CELLS,
    'snap (no MMG remeshing)': SNAPS,
}, dtype=object).to_frame('value')

# %%
# Each unit has one dry density (t/m3):

# %%
density_by_unit = {
    project.units[k - 1]: v for k, v in project.density_by_unit.items()
}
pd.Series(density_by_unit, name='dry density (t/m3)').round(3).to_frame()

# %%
# Tetrahedral volumes
# -------------------
# ``compute_volume_mesh`` cuts a background grid of tetrahedra by the model's fields.
# A unit's volume is the sum of its tetrahedra. ``unit_volumes`` is keyed by
# ``(stack, interval)``; ``units`` and ``unit_names`` give the names in the same
# order. ``snap`` is the fraction of a tetrahedron edge within which a surface moves
# onto a node. It avoids slivers but shifts the surface. We mesh two sizes with a
# small snap and with the default ``snap = 0.15``.

# %%
meshes, runs = {}, {}
for snap in SNAPS:
    for cells in MESH_CELLS:
        start = time.perf_counter()
        mesh = compute_volume_mesh(geo_model, cells=cells, snap=snap, remesh=False)
        meshes[cells, snap] = mesh
        volumes = dict(zip(mesh.unit_names, mesh.unit_volumes.values()))
        runs[cells, snap] = {
            'tetrahedra': len(mesh.tetrahedra),
            'time (s)': round(time.perf_counter() - start, 1),
            **{f"{name} (m3)": round(v) for name, v in volumes.items()},
        }

# %%
# The table has one row per mesh:

# %%
tet_volumes = {
    key: dict(zip(m.unit_names, m.unit_volumes.values())) for key, m in meshes.items()
}
index = pd.MultiIndex.from_tuples(runs, names=['cubes', 'snap'])
pd.DataFrame(runs.values(), index=index)

# %%
# The ``(stack, interval)`` keys and the names they stand for, here for the mesh we
# keep:

# %%
mesh = meshes[MESH_CELLS[-1], SNAP]
unit_names = pd.Series(dict(zip(mesh.units, mesh.unit_names)), name='name')
unit_names.rename_axis(['stack', 'interval']).to_frame()

# %%
# With the small snap, both sizes agree within 0.1 % per unit. With the default
# snap they differ by up to 0.3 %: snap, not mesh size, drives the scatter. The 20k
# mesh with ``snap = 0.05`` is our converged value. It is not the truth, only the
# most refined support on this page; it is used below.

# %%
# Each tetrahedron also knows its fault block: a row of ``block_sides``, the side of
# the fault it lies on. We name the blocks by their centroids: west of x = 50 m is
# fault block 0, as in the block model. An exploded view then shows the three units;
# the ``lower`` unit carries the two domains, in the colours of the resource series.

# %%
points = mesh.nodes[mesh.tetrahedra]
centroids = points.mean(axis=1)
edge_1, edge_2, edge_3 = (points[:, k] - points[:, 0] for k in (1, 2, 3))
volume = np.abs(np.einsum('ij,ij->i', edge_1, np.cross(edge_2, edge_3))) / 6.
fault_id = np.array([
    int(np.median(centroids[mesh.tet_blocks == b, 0]) > 50.)
    for b in range(len(mesh.block_sides))
])
lower = mesh.unit_names.index('lower')
tet_domain = {label: (mesh.tet_units == lower) & (fault_id[mesh.tet_blocks] == key[1])
              for label, key in project.domains.items()}
in_unit = {name: mesh.tet_units == i for i, name in enumerate(mesh.unit_names)}
grid, boundary = to_pyvista(mesh)

# %%
# The view pulls the units 40 m apart in z; the legend gives the volume of each part.

# %%
parts = (  # cells, colour, label, shift in z
    (in_unit['upper'], unit_color['upper'], 'upper', 40.),
    (tet_domain[WEST], DOMAIN_COLORS[WEST], 'lower, west block', 0.),
    (tet_domain[EAST], DOMAIN_COLORS[EAST], 'lower, east block', 0.),
    (in_unit['basement'], unit_color['basement'], 'basement', -40.),
)
plotter = pv.Plotter()
for mask, color, label, shift in parts:
    part = grid.extract_cells(np.flatnonzero(mask)).translate((0., 0., shift))
    plotter.add_mesh(part, color=color, label=f"{label}: {volume[mask].sum():,.0f} m3")
plotter.add_text(f"Tetrahedral units (20k cubes, snap {SNAP}), exploded 40 m in z",
                 font_size=12)
# sphinx_gallery_start_ignore
finish_scene(plotter, legend_size=(.28, .17), view=(25., -30.), loc='upper right')
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Closed shells: a closure check
# ------------------------------
# Before remeshing, the mesher keeps each unit as a closed triangle shell
# (``mesh.complex.shell``). By the divergence theorem, a closed shell with outward
# triangles encloses ``sum(v0 . (v1 x v2)) / 6``. The shell shares its geometry with
# the tetrahedra, so this checks that the unit is closed; it is not an independent
# estimate. Dual-contouring surfaces stop at the model box; page 2 of this section
# closes them. A closed shell uses every edge in exactly two triangles.

# %%
shells = {}
for unit, name in zip(mesh.units, mesh.unit_names):
    vertices, triangles = mesh.complex.shell(unit)
    v0, v1, v2 = (vertices[triangles[:, k]] for k in range(3))
    shell_volume = np.einsum('ij,ij->i', v0, np.cross(v1, v2)).sum() / 6.
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                            triangles[:, [2, 0]]])
    counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1]
    shells[name] = {
        'shell (m3)': shell_volume,
        'tetrahedra (m3)': tet_volumes[MESH_CELLS[-1], SNAP][name],
        'triangles per edge': np.unique(counts).tolist(),
    }
pd.DataFrame.from_dict(shells, orient='index').round(0)

# %%
# The figure pulls the ``lower`` shell apart: top contact, base contact, box faces.
# A few triangles lie on the fault plane at x = 50 m, where a contact steps across
# the fault; they are drawn as thick red lines. First we name each triangle of the
# shell by the patch it belongs to:

# %%
unit = mesh.units[lower]
vertices, triangles = mesh.complex.shell(unit)
names = dict(zip(mesh.units, mesh.unit_names))
face_kind = {'extent': 'model box face', 'fault': 'fault step'}
faces = np.array([
    f"contact with {names[a if b == unit else b]}" if kind == 'interface'
    else face_kind[kind]
    for kind, (a, b) in zip(mesh.complex.patch_kinds, mesh.complex.unit_sides)
    if a != b and unit in (a, b)
])
vtk_faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
shell = pv.PolyData(vertices, vtk_faces)

# %%
# Then we draw each kind of patch, shifted in z:

# %%
patches = {  # colour, shift in z
    'contact with upper': (unit_color['upper'], 25.),
    'contact with basement': (unit_color['basement'], -25.),
    'model box face': ('#9a9a9a', 0.),
    'fault step': ('#d62728', 0.),
}
plotter = pv.Plotter()
for label, (color, shift) in patches.items():
    part = shell.extract_cells(np.flatnonzero(faces == label))
    part = part.translate((0., 0., shift))
    plotter.add_mesh(part, color=color, label=f"{label}: {part.n_cells} triangles",
                     **shell_part_style(label, color))
plotter.add_text("Closed shell of the 'lower' unit, pulled apart 25 m in z",
                 font_size=12)
# sphinx_gallery_start_ignore
finish_scene(plotter, legend_size=(.26, .15), view=(25., -30.), axes=False,
             loc='upper right')
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Block-model volumes and supersampling
# -------------------------------------
# A block model gives each cell a share of each domain, ``volume_fraction``. With
# ``supersample=s`` that share is read from ``s**3`` points per cell, with no new
# solve. The volume of a domain is its fractions times the cell volume. Each block
# model needs its own density, set as in the resource series.

# %%
block_models, runs = {}, {}
for s in SUPERSAMPLES:
    start = time.perf_counter()
    model = BlockModel.from_geo_model(geo_model, supersample=s)
    density = {key: project.density_by_unit[key[0]] for key in model.volume_fraction}
    model.set_density(density, basis='dry')
    block_models[s] = model
    runs[s] = {'points per cell': s ** 3,
               'time (s)': round(time.perf_counter() - start, 1)}
pd.DataFrame.from_dict(runs, orient='index').rename_axis('supersample s')

# %%
# The volume of each unit and each domain on every support:

# %%
unit_keys = {}
for name in mesh.unit_names:
    stack = project.units.index(name) + 1
    unit_keys[name] = ((stack, 0), (stack, 1))
groups = {**unit_keys, **project.domains}
cell_vol = {
    s: {
        g: m.domain_volume_fraction(key).sum() * m.cell_volume
        for g, key in groups.items()
    }
    for s, m in block_models.items()
}

# %%
# Next to them, the tetrahedra, then the table with one row per support:

# %%
tet_vol = {**tet_volumes[MESH_CELLS[-1], SNAP],
           **{g: volume[mask].sum() for g, mask in tet_domain.items()}}
table = pd.DataFrame({**{f"cells, s={s}": row for s, row in cell_vol.items()},
                      'tetrahedra': tet_vol}).T
table = table.rename(columns=lambda g: g.replace('lower unit, ', 'lower, '))
table.rename_axis(index='support', columns='volume (m3)').round(0)

# %%
# Against the converged value, each unit is off by up to 1.2 % at ``s = 1``, about
# 0.1 % from ``s = 2`` and 0.03 % at ``s = 4``. The grey lines are the four meshes:
# the 5k mesh at the default snap is further off than any ``s >= 2``.

# %%
reference = tet_volumes[MESH_CELLS[-1], SNAP]['lower']  # the converged value
s_axis = np.array(SUPERSAMPLES)
fig, ax = plt.subplots()
for (cells, snap), row in tet_volumes.items():
    difference = 100 * (row['lower'] / reference - 1)
    label = f"tetrahedra, {cells // 1000}k cubes, snap {snap}"
    ax.axhline(difference, label=label, **mesh_line_style(cells, snap))
block = [100 * (cell_vol[s]['lower'] / reference - 1) for s in s_axis]
ax.plot(s_axis, block, 'o-', color=unit_color['lower'], label='block model, lower unit')
ax.set(xlabel='supersample s (sub-points per cell edge)', xticks=s_axis,
       ylabel='difference to converged volume (%)', ylim=(-.4, .8),
       title='Lower unit volume: block model vs tetrahedra')
# sphinx_gallery_start_ignore
ax.legend(loc='upper right', fontsize=8)
# sphinx_gallery_end_ignore

# %%
# The split between the fault blocks does not converge smoothly. The fault is the
# plane x = 50 m, and the cell column from 48 to 52 m has its centres on it. With an
# odd ``s`` the middle sub-points lie on the plane and go to the west block. With an
# even ``s`` none do, so the column splits in half, as the tetrahedra do.

# %%
fig, ax = plt.subplots()
for label in project.domains:
    color = DOMAIN_COLORS[label]
    block = [cell_vol[s][label] for s in s_axis]
    ax.plot(s_axis, block, 'o-', color=color, label=f"block model, {label}")
    ax.axhline(tet_vol[label], color=color, ls=':',
               label=f"tetrahedra, {label} (lines coincide)")
ax.set(xlabel='supersample s (sub-points per cell edge)', xticks=s_axis,
       ylabel='domain volume (m3)',
       title='Split between the fault blocks: odd s favours the west')
# sphinx_gallery_start_ignore
ax.legend(loc='upper right', fontsize=8)
# sphinx_gallery_end_ignore

# %%
# ``from_geo_model`` bounds the error by the crossed cells times ``1 / s`` of their
# volume. The bound, in the table below, is far looser than the differences.

# %%
lower_s4 = block_models[4].domain_volume_fraction(project.lower_group)
crossed = int(((lower_s4 > 0) & (lower_s4 < 1)).sum())
print(f"{crossed} cells straddle a contact.")
bound = 100 * crossed * block_model.cell_volume / s_axis / reference
pd.Series(bound, index=pd.Index(SUPERSAMPLES, name='supersample s'),
          name='bound (% of the unit)').round(1).to_frame()

# %%
# Where the difference sits
# -------------------------
# The difference between ``s = 1`` and ``s = 4`` is zero in most cells. It sits in a
# one-cell skin along each contact and in the column at the fault. The section shows
# it for the west block, so both effects appear. The 3D view then shows the cells a
# contact crosses, coloured by their ``lower`` fraction at ``s = 4``. Only cells
# beyond y = 20 m are drawn; in front, the red tetrahedral contact surfaces run on.
# The fault column is outlined.

# %%
west = project.domains[WEST]
change = block_models[4].volume_fraction[west] - block_model.volume_fraction[west]
array, section = section_slice(block_model, change, SECTION)
fig, ax = plt.subplots()
image = ax.imshow(array, origin='lower', extent=section.extent, cmap='RdBu_r',
                  vmin=-1., vmax=1., interpolation='nearest')
ax.axvline(50., color='k', ls=':', lw=1.2, label='GemPy fault plane (x = 50 m)')
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1.2,
           label='fault-block boundary of the cells (x = 52 m)')
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f"Change of the west-block fraction, s = 4 minus s = 1, {section.label}")
fig.colorbar(image, ax=ax, shrink=.8, label='volume fraction change (-)')
# sphinx_gallery_start_ignore
fig.legend(loc='outside lower center', ncol=2)
fig.set_size_inches(8, 6.4)  # a square section with a colour bar and a legend
# sphinx_gallery_end_ignore
print(f"cells that change: {(np.abs(change) > 0).sum()} of {block_model.n_cells}; "
      f"net change {change.sum() * block_model.cell_volume:,.0f} m3")

# %%
# For the 3D view we pick the straddling cells beyond y = 20 m, the cells of the fault
# column and the tetrahedral contact surfaces:

# %%
west_s4 = block_models[4].volume_fraction[west]
fault_column = (west_s4 > 0) & (west_s4 < 1) & (lower_s4 == 1)
cells_3d = to_pyvista_grid(
    block_model, {'fraction': lower_s4, 'fault_column': fault_column.astype(float)}
)
cells_3d.cell_data['y'] = cells_3d.cell_centers().points[:, 1]
straddling = cells_3d.threshold((1e-6, 1 - 1e-6), scalars='fraction')
straddling = straddling.threshold(20., scalars='y')
column = cells_3d.threshold(.5, scalars='fault_column').extract_all_edges()
contacts = boundary.extract_cells(np.flatnonzero(mesh.boundary_kinds == 'interface'))
size = np.ptp(np.reshape(block_model.extent, (3, 2)), axis=1)
edge = np.ptp(block_model.extent[:2]) / block_model.resolution[0]

# %%
# The straddling cells coloured by their ``lower`` fraction, the contacts in red and
# the fault column outlined:

# %%
plotter = pv.Plotter()
plotter.add_mesh(straddling, scalars='fraction', cmap='viridis', clim=(0, 1),
                 show_edges=True,
                 scalar_bar_args=dict(title='lower fraction (-)', **BAR_AT_RIGHT))
plotter.add_mesh(contacts.clip('y', origin=(0., 20., 0.)), color='#d62728',
                 label='contact surfaces, y < 20 m')
plotter.add_mesh(column, color='k', label='fault column, split between blocks')
plotter.add_text(
    f"{crossed} cells straddle a contact of the lower unit (fractions at s = 4)\n"
    f"model box {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} m, cells {edge:.0f} m",
    font_size=12,
)
# sphinx_gallery_start_ignore
finish_scene(plotter, legend_size=(.3, .09), view=(20., -25.))
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Carrying the Cu estimate onto tetrahedra
# ----------------------------------------
# The estimate lives on cells of the ``lower`` unit. Each tetrahedron takes the Cu of
# the nearest estimated cell of its own domain. Near a contact or the fault, that is
# not always the cell that holds its centroid. The supersampled cells get the same
# treatment, one field per domain. Both supports read the same cells, so the
# differences in tonnes and metal below are mostly geometric. The 3D view compares
# the supports above the cut-off: all-or-nothing cells at ``s = 1``, and tetrahedra
# that follow the contacts. First, the cell that holds each centroid:

# %%
cu = block_model.fields['cu']
density = project.density_by_unit[project.lower]
origin = np.asarray(block_model.extent[::2])
spacing = (np.asarray(block_model.extent[1::2]) - origin) / block_model.resolution
ijk = ((centroids - origin) // spacing).astype(int)
ijk = np.clip(ijk, 0, np.array(block_model.resolution) - 1)
holding = np.ravel_multi_index(ijk.T, block_model.resolution)  # holds each centroid

# %%
# Then, per domain, the nearest estimated cell of every tetrahedron and of every
# supersampled cell. The table counts the tetrahedra that took a cell other than
# the one holding their centroid:

# %%
tet_cu, block_model_s4 = np.full(len(volume), np.nan), block_models[4]
nearest_counts = {}
for label, key in project.domains.items():
    in_domain = (block_model.lith == key[0]) & (block_model.fault == key[1])
    cells = np.flatnonzero(in_domain & np.isfinite(cu))
    tree, inside = cKDTree(block_model.cell_centers[cells]), tet_domain[label]
    source = cells[tree.query(centroids[inside])[1]]
    tet_cu[inside] = cu[source]
    nearest = cells[tree.query(block_model_s4.cell_centers)[1]]
    block_model_s4.add_field(f"cu {label}", cu[nearest], unit='%')
    nearest_counts[label] = {
        'tetrahedra': int(inside.sum()),
        'took another cell': int((source != holding[inside]).sum()),
    }
pd.DataFrame.from_dict(nearest_counts, orient='index')

# %%
# The two supports above the cut-off, side by side:

# %%
lower_cells = block_model.domain_volume_fraction(project.lower_group) > 0
cells_cu = to_pyvista_grid(block_model, {'cu': np.where(lower_cells, cu, np.nan)})
grid.cell_data['cu'] = tet_cu
supports = ((cells_cu, 'Cells, s = 1'), (grid, f"Tetrahedra, 20k cubes, snap {SNAP}"))
plotter = pv.Plotter(shape=(1, 2))
for col, (data, what) in enumerate(supports):
    plotter.subplot(0, col)
    above = data.threshold(CUTOFF, scalars='cu')
    above = above.clip('y', origin=(0., 22., 0.), invert=False)
    plotter.add_mesh(above, scalars='cu', cmap='plasma', clim=(CUTOFF, 1.6),
                     show_edges=col == 0,
                     scalar_bar_args=dict(title='estimated Cu (%)', n_labels=4))
    plotter.add_text(f"{what}: Cu >= {CUTOFF} %, y > 22 m", font_size=11)
# sphinx_gallery_start_ignore
for col in range(2):
    plotter.subplot(0, col)
    plotter.camera_position = 'xz'
    plotter.camera.elevation, plotter.camera.azimuth = 20., -25.
plotter.window_size = (1200, 600)  # two views side by side
# sphinx_gallery_end_ignore
plotter.link_views()
plotter.show()

# %%
# Tonnes and metal above the cut-off
# ----------------------------------
# Each domain has one dry density, the mean measured in its logged unit. Tonnes
# therefore move exactly with volume. ``cell_tonnes`` gives the tonnes of a whole
# domain; ``tonnage_grade`` sums tonnes and contained Cu of the cells above the
# cut-off. The tetrahedra get the same sums by hand: volume times density, and
# tonnes times Cu / 100.

# %%
def on_cells(model, field, domain):
    """Domain tonnes, tonnes above the cut-off and Cu metal (t) on a block model."""
    above = tonnage_grade(model, model.fields[field] >= CUTOFF, field, domain=domain)
    whole = cell_tonnes(model, domain=domain).sum()
    return whole, above.tonnes, .01 * above.content[field]


def on_tetrahedra(label):
    """The same three sums on the tetrahedra of one domain, by hand."""
    keep = tet_domain[label] & (tet_cu >= CUTOFF)
    whole = density * volume[tet_domain[label]].sum()
    metal = .01 * density * (volume[keep] * tet_cu[keep]).sum()
    return whole, density * volume[keep].sum(), metal


# %%
# One row per domain and support, the sum over both blocks, and the metal of each
# support relative to the tetrahedra:

# %%
rows = {}
for label, key in project.domains.items():
    rows[label, 'cells, s=1'] = on_cells(block_model, 'cu', key)
    rows[label, 'cells, s=4'] = on_cells(block_model_s4, f"cu {label}", key)
    rows[label, 'tetrahedra'] = on_tetrahedra(label)
columns = ['domain (t)', '>= cut-off (t)', 'Cu metal (t)']
index = pd.MultiIndex.from_tuples(rows, names=['domain', 'support'])
tonnage = pd.DataFrame(rows.values(), index=index, columns=columns)

# %%
# The sum over both blocks, and the metal of each support against the tetrahedra:

# %%
sums = tonnage.groupby(level='support').sum()
both = pd.concat({'both blocks': sums}, names=['domain'])
tonnage = pd.concat([tonnage, both])
tet_metal = tonnage.xs('tetrahedra', level='support')['Cu metal (t)']
metal_vs_tet = tonnage['Cu metal (t)'].div(tet_metal, level='domain')
tonnage['metal vs tet. (%)'] = 100 * (metal_vs_tet - 1)
tonnage.round({'domain (t)': 0, '>= cut-off (t)': 0, 'Cu metal (t)': 1,
               'metal vs tet. (%)': 2})

# %%
# ``TonnageGrade.to_evidence`` names the Table 1 items these sums can inform:

# %%
east = project.domains[EAST]
east_grade = tonnage_grade(block_model, cu >= CUTOFF, 'cu', domain=east)
print('evidence items:', [item.item_id for item in east_grade.to_evidence()])

# %%
# The metal of each support per domain, relative to the tetrahedra:

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, label in zip(axes, project.domains):
    metal = tonnage.loc[label, 'Cu metal (t)']
    relative = 100 * (metal / metal['tetrahedra'] - 1)
    bars = ax.bar(metal.index, metal, color=DOMAIN_COLORS[label], alpha=.9,
                  edgecolor='k')
    ax.bar_label(bars, labels=[f"{m:,.1f} t\n({r:+.1f} %)"
                               for m, r in zip(metal, relative)])
    ax.set(xlabel='support', title=f"{label}: Cu metal at Cu >= {CUTOFF} %")
axes[0].set_ylabel('contained Cu metal (t)')
fig.suptitle('Same estimate, three supports: the difference is geometry '
             '(% relative to tetrahedra)')
# sphinx_gallery_start_ignore
for ax in axes:
    ax.margins(y=.2)
fig.set_size_inches(11, 4.4)  # two panels with long titles
# sphinx_gallery_end_ignore

# %%
# At ``s = 1`` the west block gains the fault column and the east block loses it.
# That is about +5 % and -4 % of metal. The column takes the richer west estimate,
# so the gain outweighs the loss. Over both blocks the tonnes above the cut-off move
# by about 1 %, the metal by about 3 %. At ``s = 4`` each block agrees with the
# tetrahedra within about 1.3 % of metal. Both blocks together agree within 0.4 % in
# tonnes and 0.03 % in metal.

# %%
# Tonnage evidence the CP can cite
# --------------------------------
# These are tonnes and metal from three supports of one geological model and one
# estimate. Their spread is one input the CP may cite under ``T1-4.2(ii)``
# (estimation choices, including domains), with the density basis under
# ``T1-3.7(iv)``. ``T1-3.7(i)`` (how density was measured) is covered on the
# block-model page of the resource series. Those are the IDs
# ``TonnageGrade.to_evidence`` printed above. The comparison is evidence, not a
# ruling: whether the spread matters is the CP's call.

# %%
# Choices made here
# -----------------
# * Supersampling 1 to 4 points per cell edge; ``s = 6`` (216 points per cell) is too
#   slow here.
# * Tetrahedral meshes of 5,000 and 20,000 background cubes, without MMG remeshing
#   (``mmgpy`` is an optional dependency; page 3 of this section remeshes).
# * ``snap = 0.05`` for the converged value and the figures, and the default 0.15 for
#   comparison. ``snap = 0`` can fail the mesher's closure audit on fine meshes, so
#   keep it at a few hundredths.
# * Tetrahedra take the Cu of the nearest estimated cell of their domain.
# * Cut-off ``cutoff_pct`` from ``CHOICES``, CP-defined for this synthetic example.

# %%
# With real data
# --------------
# * Faults have throw, so the fault column carries different units on each side.
#   Only the tetrahedra follow the fault plane, to the snap tolerance.
# * Thin or steep units have more crossed cells per m3, so supersampling matters more.
# * The block model has regular-grid support: cell fractions say how much, not where
#   inside the cell. A selective mining unit may need a different cell size.
# * Density varies inside a unit; tonnes then follow its estimate, not one value.

# %%
# Exercises
# ---------
# * Build ``BlockModel.from_geo_model(geo_model, supersample=5)``. Does the west
#   block move towards ``s = 3`` or ``s = 4``, and why?
# * Interpolate Cu linearly at the tetrahedron centroids instead of taking the nearest
#   cell. How much does the metal above the cut-off change?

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
packages = ["gempy", "gempy_engine", "gempy_plugins", "torch", "numpy", "scipy",
            "pyvista", "matplotlib"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 6
