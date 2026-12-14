"""
Volumes and tonnage
===================

Tonnes are volume times density, so every resource number starts from a volume.
This page measures the volume of each unit of the synthetic copper project on two
supports, tetrahedra and block-model cells, with closed shells as a closure check.
It shows where the cell volumes differ and how large that difference is in tonnes
and contained Cu above the CP's cut-off.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[volume-mesh,resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the synthetic project, the tetrahedral mesh,
                       ``BlockModel`` and tonnage), ``torch`` (the project's Cu estimate),
                       ``scipy`` (nearest-cell search), ``pyvista`` (3D views), ``matplotlib``
                       (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   Surfaces: :ref:`sphx_glr_tutorials_e_meshing_a01_surface_meshes.py`, closed in
   :ref:`sphx_glr_tutorials_e_meshing_b02_watertight_and_joint_meshes.py` and filled with
   tetrahedra in :ref:`sphx_glr_tutorials_e_meshing_c03_tetrahedral_volume_meshes.py`.
   Block model: :ref:`sphx_glr_tutorials_d_resource_estimation_b02_domains_and_block_model.py`.
   Cu estimate: :ref:`sphx_glr_tutorials_d_resource_estimation_e05_estimation.py`.
   Cut-off: :ref:`sphx_glr_tutorials_d_resource_estimation_k11_economic_extraction.py`.
"""

# %%
# One deposit, two supports and a closure check
# ---------------------------------------------
# We rebuild the copper project up to its Cu estimate. Every number below compares
# supports of the same GemPy model: no geology changes on this page.

# %%
import sys
import time

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.tonnage import cell_tonnes, tonnage_grade
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, DOMAIN_COLORS, EAST, FAULT_BLOCK_BOUNDARY_X_M, SECTION, WEST, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice, to_pyvista_grid
from gempy_plugins.volume_mesh import compute_volume_mesh, to_pyvista

project = copper_project(upto='estimate')
geo_model, bm = project.geo_model, project.block_model
SUPERSAMPLES = (1, 2, 3, 4)       # sub-points per cell edge, compared below
MESH_CELLS = (5_000, 20_000)      # background cubes of the tetrahedral meshes
SNAPS = (.05, .15)                # small snap for the reference, and the mesher's default
SNAP = SNAPS[0]
CUTOFF = CHOICES['cutoff_pct']
print(f"resolution {CHOICES['resolution']}, cutoff_pct {CUTOFF}, supersample {SUPERSAMPLES}, "
      f"mesh cubes {MESH_CELLS}, snap {SNAPS} (no MMG remeshing)")
print('dry density (t/m3):', {project.units[k - 1]: round(v, 3) for k, v in project.density_by_unit.items()})
unit_color = {e.name: e.color for e in geo_model.structural_frame.structural_elements}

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
meshes = {}
for snap in SNAPS:
    for cells in MESH_CELLS:
        start = time.perf_counter()
        meshes[cells, snap] = m = compute_volume_mesh(geo_model, cells=cells, snap=snap, remesh=False)
        print(f"{cells:>6} cubes, snap {snap}: {len(m.tetrahedra):>7} tetrahedra in "
              f"{time.perf_counter() - start:.1f} s, volumes (m3):",
              {name: round(v) for name, v in zip(m.unit_names, m.unit_volumes.values())})
mesh = meshes[MESH_CELLS[-1], SNAP]
tet_volumes = {key: dict(zip(m.unit_names, m.unit_volumes.values())) for key, m in meshes.items()}
print('(stack, interval) -> name:', dict(zip(mesh.units, mesh.unit_names)))

# %%
# With the small snap, both sizes agree within 0.1 % per unit. With the default
# snap they differ by up to 0.3 %: snap, not mesh size, drives the scatter. The 20k mesh with ``snap = 0.05`` is our converged value. It
# is not the truth, only the most refined support on this page; it is used below.

# %%
# Each tetrahedron also knows its fault block: a row of ``block_sides``, the side of
# the fault it lies on. We name the blocks by their centroids: west of x = 50 m is
# fault block 0, as in the block model. An exploded view then shows the three units;
# the ``lower`` unit carries the two domains, in the colours of the resource series.

# %%
points = mesh.nodes[mesh.tetrahedra]
centroids = points.mean(axis=1)
volume = np.abs(np.einsum('ij,ij->i', points[:, 1] - points[:, 0],
                          np.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 0]))) / 6.
fault_id = np.array([int(np.median(centroids[mesh.tet_blocks == b, 0]) > 50.) for b in range(len(mesh.block_sides))])
lower = mesh.unit_names.index('lower')
tet_domain = {label: (mesh.tet_units == lower) & (fault_id[mesh.tet_blocks] == key[1])
              for label, key in project.domains.items()}
grid, boundary = to_pyvista(mesh)
in_unit = {name: mesh.tet_units == i for i, name in enumerate(mesh.unit_names)}
plotter = pv.Plotter(window_size=(1050, 600))
for mask, color, label, shift in ((in_unit['upper'], unit_color['upper'], 'upper', 40.),
                                  (tet_domain[WEST], DOMAIN_COLORS[WEST], 'lower, west block', 0.),
                                  (tet_domain[EAST], DOMAIN_COLORS[EAST], 'lower, east block', 0.),
                                  (in_unit['basement'], unit_color['basement'], 'basement', -40.)):
    plotter.add_mesh(grid.extract_cells(np.flatnonzero(mask)).translate((0., 0., shift)), color=color,
                     label=f"{label}: {volume[mask].sum():,.0f} m3")
plotter.add_legend(bcolor='w', face='rectangle', size=(.32, .2), loc='lower left')
plotter.add_text(f'Tetrahedral units (20k cubes, snap {SNAP}), exploded 40 m apart in z', font_size=12)
plotter.add_axes(xlabel='x', ylabel='y', zlabel='z', viewport=(.85, 0., 1., .2))
plotter.camera_position = 'xz'
plotter.camera.elevation, plotter.camera.azimuth = 25., -30.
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
for unit, name in zip(mesh.units, mesh.unit_names):
    vertices, triangles = mesh.complex.shell(unit)
    v0, v1, v2 = (vertices[triangles[:, k]] for k in range(3))
    shell_volume = np.einsum('ij,ij->i', v0, np.cross(v1, v2)).sum() / 6.
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    use = np.unique(np.unique(edges, axis=0, return_counts=True)[1])
    print(f"{name:<9} shell {shell_volume:>10,.0f} m3, tetrahedra {tet_volumes[MESH_CELLS[-1], SNAP][name]:>10,.0f} m3; "
          f"each edge used by {use} triangles")

# %%
# The figure pulls the ``lower`` shell apart: top contact, base contact, box faces.
# A few triangles lie on the fault plane at x = 50 m, where a contact steps across
# the fault; they are drawn as thick red lines.
unit = mesh.units[lower]
vertices, triangles = mesh.complex.shell(unit)
names = dict(zip(mesh.units, mesh.unit_names))
face_kind = {'extent': 'model box face', 'fault': 'fault step'}
faces = [f"contact with {names[a if b == unit else b]}" if kind == 'interface' else face_kind[kind]
         for kind, (a, b) in zip(mesh.complex.patch_kinds, mesh.complex.unit_sides) if a != b and unit in (a, b)]
shell = pv.PolyData(vertices, np.column_stack((np.full(len(triangles), 3), triangles)).ravel())
plotter = pv.Plotter(window_size=(1050, 600))
for label, color, shift in (('contact with upper', unit_color['upper'], 25.),
                            ('contact with basement', unit_color['basement'], -25.), ('model box face', '#9a9a9a', 0.),
                            ('fault step', '#d62728', 0.)):
    part = shell.extract_cells(np.flatnonzero(np.array(faces) == label)).translate((0., 0., shift))
    box, step = label == 'model box face', label == 'fault step'
    plotter.add_mesh(part, color=color, show_edges=not box, edge_color=color if step else '#444444',
                     line_width=4. if step else .5, style='wireframe' if step else 'surface',
                     opacity=.6 if box else 1., label=f"{label}: {part.n_cells} triangles")
plotter.add_legend(bcolor='w', face='rectangle', size=(.26, .15), loc='lower left')
plotter.add_text("Closed shell of the 'lower' unit, pulled apart 25 m in z", font_size=12)
plotter.camera_position = 'xz'
plotter.camera.elevation, plotter.camera.azimuth = 25., -30.
plotter.show()

# %%
# Block-model volumes and supersampling
# -------------------------------------
# A block model gives each cell a share of each domain, ``volume_fraction``. With
# ``supersample=s`` that share is read from ``s**3`` points per cell, with no new
# solve. The volume of a domain is its fractions times the cell volume. Each block
# model needs its own density, set as in the resource series.
block_models = {}
for s in SUPERSAMPLES:
    start = time.perf_counter()
    block_models[s] = model = BlockModel.from_geo_model(geo_model, supersample=s)
    model.set_density({key: project.density_by_unit[key[0]] for key in model.volume_fraction}, basis='dry')
    print(f"supersample={s}: {s ** 3:>3} points per cell, {time.perf_counter() - start:.1f} s")
groups = {**{n: ((project.units.index(n) + 1, 0), (project.units.index(n) + 1, 1)) for n in mesh.unit_names},
          **project.domains}
cell_vol = {s: {g: m.domain_volume_fraction(key).sum() * m.cell_volume for g, key in groups.items()}
            for s, m in block_models.items()}
tet_vol = {**tet_volumes[MESH_CELLS[-1], SNAP], **{g: volume[m].sum() for g, m in tet_domain.items()}}
print(f"{'volume (m3)':<14}" + ''.join(f"{g.replace('lower unit, ', 'lower, '):>19}" for g in groups))
for support, row in [*((f'cells, s={s}', v) for s, v in cell_vol.items()), ('tetrahedra', tet_vol)]:
    print(f"{support:<14}" + ''.join(f"{row[g]:>19,.0f}" for g in groups))

# %%
# Against the converged value, each unit is off by up to 1.2 % at ``s = 1``, about
# 0.1 % from ``s = 2`` and 0.03 % at ``s = 4``. The grey lines are the four meshes:
# the 5k mesh at the default snap is further off than any ``s >= 2``.
# The split between the fault blocks does not converge smoothly. The fault is the
# plane x = 50 m, and the cell column from 48 to 52 m has its centres on it. With an
# odd ``s`` the middle sub-points lie on the plane and go to the west block. With an
# even ``s`` none do, so the column splits in half, as the tetrahedra do.
# ``from_geo_model`` bounds the error by the crossed cells times ``1 / s`` of their
# volume. The bound, printed under the figure, is far looser than the differences.

# %%
f4 = block_models[4].domain_volume_fraction(project.lower_group)
crossed = int(((f4 > 0) & (f4 < 1)).sum())
reference = tet_volumes[MESH_CELLS[-1], SNAP]['lower']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
s_axis = np.array(SUPERSAMPLES)
for (cells, snap), row in tet_volumes.items():
    ax1.axhline(100 * (row['lower'] / reference - 1), color='0.25' if snap == SNAP else '0.65',
                ls='-' if cells == MESH_CELLS[-1] else '--', lw=1.5,
                label=f"tetrahedra, {cells // 1000}k cubes, snap {snap}")
ax1.plot(s_axis, [100 * (cell_vol[s]['lower'] / reference - 1) for s in s_axis],
         'o-', color=unit_color['lower'], label='block model, lower unit')
ax1.set(xlabel='supersample s (sub-points per cell edge)', ylabel='difference to converged volume (%)',
        title='Lower unit volume: block model vs tetrahedra', xticks=s_axis, ylim=(-.4, .8))
ax1.legend(loc='upper right', fontsize=8)
for label in project.domains:
    ax2.plot(s_axis, [cell_vol[s][label] for s in s_axis], 'o-', color=DOMAIN_COLORS[label],
             label=f"block model, {label}")
    ax2.axhline(tet_vol[label], color=DOMAIN_COLORS[label], ls=':', label=f"tetrahedra, {label} (lines coincide)")
ax2.set(xlabel='supersample s (sub-points per cell edge)', ylabel='domain volume (m3)', xticks=s_axis,
        title='Split between the fault blocks: odd s favours the west')
ax2.legend(loc='upper right', fontsize=8)
bound = 100 * crossed * bm.cell_volume / s_axis / reference
print(f"{crossed} cells straddle a contact; bound for s = {SUPERSAMPLES}: {np.round(bound, 1)} % of the unit")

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
change = block_models[4].volume_fraction[west] - bm.volume_fraction[west]
array, s_ = section_slice(bm, change, SECTION)
fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
image = ax.imshow(array, origin='lower', extent=s_.extent, cmap='RdBu_r', vmin=-1., vmax=1., interpolation='nearest')
ax.axvline(50., color='k', ls=':', lw=1.2, label='GemPy fault plane (x = 50 m)')
ax.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', ls='--', lw=1.2, label='fault-block boundary of the cells (x = 52 m)')
ax.set(xlabel='x (m)', ylabel='z (m)', title=f"Change of the west-block fraction, s = 4 minus s = 1, {s_.label}")
ax.legend(loc='lower left', fontsize=9)
fig.colorbar(image, ax=ax, shrink=.8, label='volume fraction change (-)')
print(f"cells that change: {(np.abs(change) > 0).sum()} of {bm.n_cells}; "
      f"net change {change.sum() * bm.cell_volume:,.0f} m3")

# %%
w4 = block_models[4].volume_fraction[west]
cells_3d = to_pyvista_grid(bm, {'fraction': f4, 'fault_column': ((w4 > 0) & (w4 < 1) & (f4 == 1)).astype(float)})
contacts = boundary.extract_cells(np.flatnonzero(mesh.boundary_kinds == 'interface'))
cells_3d.cell_data['y'] = cells_3d.cell_centers().points[:, 1]
plotter = pv.Plotter(window_size=(900, 600))
straddling = cells_3d.threshold((1e-6, 1 - 1e-6), scalars='fraction').threshold(20., scalars='y')
plotter.add_mesh(straddling, scalars='fraction', cmap='viridis', clim=(0, 1), show_edges=True,
                 scalar_bar_args=dict(title='lower fraction (-)', vertical=True, position_x=.84,
                                      position_y=.25, height=.5))
plotter.add_mesh(contacts.clip('y', origin=(0., 20., 0.)), color='#d62728', label='contact surfaces, y < 20 m')
plotter.add_mesh(cells_3d.threshold(.5, scalars='fault_column').extract_all_edges(), color='k',
                 label='fault column, split between blocks')
plotter.add_legend(bcolor='w', face='rectangle', size=(.3, .09), loc='lower left')
size, edge = np.ptp(np.reshape(bm.extent, (3, 2)), axis=1), np.ptp(bm.extent[:2]) / bm.resolution[0]
plotter.add_text(f'{crossed} cells straddle a contact of the lower unit (fractions at s = 4)\n'
                 f"model box {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} m, cells {edge:.0f} m", font_size=12)
plotter.add_axes(xlabel='x', ylabel='y', zlabel='z', viewport=(.85, 0., 1., .2))
plotter.camera_position = 'xz'
plotter.camera.elevation, plotter.camera.azimuth = 20., -25.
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
# that follow the contacts.
cu, rho = bm.fields['cu'], project.density_by_unit[project.lower]
spacing = (np.asarray(bm.extent[1::2]) - bm.extent[::2]) / bm.resolution
ijk = np.clip(((centroids - bm.extent[::2]) // spacing).astype(int), 0, np.array(bm.resolution) - 1)
holding = np.ravel_multi_index(ijk.T, bm.resolution)       # the cell that holds each centroid
tet_cu, grid4 = np.full(len(volume), np.nan), block_models[4]
for label, key in project.domains.items():
    cells = np.flatnonzero((bm.lith == key[0]) & (bm.fault == key[1]) & np.isfinite(cu))
    tree, inside = cKDTree(bm.cell_centers[cells]), tet_domain[label]
    source = cells[tree.query(centroids[inside])[1]]
    tet_cu[inside] = cu[source]
    grid4.add_field(f"cu {label}", cu[cells[tree.query(grid4.cell_centers)[1]]], unit='%')
    print(f"{label}: {inside.sum()} tetrahedra, {(source != holding[inside]).sum()} took a cell other than "
          f"the one holding their centroid")

# %%
cells_cu = to_pyvista_grid(bm, {'cu': np.where(bm.domain_volume_fraction(project.lower_group) > 0, cu, np.nan)})
grid.cell_data['cu'] = tet_cu
plotter = pv.Plotter(shape=(1, 2), window_size=(1200, 600))
for col, (data, what) in enumerate(((cells_cu, 'Cells, s = 1'), (grid, f'Tetrahedra, 20k cubes, snap {SNAP}'))):
    plotter.subplot(0, col)
    above = data.threshold(CUTOFF, scalars='cu').clip('y', origin=(0., 22., 0.), invert=False)
    plotter.add_mesh(above, scalars='cu', cmap='plasma', clim=(CUTOFF, 1.6), show_edges=col == 0,
                     scalar_bar_args=dict(title='estimated Cu (%)', n_labels=4))
    plotter.add_text(f"{what}: Cu >= {CUTOFF} %, y > 22 m", font_size=11)
    plotter.camera_position = 'xz'
    plotter.camera.elevation, plotter.camera.azimuth = 20., -25.
    plotter.camera.zoom(1.)
plotter.link_views()
plotter.show()

# %%
# Tonnes and metal above the cut-off
# ----------------------------------
# Each domain has one dry density, the mean measured in its logged unit. Tonnes
# therefore move exactly with volume. ``cell_tonnes`` gives the tonnes of a whole domain;
# ``tonnage_grade`` sums tonnes and contained Cu of the cells above the cut-off. The
# tetrahedra get the same sums by hand: volume times density, and tonnes times Cu / 100.
rows = {}
for label, key in project.domains.items():
    tg1 = tonnage_grade(bm, cu >= CUTOFF, 'cu', domain=key)
    field = grid4.fields[f"cu {label}"]
    tg4 = tonnage_grade(grid4, field >= CUTOFF, f"cu {label}", domain=key)
    keep = tet_domain[label] & (tet_cu >= CUTOFF)
    rows[label] = {
        'cells, s=1': (cell_tonnes(bm, domain=key).sum(), tg1.tonnes, .01 * tg1.content['cu']),
        'cells, s=4': (cell_tonnes(grid4, domain=key).sum(), tg4.tonnes, .01 * tg4.content[f"cu {label}"]),
        'tetrahedra': (rho * volume[tet_domain[label]].sum(), rho * volume[keep].sum(),
                       .01 * rho * (volume[keep] * tet_cu[keep]).sum())}
rows['both blocks'] = {s: tuple(np.sum([rows[label][s] for label in project.domains], axis=0)) for s in rows[WEST]}
print(f"{'':<24}{'support':<12}{'domain (t)':>12}{'>= cut-off (t)':>16}{'Cu metal (t)':>14}{'metal vs tet.':>15}")
for label, row in rows.items():
    for support, (whole, t, metal) in row.items():
        print(f"{label:<24}{support:<12}{whole:>12,.0f}{t:>16,.0f}{metal:>14,.1f}"
              f"{100 * (metal / row['tetrahedra'][2] - 1):>14.2f}%")
print('evidence items:', [item.item_id for item in tg1.to_evidence()])

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained', sharey=True)
supports = list(rows[WEST])
x = np.arange(len(supports))
for ax, label in zip(axes, project.domains):
    metal = [rows[label][s][2] for s in supports]
    bars = ax.bar(x, metal, color=DOMAIN_COLORS[label], alpha=.9, edgecolor='k')
    ax.bar_label(bars, labels=[f"{m:,.1f} t\n({100 * (m / metal[-1] - 1):+.1f} %)" for m in metal], fontsize=9)
    ax.set(xticks=x, xticklabels=supports, xlabel='support', title=f"{label}: Cu metal at Cu >= {CUTOFF} %")
    ax.margins(y=.2)
axes[0].set_ylabel('contained Cu metal (t)')
fig.suptitle('Same estimate, three supports: the difference is geometry (% relative to tetrahedra)')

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
# * Supersampling 1 to 4 points per cell edge; ``s = 6`` (216 points per cell) is too slow here.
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
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for package in ("gempy", "gempy_engine", "gempy_plugins", "torch", "numpy", "scipy", "pyvista", "matplotlib"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
