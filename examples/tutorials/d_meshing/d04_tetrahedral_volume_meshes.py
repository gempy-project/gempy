"""
Tetrahedral volume meshes
=========================

A simulation, a geomechanical study or a check of unit volumes needs closed volumes, not
surfaces. This page builds a conforming tetrahedral mesh of the copper model, step by
step. A background grid is cut by the fault, then by the horizons, then optionally
improved by MMG. Every tetrahedron knows its unit and fault block. The mesh therefore
gives domain volumes to check a block model against.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[volume-mesh,resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (``volume_mesh``, the synthetic copper project and its
                       block model), ``mmgpy`` (MMG3D remeshing, optional: ``remesh=False``
                       works without it), ``pyvista`` (3D figures and VTK export),
                       ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py` extracts the surfaces of a
   model; :ref:`sphx_glr_tutorials_d_meshing_c03_watertight_and_joint_meshes.py` closes them
   into shells at a vertical fault. This page meshes the volumes between them instead.
   :ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py` builds
   the copper domains and block model compared at the end.
"""

# %%
# The model and the choices
# -------------------------
# The copper project of the resource series has three units and a vertical fault at
# x = 50 m. The mesher evaluates the model's own fields, so it needs a computed model.

# %%
import copy
import dataclasses
import sys
import tempfile
from pathlib import Path

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from gempy_plugins.resource_reporting.examples.tutorial_project import DOMAIN_COLORS, EAST, WEST, copper_project
from gempy_plugins.volume_mesh import compute_volume_mesh, to_pyvista, volume_mesh_from_evaluator, write_volume_mesh
from gempy_plugins.volume_mesh.background_grid import background_shape, kuhn_grid
from gempy_plugins.volume_mesh.export import to_unstructured_grid
from gempy_plugins.volume_mesh.field_cut import cut_field_volumes
from gempy_plugins.volume_mesh.quality import dihedral_angles, quality_report

project = copper_project(upto='block_model')
geo_model, block_model = project.geo_model, project.block_model
extent = np.asarray(geo_model.grid.regular_grid.extent, dtype=float)
colors = {e.name: e.color for e in geo_model.structural_frame.structural_elements}   # GemPy's colours
CELLS = 12_000            # background cubes of the main mesh
SNAP = .15                # fraction of an edge within which a surface moves onto a vertex
MMG_SETTINGS = [(1e-3, 1.4), (1e-3, 2.3), (1e-2, 1.4)]   # (hausd, hgrad) pairs compared below
DEMO_CUBES = 5000         # coarser background grid for the step-by-step cut
THROW_M = 12.             # drop of the east block in the throw comparison
print('elements:', project.units, '| extent (m):', extent)
print(f"CELLS={CELLS}  DEMO_CUBES={DEMO_CUBES}  SNAP={SNAP}  THROW_M={THROW_M}  "
      f"MMG settings (hausd, hgrad)={MMG_SETTINGS}")


def frame(plotter, position, focus, zoom=1.):
    """Look from ``position`` towards ``focus``, fit the scene, then zoom."""
    plotter.camera_position = [position, focus, (0, 0, 1)]
    plotter.reset_camera()
    plotter.camera.zoom(zoom)


def label(plotter, points, texts, size=12):
    plotter.add_point_labels(np.atleast_2d(np.asarray(points, dtype=float)), texts, font_size=size, text_color='k',
                             shape_color='w', shape_opacity=.85, show_points=False, always_visible=True)


def back_half(plotter, m, title, unit_names):
    """Tetrahedra of ``m`` behind y = 22 m, coloured by unit, seen from the front."""
    half = to_pyvista(m)[0].clip('y', origin=(0, 22, 0), invert=False, crinkle=True)
    plotter.add_mesh(half, scalars='unit', cmap=[colors[n] for n in unit_names], clim=[-.5, 2.5],
                     show_edges=True, line_width=.3, show_scalar_bar=False)
    plotter.add_text(f"{title}: {len(m.tetrahedra)} tetrahedra", position='upper_edge', font_size=11)


# %%
# The Kuhn background grid
# ------------------------
# The mesher fills the box with cubes and splits each cube into six tetrahedra. All six
# share the cube diagonal from corner 000 to corner 111. Neighbouring cubes then agree
# on every face, so the grid is conforming before any cut.

# %%
toy_nodes, toy_tets = kuhn_grid([0, 2, 0, 1, 0, 1], (2, 1, 1))     # two unit cubes, side by side
print(f"{len(toy_tets)} tetrahedra in 2 cubes; dihedral angles (deg): "
      f"{np.unique(np.round(dihedral_angles(toy_nodes, toy_tets)))}")
toy = to_unstructured_grid(toy_nodes, toy_tets)
first_cube = np.flatnonzero(toy_nodes[toy_tets].mean(axis=1)[:, 0] < 1)      # its 6 tetrahedra
plotter = pv.Plotter(shape=(1, 2), window_size=(900, 450))
plotter.add_mesh(toy.extract_all_edges(), color='k', line_width=1.5)
for start in (0, 1):
    plotter.add_mesh(pv.Line((start, 0, 0), (start + 1, 1, 1)), color='crimson', line_width=6)
label(plotter, [(.5, .5, .5), (1.5, .5, .5)], ['000-111 diagonal'] * 2, size=10)
plotter.add_text('Two cubes, 12 tetrahedra (edges)', position='upper_edge', font_size=11)
frame(plotter, (3.6, -3.2, 2.4), (1, .5, .5), .95)
plotter.subplot(0, 1)
for k, i in enumerate(first_cube):
    shift = (toy_nodes[toy_tets[i]].mean(axis=0) - .5) * 2.2         # pull away from the cube centre
    plotter.add_mesh(to_unstructured_grid(toy_nodes + shift, toy_tets[[i]]), color=plt.cm.tab10(k)[:3],
                     show_edges=True)
plotter.add_text('6 tetrahedra of one cube', position='upper_edge', font_size=10)
frame(plotter, (3.4, -2.6, 2.2), (.5, .5, .5), 1.)
plotter.show()

# %%
# On the copper model the cubes are close to 4.4 m. ``background_shape`` picks the grid
# for a requested number of cubes. Before any cut, every angle lies between 44 and 90
# degrees: there are no slivers yet.

# %%
shape = background_shape(extent, DEMO_CUBES)
nodes, tets = kuhn_grid(extent, shape)
longest = np.linalg.norm(nodes[tets[:, 3]] - nodes[tets[:, 0]], axis=1).max()   # the cube diagonal
print(f"grid {shape.tolist()} cubes of {np.round((extent[1::2] - extent[::2]) / shape, 2)} m: {len(tets)} "
      f"tetrahedra; longest edge {longest:.2f} m")
print({k: round(v, 3) for k, v in quality_report(nodes, tets).items()})

# %%
# Cutting by the fault, then by the horizons
# ------------------------------------------
# ``gp.prepare_field_evaluator`` freezes the solved weights for new points. The fault is
# cut in first: new vertices go where its field crosses zero. The tetrahedra then fall
# into two fault blocks. Inside each block the horizons are cut with that block's own
# fault drift, so a throw is not smeared across the fault. The section on a fault with
# throw, further down, measures this.

# %%
evaluator = gp.prepare_field_evaluator(geo_model)


def cut_grid(isovalues, snap):
    return cut_field_volumes(nodes, tets, fault_values=evaluator.fault_values, stack_isovalues=isovalues,
                             block_fields=lambda points, stacks, sides: evaluator(points, stacks, fault_sides=sides),
                             fault_stacks=evaluator.fault_stacks, snap=snap)


fault_only = [levels if g in evaluator.fault_stacks else [] for g, levels in enumerate(evaluator.stack_isovalues)]
stages = {'fault': cut_grid(fault_only, SNAP), 'fault and horizons': cut_grid(evaluator.stack_isovalues, SNAP)}
for p in stages['fault and horizons'].stats['passes']:
    surface = 'fault' if p['surface'][0] == 'fault' else f"horizon, level {p['surface'][1]:.3f}"
    print(f"{surface:<24} inserted {p['points']:>4} vertices -> {p['tets']:>6} tetrahedra")

# %%
# The cut seen from inside: a window around the fault, behind y = 22 m. Each panel adds
# one step. The cuts insert rows of new vertices along the fault and the two horizons;
# the rest of the grid keeps its regular pattern.

# %%
cut = stages['fault and horizons']
centroids = cut.nodes[cut.tetrahedra].mean(axis=1)
_, interval = evaluator.classify_units(centroids, fault_sides=cut.block_sides[cut.blocks].T)   # 0, 1, 2 = units
views = [('background grid', to_unstructured_grid(nodes, tets, dict(c=np.zeros(len(tets)))), ['#d9d9d9'], []),
         ('after the fault cut', to_unstructured_grid(stages['fault'].nodes, stages['fault'].tetrahedra,
                                                      dict(c=stages['fault'].blocks)), ['#9ecae1', '#fdae6b'],
          [((42, 22, 80), 'west block'), ((58, 22, 80), 'east block')]),
         ('after the horizon cuts', to_unstructured_grid(cut.nodes, cut.tetrahedra, dict(c=interval)),
          [colors[n] for n in ('upper', 'lower', 'basement')],
          [((40, 22, 84), 'upper'), ((40, 22, 62), 'lower'), ((40, 22, 40), 'basement')])]
plotter = pv.Plotter(shape=(1, 3), window_size=(1200, 520))
for column, (title, grid, cmap, labels) in enumerate(views):
    plotter.subplot(0, column)
    window = grid.clip_box([36, 64, 22, 40, 36, 88], invert=False, crinkle=True)
    plotter.add_mesh(window, scalars='c', cmap=cmap, clim=[-.5, len(cmap) - .5], show_edges=True,
                     show_scalar_bar=False)
    if labels:
        label(plotter, [p for p, _ in labels], [t for _, t in labels], size=11)
    plotter.add_text(title, position='upper_edge', font_size=11)
plotter.subplot(0, 0)
frame(plotter, (50, -60, 75), (50, 22, 62), 1.25)
plotter.link_views()
plotter.show()

# %%
# Snapping removes most slivers
# -----------------------------
# A level that crosses an edge very close to a vertex cuts a sliver: a flat tetrahedron
# with a tiny dihedral angle. ``snap`` moves such a crossing onto the vertex instead. The
# surface then shifts by at most ``snap`` times the edge length; the table bounds it with
# the longest edge. The shift also changes unit volumes, so the table adds the ``lower``
# unit's volume.

# %%
def lower_volume(c):
    """Volume (m3) of the tetrahedra whose centroid lies in the ``lower`` unit."""
    _, units = evaluator.classify_units(c.nodes[c.tetrahedra].mean(axis=1), fault_sides=c.block_sides[c.blocks].T)
    return to_unstructured_grid(c.nodes, c.tetrahedra).compute_cell_sizes()['Volume'][units == 1].sum()


SNAPS = (0., .05, .15, .3)
sweep, lower_m3 = {}, {}
for snap in SNAPS:
    trial = cut_grid(evaluator.stack_isovalues, snap)
    sweep[snap], lower_m3[snap] = quality_report(trial.nodes, trial.tetrahedra), lower_volume(trial)
print(f"{'snap':>5}{'tetrahedra':>12}{'min angle < 5':>15}{'< 10':>8}{'max > 165':>11}{'min angle (deg)':>17}"
      f"{'shift bound (m)':>17}{'lower unit (m3)':>17}")
for snap, q in sweep.items():
    print(f"{snap:>5}{q['tetrahedra']:>12}{round(q['below_5'] * q['tetrahedra']):>15}"
          f"{round(q['below_10'] * q['tetrahedra']):>8}{round(q['above_165'] * q['tetrahedra']):>11}"
          f"{q['min_dihedral']:>17.4f}{snap * longest:>17.2f}{lower_m3[snap]:>17,.0f}")
slivers = dihedral_angles(cut.nodes, cut.tetrahedra).min(axis=1) < 5
print(f"snap {SNAP}: {slivers.sum()} tetrahedra below 5 deg, "
      f"{np.mean(np.abs(centroids[slivers, 0] - 50) < 3):.0%} of them within 3 m of the fault plane x = 50 m")

fig, (ax, ax_v) = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
for key, text in (('below_5', 'min dihedral < 5 deg'), ('below_10', 'min dihedral < 10 deg'),
                  ('above_165', 'max dihedral > 165 deg')):
    ax.plot(SNAPS, [sweep[s][key] * sweep[s]['tetrahedra'] for s in SNAPS], 'o-', label=text)
ax.set(xlabel='snap (fraction of an edge)', ylabel='number of tetrahedra', yscale='log',
       title=f"Poorly shaped tetrahedra ({len(tets)} before the cut)")
ax.legend()
ax_v.plot(SNAPS, [100 * (lower_m3[s] / lower_m3[0.] - 1) for s in SNAPS], 'o-', color='k')
ax_v.axhline(0, color='grey', lw=.8)
ax_v.set(xlabel='snap (fraction of an edge)', ylabel='change from snap = 0 (%)',
         title=f"Volume of the lower unit (snap = 0: {lower_m3[0.]:,.0f} m3)")

# %%
# Snapping removes most slivers, and fewer points are inserted. It is not free: the
# ``lower`` unit's volume moves by up to about 0.25 %, and not steadily with snap.
# The smallest angle does not move. The remaining slivers sit where the fault meets a
# horizon. With no throw, the two blocks cut the fault face at nearly the same height.
# That is the worst case for this mesher; a fault with throw follows below.

# %%
# The VolumeMesh object
# ---------------------
# ``compute_volume_mesh`` runs these steps in one call and returns a ``VolumeMesh`` in
# model coordinates. Its arrays index each other: every tetrahedron has a unit (a row
# of ``units``) and a fault block (a row of ``block_sides``).

# %%
mesh = compute_volume_mesh(geo_model, cells=CELLS, snap=SNAP, remesh=False)
for f in dataclasses.fields(mesh):
    value = getattr(mesh, f.name)
    shown = (f"array {value.shape} {value.dtype}" if isinstance(value, np.ndarray) else
             type(value).__name__ if f.name in ('complex', 'report') else value)
    print(f"{f.name:<20} {shown}")
print('unit ids:', dict(zip(mesh.unit_names, mesh.unit_ids.tolist())), '| report keys:', list(mesh.report))
print(f"background {mesh.report['background_shape']} cubes of "
      f"{np.round((extent[1::2] - extent[::2]) / mesh.report['background_shape'], 2)} m")

# %%
# Units and fault blocks in 3D
# ----------------------------
# ``to_pyvista`` returns the tetrahedra with ``unit``, ``unit_id`` and ``block`` cell
# arrays. Pulling the pieces apart shows the six (unit, fault block) regions. The two
# regions of the ``lower`` unit are the series' two mineralised domains.

# %%
grid, boundary = to_pyvista(mesh)
centres = grid.cell_centers().points
west_block = int(np.argmin([centres[mesh.tet_blocks == b, 0].mean() for b in range(len(mesh.block_sides))]))
plotter = pv.Plotter(window_size=(900, 650))
for u, name in enumerate(mesh.unit_names):
    for b in range(len(mesh.block_sides)):
        side = 'west' if b == west_block else 'east'
        piece = grid.extract_cells(np.flatnonzero((mesh.tet_units == u) & (mesh.tet_blocks == b)))
        color = DOMAIN_COLORS[WEST if side == 'west' else EAST] if name == 'lower' else colors[name]
        piece = piece.translate((-15 if side == 'west' else 15, 0, 30 * (1 - u)))
        plotter.add_mesh(piece, color=color)
        label(plotter, piece.center + np.array([0, -20, 0]), [f"{name}, {side} block"], size=11)
plotter.add_text('Exploded (unit, fault block) regions', position='upper_edge', font_size=12)
frame(plotter, (-110, -230, 140), (50, 20, 50), 1.)
plotter.show()

# %%
# Boundary triangles carry a ``kind``. ``interface`` separates units, ``fault`` is a
# fault face between different units and ``fault_internal`` a fault face inside one
# unit. ``extent`` is the model box. This fault has no throw, so nearly all fault faces
# are ``fault_internal``. The ``fault`` triangles are thin strips (red lines) where a
# horizon meets the fault: the small step between the two blocks' horizons.

# %%
counts = mesh.report['complex']['patch_counts']
steps = boundary.extract_cells(np.flatnonzero(boundary.cell_data['kind'] == 'fault'))
print('boundary triangles by kind:', counts)
print(f"'fault' triangles: {steps.area:.2f} m2 in total, "
      f"at z = {np.unique(np.round(steps.cell_centers().points[:, 2]))} m")
KIND_COLORS = {'interface': '#c98a00', 'fault': 'crimson', 'fault_internal': '#4c72b0', 'extent': '#808080'}
plotter = pv.Plotter(window_size=(1000, 650))
for kind, color in KIND_COLORS.items():
    faces = boundary.extract_cells(np.flatnonzero(boundary.cell_data['kind'] == kind))
    plotter.add_mesh(faces, color=color, opacity={'extent': .12, 'fault_internal': .6}.get(kind, 1.),
                     label=f"{kind} ({counts[kind]})")
plotter.add_mesh(steps.extract_all_edges(), color='crimson', line_width=5, render_lines_as_tubes=True)
plotter.add_legend(bcolor='w', size=(.24, .14), loc='upper left', face='rectangle')
box = ' x '.join(f"{v:g}" for v in extent[1::2] - extent[::2])
plotter.add_text(f"Boundary triangles by kind (count); box {box} m", position='upper_edge', font_size=12)
frame(plotter, (-70, -150, 130), (50, 20, 50), .85)
plotter.show()

# %%
# A fault with throw
# ------------------
# :ref:`sphx_glr_tutorials_d_meshing_c03_watertight_and_joint_meshes.py` drops the east
# block by 12 m and moves four horizon contacts off the fault, to x = 45 m. We do the same
# but keep the fault at x = 50 m. The mesher, cubes and snap are unchanged. The figure
# shows a window behind y = 22 m, with the east block pulled 10 m east.

# %%
thrown = copy.deepcopy(geo_model)
points = thrown.structural_frame.surface_points_copy.df
horizon = (points.id != thrown.structural_frame.element_name_id_map['fault']).to_numpy()
east, on_fault = np.where(horizon & (points.X > 50))[0], np.where(horizon & (points.X == 50))[0]
gp.modify_surface_points(thrown, slice=east, Z=points.Z.to_numpy()[east] - THROW_M)
gp.modify_surface_points(thrown, slice=on_fault, X=45.)                            # contacts off the fault
print(f"{len(east)} horizon points lowered by {THROW_M:g} m, {len(on_fault)} moved from x = 50 m to x = 45 m")
thrown_mesh = compute_volume_mesh(thrown, cells=CELLS, snap=SNAP, remesh=False)
print(f"{'model':<12}{'min (deg)':>10}{'< 5 deg':>9}{'fault triangles':>17}{'lower unit (m3)':>17}"
      f"   median z of the interfaces 3 m west / east of the fault (m)")
for text, m in (('no throw', mesh), ('12 m throw', thrown_mesh)):
    faces = to_pyvista(m)[1]
    at, surface = faces.cell_centers().points, faces.cell_data['surface']
    z = {m.surface_names[k]: [np.median(at[(faces.cell_data['kind'] == 'interface') & (surface == k)
                                          & (np.abs(at[:, 0] - x) < 3), 2]) for x in (47, 53)] for k in (1, 2)}
    print(f"{text:<12}{m.report['quality']['min_dihedral']:>10.4f}{m.report['quality']['below_5']:>9.2%}"
          f"{m.report['complex']['patch_counts']['fault']:>17}{m.unit_volumes[m.units[1]]:>17,.0f}   "
          + ',  '.join(f"{k} {w:.1f} / {e:.1f}" for k, (w, e) in z.items()))

plotter = pv.Plotter(shape=(1, 2), window_size=(1100, 560))
for column, (title, m) in enumerate((('No throw', mesh), ('12 m throw', thrown_mesh))):
    plotter.subplot(0, column)
    tets_grid, faces = to_pyvista(m)
    window = tets_grid.clip_box([30, 70, 22, 40, 20, 100], invert=False, crinkle=True)
    west = window.cell_centers().points[:, 0] < 50
    for part, dx in ((np.flatnonzero(west), 0), (np.flatnonzero(~west), 10)):   # east block pulled 10 m east
        plotter.add_mesh(window.extract_cells(part).translate((dx, 0, 0)), scalars='unit', clim=[-.5, 2.5],
                         cmap=[colors[n] for n in m.unit_names], show_edges=True, line_width=.3, show_scalar_bar=False)
    steps_m = faces.extract_cells(np.flatnonzero(faces.cell_data['kind'] == 'fault'))
    plotter.add_mesh(steps_m.clip('y', origin=(0, 22, 0), invert=False).translate((.2, 0, 0)), color='crimson')
    plotter.add_text(f"{title}: {steps_m.n_cells} 'fault' triangles (red)", position='upper_edge', font_size=11)
    label(plotter, [(36, 22, 90), (36, 22, 61), (36, 22, 30)], m.unit_names, size=11)
    frame(plotter, (150, -120, 95), (56, 31, 60), .95)
plotter.show()

# %%
# The throw is kept: each horizon sits about 12 m lower east of the fault. The 'fault'
# triangles now cover the whole step, and the share below 5 degrees drops from 0.44 % to
# 0.03 %. With no throw the two blocks' horizons meet the fault face at nearly the same
# height. Its 83 'fault' triangles are strips too thin to see in the left panel. That zero-throw case, used in the rest of this page and the resource series,
# is the worst case for slivers.

# %%
# Mesh quality before and after MMG remeshing
# -------------------------------------------
# MMG3D (``pip install mmgpy``, optional) moves, splits and collapses tetrahedra while
# keeping every interface and fault face. ``hausd`` limits how far a surface may move,
# as a fraction of the box diagonal. ``hgrad`` limits how fast sizes grow between
# neighbours. Each setting is timed. The histograms count tetrahedra by their smallest
# dihedral angle, on a log axis so the few slivers stay visible.

# %%
diagonal = np.linalg.norm(extent[1::2] - extent[::2])
results = {'cut, no remesh': (mesh, None)}
for hausd, hgrad in MMG_SETTINGS:
    results[f"hausd={hausd:g}, hgrad={hgrad:g}"] = (compute_volume_mesh(
        geo_model, cells=CELLS, snap=SNAP, remesh=True, hausd=hausd, hgrad=hgrad), hausd * diagonal)
print(f"{'mesh':<24}{'tetrahedra':>11}{'shape median':>13}{'min < 5':>8}{'max > 165':>10}{'min (deg)':>10}"
      f"{'max (deg)':>10}{'hausd (m)':>10}{'volume change':>14}{'remesh (s)':>11}")
for text, (m, hausd_m) in results.items():
    q, hausd_text = m.report['quality'], '-' if hausd_m is None else f"{hausd_m:.2f}"
    print(f"{text:<24}{q['tetrahedra']:>11}{q['shape_median']:>13.3f}{q['below_5']:>8.2%}{q['above_165']:>10.2%}"
          f"{q['min_dihedral']:>10.4f}{q['max_dihedral']:>10.2f}{hausd_text:>10}"
          f"{m.report['unit_volume_change']:>14.1e}{m.report['seconds'].get('remesh', 0.):>11.1f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
for text, (m, _) in results.items():
    low = dihedral_angles(m.nodes, m.tetrahedra).min(axis=1)
    axes[0].hist(low, bins=np.linspace(0, 75, 31), histtype='step', lw=1.8, label=f"{text} ({len(low)})")
    axes[1].hist(low, bins=np.linspace(0, 10, 21), histtype='step', lw=1.8)
for ax, title in zip(axes, ('All tetrahedra', 'The tail below 10 deg')):
    ax.set(xlabel='smallest dihedral angle of the tetrahedron (deg)', ylabel='number of tetrahedra',
           yscale='log', title=title)
fig.legend(title='mesh (tetrahedra)', loc='outside lower center', ncol=4, fontsize=9)

# %%
# The cut mesh keeps the 45 degree peak of the Kuhn grid. MMG spreads the angles, raises
# the median shape quality and cuts the slivers below 5 degrees about five-fold. It does
# not remove the worst ones, and its largest angles grow towards 180 degrees. A larger
# ``hausd`` lets surfaces move by 1.5 m: the mesh coarsens and unit volumes change more.
#
# The top row shows where the worst tetrahedra sit: mostly where the fault meets the
# horizons, because MMG must keep both surfaces there. With no throw these are the
# near-coincident steps seen above. The bottom row shows the back half of the model:
# MMG coarsens the inside of the units and refines near the surfaces.

# %%
remeshed = results[f"hausd={MMG_SETTINGS[0][0]:g}, hgrad={MMG_SETTINGS[0][1]:g}"][0]
interfaces = boundary.extract_cells(np.flatnonzero(boundary.cell_data['kind'] == 'interface'))
plotter = pv.Plotter(shape=(2, 2), window_size=(1100, 1000))
for column, (title, m) in enumerate((('cut', mesh), ('after MMG', remeshed))):
    plotter.subplot(0, column)
    low = dihedral_angles(m.nodes, m.tetrahedra).min(axis=1)
    plotter.add_mesh(interfaces, color=KIND_COLORS['interface'], opacity=.25)
    plotter.add_mesh(pv.Plane(center=(50, 20, 50), direction=(1, 0, 0), i_size=100, j_size=40),
                     color=KIND_COLORS['fault_internal'], opacity=.2)
    plotter.add_mesh(to_unstructured_grid(m.nodes, m.tetrahedra[low < 5]), color='crimson')
    plotter.add_mesh(pv.Box(extent), style='wireframe', color='k')
    plotter.add_text(f"{title}: {np.sum(low < 5)} below 5 deg (red)", position='upper_edge', font_size=11)
    label(plotter, [(5, 20, 62), (50, 0, 20)], ['horizons', 'fault plane'], size=11)
    frame(plotter, (-60, -110, 150), (50, 20, 55), .95)
    plotter.subplot(1, column)
    back_half(plotter, m, title, m.unit_names)
    label(plotter, [(8, 22, 92), (8, 22, 60), (8, 22, 25)], m.unit_names, size=11)
    frame(plotter, (50, -150, 50), (50, 22, 50), 1.2)
plotter.show()

# %%
# Meshing a window with an evaluator you already have
# ---------------------------------------------------
# ``volume_mesh_from_evaluator`` takes any prepared evaluator and any box in its
# coordinates. Here it meshes a window around the fault with no new solve: the same
# number of cubes, so they are smaller. Without the engine's unit values, ``unit_ids``
# stay -1; the names come from the full mesh.

# %%
window = np.array([30., 70., 0., 40., 30., 100.])
local = volume_mesh_from_evaluator(evaluator, window, cells=CELLS, snap=SNAP, remesh=False)
local.report['coordinates'] = 'model'       # a world-coordinate evaluator, as the docstring asks
names = dict(zip(mesh.units, mesh.unit_names))
print('unit_ids:', local.unit_ids, '| volumes (m3):', {names[u]: round(v) for u, v in local.unit_volumes.items()})
size = window[1::2] - window[::2]
print(f"cubes of {np.round(size / local.report['background_shape'], 2)} m; sum of unit volumes "
      f"{sum(local.unit_volumes.values()):,.1f} m3, window {np.prod(size):,.1f} m3")
plotter = pv.Plotter(shape=(1, 2), window_size=(1100, 520))
for column, (title, m) in enumerate((('full model', mesh), ('window', local))):
    plotter.subplot(0, column)
    back_half(plotter, m, title, [names[u] for u in m.units])
    plotter.add_mesh(pv.Box(window), style='wireframe', color='crimson', line_width=3)   # the window outline
plotter.subplot(0, 0)
frame(plotter, (50, -150, 50), (50, 22, 50), 1.2)
plotter.link_views()
plotter.show()

# %%
# What the mesh means for a resource estimate
# -------------------------------------------
# The mesh splits the units at the fault plane x = 50 m. The block model of the series
# splits them at the cell face x = 52 m, its fault-block boundary. A 2 m slab therefore
# moves from the east to the west domain. The unit totals differ by 0.4 to 1.1 %. The block
# model is not the reference here: with one sample per cell it is the least accurate
# support, as :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py` shows. The last column
# repeats the mesh with ``snap = 0``, to separate the snap from the mesh.

# %%
def domain_volumes(m):
    """Mesh volume (m3) of each (unit, west/east fault block)."""
    tets_grid = to_pyvista(m)[0]
    sizes, x = tets_grid.compute_cell_sizes()['Volume'], tets_grid.cell_centers().points[:, 0]
    west = int(np.argmin([x[m.tet_blocks == b].mean() for b in range(len(m.block_sides))]))
    return {(u, side): sizes[(m.tet_units == u) & (m.tet_blocks == b)].sum()
            for u in range(len(m.units)) for side, b in (('west', west), ('east', 1 - west))}


meshed, unsnapped = domain_volumes(mesh), domain_volumes(compute_volume_mesh(geo_model, cells=CELLS, snap=0.,
                                                                             remesh=False))
print(f"{'unit, fault block':<20}{'mesh (m3)':>11}{'block model (m3)':>18}{'block model / mesh - 1':>24}"
      f"{'mesh, snap 0 (m3)':>19}{'block model / snap 0 - 1':>26}")
for u, name in enumerate(mesh.unit_names):
    rows = [(side, meshed[u, side], unsnapped[u, side],
             block_model.volume_fraction[(int(mesh.unit_ids[u]), fault_id)].sum() * block_model.cell_volume)
            for side, fault_id in (('west', 0), ('east', 1))]
    rows.append(('both', *np.sum([r[1:] for r in rows], axis=0)))
    for side, v, v0, cells in rows:
        print(f"{name + ', ' + side:<20}{v:>11,.0f}{cells:>18,.0f}{cells / v - 1:>24.1%}{v0:>19,.0f}"
              f"{cells / v0 - 1:>26.1%}")

# %%
# On this mesh the snap adds 0.2 % to the ``lower`` unit (120,272 against 119,998 m3).
# On the coarser grid above it removed 0.25 %: the sign depends on the grid. Against the
# snap-0 mesh, the block model's ``lower`` unit is 0.6 % high, not 0.4 %.

# %%
# Export
# ------
# ``write_volume_mesh`` writes the tetrahedra as ``.vtu`` and the boundary triangles as
# ``<stem>_boundary.vtp``. ParaView and meshio-based simulators read both.

# %%
with tempfile.TemporaryDirectory() as folder:
    path = write_volume_mesh(remeshed, Path(folder) / 'copper_volume_mesh')
    for written in sorted(Path(folder).iterdir()):
        print(f"{written.name:<34}{written.stat().st_size / 1e6:>6.2f} MB")
    back = pv.read(path)
    print(f"read back: {back.n_cells} tetrahedra, cell arrays {list(back.cell_data)}")

# %%
# Choices made here
# -----------------
# * The copper project's model, meshed with 12,000 background cubes of about 3.2 m.
# * ``snap = 0.15``: surfaces move by at most 0.15 of an edge, a bound of 0.85 m on the
#   main mesh. It moves the ``lower`` unit's volume by up to about 0.25 %.
# * Page 2's 12 m throw, with the fault kept at x = 50 m, for one comparison.
# * A coarser grid of 5,000 cubes for the step-by-step cut and the snap comparison.
# * A window around the fault, meshed with the same number of smaller cubes.
# * MMG settings compared: ``hausd`` 0.001 and 0.01 of the diagonal, ``hgrad`` 1.4 and 2.3.
# * All of these are CP-defined for this synthetic example, not recommendations.

# %%
# With real data
# --------------
# * A fault with throw gives many more ``fault`` triangles and far fewer slivers. The
#   field evaluator supports independent faults only, and no micro-anisotropy.
# * A fault with little or no throw is the worst case: slivers remain where it meets the
#   horizons, even after MMG. Check the quality report against what the simulator needs.
# * Thin units need cubes smaller than their thickness; a window is one way to get them.
# * MMG is an optional dependency; without it, ``remesh=False`` gives the conforming cut mesh.

# %%
# Exercises
# ---------
# * Mesh with ``cells=5000`` and ``cells=20000``, each with ``snap=0.15`` and ``snap=0``.
#   Which moves the ``lower`` unit's volume more: the mesh size or the snap?
# * Remesh with ``hmax=0.02``. How many tetrahedra result, and how does the histogram change?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "mmgpy", "pyvista", "numpy", "matplotlib"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
