"""
Watertight and joint meshes
===========================

A horizon mesh is useful for volumes only if it meets the fault and the model boundary
without gaps. This page compares GemPy's five overlap modes on a faulted layered model.
It counts the open edges of every surface and reads the extraction reports. It then
closes the meshes into shells and measures the volume of a unit: the number that becomes
tonnes in a resource estimate.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the synthetic copper model, its density and
                       the ``BlockModel`` volumes), ``pyvista`` (3D views, open-edge
                       counts and shell volumes), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py` explains dual contouring,
   octree levels and triangulation. The model comes from the resource series
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`).
   :doc:`/meshing_and_field_queries` is the reference for every option used here.
"""

# %%
# A faulted layered model
# -----------------------
# The resource series uses a copper model with a vertical fault at x = 50 m and no throw.
# This page drops its east block by 12 m, so the horizons step at the fault. It also
# moves the 4 horizon points at x = 50 m, on the fold crest, to x = 45 m, off the fault.

# %%
import copy
import sys
from collections import Counter

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from gempy_engine.core.exceptions import MeshExtractionError

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.resource_reporting.examples.tutorial_project import DOMAIN_COLORS, EAST, WEST, copper_project

THROW_M = 12.0          # CP-defined for this synthetic example: drop of the east block
FAULT_X_M = 50.5        # fault plane moved off x = 50 m (see the joint section)
OCTREE_LEVELS = 4       # 16 octree cells per axis for the meshes
TOL_M = 1e-6            # two vertices closer than this are the same vertex
MODES = ('none', 'pretty', 'watertight', 'joint', 'joint_contacts')
config = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False)

project = copper_project(upto='block_model')
series = copy.deepcopy(project.geo_model)                         # the series model, meshing switched on
evaluation = series.interpolation_options.evaluation_options
evaluation.compute_scalar_gradient = False
evaluation.mesh_extraction = True
evaluation.number_octree_levels = evaluation.number_octree_levels_surface = OCTREE_LEVELS
evaluation.octree_refinement_mode = gp.data.OctreeRefinementMode.BALANCED   # fills support_report; joint needs it
evaluation.triangulation_method = gp.data.TriangulationMethod.QUADS

model = copy.deepcopy(series)                                     # this page's variant: throw, fault at 50.5 m
points = model.structural_frame.surface_points_copy.df
fault_id = model.structural_frame.element_name_id_map['fault']
horizon = (points.id != fault_id).to_numpy()
east, on_fault = np.where(horizon & (points.X > 50))[0], np.where(horizon & (points.X == 50))[0]
gp.modify_surface_points(model, slice=east, Z=points.Z.to_numpy()[east] - THROW_M)
gp.modify_surface_points(model, slice=on_fault, X=45.)           # keep contacts off the fault plane
gp.modify_surface_points(model, slice=np.where(~horizon)[0], X=FAULT_X_M)
fault_orientations = np.where(model.structural_frame.orientations_copy.df.id == fault_id)[0]
gp.modify_orientations(model, slice=fault_orientations, X=FAULT_X_M)
colors = {e.name: e.color for e in model.structural_frame.structural_elements}
extent = np.asarray(model.grid.regular_grid.extent)
cell = (extent[1::2] - extent[::2]) / 2 ** OCTREE_LEVELS
print(f"throw {THROW_M:g} m, fault plane x = {FAULT_X_M:g} m, {len(on_fault)} of {horizon.sum()} horizon points "
      f"moved to x = 45 m, octree levels {OCTREE_LEVELS} (cells of {cell} m), refinement BALANCED, triangulation QUADS")

# %%
# GemPy names a unit after the surface at its base. The ``lower`` unit, which holds the
# copper in the series, lies between the ``lower`` surface below and the ``upper``
# surface above.
#
# One run per overlap mode
# ------------------------
# ``mesh_extraction_overlap`` chooses how surfaces that meet are meshed. ``none`` meshes
# each surface alone. ``pretty`` and ``watertight`` give the horizon vertices next to
# the fault the fault's own vertices. ``joint`` and ``joint_contacts`` extract all
# surfaces together, so surfaces that meet share vertices. All other options are equal.


# %%
def run(base, mode, snap=True):
    """Deep copy of ``base`` meshed with one overlap mode; returns the model and one PolyData per surface."""
    m = copy.deepcopy(base)
    m.interpolation_options.evaluation_options.mesh_extraction_overlap = mode
    m.interpolation_options.evaluation_options.mesh_extraction_snap_to_extent = snap
    gp.compute_model(m, config)
    elements = [e for e in m.structural_frame.structural_elements if e.mesh is not None]
    return m, {e.name: pv.PolyData(np.asarray(e.mesh.vertices, float), np.insert(e.mesh.edges, 0, 3, axis=1).ravel())
               .clean(tolerance=TOL_M, absolute=True) for e in elements}


runs = {mode: run(model, mode) for mode in MODES}
print({mode: meshes['fault'].n_cells for mode, (_, meshes) in runs.items()}, 'triangles in the fault mesh')

# %%
# ``joint`` meshes the fault once per fault block, so its fault has twice the triangles.
# The x = 50 m fault of the series model lies exactly on octree cell corners. ``joint``
# refuses that geometry with an error instead of switching mode silently:

# %%
try:
    run(series, 'joint')
except MeshExtractionError as error:
    print(f"MeshExtractionError, code {error.code!r}: {error}")

# %%
# Where the horizons meet the fault
# ---------------------------------
# A close-up of both horizons at the fault, seen from the south-east. The octree cells
# are 6.25 m in x and z and 2.5 m in y.
# ``extract_feature_edges(boundary_edges=True)`` returns the open edges: those used by
# one triangle only. They are coloured by where they lie: on the model boundary
# (expected), on the fault (expected) or anywhere else (a hole or a gap).


# %%
def open_edges(mesh, fault_mesh):
    """Open edges of ``mesh``, each labelled 'boundary', 'fault' or 'elsewhere' in cell_data['kind']."""
    edges = mesh.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                       non_manifold_edges=False)
    centres = edges.cell_centers().points
    on_box = ((np.abs(centres - extent[::2]) < TOL_M) | (np.abs(centres - extent[1::2]) < TOL_M)).any(axis=1)
    _, nearest = fault_mesh.find_closest_cell(centres, return_closest_point=True)
    on_fault = np.linalg.norm(centres - nearest, axis=1) < 1e-3
    edges.cell_data['kind'] = np.where(on_box, 'boundary', np.where(on_fault, 'fault', 'elsewhere'))
    return edges


EDGE_COLORS = {'boundary': '#1f77b4', 'fault': '#2ca02c', 'elsewhere': '#d62728'}


def close_up(modes):
    plotter = pv.Plotter(shape=(1, len(modes)), window_size=(480 * len(modes), 560), border=False)
    for k, mode in enumerate(modes):
        plotter.subplot(0, k)
        meshes = runs[mode][1]
        plotter.add_mesh(meshes['fault'], color=colors['fault'], opacity=.25)
        for name in ('upper', 'lower'):
            plotter.add_mesh(meshes[name], color=colors[name], show_edges=True, edge_color='#555555', line_width=.5)
            edges = open_edges(meshes[name], meshes['fault'])
            for kind, color in EDGE_COLORS.items():
                if (edges.cell_data['kind'] == kind).any():
                    plotter.add_mesh(edges.extract_cells(edges.cell_data['kind'] == kind), color=color, line_width=5)
        title = plotter.add_text(f"{mode}\ncells {cell[0]:g} m in x and z", font_size=11, position='upper_left')
        title.GetTextProperty().SetBackgroundColor(1, 1, 1)
        title.GetTextProperty().SetBackgroundOpacity(.85)
        plotter.camera_position = [(105., -62., 112.), (45., 12., 47.), (0., 0., 1.)]
        plotter.camera.zoom(.72)
    plotter.subplot(0, 0)
    surfaces = [['fault (x = 50.5 m)', '#aaaaaa'], ['upper surface', colors['upper']],
                ['lower surface', colors['lower']]]
    plotter.add_legend(surfaces + [[f"open edge: {kind}", c] for kind, c in EDGE_COLORS.items()], bcolor='w',
                       face='rectangle', size=(.42, .3), loc='lower left')
    return plotter


close_up(('none', 'pretty', 'watertight')).show()

# %%
# With ``none`` each horizon runs as a ramp through the fault: the fault does not cut
# it. ``pretty`` and ``watertight`` cut the horizons and end them on the fault (green),
# but small red holes remain inside the horizons. The joint modes:

# %%
close_up(('joint', 'joint_contacts')).show()

# %%
# No red edges are left: the horizons end on the fault and at the model boundary only.
# ``joint`` draws its fault twice, once per fault block, so it looks darker. A section
# through the meshes at y = 20 m shows the ramp of ``none`` in 2D. It also shows that
# ``pretty`` and ``joint_contacts`` bend the fault where the horizons meet it.

# %%
fig, axes = plt.subplots(1, 4, figsize=(12, 4.4), layout='constrained', sharey=True)
for ax, mode in zip(axes, ('none', 'pretty', 'joint', 'joint_contacts')):
    for name, mesh in runs[mode][1].items():
        cut = mesh.slice(normal='y', origin=(0., 20., 0.))
        for i, j in cut.lines.reshape(-1, 3)[:, 1:]:
            ax.plot(cut.points[[i, j], 0], cut.points[[i, j], 2], color=colors[name], lw=2.5)
    ax.set(title=mode, xlabel='x (m)', xlim=(30, 70), ylim=(20, 85))
axes[0].set_ylabel('z (m)')
fig.legend(handles=[plt.Line2D([], [], color=colors[n], lw=2.5, label=f"{n} mesh")
                    for n in ('fault', 'upper', 'lower')], loc='outside lower center', ncol=3)
fig.suptitle('Meshes cut by the section y = 20 m, close to the fault')

# %%
# Counting open edges and shared vertices
# ---------------------------------------
# The pictures, as numbers. Non-manifold edges are used by three or more triangles.
# ``shared`` counts horizon vertices that coincide with a fault vertex. PyVista's
# ``is_manifold`` is ``True`` only for a closed surface. Every horizon ends at the model
# boundary, so it is ``False`` throughout; the edge counts tell the modes apart.

# %%
counts = {}
print(f"{'mode':<16}{'surface':<8}{'open: boundary':>15}{'fault':>7}{'elsewhere':>10}"
      f"{'non-manifold':>14}{'shared':>8}{'is_manifold':>13}")
for mode, (_, meshes) in runs.items():
    for name in ('upper', 'lower'):
        mesh = meshes[name]
        c = counts[mode, name] = Counter(open_edges(mesh, meshes['fault']).cell_data['kind'])
        c['non_manifold'] = mesh.extract_feature_edges(boundary_edges=False, feature_edges=False,
                                                       manifold_edges=False, non_manifold_edges=True).n_cells
        distance = np.linalg.norm(mesh.points[:, None] - meshes['fault'].points[None], axis=2).min(axis=1)
        print(f"{mode:<16}{name:<8}{c['boundary']:>15}{c['fault']:>7}{c['elsewhere']:>10}"
              f"{c['non_manifold']:>14}{(distance < TOL_M).sum():>8}{str(mesh.is_manifold):>13}")
print({mode: round(float(np.abs(meshes['fault'].points[:, 0] - FAULT_X_M).max()), 2) for mode, (_, meshes) in
       runs.items()}, 'largest distance of a fault vertex from the plane x = 50.5 m (m)')

# %%
fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
for j, (kind, label) in enumerate((('boundary', 'open, on model boundary'), ('fault', 'open, on fault'),
                                   ('elsewhere', 'open, elsewhere (holes, gaps)'), ('non_manifold', 'non-manifold'))):
    ax.bar(np.arange(len(MODES)) + (j - 1.5) * .2, [counts[mode, 'upper'][kind] for mode in MODES], .2,
           color=EDGE_COLORS.get(kind, '#7f7f7f'), label=label)
ax.set(xticks=range(len(MODES)), xticklabels=MODES, xlabel='mesh_extraction_overlap', ylim=(0, 100),
       ylabel='edges of the upper surface (count)', title='Open and non-manifold edges of the upper surface per mode')
ax.legend(loc='upper center', ncol=2)

# %%
# ``watertight`` gives exactly the counts of ``pretty`` here. Its extra step treats
# erosion and onlap contacts between stacks, and this model has only one non-fault
# stack. Also, in this engine version the per-model setting behaves as ``pretty``: the
# extra step runs only when the environment variable ``DUAL_CONTOURING_VERTEX_OVERLAP``
# is ``watertight`` at import. Only the joint modes leave no holes and no non-manifold
# edges. ``pretty`` and ``joint_contacts`` move fault vertices by up to 0.85 m to meet
# the horizons; ``none`` and ``joint`` keep the fault planar.
#
# What the reports say
# --------------------
# Each ``element.mesh`` carries the engine's diagnostics. The non-joint modes fill
# ``support_report``, with any refinement mode but ``FAST``. It checks that every
# sampled crossing has the cells it needs. The joint modes fill ``contact_report``
# instead. Only plain entries are printed; ``violations`` lists every edge.

# %%
upper = {mode: next(e.mesh for e in m.structural_frame.structural_elements if e.name == 'upper')
         for mode, (m, _) in runs.items()}
for mode in ('none', 'pretty'):
    print(mode, {key: value for key, value in upper[mode].support_report.items() if key != 'violations'})
for mode in ('joint', 'joint_contacts'):
    report = upper[mode].contact_report
    print(mode, {key: value for key, value in report.items() if not isinstance(value, (dict, list, tuple))})
print('joint, bank 0:', {key: upper['joint'].contact_report['banks'][0][key]
                         for key in ('contact_type', 'separator_geometry', 'interior_topology', 'finite_faults')})

# %%
# Every missing cell lies outside the model (``physical``): no refinement support is
# missing. The report checks the sampled crossings, not the triangles made from them,
# so ``pretty`` passes it with holes and non-manifold edges. ``joint`` keeps one fault
# surface per fault block (``cross_bank_id_joins`` is False). ``joint_contacts`` keeps
# one fault surface and merges horizon vertices onto it (``pretty_fault_vertex_merge``).
# Neither certifies the interior topology, and neither supports finite faults.
#
# The model boundary
# ------------------
# ``mesh_extraction_snap_to_extent`` (default ``True``) moves the border vertices of
# every surface onto the model faces. Without it the surfaces stop inside the last
# octree cell. The same mode (``joint_contacts``) with snapping on and off:

# %%
unsnapped = run(model, 'joint_contacts', snap=False)[1]
plotter = pv.Plotter(shape=(1, 2), window_size=(1000, 520), border=False)
for k, (label, meshes) in enumerate((('snap on', runs['joint_contacts'][1]), ('snap off', unsnapped))):
    plotter.subplot(0, k)
    plotter.add_mesh(pv.Box(extent).extract_all_edges(), color='k', line_width=1)
    plotter.add_mesh(pv.Box(extent), color='#9ecae1', opacity=.12)
    for name in ('upper', 'lower'):
        plotter.add_mesh(meshes[name], color=colors[name], show_edges=True, edge_color='#555555', line_width=.5)
        plotter.add_mesh(open_edges(meshes[name], meshes['fault']), color=EDGE_COLORS['boundary'], line_width=5)
    gap = np.abs(open_edges(meshes['upper'], meshes['fault']).points[:, 1] - extent[2]).min()
    plotter.add_text(f"{label}: smallest gap to the y = 0 m face {gap:.2f} m", font_size=8, position='upper_edge')
    plotter.camera_position = [(-75., -95., 120.), (15., 10., 50.), (0., 0., 1.)]
plotter.add_text('pale blue: model box\nblue lines: open edges', font_size=8, position='lower_right')
plotter.show()

# %%
# Closed shells make volumes
# --------------------------
# A volume needs a closed surface. Each horizon piece of one fault block is closed
# downwards: vertical walls from its open edges to the model floor, and a flat floor.
# The fault and the model sides are vertical here, so the walls follow them (within
# the 0.85 m bend of the ``joint_contacts`` fault). The unit volume is the shell under
# the ``upper`` piece minus the shell under the ``lower`` one.
# A dipping fault needs the tetrahedral mesh of the next page instead.


# %%
def close_below(piece, z_floor):
    """Closed shell under a horizon piece (walls and floor added), or None and the reason it cannot be closed."""
    border = piece.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                         non_manifold_edges=False)
    problems = dict(border_loops=int(border.connectivity().cell_data['RegionId'].max()) + 1,
                    non_manifold_edges=piece.extract_feature_edges(boundary_edges=False, feature_edges=False,
                                                                   manifold_edges=False).n_cells)
    if problems != dict(border_loops=1, non_manifold_edges=0):
        return None, problems
    n = border.n_points                                              # border, floor copy, floor centre
    floor = border.points * [1, 1, 0] + [0, 0, z_floor]
    faces = [face for a, b in border.lines.reshape(-1, 3)[:, 1:]
             for face in ((3, a, b, b + n), (3, a, b + n, a + n), (3, a + n, b + n, 2 * n))]
    walls = pv.PolyData(np.vstack([border.points, floor, [*floor[:, :2].mean(axis=0), z_floor]]), np.ravel(faces))
    shell = (piece.triangulate() + walls).extract_surface(algorithm='dataset_surface').clean(tolerance=TOL_M)
    return shell.compute_normals(consistent_normals=True, auto_orient_normals=True), problems


def shells(meshes, west_side):
    """Shells under the upper and the lower surface in one fault block."""
    sides = {name: (meshes[name].cell_centers().points[:, 0] < FAULT_X_M) == west_side for name in ('upper', 'lower')}
    return [close_below(meshes[name].extract_cells(side).extract_surface(algorithm='dataset_surface'), extent[4])
            for name, side in sides.items()]


for mode in ('none', 'pretty', 'watertight'):
    print(f"{mode:<12} upper surface, west block, cannot be closed: {shells(runs[mode][1], True)[0][1]}")
print(f"'volume' of the open upper surface (none): {runs['none'][1]['upper'].volume:,.0f} m3 "
      f"(n_open_edges = {runs['none'][1]['upper'].n_open_edges})")
(outer, _), (inner, _) = shells(runs['joint_contacts'][1], True)
print(f"shell under the upper surface, west block (joint_contacts): n_open_edges = {outer.n_open_edges}, "
      f"is_manifold = {outer.is_manifold}, volume = {outer.volume:,.0f} m3")

# %%
# Holes and non-manifold edges break the border of the first three modes into several
# loops (``border_loops``). Beware: ``.volume`` does not check closure, so on an open
# mesh it still returns a number. The two shells of the west block, cut at y = 20 m to
# show they are solid. The shell under the ``lower`` surface fits inside the one under
# the ``upper`` surface; their difference is the unit.

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(1000, 520), border=False)
for k, (shell, name, color) in enumerate(((outer, 'upper', DOMAIN_COLORS[WEST]), (inner, 'lower', colors['lower']))):
    plotter.subplot(0, k)
    plotter.add_mesh(shell.clip_closed_surface('y', origin=(0, 20, 0)), color=color, show_edges=True,
                     edge_color='#333333', line_width=.4)
    plotter.add_mesh(pv.Box(extent).extract_all_edges(), color='k', line_width=1)
    plotter.add_text(f"under the {name} surface, west block: {shell.volume:,.0f} m3\n"
                     f"open edges {shell.n_open_edges}, is_manifold {shell.is_manifold}", font_size=9,
                     position='upper_edge')
    plotter.camera_position = [(-100., -165., 105.), (45., 20., 48.), (0., 0., 1.)]
    plotter.camera.zoom(.85)
plotter.add_text(f"lower unit, west block = difference = {outer.volume - inner.volume:,.0f} m3\n"
                 f"(joint_contacts, shells cut at y = 20 m)", font_size=9, position='lower_right')
plotter.show()

# %%
# Mesh volumes and the block model
# --------------------------------
# The regular-grid estimate is a ``BlockModel`` as in
# :ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`. It is
# built on this page's variant, so its volumes differ from that page. Each 4 m cell goes
# to the unit at its centre. Its fault blocks meet at the cell face x = 52 m, the mesh
# blocks at the fault plane x = 50.5 m. So compare totals: the west block of the grid
# gains that 1.5 m strip from the east block. The grid is not exact either:
# :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py` finds it off by up to
# 1.2 % per unit with one point per cell. Its total for 8 points per cell is printed too.

# %%
grid = BlockModel.from_geo_model(runs['joint_contacts'][0])      # the variant, computed on the series grid
volume = {'regular grid (BlockModel)': {label: grid.volume_fraction[key].sum() * grid.cell_volume
                                        for label, key in project.domains.items()}}
for label, meshes in (*((mode, runs[mode][1]) for mode in MODES), ('joint_contacts, snap off', unsnapped)):
    pairs = {block: shells(meshes, block == WEST) for block in (WEST, EAST)}
    if all(shell is not None for pair in pairs.values() for shell, _ in pair):
        volume[label] = {block: upper_shell.volume - lower_shell.volume
                         for block, ((upper_shell, _), (lower_shell, _)) in pairs.items()}
density = project.density_by_unit[project.lower]
reference = sum(volume['regular grid (BlockModel)'].values())
print(f"{'source':<28}{'west (m3)':>11}{'east (m3)':>11}{'total (m3)':>12}{'total (t)':>11}{'vs grid':>9}")
for label, by_block in volume.items():
    total = sum(by_block.values())
    print(f"{label:<28}{by_block[WEST]:>11,.0f}{by_block[EAST]:>11,.0f}{total:>12,.0f}{total * density:>11,.0f}"
          f"{100 * (total / reference - 1):>8.1f}%")
print(f"not closable: {[m for m in MODES if m not in volume]}; lower unit dry density {density:.3f} t/m3 "
      f"(resource series, domains and block model page)")
fine = BlockModel.from_geo_model(runs['joint_contacts'][0], supersample=2)
fine_total = sum(fine.volume_fraction[key].sum() for key in project.domains.values()) * fine.cell_volume
print(f"grid total with supersample=2 (8 points per cell): {fine_total:,.0f} m3, "
      f"{100 * (fine_total / reference - 1):+.2f} % vs one point per cell")

# %%
fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
left = np.zeros(len(volume))
for block in (WEST, EAST):
    values = np.array([by_block[block] for by_block in volume.values()]) / 1e3
    ax.barh(list(volume), values, left=left, color=DOMAIN_COLORS[block], label=block)
    left += values
ax.axvline(reference / 1e3, color='k', ls='--', lw=1, label='regular grid total')
ax.set(xlabel='volume of the lower unit (thousand m3)', xlim=(0, 140),
       title='Lower unit volume: closed mesh shells against the block model')
ax.invert_yaxis()
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=3, fontsize=9)
ax.secondary_xaxis('top', functions=(lambda v: v * density, lambda t: t / density)).set_xlabel(
    f'dry tonnes at {density:.3f} t/m3 (thousand t)')

# %%
# Both joint modes agree with the grid total within 1 %: ``joint`` by 0.1 %,
# ``joint_contacts`` by 0.5 %. With 8 points per cell the grid total moves by only
# 0.01 %, so here these gaps come from the meshes, not from the grid total. Without
# snapping, the walls stand at the open borders, short of the model faces. The strip
# between is lost: about 13 % of the volume, and so of the tonnes. A mesh that cannot be
# closed gives no volume; an open one gives a wrong one.

# %%
# Choices made here
# -----------------
# * The series' copper model with a 12 m throw and the fault moved to x = 50.5 m.
# * The 4 horizon points at x = 50 m moved to x = 45 m, so no contact lies on the fault.
# * Four octree levels, ``BALANCED`` refinement and ``QUADS`` triangulation for all modes.
# * Vertices closer than 1e-6 m are merged before edges are counted.
# * Unit volumes come from shells closed downwards, valid here because the fault is vertical.

# %%
# With real data
# --------------
# * Faults dip and end inside the model. ``joint`` takes no fault or one verified
#   independent infinite planar fault; ``joint_contacts`` takes several independent
#   infinite faults. Check the reports before you trust a mesh.
# * Closing a shell is a geometric test: run it on every unit you report.
# * Mesh volumes and grid volumes answer the same question on different supports.
#   :ref:`sphx_glr_tutorials_d_meshing_d04_tetrahedral_volume_meshes.py` builds closed
#   tetrahedral units; :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py`
#   compares their volumes and tonnes with the block model of
#   :ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`.

# %%
# Exercises
# ---------
# * Set ``THROW_M = 0``. Which modes still cut the horizons at the fault?
# * Raise ``OCTREE_LEVELS`` to 5. How does the volume lost without snapping change, and why?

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

for package in ("gempy", "gempy_engine", "gempy_plugins", "pyvista", "numpy", "matplotlib"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")
