"""
Watertight and joint meshes
===========================

A horizon mesh is useful for volumes only if it meets the fault and the model boundary
without gaps. This page compares GemPy's five overlap modes on a faulted layered model.
It counts the open edges of every surface and reads the extraction reports. It then
closes the meshes into shells and measures the volume of a unit: the number that becomes
tonnes in a resource estimate.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 11 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the synthetic copper model, its density
   and the ``BlockModel`` volumes), ``pyvista`` (3D views, open-edge counts and shell
   volumes), ``matplotlib`` (figures)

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
# The resource series uses a copper model with a vertical fault at x = 50 m and no
# throw. This page drops its east block by 12 m, so the horizons step at the fault. It
# also moves the 4 horizon points at x = 50 m, on the fold crest, to x = 45 m, off the
# fault.

# %%
import copy
from collections import Counter

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from gempy_engine.core.exceptions import MeshExtractionError

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    DOMAIN_COLORS, EAST, WEST, copper_project,
)

# sphinx_gallery_start_ignore
# Plumbing for the tables and 3D views below; it runs but is not shown on the page.
pd.set_option('display.max_colwidth', None)  # show the full text of every table cell

# cameras: position, focus, up
CLOSE_UP_CAMERA = [(105., -62., 112.), (45., 12., 47.), (0., 0., 1.)]
SNAP_CAMERA = [(-75., -95., 120.), (15., 10., 50.), (0., 0., 1.)]
SHELL_CAMERA = [(-100., -165., 105.), (45., 20., 48.), (0., 0., 1.)]


def label_view(plotter, text, camera, zoom=1., font_size=11):
    """Label one view on a white box and set its camera."""
    title = plotter.add_text(text, font_size=font_size, position='upper_left')
    title.GetTextProperty().SetBackgroundColor(1, 1, 1)
    title.GetTextProperty().SetBackgroundOpacity(.85)
    plotter.camera_position = camera
    plotter.camera.zoom(zoom)


def add_edge_legend(plotter):
    """Legend of the close-ups: the three surfaces and the three kinds of open edge."""
    plotter.subplot(0, 0)
    entries = [['fault (x = 50.5 m)', '#aaaaaa'], ['upper surface', colors['upper']],
               ['lower surface', colors['lower']]]
    entries += [[f"open edge: {kind}", color] for kind, color in EDGE_COLORS.items()]
    plotter.add_legend(entries, bcolor='w', face='rectangle', size=(.42, .3),
                       loc='lower left')
# sphinx_gallery_end_ignore

# %%
# The choices of this page, in one place:

# %%
THROW_M = 12.0  # CP-defined for this synthetic example: drop of the east block
FAULT_X_M = 50.5  # fault plane moved off x = 50 m (see the joint section)
OCTREE_LEVELS = 4  # 16 octree cells per axis for the meshes
TOL_M = 1e-6  # two vertices closer than this are the same vertex
MODES = ('none', 'pretty', 'watertight', 'joint', 'joint_contacts')
config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False,
)

# %%
# The series model, with meshing switched on. ``BALANCED`` refinement fills the
# ``support_report`` below, and ``joint`` needs it.

# %%
project = copper_project(upto='block_model')
series = copy.deepcopy(project.geo_model)
evaluation = series.interpolation_options.evaluation_options
evaluation.compute_scalar_gradient = False
evaluation.mesh_extraction = True
evaluation.number_octree_levels = OCTREE_LEVELS
evaluation.number_octree_levels_surface = OCTREE_LEVELS
evaluation.octree_refinement_mode = gp.data.OctreeRefinementMode.BALANCED
evaluation.triangulation_method = gp.data.TriangulationMethod.QUADS

# %%
# This page's variant: the east block drops by the throw, the crest points move off the
# fault, and the fault moves to x = 50.5 m.

# %%
model = copy.deepcopy(series)
points = model.structural_frame.surface_points_copy.df
fault_id = model.structural_frame.element_name_id_map['fault']
horizon = (points.id != fault_id).to_numpy()
east = np.where(horizon & (points.X > 50))[0]
on_fault = np.where(horizon & (points.X == 50))[0]
gp.modify_surface_points(model, slice=east, Z=points.Z.to_numpy()[east] - THROW_M)
gp.modify_surface_points(model, slice=on_fault, X=45.)  # contacts off the fault plane
gp.modify_surface_points(model, slice=np.where(~horizon)[0], X=FAULT_X_M)
orientations = model.structural_frame.orientations_copy.df
fault_orientations = np.where(orientations.id == fault_id)[0]
gp.modify_orientations(model, slice=fault_orientations, X=FAULT_X_M)

# %%
# The variant in numbers:

# %%
colors = {element.name: element.color
          for element in model.structural_frame.structural_elements}
extent = np.asarray(model.grid.regular_grid.extent)
cell = (extent[1::2] - extent[::2]) / 2 ** OCTREE_LEVELS
pd.Series({
    'throw (m)': THROW_M,
    'fault plane x (m)': FAULT_X_M,
    'horizon points moved to x = 45 m': f"{len(on_fault)} of {horizon.sum()}",
    'octree levels': OCTREE_LEVELS,
    'octree cell x, y, z (m)': ', '.join(f"{size:g}" for size in cell),
    'refinement': 'BALANCED',
    'triangulation': 'QUADS',
}, dtype=object).to_frame('value')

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
    """A copy of ``base`` meshed with one overlap mode, and one PolyData per surface."""
    meshed = copy.deepcopy(base)
    options = meshed.interpolation_options.evaluation_options
    options.mesh_extraction_overlap = mode
    options.mesh_extraction_snap_to_extent = snap
    gp.compute_model(meshed, config)
    meshes = {}
    for element in meshed.structural_frame.structural_elements:
        if element.mesh is not None:
            vertices = np.asarray(element.mesh.vertices, float)
            faces = np.insert(element.mesh.edges, 0, 3, axis=1).ravel()
            polydata = pv.PolyData(vertices, faces)
            meshes[element.name] = polydata.clean(tolerance=TOL_M, absolute=True)
    return meshed, meshes


# %%
# One run per mode; the fault mesh of each:

# %%
runs = {mode: run(model, mode) for mode in MODES}
pd.Series({mode: meshes['fault'].n_cells for mode, (_, meshes) in runs.items()},
          name='triangles in the fault mesh').to_frame()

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
    """Open edges of ``mesh``, labelled 'boundary', 'fault' or 'elsewhere' in 'kind'."""
    edges = mesh.extract_feature_edges(
        boundary_edges=True, feature_edges=False, manifold_edges=False,
        non_manifold_edges=False,
    )
    centres = edges.cell_centers().points
    on_box = ((np.abs(centres - extent[::2]) < TOL_M)
              | (np.abs(centres - extent[1::2]) < TOL_M)).any(axis=1)
    _, nearest = fault_mesh.find_closest_cell(centres, return_closest_point=True)
    on_fault = np.linalg.norm(centres - nearest, axis=1) < 1e-3
    kind = np.where(on_box, 'boundary', np.where(on_fault, 'fault', 'elsewhere'))
    edges.cell_data['kind'] = kind
    return edges


EDGE_COLORS = {'boundary': '#1f77b4', 'fault': '#2ca02c', 'elsewhere': '#d62728'}


# %%
# One view per mode: the fault, both horizons with their triangles, and the open edges
# in the colour of their kind.


# %%
def add_surfaces(plotter, meshes):
    """The fault, both horizons and their open edges, coloured by kind."""
    plotter.add_mesh(meshes['fault'], color=colors['fault'], opacity=.25)
    for name in ('upper', 'lower'):
        plotter.add_mesh(meshes[name], color=colors[name], show_edges=True,
                         edge_color='#555555', line_width=.5)
        edges = open_edges(meshes[name], meshes['fault'])
        for kind, color in EDGE_COLORS.items():
            is_kind = edges.cell_data['kind'] == kind
            if is_kind.any():
                plotter.add_mesh(edges.extract_cells(is_kind), color=color,
                                 line_width=5)


# %%
# The close-ups of several modes side by side:


# %%
def close_up(modes):
    """One close-up per mode, side by side."""
    plotter = pv.Plotter(shape=(1, len(modes)), window_size=(480 * len(modes), 560),
                         border=False)
    for k, mode in enumerate(modes):
        plotter.subplot(0, k)
        add_surfaces(plotter, runs[mode][1])
        label_view(plotter, f"{mode}\ncells {cell[0]:g} m in x and z", CLOSE_UP_CAMERA,
                   zoom=.72)
    add_edge_legend(plotter)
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
fig, axes = plt.subplots(1, 4, sharey=True)
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 4.4)  # four panels side by side need a wider figure
# sphinx_gallery_end_ignore
for ax, mode in zip(axes, ('none', 'pretty', 'joint', 'joint_contacts')):
    for name, mesh in runs[mode][1].items():
        cut = mesh.slice(normal='y', origin=(0., 20., 0.))
        for i, j in cut.lines.reshape(-1, 3)[:, 1:]:
            ax.plot(cut.points[[i, j], 0], cut.points[[i, j], 2], color=colors[name],
                    lw=2.5)
    ax.set(title=mode, xlabel='x (m)', xlim=(30, 70), ylim=(20, 85))
axes[0].set_ylabel('z (m)')
fig.suptitle('Meshes cut by the section y = 20 m, close to the fault')
# sphinx_gallery_start_ignore
fig.legend(handles=[plt.Line2D([], [], color=colors[n], lw=2.5, label=f"{n} mesh")
                    for n in ('fault', 'upper', 'lower')],
           loc='outside lower center', ncol=3)
# sphinx_gallery_end_ignore

# %%
# Counting open edges and shared vertices
# ---------------------------------------
# The pictures, as numbers. Non-manifold edges are used by three or more triangles.
# ``shared`` counts horizon vertices that coincide with a fault vertex. PyVista's
# ``is_manifold`` is ``True`` only for a closed surface. Every horizon ends at the model
# boundary, so it is ``False`` throughout; the edge counts tell the modes apart.


# %%
def edge_counts(mesh, fault_mesh):
    """Open edges by kind, non-manifold edges and vertices shared with the fault."""
    kinds = Counter(open_edges(mesh, fault_mesh).cell_data['kind'])
    non_manifold = mesh.extract_feature_edges(
        boundary_edges=False, feature_edges=False, manifold_edges=False,
        non_manifold_edges=True,
    )
    distance = np.linalg.norm(mesh.points[:, None] - fault_mesh.points[None], axis=2)
    return {
        **{f"open: {kind}": kinds[kind] for kind in EDGE_COLORS},
        'non-manifold': non_manifold.n_cells,
        'shared': int((distance.min(axis=1) < TOL_M).sum()),
        'is_manifold': mesh.is_manifold,
    }


# %%
# The counts of both horizons in every mode:

# %%
counts = pd.DataFrame.from_dict(
    {(mode, name): edge_counts(meshes[name], meshes['fault'])
     for mode, (_, meshes) in runs.items() for name in ('upper', 'lower')},
    orient='index',
).rename_axis(['mode', 'surface'])
counts

# %%
# How far each mode moves the fault vertices off the plane x = 50.5 m:

# %%
pd.Series(
    {mode: np.abs(meshes['fault'].points[:, 0] - FAULT_X_M).max()
     for mode, (_, meshes) in runs.items()},
    name='largest distance of a fault vertex from x = 50.5 m (m)',
).round(2).to_frame()

# %%
# The edge counts of the upper surface as a chart:

# %%
bar_labels = {
    'open: boundary': 'open, on model boundary',
    'open: fault': 'open, on fault',
    'open: elsewhere': 'open, elsewhere (holes, gaps)',
    'non-manifold': 'non-manifold',
}
upper_counts = counts.xs('upper', level='surface')[list(bar_labels)]
ax = upper_counts.rename(columns=bar_labels).plot.bar(
    color=[*EDGE_COLORS.values(), '#7f7f7f'], rot=0, ylim=(0, 100),
    xlabel='mesh_extraction_overlap', ylabel='edges of the upper surface (count)',
    title='Open and non-manifold edges of the upper surface per mode',
)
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
# instead. Only plain entries are shown; ``violations`` lists every edge.

# %%
upper = {}
for mode, (meshed, _) in runs.items():
    elements = meshed.structural_frame.structural_elements
    upper[mode] = next(element.mesh for element in elements if element.name == 'upper')


def plain(report):
    """The entries of a report that hold one value (no dict, list or tuple)."""
    return {key: value for key, value in report.items()
            if not isinstance(value, (dict, list, tuple))}


pd.DataFrame({mode: plain(upper[mode].support_report) for mode in ('none', 'pretty')})

# %%
# The ``contact_report`` of the joint modes (a blank where a mode has no such entry):

# %%
pd.DataFrame({mode: plain(upper[mode].contact_report)
              for mode in ('joint', 'joint_contacts')}).fillna('')

# %%
# ``joint`` reports per fault block (bank); the first bank:

# %%
bank = upper['joint'].contact_report['banks'][0]
keys = ('contact_type', 'separator_geometry', 'interior_topology', 'finite_faults')
pd.Series({key: bank[key] for key in keys}).to_frame('joint, bank 0')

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
views = {'snap on': runs['joint_contacts'][1], 'snap off': unsnapped}
gaps = {}  # smallest distance of an open upper-surface edge to the y = 0 m face
for label, meshes in views.items():
    upper_edges = open_edges(meshes['upper'], meshes['fault'])
    gaps[label] = np.abs(upper_edges.points[:, 1] - extent[2]).min()

# %%
# Both versions in the model box, with their open edges:

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(1000, 520), border=False)
for k, (label, meshes) in enumerate(views.items()):
    plotter.subplot(0, k)
    plotter.add_mesh(pv.Box(extent).extract_all_edges(), color='k', line_width=1)
    plotter.add_mesh(pv.Box(extent), color='#9ecae1', opacity=.12)
    for name in ('upper', 'lower'):
        edges = open_edges(meshes[name], meshes['fault'])
        plotter.add_mesh(meshes[name], color=colors[name], show_edges=True,
                         edge_color='#555555', line_width=.5)
        plotter.add_mesh(edges, color=EDGE_COLORS['boundary'], line_width=5)
    text = f"{label}: smallest gap to the y = 0 m face {gaps[label]:.2f} m"
    label_view(plotter, text, SNAP_CAMERA, font_size=9)
plotter.add_text('pale blue: model box\nblue lines: open edges', font_size=8,
                 position='lower_right')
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
def border_problems(piece):
    """The border of a horizon piece, and what stops it from being closed."""
    border = piece.extract_feature_edges(
        boundary_edges=True, feature_edges=False, manifold_edges=False,
        non_manifold_edges=False,
    )
    non_manifold = piece.extract_feature_edges(
        boundary_edges=False, feature_edges=False, manifold_edges=False,
    )
    loops = int(border.connectivity().cell_data['RegionId'].max()) + 1
    return border, dict(border_loops=loops, non_manifold_edges=non_manifold.n_cells)


# %%
# A piece with one border loop and no non-manifold edges gets walls and a floor:


# %%
def close_below(piece, z_floor):
    """Closed shell under a horizon piece, or None and why it cannot be closed."""
    border, problems = border_problems(piece)
    if problems != dict(border_loops=1, non_manifold_edges=0):
        return None, problems
    n = border.n_points  # vertices: border, floor copy, floor centre
    floor = border.points * [1, 1, 0] + [0, 0, z_floor]
    centre = [*floor[:, :2].mean(axis=0), z_floor]
    # three triangles per border edge: two for the wall, one for the floor
    faces = [(3, a, b, b + n, 3, a, b + n, a + n, 3, a + n, b + n, 2 * n)
             for a, b in border.lines.reshape(-1, 3)[:, 1:]]
    walls = pv.PolyData(np.vstack([border.points, floor, centre]), np.ravel(faces))
    shell = (piece.triangulate() + walls).extract_surface(algorithm='dataset_surface')
    shell = shell.clean(tolerance=TOL_M)
    shell = shell.compute_normals(consistent_normals=True, auto_orient_normals=True)
    return shell, problems


# %%
# Each fault block cuts its own piece out of both horizons:


# %%
def shells(meshes, west_side):
    """Shells under the upper and the lower surface in one fault block."""
    pieces = []
    for name in ('upper', 'lower'):
        side = (meshes[name].cell_centers().points[:, 0] < FAULT_X_M) == west_side
        pieces.append(meshes[name].extract_cells(side).extract_surface(
            algorithm='dataset_surface'))
    return [close_below(piece, extent[4]) for piece in pieces]


# %%
# Which modes give an upper surface, west block, that can be closed:

# %%
pd.DataFrame.from_dict({mode: shells(runs[mode][1], True)[0][1] for mode in MODES},
                       orient='index')

# %%
# An open surface against a closed shell, both under the upper surface of the west
# block:

# %%
open_upper = runs['none'][1]['upper']
(outer, _), (inner, _) = shells(runs['joint_contacts'][1], True)


def closure(mesh):
    """Open edges, manifold flag and the volume PyVista returns for a mesh."""
    return {'n_open_edges': mesh.n_open_edges, 'is_manifold': mesh.is_manifold,
            "'volume' (m3)": round(mesh.volume)}


pd.DataFrame.from_dict({
    'open upper surface (none)': closure(open_upper),
    'shell under the upper surface, west block (joint_contacts)': closure(outer),
}, orient='index')

# %%
# Holes and non-manifold edges break the border of the first three modes into several
# loops (``border_loops``). Beware: ``.volume`` does not check closure, so on an open
# mesh it still returns a number. The two shells of the west block, cut at y = 20 m to
# show they are solid. The shell under the ``lower`` surface fits inside the one under
# the ``upper`` surface; their difference is the unit.

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(1000, 520), border=False)
views = ((outer, 'upper', DOMAIN_COLORS[WEST]), (inner, 'lower', colors['lower']))
for k, (shell, name, color) in enumerate(views):
    plotter.subplot(0, k)
    plotter.add_mesh(shell.clip_closed_surface('y', origin=(0, 20, 0)), color=color,
                     show_edges=True, edge_color='#333333', line_width=.4)
    plotter.add_mesh(pv.Box(extent).extract_all_edges(), color='k', line_width=1)
    text = (f"under the {name} surface, west block: {shell.volume:,.0f} m3\n"
            f"open edges {shell.n_open_edges}, is_manifold {shell.is_manifold}")
    label_view(plotter, text, SHELL_CAMERA, zoom=.85, font_size=9)
plotter.add_text(f"lower unit, west block = difference = "
                 f"{outer.volume - inner.volume:,.0f} m3\n"
                 f"(joint_contacts, shells cut at y = 20 m)", font_size=9,
                 position='lower_right')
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
# 1.2 % per unit with one point per cell. Its total for 8 points per cell is shown too.

# %%
grid = BlockModel.from_geo_model(runs['joint_contacts'][0])  # the variant, series grid
volume = {'regular grid (BlockModel)': {
    label: grid.volume_fraction[key].sum() * grid.cell_volume
    for label, key in project.domains.items()
}}

# %%
# The mesh volume of the unit, for every mode whose four pieces (two surfaces, two
# fault blocks) can be closed:

# %%
sources = {mode: runs[mode][1] for mode in MODES}
sources['joint_contacts, snap off'] = unsnapped
for label, meshes in sources.items():
    pairs = {block: shells(meshes, block == WEST) for block in (WEST, EAST)}
    if all(shell is not None for pair in pairs.values() for shell, _ in pair):
        volume[label] = {
            block: upper_shell.volume - lower_shell.volume
            for block, ((upper_shell, _), (lower_shell, _)) in pairs.items()
        }
print(f"not closable: {[mode for mode in MODES if mode not in volume]}")

# %%
# The volumes and tonnes side by side; the lower unit dry density comes from the
# resource series (domains and block model page):

# %%
density = project.density_by_unit[project.lower]
reference = sum(volume['regular grid (BlockModel)'].values())
table = pd.DataFrame(volume).T.rename(columns={WEST: 'west (m3)', EAST: 'east (m3)'})
table['total (m3)'] = table.sum(axis=1)
table['total (t)'] = table['total (m3)'] * density
table['vs grid (%)'] = 100 * (table['total (m3)'] / reference - 1)
print(f"Lower unit dry density {density:.3f} t/m3.")
whole = ['west (m3)', 'east (m3)', 'total (m3)', 'total (t)']
table[whole] = table[whole].round().astype(int)
table.round({'vs grid (%)': 1})

# %%
# The grid total with 8 points per cell (``supersample=2``):

# %%
fine = BlockModel.from_geo_model(runs['joint_contacts'][0], supersample=2)
fine_total = fine.cell_volume * sum(fine.volume_fraction[key].sum()
                                    for key in project.domains.values())
pd.DataFrame({
    'grid total (m3)': [round(reference), round(fine_total)],
    'vs one point per cell (%)': [0., 100 * (fine_total / reference - 1)],
}, index=['one point per cell', '8 points per cell (supersample=2)']).round(2)

# %%
# The volumes of every closable source as stacked bars, with dry tonnes on the top
# axis:

# %%
fig, ax = plt.subplots()
left = np.zeros(len(volume))
for block in (WEST, EAST):
    values = np.array([by_block[block] for by_block in volume.values()]) / 1e3
    ax.barh(list(volume), values, left=left, color=DOMAIN_COLORS[block], label=block)
    left += values
ax.axvline(reference / 1e3, color='k', ls='--', lw=1, label='regular grid total')
ax.set(xlabel='volume of the lower unit (thousand m3)', xlim=(0, 140),
       title='Lower unit volume: closed mesh shells against the block model')
ax.invert_yaxis()
tonnes = ax.secondary_xaxis('top', functions=(lambda v: v * density,
                                              lambda t: t / density))
tonnes.set_xlabel(f'dry tonnes at {density:.3f} t/m3 (thousand t)')
# sphinx_gallery_start_ignore
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=3)
# sphinx_gallery_end_ignore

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
# * Four octree levels, ``BALANCED`` refinement and ``QUADS`` triangulation for all
#   modes.
# * Vertices closer than 1e-6 m are merged before edges are counted.
# * Unit volumes come from shells closed downwards, valid here because the fault is
#   vertical.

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
# * Raise ``OCTREE_LEVELS`` to 5. How does the volume lost without snapping change, and
#   why?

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
packages = ('gempy', 'gempy_engine', 'gempy_plugins', 'pyvista', 'numpy', 'pandas',
            'matplotlib')
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 2
