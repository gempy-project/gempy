"""
15. The resource model in 3D
============================

Sections show one layer of cells at a time; a resource is a volume. This page draws
the synthetic copper project in 3D with PyVista, one piece at a time. The pieces are
holes, surfaces, block model, estimate, categories, shell and extrapolated cells.
Each step explains the PyVista call it uses, so you can draw your own model the same
way.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 8 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the copper project, ``to_pyvista_grid``,
   category colours, extrapolation test), ``pyvista`` (every 3D figure), ``torch`` and
   ``scipy`` (used by the project helper).

.. admonition:: Before this page
   :class: tip

   ``copper_project(upto='extraction')`` rebuilds every stage of the series; the
   :ref:`overview <sphx_glr_tutorials_g_resource_estimation>` lists them. This page draws
   the holes of :ref:`page 1 <sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py>`,
   the domains of :ref:`page 2 <sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py>`,
   the estimate of :ref:`page 5 <sphx_glr_tutorials_g_resource_estimation_e05_estimation.py>`,
   the categories of :ref:`page 10 <sphx_glr_tutorials_g_resource_estimation_j10_classification.py>`,
   the shell of :ref:`page 11 <sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py>`
   and the extrapolation test of :ref:`page 12 <sphx_glr_tutorials_g_resource_estimation_l12_extrapolation.py>`.
   :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py` explains the GemPy surface meshes.
"""

# %%
# The project and its choices
# ---------------------------
# We rebuild the whole project and show the choices this page draws; all are
# CP-defined for this synthetic example. Every view uses one camera, set with
# ``camera_position``: where it stands (south-east), where it looks and which way is
# up. A hidden helper, ``new_plotter``, adds the model box (``outline``), the
# fault-block boundary of page 2 and a title. ``CU`` holds the ``add_mesh`` options that
# colour by Cu, with ``lighting=False``: lit faces turned from the light darken and no
# longer match the bar.

# %%
import copy

import gempy as gp
import numpy as np
import pandas as pd
import pyvista as pv

# %%
# The plugin pieces: drillhole positions, the extrapolation test, the copper project
# and its colours.

# %%
from gempy_plugins.property_estimation.drillholes import positions_along_hole
from gempy_plugins.resource_reporting import Category, assess_extrapolation
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES,
    DOMAIN_COLORS,
    FAULT_BLOCK_BOUNDARY_X_M,
    WEST,
    copper_project,
)
from gempy_plugins.resource_reporting.plotting import (
    CATEGORY_COLORS,
    SERIES_COLORS,
    to_pyvista_grid,
)
# sphinx_gallery_start_ignore
# Plumbing for the 3D views below; it runs but is not shown on the page.
pd.set_option('display.max_colwidth', None)  # show the full text of every table cell
CAMERA = [(225., -190., 195.), (50., 20., 48.), (0., 0., 1.)]  # position, focus, up
CU_BAR = dict(title='Cu (%)', vertical=True, position_x=.87, position_y=.42,
              height=.46, fmt='%.1f')
FAULT_X_M = 50.  # x of the GemPy fault plane (m)
FAULT_PLANE = pv.Plane(center=(FAULT_X_M, 20., 50.), direction=(1., 0., 0.),
                       i_size=100., j_size=40.)
BOUNDARY = FAULT_PLANE.translate(
    (FAULT_BLOCK_BOUNDARY_X_M - FAULT_X_M, 0., 0.)).extract_feature_edges()


def new_plotter(*titles):
    """One view per title, side by side, with the model box, boundary, axes, title."""
    size = (900, 600) if len(titles) == 1 else (1200, 520)
    plotter = pv.Plotter(shape=(1, len(titles)), window_size=size)
    for column, title in enumerate(titles):
        plotter.subplot(0, column)  # later add_mesh calls draw in this view
        plotter.add_mesh(pv.Box(block_model.extent).outline(), color='#4d4d4d')
        boundary_x = f"{FAULT_BLOCK_BOUNDARY_X_M:g}"
        plotter.add_mesh(BOUNDARY, color='k', line_width=2,
                         label=f"fault-block boundary (x = {boundary_x} m)")
        plotter.add_title(title, font_size=11 if len(titles) == 1 else 9)
        plotter.show_axes()
        plotter.camera_position = CAMERA
    plotter.link_views()  # one camera for all views
    return plotter


def add_legend(plotter, size):
    """Legend of the labelled meshes, at the upper left just below the title."""
    legend = plotter.add_legend(size=size, bcolor='w', face='rectangle',
                                loc='upper left')
    legend.SetPosition(.01, .91 - size[1])  # the VTK actor: move it below the title
# sphinx_gallery_end_ignore

# %%
# The project, and the choices this page draws:

# %%
project = copper_project(upto='extraction')
block_model, geo_model = project.block_model, project.geo_model
tables = project.tables
names = ('resolution', 'cap_pct', 'cutoff_pct', 'extrapolation_factor')
pd.Series({name: CHOICES[name] for name in names}, name='choice').to_frame()

# %%
# Two small helpers are used by every view. ``opened`` clips a mesh at y = 22 m
# (``SECTION``), keeping the part north of the cut; ``crinkle=True`` keeps whole cells.
# ``cells_of`` keeps the cells whose integer array equals one code.

# %%
CU = dict(scalars='cu', cmap='viridis', clim=(0., CHOICES['cap_pct']),
          scalar_bar_args=CU_BAR, lighting=False)


def opened(mesh, crinkle=False):
    """The part north of y = 22 m; ``crinkle=True`` keeps whole cells."""
    return mesh.clip(normal='y', origin=(0., 22., 0.), invert=False, crinkle=crinkle)


def cells_of(mesh, array, code):
    """The cells whose integer ``array`` equals ``code``."""
    return mesh.threshold((code - .5, code + .5), scalars=array)

# %%
# Drillholes as tubes
# -------------------
# A hole is a line through space. ``positions_along_hole`` (page 1) desurveys the ends
# of every assay interval and ``pv.lines_from_points`` joins them. Each segment gets its
# Cu as *cell data*; ``tube`` wraps it in a cylinder and keeps the data. Unassayed
# intervals have NaN Cu, drawn in grey (``nan_color``).

# %%
assay = tables['assay']
traces = []
for hole in np.unique(assay['hole_id']):
    rows = assay['hole_id'] == hole
    ends = np.append(assay['from'][rows], assay['to'][rows][-1])
    trace = pv.lines_from_points(positions_along_hole(project.samples, hole, ends))
    trace.cell_data['cu'] = assay['cu'][rows]
    traces.append(trace)
holes = pv.merge(traces).tube(radius=.8, n_sides=12)

# %%
# A summary of the holes and their raw assays:

# %%
pd.Series({
    'holes': len(traces),
    'tube faces': holes.n_cells,
    'raw Cu min (%)': np.nanmin(assay['cu']),
    'raw Cu max (%)': np.nanmax(assay['cu']),
    'intervals above the cap': int((assay['cu'] > CHOICES['cap_pct']).sum()),
}, name='drillholes').round(2).to_frame()

# %%
# The tubes in 3D, with the GemPy fault plane for reference:

# %%
plotter = new_plotter('Drillholes coloured by assayed Cu (grey: not assayed)')
plotter.add_mesh(holes, nan_color='#bfbfbf', **CU)
plotter.add_mesh(FAULT_PLANE, color='#333333', opacity=.15,
                 label=f"GemPy fault plane (x = {FAULT_X_M:g} m)")
add_legend(plotter, (.36, .1))
plotter.show()

# %%
# The tubes show raw assays, before capping. The colour scale ends at the cap
# (``cap_pct``), as on page 1; the intervals above it take the top colour. Only the
# ``lower`` unit was assayed, so colour shows where each hole crosses it.
#
# The GemPy surfaces
# ------------------
# The block model sees the geology as cells. GemPy can also extract the surfaces as
# triangle meshes by dual contouring. The project model was computed without them, so
# we compute a copy with ``mesh_extraction`` on. Dual contouring runs on the surface
# octree, not on the 4 m block-model grid; we print its leaf size.

# %%
meshed = copy.deepcopy(geo_model)
options = meshed.interpolation_options.evaluation_options
options.mesh_extraction = True
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy,
    dtype='float64',
)
gp.compute_model(meshed, engine_config=engine_config)

# %%
# The leaf size of the surface octree:

# %%
levels = options.number_octree_levels_surface
leaves = np.diff(np.reshape(block_model.extent, (3, 2))).ravel() / 2 ** levels
print(f"surface octree: {levels} levels, leaves {leaves} m")

# %%
# Each element holds ``vertices`` (m) and ``edges`` (triangles); PyVista wants
# ``[3, i, j, k]`` face rows, so we put a 3 in front of every triangle.

# %%
surfaces = {}
for element in meshed.structural_frame.structural_elements:
    if element.vertices is not None:  # the basement has no surface of its own
        faces = np.column_stack([np.full(len(element.edges), 3), element.edges]).ravel()
        surfaces[element.name] = (pv.PolyData(element.vertices, faces), element.color)
pd.DataFrame({
    name: {'vertices': mesh.n_points, 'triangles': mesh.n_cells}
    for name, (mesh, color) in surfaces.items()
}).T

# %%
# A vertical line through x = 70, y = 22 m meets each surface; we compare its height
# with the lowest cell centre of the unit of the same name in that column.

# %%
column = block_model.reshape(block_model.lith)[17, 5]  # cells at x = 70, y = 22 m
z = block_model.reshape(block_model.cell_centers[:, 2])[17, 5]
rows = {}
for name in ('upper', 'lower'):
    hit = surfaces[name][0].ray_trace((70., 22., 200.), (70., 22., -100.))[0][0, 2]
    lowest = z[column == project.units.index(name) + 1].min()
    rows[name] = {'lowest cell centre z (m)': lowest, 'surface z (m)': hit}
pd.DataFrame(rows).T.round(1)

# %%
# The surfaces in 3D, with the drillholes:

# %%
plotter = new_plotter('GemPy surfaces with the drillholes')
for name, (mesh, color) in surfaces.items():
    plotter.add_mesh(mesh, color=color, opacity=.35 if name == 'fault' else .8,
                     smooth_shading=True, label=f"surface '{name}'")
plotter.add_mesh(holes, nan_color='#bfbfbf', **CU)
add_legend(plotter, (.3, .16))
plotter.show()

# %%
# Each surface is the base of the unit of the same name. At x = 70 m the lowest cell
# of each unit sits just above its surface. So the mineralised ``lower`` unit lies
# between the two folded surfaces, and the holes cross both. The fault surface has no
# offset here; it only separates the two fault blocks. The small dark kinks where the
# surfaces meet the fault come from the coarse octree leaves printed above.
#
# The block model as ``ImageData``
# --------------------------------
# A regular block model is a ``pyvista.ImageData``: an origin, a spacing and the
# dimensions, which count points (one more than cells along each axis).
# ``to_pyvista_grid`` attaches flat per-cell arrays as cell data, reordered from our z
# fastest to PyVista's x fastest. We attach the domain code, the estimate, the category
# and the masks of pages 11 and 12 (whose test is rerun here). First the domain code
# of every cell, from the volume fractions of page 2.

# %%
keys = sorted(block_model.volume_fraction)  # (lith id, fault block id), as on page 2
domain = np.full(block_model.n_cells, -1)
for code, key in enumerate(keys):
    domain[block_model.volume_fraction[key] > 0] = code

# %%
# Then the extrapolation test of page 12, rerun on the reported Inferred cells.

# %%
inferred = project.classification.category == Category.INFERRED.code
reported_inferred = inferred & project.extraction.mask
extrapolation = assess_extrapolation(
    block_model,
    project.lower_samples.xyz,
    reported_inferred,
    basis='distance',
    nominal_spacing=project.spacing,
    factor=CHOICES['extrapolation_factor'],
    domain=project.lower_group,
)

# %%
# ``to_pyvista_grid`` puts all these arrays on one ``ImageData``:

# %%
grid = to_pyvista_grid(block_model, {
    'domain': domain,
    'cu': block_model.fields['cu'],
    'category': project.classification.category,
    'shell': project.shell.mask.astype(float),
    'retained': project.extraction.mask,
    'extrapolated': extrapolation.extrapolated_mask,
})
pd.Series({
    'dimensions (points)': grid.dimensions,
    'spacing (m)': grid.spacing,
    'cells': grid.n_cells,
    'cell arrays': ', '.join(grid.cell_data.keys()),
}, name='grid').to_frame()

# %%
# ``find_closest_cell`` checks the order: the top south-west cell must be ``upper`` in
# the west block.

# %%
corner = grid.find_closest_cell((2., 2., 98.))  # the top south-west corner cell
print(f"cell nearest (2, 2, 98) m: domain {keys[grid['domain'][corner]]}")

# %%
# Domains: threshold and clip
# ---------------------------
# ``threshold`` keeps the cells whose value lies in a range; ``cells_of`` picks one
# domain code with it. ``opened`` clips the waste, in GemPy colours, south of y = 22 m.
# The mineralised domains stay whole, so their shape shows through the opened waste.
# ``crinkle=True`` keeps whole cells; ``invert=False`` keeps the side the normal points
# to. First a table of the estimate in each mineralised domain.

# %%
by_domain = {key: label for label, key in project.domains.items()}
cutoff = CHOICES['cutoff_pct']
rows = {}
for code, key in enumerate(keys):
    if key in by_domain:
        cu = cells_of(grid, 'domain', code)['cu']
        rows[by_domain[key]] = {
            'cells': len(cu),
            'estimate min (% Cu)': cu.min(),
            'estimate max (% Cu)': cu.max(),
            'cells below the cut-off': int((cu < cutoff).sum()),
        }
pd.DataFrame(rows).T.round(2)

# %%
# The domains in 3D: the mineralised domains whole, the waste units clipped:

# %%
unit_color = {e.name: e.color for e in geo_model.structural_frame.structural_elements}
plotter = new_plotter("Domains of the block model; waste units clipped at y = 22 m")
for code, key in enumerate(keys):
    cells, name = cells_of(grid, 'domain', code), project.units[key[0] - 1]
    if key in by_domain:
        plotter.add_mesh(cells, color=DOMAIN_COLORS[by_domain[key]], show_edges=True,
                         edge_color='#4d4d4d', label=by_domain[key])
    else:  # one legend entry per waste unit
        plotter.add_mesh(opened(cells, crinkle=True), color=unit_color[name],
                         opacity=.6, label=f"{name}, clipped" if key[1] == 0 else None)
add_legend(plotter, (.32, .3))
plotter.show()

# %%
# The estimate above the cut-off, and slices
# ------------------------------------------
# ``threshold(value)`` with one number keeps the cells at or above it. With
# ``cutoff_pct`` on the Cu estimate it keeps the cells that pass the cut-off. On the
# left we clip them at y = 22 m and add the composites as spheres in the same colours.
# On the right ``slice_orthogonal`` cuts every estimated cell (``threshold(0.)`` drops
# the NaN ones) by three planes. ``subplot(0, k)`` picks one of the two views.

# %%
above = grid.threshold(cutoff, scalars='cu')
print(f"cells with Cu >= {cutoff} %: {above.n_cells} "
      f"(cut-off mask of page 11: {int(project.cutoff.mask.sum())})")
composites = pv.PolyData(project.lower_samples.xyz)
composites['cu'] = project.lower_samples.values

# %%
# Two views with one camera: the cells above the cut-off on the left, the slices on
# the right.

# %%
plotter = new_plotter(
    f"Cu >= cut-off ({cutoff} %), clipped at y = 22 m, and composites",
    'Cu estimate on slices at x = 30, y = 22 and z = 60 m',
)
plotter.subplot(0, 0)
plotter.add_mesh(opened(above, crinkle=True), show_edges=True,
                 edge_color='#4d4d4d', **CU)
plotter.add_mesh(composites, **{**CU, 'show_scalar_bar': False}, point_size=9,
                 render_points_as_spheres=True)
plotter.subplot(0, 1)
slices = grid.threshold(0., scalars='cu').slice_orthogonal(x=30., y=22., z=60.)
# one colour bar, in the left view, serves both
plotter.add_mesh(slices, **{**CU, 'show_scalar_bar': False})
plotter.show()

# %%
# The estimate grades smoothly within each fault block and changes across the
# fault-block boundary. As the domain table shows, the west block ranges from 0.34 to
# 2.09 % Cu and the east block from 0.08 to 0.74 %. Most cells below the cut-off are
# east.
#
# Categories
# ----------
# The category array holds codes 0 to 3 (Unclassified, Measured, Indicated, Inferred).
# ``cells_of`` keeps one code at a time, so Unclassified is never drawn. Each category
# has its fixed colour and is clipped at y = 22 m, since Measured lies inside the body.

# %%
categories = (Category.MEASURED, Category.INDICATED, Category.INFERRED)
west_code = keys.index(project.domains[WEST])
rows = {}
for category in categories:
    cells = cells_of(grid, 'category', category.code)
    west = int((cells['domain'] == west_code).sum())
    rows[category.label] = {'cells': cells.n_cells, 'west': west,
                            'east': cells.n_cells - west}
pd.DataFrame(rows).T

# %%
# Each category in its colour, clipped at y = 22 m:

# %%
plotter = new_plotter('Proposed categories (Unclassified hidden), clipped at y = 22 m')
for category in categories:
    cells = cells_of(grid, 'category', category.code)
    plotter.add_mesh(opened(cells, crinkle=True), color=CATEGORY_COLORS[category],
                     show_edges=True, edge_color='#666666', ambient=.3,
                     label=f"{category.label} ({cells.n_cells} cells)")
add_legend(plotter, (.3, .2))
plotter.show()

# %%
# Measured sits around the infill cluster in the west block. Indicated covers the
# regular pattern and the east block, where the CP override of page 10 applies.
# Inferred fills the margins.
#
# The constraining shell as a surface
# -----------------------------------
# The shell of page 11 is a set of cells. ``cell_data_to_point_data`` averages its mask
# onto the cell corners, and ``contour([0.5])`` draws where it crosses one half. The
# mask is attached as floats; a boolean one would average to 0 or 1. The shell reaches
# the model top, so the surface is its floor. It is smoothed and for display; the test
# uses the cells.

# %%
shell = grid.cell_data_to_point_data().contour([.5], scalars='shell')
retained = grid.threshold(.5, scalars='retained')
pd.Series({
    'shell cells': int(project.shell.mask.sum()),
    'shell surface triangles': shell.n_cells,
    'retained cells': retained.n_cells,
    'retained cells (page 11)': int(project.extraction.mask.sum()),
}, name='shell').to_frame()

# %%
# The floor is the lowest shell cell of each (x, y) column. Here it is at y = 22 m, as
# a table of z along x. We also store the elevation of every vertex for the colours.

# %%
shell_cells = block_model.reshape(project.shell.mask)
floor = np.argmax(shell_cells, axis=2)  # lowest shell cell of each (x, y) column
shell['z'] = shell.points[:, 2]  # elevation of every vertex (m)
pd.Series({4 * i + 2: int(4 * floor[i, 5] + 2) for i in (0, 6, 12, 18, 24)},
          name='shell floor z (m)').rename_axis('x (m)').to_frame()

# %%
# On the left the floor is coloured by elevation, with white 10 m contours. On the right
# are the retained cells, clipped at y = 22 m. ``camera.elevation`` raises the shared
# camera 25 degrees to look down on the floor.

# %%
plotter = new_plotter('Floor of the constraining shell (black: fault-block boundary)',
                      'Retained cells above the shell floor, clipped at y = 22 m')
plotter.subplot(0, 0)
plotter.add_mesh(shell, scalars='z', cmap='cividis',
                 scalar_bar_args={**CU_BAR, 'title': 'floor z (m)', 'fmt': '%.0f'})
plotter.add_mesh(shell.contour(np.arange(30., 90., 10.), scalars='z'), color='w',
                 line_width=1.5)
plotter.subplot(0, 1)
plotter.add_mesh(shell, color='#7f7f7f', opacity=.5)
plotter.add_mesh(opened(retained, crinkle=True), show_edges=True, edge_color='#4d4d4d',
                 **CU)
plotter.camera.elevation = 25.
plotter.show()

# %%
# On the section the floor runs from z = 34 m at the west edge to 90 m at the east edge.
# It is deepest where the shell meets the model edge, which page 11 warns flatters it.
#
# Extrapolated Inferred cells
# ---------------------------
# Page 12 calls a reported Inferred cell extrapolated when it lies farther than
# ``extrapolation_factor`` times the nominal drill spacing from the nearest composite.
# Two thresholds pick the reported Inferred cells; a third, the extrapolated ones.

# %%
reported = cells_of(grid, 'category', Category.INFERRED.code)
reported = reported.threshold(.5, scalars='retained')
far = reported.threshold(.5, scalars='extrapolated')
threshold_m = extrapolation.metadata['threshold_distance_m']
pd.Series({
    'reported Inferred cells': reported.n_cells,
    'extrapolated cells': far.n_cells,
    'extrapolated share of the tonnes (%)': 100 * extrapolation.proportion_tonnes,
    'threshold distance (m)': threshold_m,
}, name='extrapolation').round(1).to_frame()

# %%
# The reported Inferred cells, translucent, and the extrapolated ones, opaque:

# %%
plotter = new_plotter('Reported Inferred cells and the extrapolated ones')
plotter.add_mesh(reported, color=CATEGORY_COLORS[Category.INFERRED], opacity=.5,
                 label='reported Inferred')
plotter.add_mesh(far, color=SERIES_COLORS[1], show_edges=True, edge_color='#4d4d4d',
                 label=f"extrapolated (> {threshold_m:.1f} m from a composite)")
plotter.add_mesh(composites, color='#8c8c8c', point_size=7,
                 render_points_as_spheres=True, label='composites')
add_legend(plotter, (.42, .16))
plotter.enable_depth_peeling()  # sort the translucent cells correctly
plotter.show()

# %%
# The extrapolated cells sit at the west edge of the model, beyond the westernmost
# holes, as in the plan view of page 12.
#
# The whole model in one view
# ---------------------------
# The last view combines the ``lower`` surface, the holes, the shell floor and the
# retained cells by category. Cells and holes are clipped at y = 22 m; the surfaces stay
# whole, so they show south of the cut, below the cells. ``camera.azimuth`` turns the
# camera 25 degrees to face the cut, and ``camera.elevation`` raises it 15.

# %%
plotter = new_plotter('Retained cells by category, shell floor, holes, lower surface')
plotter.add_mesh(surfaces['lower'][0], color=surfaces['lower'][1], opacity=.9,
                 smooth_shading=True, label="surface 'lower'")
plotter.add_mesh(shell, color='#9e9e9e', show_edges=True, edge_color='#5e5e5e',
                 label='floor of the constraining shell')
for category in categories:
    cells = cells_of(opened(retained, crinkle=True), 'category', category.code)
    plotter.add_mesh(cells, color=CATEGORY_COLORS[category], show_edges=True,
                     edge_color='#666666', ambient=.3,
                     label=f"{category.label} (retained)")
plotter.add_mesh(opened(holes), color='#4d4d4d', label='drillholes north of y = 22 m')
add_legend(plotter, (.34, .26))
plotter.camera.azimuth = -25.
plotter.camera.elevation = 15.
plotter.show()

# %%
# Choices made here
# -----------------
# * One camera, raised for the shell floor and turned for the last view.
# * The Cu colour scale ends at the cap (``cap_pct``), unlit; the tubes show raw assays.
# * Whole cells (``crinkle``); the shell surface is a smoothed contour, for display
#   only.
# * Every threshold comes from ``CHOICES`` and earlier pages; this page adds none.

# %%
# With real data
# --------------
# * Block models have millions of cells: threshold or clip before drawing.
# * Sub-blocked models do not fit one ``ImageData``; they need an unstructured grid.
# * Topography and mined-out volumes are surfaces too; the shell sits below them.

# %%
# Exercises
# ---------
# * Colour the tubes by the logged unit (``assay['lith']``) over the ``lower`` surface.
#   How far do the logged contacts sit from the surface?
# * Draw the nested shells of page 11 as contours of the smallest revenue factor per
#   cell.
# * Raise ``number_octree_levels_surface`` to 5 before meshing the surfaces. Do the
#   kinks at the fault shrink, and how much longer does the model take?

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
packages = ["gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch",
            "pyvista"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 8
