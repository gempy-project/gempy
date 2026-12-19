"""
Octrees: how GemPy evaluates a model
====================================

Before any mesh exists, GemPy evaluates the model on an octree. Coarse cells cover the
whole extent, and only cells that touch a contact or a fault are split into eight. This
page builds the octree of a small faulted model level by level. It shows which cells
refine and why, what each level costs, and how the result compares with a regular grid.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 15 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy pyvista matplotlib pandas

   **Beyond core GemPy:** ``pyvista`` (3D views), ``matplotlib`` (figures), ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the regular and
   octree grids. :doc:`/meshing_and_field_queries` is the reference for every option.
"""

# %%
# A small faulted model
# ---------------------
# Two horizons dip gently west and a normal fault, dipping 60 degrees east, drops them
# 80 m. The model is built in the page, so it needs no downloads.

# %%
import time

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

# %%
# The choices of this page, in one place:

# %%
CHOICES = dict(
    extent_m=[0, 1000, 0, 1000, 0, 500],
    fault_dip_deg=60.0,
    throw_m=80.0,
    number_octree_levels=5,
    number_octree_levels_surface=4,
    y_section_m=510.0,
)
DIP = np.radians(CHOICES["fault_dip_deg"])
Y_SECTION_M = CHOICES["y_section_m"]  # the 2D sections; inside a cell at every level
CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
# sphinx_gallery_start_ignore


def box_and_axes(plotter, box=True):
    """Add the model box and an x-y-z orientation marker to a 3D scene."""
    if box:
        plotter.add_mesh(pv.Box(CHOICES["extent_m"]).outline(), color="grey")
    plotter.add_axes(xlabel="x", ylabel="y", zlabel="z", line_width=3)


# sphinx_gallery_end_ignore
pd.Series(CHOICES, name="value").to_frame()

# %%
# Two small helpers: one times a run, the other gives the fault plane at any depth.


# %%
def timed(geo_model, **kwargs):
    """Compute the model; return the run time in seconds."""
    start = time.perf_counter()
    gp.compute_model(geo_model, CONFIG, **kwargs)
    return time.perf_counter() - start


def fault_x(z):
    """x (m) of the fault plane at depth z: it passes through x = 500 m at z = 250 m."""
    return 500.0 + (250.0 - z) / np.tan(DIP)


# %%
# ``element`` builds one structural element from its surface points and a single
# orientation.


# %%
def element(name, color, x, y, z, at, pole):
    at, pole = np.array([at]).T, np.array([pole]).T  # one orientation
    orientations = gp.data.OrientationsTable.from_arrays(
        *at, G_x=pole[0], G_y=pole[1], G_z=pole[2], names=name
    )
    points = gp.data.SurfacePointsTable.from_arrays(x=x, y=y, z=z, names=name)
    return gp.data.StructuralElement(
        name=name, color=color, orientations=orientations, surface_points=points
    )


# %%
# The fault has nine points on its plane. Each horizon has eight points, and east of
# the fault (the hanging wall) they drop by the throw.


# %%
def fault_element():
    plane = np.meshgrid([200.0, 500.0, 800.0], [100.0, 250.0, 400.0])
    fy, fz = (a.ravel() for a in plane)
    pole = (np.sin(DIP), 0.0, np.cos(DIP))
    return element("fault", "#527682", fault_x(fz), fy, fz, (500.0, 500.0, 250.0), pole)


def horizon_elements():
    plan = np.meshgrid([100.0, 300.0, 700.0, 900.0], [200.0, 800.0])
    hx, hy = (a.ravel() for a in plan)
    horizons = []
    for name, z0, color in (("upper", 320.0, "#e5a03c"), ("lower", 200.0, "#a1c349")):
        hz = z0 + 0.1 * (hx - 500.0)  # 5.7 degrees up to the east
        # hanging wall (east) down
        hz = np.where(hx > fault_x(hz), hz - CHOICES["throw_m"], hz)
        orientation = ((200.0, 500.0, z0 - 30.0), (-0.1, 0.0, 1.0))
        horizons.append(element(name, color, hx, hy, hz, *orientation))
    return horizons


# %%
# The fault goes in its own group, which offsets the strata group.


# %%
def structural_frame():
    relation = gp.data.StackRelationType
    faults = gp.data.StructuralGroup(
        name="faults", elements=[fault_element()], structural_relation=relation.FAULT
    )
    strata = gp.data.StructuralGroup(
        name="strata", elements=horizon_elements(), structural_relation=relation.ERODE
    )
    frame = gp.data.StructuralFrame(
        structural_groups=[faults, strata], color_gen=gp.data.ColorsGenerator()
    )
    frame.fault_relations = np.array([[0, 1], [0, 0]])  # the fault offsets the strata
    return frame


# %%
# ``build`` makes the model. Later the same function builds a second model on a
# regular grid, for comparison.


# %%
def build(resolution=None):
    """The model, with the octree (``resolution=None``) or a regular grid."""
    return gp.create_geomodel(
        project_name="octrees",
        extent=CHOICES["extent_m"],
        resolution=resolution,
        refinement=CHOICES["number_octree_levels"],
        structural_frame=structural_frame(),
    )


model = build()
frame = model.structural_frame
fault = frame.get_element_by_name("fault")
UNITS = {  # lith id -> element
    i + 1: e for i, e in enumerate(frame.structural_elements) if e.name != "fault"
}

# %%
# ``resolution=None`` makes the octree the model's grid. Level 0 has cells about as
# deep as they are wide: the extent is 1000 x 1000 x 500 m, so 4 x 4 x 2 cells.
# Each level halves the cells. ``refinement=5`` gives levels 0 to 4.

# %%
options = model.interpolation_options.evaluation_options
options.number_octree_levels_surface = CHOICES["number_octree_levels_surface"]
octree_grid = model.grid.octree_grid
pd.Series(
    {
        "level-0 cells": octree_grid.base_resolution.tolist(),
        "finest grid": octree_grid.resolution.tolist(),
        "octree_min_level": options.octree_min_level,
        "mode": options.octree_refinement_mode.name,
    },
    name="value",
).to_frame()

# %%
# ``on_octree_level``, a callback GemPy calls as each level is finished, times the levels.

# %%
stamps = [time.perf_counter()]
total_seconds = timed(
    model, on_octree_level=lambda level, octrees: stamps.append(time.perf_counter())
)
levels = model.solutions.octrees_output
level_seconds = np.diff(stamps)
print(f"Computed in {total_seconds:.2f} s ({level_seconds.sum():.2f} s in the levels).")

# %%
# The run also gives a mesh for each surface and the lithology on the finest grid.

# %%
meshes = {
    e.name: pv.PolyData(e.vertices, np.insert(e.edges, 0, 3, axis=1).ravel())
    for e in frame.structural_elements
    if e.vertices is not None
}
lith = model.solutions.raw_arrays.lith_block.reshape(model.grid.octree_grid.resolution)
print(f"Lithology on the finest grid: {lith.shape}.")
vertices = {name: mesh.n_points for name, mesh in meshes.items()}
pd.Series(vertices, name="mesh vertices").to_frame()

# %%
# The lithology in a section, on the finest grid: each leaf fills the fine cells it
# covers. The model does not vary in y, so all surface points are drawn.

# %%
j = int(Y_SECTION_M / CHOICES["extent_m"][3] * lith.shape[1])
fig, ax = plt.subplots()
ax.imshow(
    lith[:, j, :].T,
    extent=CHOICES["extent_m"][:2] + CHOICES["extent_m"][4:],
    cmap=ListedColormap([UNITS[i].color for i in sorted(UNITS)]),
    vmin=1.5, vmax=4.5, origin="lower", interpolation="nearest",
)
for e in frame.structural_elements:
    xyz = e.surface_points.data
    ax.scatter(xyz["X"], xyz["Z"], c=e.color, edgecolors="k", s=40, zorder=3)
ax.plot(fault_x(np.array([0.0, 500.0])), [0.0, 500.0], color=fault.color, lw=2)
ax.set(xlabel="x (m)", ylabel="z (m)", aspect="equal")
ax.set_title(f"Lithology at y = {Y_SECTION_M:g} m, finest octree level (15.6 m cells)")
# sphinx_gallery_start_ignore
ax.legend(
    handles=[Patch(color=e.color, label=f"{e.name} (id {i})") for i, e in UNITS.items()]
    + [plt.Line2D([], [], color=fault.color, lw=2, marker="o", mec="k", label="fault")],
    loc="upper left", bbox_to_anchor=(1.01, 1.0), title="units and inputs (dots)",
)
# sphinx_gallery_end_ignore

# %%
# Which cells refine, and why
# ---------------------------
# Every level evaluates the model at its cell centers and at the eight corners of each
# cell. A cell refines when its corners disagree: they hold different units or lie in
# different fault blocks. Below ``octree_min_level`` (2) every cell refines, so levels
# 1 and 2 are complete. The figure after the table shows why each cell refines, level
# by level, with the contacts and the fault cut from the meshes.
#
# Three helpers read an octree level: its cells, its corner count, and an output at
# the eight corners of each cell.


# %%
def cells(level):
    """Cell centers (m) and cell size (m) of one octree level."""
    transform = model.input_transform
    centers = transform.apply_inverse(np.asarray(level.grid.octree_grid.values))
    return centers, np.asarray(level.dxdydz) / transform.scale


def n_corners(level):
    return 0 if level.grid.corners_grid is None else len(level.grid.corners_grid.values)


def at_corners(values, level):
    """A per-point array of the stratigraphic output, as (cells, 8 corners)."""
    corners = level.outputs[-1].grid.corners_grid_slice
    return np.rint(np.asarray(values)[corners]).reshape(-1, 8)


# %%
# A cell refines for one of these reasons, or stays a leaf. The position in
# ``REASONS`` is the code the next function returns; the colors are for the figures.

# %%
REASONS = {
    "unit only": "#e9c46a",
    "fault block": "#d1495b",
    "minimum level only": "#8ab17d",
    "not refined (leaf)": "#cfd8dc",
    "support (refinement mode)": "#5e60ce",
}


# %%
def refinement_reasons(levels):
    """Per level, one code per cell: the REASONS index of why it was (not) refined."""
    reasons = []
    for i, level in enumerate(levels):
        out = level.outputs[-1]
        code = np.full(len(cells(level)[0]), 3)  # leaf by default
        if i < len(levels) - 1:
            units = at_corners(out.block, level)
            blocks = at_corners(out.faults_block, level)
            refined = np.asarray(levels[i + 1].grid.octree_grid.active_cells)
            code[refined] = 2 if i < options.octree_min_level else 4
            code[refined & (units != units[:, :1]).any(axis=1)] = 0
            code[refined & (blocks != blocks[:, :1]).any(axis=1)] = 1
        reasons.append(code)
    return reasons


# %%
# Per level: the cell size, the cells evaluated and their share of a full grid at that
# level, the corners, the cells refined and why, and the time.

# %%
reason = refinement_reasons(levels)
rows = []
for i, level in enumerate(levels):
    centers, size = cells(level)
    dense = np.prod(model.grid.octree_grid.base_resolution * 2**i)
    unit, block, minimum = np.bincount(reason[i], minlength=5)[:3]
    rows.append({
        "cell (m)": size[0], "cells": len(centers),
        "of full (%)": 100 * len(centers) / dense, "corners": n_corners(level),
        "refined": unit + block + minimum, "unit": unit, "fault": block,
        "min level": minimum, "time (s)": level_seconds[i],
    })
table = pd.DataFrame(rows).rename_axis("level")
table.round({"cell (m)": 1, "of full (%)": 1, "time (s)": 2})

# %%
# A drawing helper for the cells of one level that cross the section, colored by why
# they refine.


# %%
def draw_section_cells(ax, level, codes):
    """Draw the cells of a level that cross the section; return their count and size."""
    centers, size = cells(level)
    near = np.abs(centers[:, 1] - Y_SECTION_M) < size[1] / 2
    boxes = [
        Rectangle((x - size[0] / 2, z - size[2] / 2), size[0], size[2])
        for x, z in centers[near][:, [0, 2]]
    ]
    colors = [list(REASONS.values())[c] for c in codes[near]]
    ax.add_collection(
        PatchCollection(boxes, facecolors=colors, edgecolors="w", linewidths=0.4)
    )
    return near.sum(), size[0]


# %%
# A second helper draws the contacts and the fault where the meshes cross the section.


# %%
def draw_section_contacts(ax):
    for name, mesh in meshes.items():
        cut = mesh.slice(normal="y", origin=(0.0, Y_SECTION_M, 0.0))
        segments = cut.points[cut.lines.reshape(-1, 3)[:, 1:]][:, :, [0, 2]]
        color = "k" if name == "fault" else "#3d405b"
        ax.add_collection(LineCollection(segments, colors=color, linewidths=1.2))


# %%
# Level by level, the cells crossing the section, colored by why they refine, with
# the contacts and the fault on top.

# %%
fig, axes = plt.subplots(3, 2, sharex=True, sharey=True)
for i, ax in enumerate(axes.flat[: len(levels)]):
    n_near, cell_m = draw_section_cells(ax, levels[i], reason[i])
    draw_section_contacts(ax)
    ax.set(
        xlim=(0, 1000), ylim=(0, 500), aspect="equal",
        title=f"level {i}: {n_near} cells of {cell_m:g} m cross the section",
    )
fig.supxlabel("x (m)")
fig.supylabel("z (m)")
fig.suptitle(f"Octree cells crossing y = {Y_SECTION_M:g} m, level by level")
# sphinx_gallery_start_ignore
fig.set_size_inches(8, 7.5)  # three rows of 2:1 sections need a taller figure
axes.flat[-1].axis("off")
axes.flat[-1].legend(
    handles=[Patch(color=c, label=r) for r, c in list(REASONS.items())[:4]]
    + [
        plt.Line2D([], [], color="#3d405b", label="contacts (from the meshes)"),
        plt.Line2D([], [], color="k", label="fault"),
    ],
    loc="center", title="why a cell refines",
)
axes[1, 1].xaxis.set_tick_params(labelbottom=True)
# sphinx_gallery_end_ignore

# %%
# One octree, many cell sizes
# ---------------------------
# Level 0 refines everywhere: each 250 m cell reaches a contact or the fault. From
# level 3 on, only cells at contacts are evaluated. Corners cost points: a level
# evaluates them only when a next level or a mesh needs them, so level 4 has none.
# A cell that is not refined is a leaf: its value stands for its whole volume. The
# leaves of all levels tile the extent once; levels 0 and 1 have none. In 3D, with the
# south-east quarter cut away, the smallest leaves trace the fault and the contacts.
#
# ``voxels`` turns cell centers and a cell size into a PyVista grid of boxes.


# %%
def voxels(centers, size, **cell_data):
    """An UnstructuredGrid of axis-aligned cells (m), with the given cell arrays."""
    unit = [[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
    points = (centers[:, None, :] + np.array(unit) * size).reshape(-1, 3)
    cell_ids = np.arange(len(points)).reshape(-1, 8)
    grid = pv.UnstructuredGrid({pv.CellType.VOXEL: cell_ids}, points)
    grid.cell_data.update(cell_data)
    return grid


# %%
# The leaves of every level, each a grid of boxes, and the label of each leaf size.

# %%
leaf_grids, leaf_sizes = [], {}
for i, level in enumerate(levels):
    centers, size = cells(level)
    is_leaf = reason[i] == 3
    leaf_grids.append(voxels(centers[is_leaf], size, level=np.full(is_leaf.sum(), i)))
    if is_leaf.any():
        leaf_sizes[i] = f"{size[0]:.4g} m"

# %%
# Merged, the leaves of all levels fill the extent exactly once. The 3D view cuts the
# south-east quarter away.

# %%
leaves = pv.merge(leaf_grids)
extent_m3 = np.prod(np.diff(CHOICES["extent_m"])[::2])
print(
    f"{leaves.n_cells} leaf cells; their volume {leaves.volume:.4g} m3, "
    f"the extent's {extent_m3:.4g} m3"
)
centers = leaves.cell_centers().points
south_east = (centers[:, 0] > 500.0) & (centers[:, 1] < 500.0)
leaves_cut = leaves.extract_cells(np.flatnonzero(~south_east))

# %%
plotter = pv.Plotter()
# sphinx_gallery_start_ignore
LEAF_BAR = dict(
    title="leaf cell size", n_labels=0, vertical=True, label_font_size=11,
    position_x=0.88, position_y=0.2, width=0.05,
)
# sphinx_gallery_end_ignore
plotter.add_mesh(
    leaves_cut,
    scalars="level", annotations=leaf_sizes, scalar_bar_args=LEAF_BAR,
    cmap=["#cfe2f3", "#f2b705", "#d1495b"],  # levels 2, 3 and 4
    clim=(1.5, len(levels) - 0.5),
    show_edges=True, edge_color="#444444", line_width=0.3, lighting=False,
)
box_and_axes(plotter)
plotter.add_text(
    "Octree leaves (levels 2 to 4), south-east quarter cut away\n"
    "box: 1000 x 1000 x 500 m",
    font_size=11,
)
# sphinx_gallery_start_ignore
plotter.camera_position = [(2300.0, -1500.0, 1500.0), (500.0, 500.0, 220.0), (0, 0, 1)]
plotter.camera.zoom(0.9)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# The cells a surface is built from
# ---------------------------------
# ``number_octree_levels_surface`` names the level the meshes come from, counted from
# 1: here 4, so level 3. Dual contouring places the vertices of a contact in the cells
# of that level whose corners hold both sides of it. The ``lower`` contact separates
# ids 3 and 4. The two counts interact: with meshes on, ``number_octree_levels`` below
# 2 becomes the surface level, and the surface level never exceeds the total.

# %%
probe = type(options)(mesh_extraction=True)  # a fresh EvaluationOptions
rows = []
for set_levels, set_surface in ((1, 4), (5, 4), (3, 5)):
    probe.number_octree_levels = set_levels
    probe.number_octree_levels_surface = set_surface
    rows.append({
        "set levels": set_levels, "set surface": set_surface,
        "used levels": probe.number_octree_levels,
        "used surface": probe.number_octree_levels_surface,
    })
pd.DataFrame(rows)

# %%
# The cells of the surface level whose corners hold both ids 3 and 4:

# %%
surface_level = levels[options.number_octree_levels_surface - 1]
units = at_corners(surface_level.outputs[-1].block, surface_level)
crossed = (units == 3).any(axis=1) & (units == 4).any(axis=1)
centers, size = cells(surface_level)
print(
    f"Level {options.number_octree_levels_surface - 1}: {crossed.sum()} cells hold "
    f"both ids 3 and 4; the lower mesh has {meshes['lower'].n_points} vertices."
)

# %%
# Each vertex of the lower mesh should lie in one of those cells:

# %%
lower_points = meshes["lower"].points
offset = np.abs(lower_points[:, None, :] - centers[crossed][None])  # to cell center (m)
inside = np.all(offset <= size / 2 + 1e-6, axis=2).any(axis=1)
print(
    f"Mesh vertices inside or on one of those cells: {inside.mean():.1%} "
    f"({meshes['lower'].n_points / crossed.sum():.2f} vertices per cell)."
)

# %%
# In 3D: the crossed cells in front of the section, as wireframe boxes colored by the
# fault block at their centers, and the lower mesh clipped at the section.

# %%
out = surface_level.outputs[-1]
fault_block = np.rint(np.asarray(out.faults_block)[out.grid.octree_grid_slice])
crossed_cells = voxels(centers[crossed], size, fault_block=fault_block[crossed])
in_front = crossed_cells.cell_centers().points[:, 1] < Y_SECTION_M
front = crossed_cells.extract_cells(np.flatnonzero(in_front))
lower_front = meshes["lower"].clip("y", origin=(0.0, Y_SECTION_M, 0.0))

# %%
plotter = pv.Plotter()
# sphinx_gallery_start_ignore
FAULT_BAR = dict(title="fault block at the cell center", n_labels=0, label_font_size=12)
# sphinx_gallery_end_ignore
plotter.add_mesh(
    front, scalars="fault_block", cmap=["#1b6ca8", "#d1495b"], clim=(-0.5, 1.5),
    style="wireframe", line_width=1.2, lighting=False,
    annotations={0: "west (0)", 1: "east (1)"}, scalar_bar_args=FAULT_BAR,
)
lower_actor = plotter.add_mesh(lower_front, color=UNITS[3].color, show_edges=True)
# sphinx_gallery_start_ignore
lower_actor.prop.edge_color = "#3d405b"
lower_actor.prop.line_width = 0.5
# sphinx_gallery_end_ignore
box_and_axes(plotter, box=False)
plotter.add_text(
    f"Level-3 cells (31 m) crossed by the lower contact, y < {Y_SECTION_M:g} m,\n"
    "and the lower mesh built in them", font_size=11,
)
# sphinx_gallery_start_ignore
plotter.camera_position = [(800.0, -1150.0, 850.0), (500.0, 250.0, 170.0), (0, 0, 1)]
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Refinement modes
# ----------------
# ``octree_refinement_mode`` also refines the neighbors of each refined cell, so that
# dual contouring finds every cell around a crossed edge. ``FAST`` adds none,
# ``BALANCED`` the six face neighbors, ``PRECISE`` all 26. Support cells are added only
# below the surface level and with meshes on. Here that is the step to level 3, so
# level 4 has the same cells in all three modes.
# With ``BALANCED``, level 3 holds the children of the cells ``FAST`` refines plus the
# children of the support cells: a halo around every contact.

# %%
by_mode, mode_seconds = {"FAST": levels}, {"FAST": total_seconds}
for mode in ("BALANCED", "PRECISE"):
    options.octree_refinement_mode = gp.data.OctreeRefinementMode[mode]
    mode_seconds[mode], by_mode[mode] = timed(model), model.solutions.octrees_output
options.octree_refinement_mode = gp.data.OctreeRefinementMode.FAST
rows = {}
for mode, octree in by_mode.items():
    counts = {f"cells, level {i}": len(cells(lv)[0]) for i, lv in enumerate(octree)}
    rows[mode] = {"time (s)": mode_seconds[mode], **counts}
    rows[mode]["support cells, level 2"] = (refinement_reasons(octree)[2] == 4).sum()
pd.DataFrame.from_dict(rows, orient="index").round({"time (s)": 2})

# %%
# Each level-2 cell that ``BALANCED`` refines has eight children at level 3. A child
# is a support cell when its parent refined only because of the mode.

# %%
balanced = by_mode["BALANCED"]
level3 = balanced[3]
parents = np.flatnonzero(np.asarray(level3.grid.octree_grid.active_cells))  # in order
is_support = refinement_reasons(balanced)[2][parents] == 4
support = np.repeat(is_support, 8)  # eight children each
centers3, size3 = cells(level3)
front = centers3[:, 1] < Y_SECTION_M
support_cells = voxels(centers3[front], size3, origin=support[front].astype(int))

# %%
# In 3D, the level-3 cells in front of the section: support cells against the cells
# ``FAST`` refines too.

# %%
plotter = pv.Plotter()
# sphinx_gallery_start_ignore
SUPPORT_BAR = dict(title="level-3 cells", n_labels=0, label_font_size=12)
# sphinx_gallery_end_ignore
plotter.add_mesh(
    support_cells, scalars="origin", scalar_bar_args=SUPPORT_BAR,
    annotations={0: "refined by FAST too", 1: "support cells"},
    cmap=["#cfd8dc", REASONS["support (refinement mode)"]], clim=(-0.5, 1.5),
    show_edges=True, edge_color="#444444", line_width=0.3, lighting=False,
)
box_and_axes(plotter)
plotter.add_text(
    f"BALANCED: level-3 cells (31 m) with y < {Y_SECTION_M:g} m\n"
    "box: 1000 x 1000 x 500 m", font_size=11,
)
# sphinx_gallery_start_ignore
plotter.camera_position = [(1900.0, -1400.0, 1300.0), (500.0, 300.0, 230.0), (0, 0, 1)]
plotter.camera.zoom(0.85)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Cost against the number of levels
# ---------------------------------
# A regular grid with the same finest cells is a second model with ``resolution`` set.
# The sweep turns meshes off, so it times evaluation only. First the octree, with 1 to
# 5 levels:

# %%
options.mesh_extraction = False
sweep = {}
for n in range(1, 6):
    options.number_octree_levels = n
    seconds = timed(model)
    sweep_levels = model.solutions.octrees_output
    sweep[n] = {
        "finest grid": tuple(int(v) for v in sweep_levels[-1].grid.octree_grid_shape),
        "octree points": sum(len(cells(lv)[0]) + n_corners(lv) for lv in sweep_levels),
        "octree (s)": seconds,
    }

# %%
# Then a regular grid with the same finest cells, from 2 levels on:

# %%
for n in range(2, 6):
    dense = build(resolution=list(sweep[n]["finest grid"]))
    dense_options = dense.interpolation_options.evaluation_options
    dense_options.mesh_extraction = False
    dense_options.number_octree_levels = 1  # the regular grid only
    sweep[n]["grid points"] = int(np.prod(sweep[n]["finest grid"]))
    sweep[n]["grid (s)"] = timed(dense)
costs = pd.DataFrame.from_dict(sweep, orient="index").rename_axis("levels")
costs.astype({"grid points": "Int64"}).round(2)

# %%
# Do the two give the same lithology, and how did the octree grow from level 3 to 4?

# %%
same = (dense.solutions.raw_arrays.lith_block.reshape(lith.shape) == lith).mean()
growth = len(cells(levels[4])[0]) / len(cells(levels[3])[0])
print(
    f"Lithology of the 5-level octree equal to the {sweep[5]['finest grid']} grid in "
    f"{same:.2%} of cells; cells from level 3 to 4 grew x{growth:.1f}."
)

# %%
# Points evaluated and run time against the number of levels, both on log axes.

# %%
fig, axes = plt.subplots(1, 2)
for kind, label, color in (
    ("octree", "octree (centers + corners)", "#1b6ca8"),
    ("grid", "regular grid, same finest cell", "#d1495b"),
):
    axes[0].plot(costs.index, costs[f"{kind} points"], "o-", color=color, label=label)
    axes[1].plot(costs.index, costs[f"{kind} (s)"], "o-", color=color, label=label)
axes[0].set(yscale="log", xlabel="number_octree_levels", ylabel="points evaluated")
axes[0].set_title("Points evaluated")
axes[1].set(yscale="log", xlabel="number_octree_levels", ylabel="run time (s)")
axes[1].set_title("Run time (meshes off)")
fig.suptitle("Cost of the octree and of a regular grid with the same finest cells")
# sphinx_gallery_start_ignore
for ax in axes:
    ax.set_xticks(costs.index)
    ax.legend(loc="upper left")
# sphinx_gallery_end_ignore

# %%
# On this small model the octree saves little: nine points per cell offset its fewer
# cells, and up to 4 levels it evaluates more points than the grid. The growth rate is
# the point. Each level multiplies the regular grid by eight. From level 3 to 4 the
# octree grew about four times, as a surface's area in cells does. Both give the same
# lithology.

# %%
# Choices made here
# -----------------
# * One normal fault and two horizons in a 1000 x 1000 x 500 m box, built in the page.
# * 5 octree levels (15.6 m finest cells), meshes from level 3 (surface level 4),
#   ``FAST`` refinement and the default ``octree_min_level`` of 2.
# * The sweep stops at 5 levels to keep the page's run time short.

# %%
# With real data
# --------------
# * Larger models have more volume away from contacts, so the octree saves more there.
# * A unit thinner than a level-2 cell can hide between corners and never refine.
#   Raise ``octree_min_level`` for thin units, or check the lithology on a regular grid.
# * Curvature refinement (``octree_curvature_threshold``, between 0 and 1) is off by
#   default and also needs ``compute_scalar_gradient``.
# * The next page builds surface meshes on the octree:
#   :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`.

# %%
# Exercises
# ---------
# * Set ``octree_min_level = 3``. How many cells does level 3 evaluate, and how much
#   longer does the run take?
# * Set ``deduplicate_octree_corners = True`` and rerun the sweep. How much of the run
#   time did the repeated corners cost?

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

rows = {}
for package in ("gempy", "gempy_engine", "numpy", "matplotlib", "pyvista"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, "__file__", None)
    imported = getattr(module, "__version__", "?") if module else "not imported"
    folder = str(Path(source).parent) if source else "no file"
    rows[package] = (installed, imported, folder)
pd.DataFrame(rows, index=["installed metadata", "imported", "folder"]).T

# sphinx_gallery_thumbnail_number = 3
