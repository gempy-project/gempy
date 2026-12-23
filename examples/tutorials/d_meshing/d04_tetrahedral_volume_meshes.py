"""
Tetrahedral volume meshes
=========================

A simulation, a geomechanical study or a check of unit volumes needs closed volumes, not
surfaces. This page builds a conforming tetrahedral mesh of the copper model, step by
step. A background grid is cut by the fault, then by the horizons, then optionally
improved by MMG. Every tetrahedron knows its unit and fault block. The mesh therefore
gives domain volumes to check a block model against.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 30 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[volume-mesh,resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (``volume_mesh``, the synthetic copper
   project and its block model), ``mmgpy`` (MMG3D remeshing, optional:
   ``remesh=False`` works without it), ``pyvista`` (3D figures and VTK export),
   ``matplotlib`` (figures)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py` extracts the surfaces of a
   model; :ref:`sphx_glr_tutorials_d_meshing_c03_watertight_and_joint_meshes.py` closes
   them into shells at a vertical fault. This page meshes the volumes between them instead.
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
import tempfile
from pathlib import Path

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

# sphinx_gallery_start_ignore
# 3D scaffolding: cameras, labels, titles and tetrahedra coloured by unit.


def frame(plotter, position, focus, zoom=1.0):
    """Look from ``position`` towards ``focus``, fit the scene, then zoom."""
    plotter.camera_position = [position, focus, (0, 0, 1)]
    plotter.reset_camera()
    plotter.camera.zoom(zoom)


def label(plotter, points, texts, size=12):
    """Add white-backed text labels at 3D points."""
    plotter.add_point_labels(
        np.atleast_2d(np.asarray(points, dtype=float)),
        texts,
        font_size=size,
        text_color="k",
        shape_color="w",
        shape_opacity=0.85,
        show_points=False,
        always_visible=True,
    )


def add_title(plotter, text, size=11):
    """Add a small title along the upper edge of the active panel."""
    plotter.add_text(text, position="upper_edge", font_size=size)


def add_tets(plotter, tets_grid, unit_names):
    """Add tetrahedra coloured by unit, with thin edges and no scalar bar."""
    plotter.add_mesh(
        tets_grid,
        scalars="unit",
        cmap=[colors[n] for n in unit_names],
        clim=[-0.5, 2.5],
        show_edges=True,
        line_width=0.3,
        show_scalar_bar=False,
    )


def back_half(plotter, m, title, unit_names):
    """Tetrahedra of ``m`` behind y = 22 m, coloured by unit, seen from the front."""
    half = to_pyvista(m)[0].clip("y", origin=(0, 22, 0), invert=False, crinkle=True)
    add_tets(plotter, half, unit_names)
    add_title(plotter, f"{title}: {len(m.tetrahedra)} tetrahedra")


# sphinx_gallery_end_ignore

# %%
# The plugin modules: the copper project and the mesher, then its building blocks and
# quality tools.

# %%
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    DOMAIN_COLORS, EAST, WEST, copper_project,
)
from gempy_plugins.volume_mesh import (
    compute_volume_mesh, to_pyvista, volume_mesh_from_evaluator, write_volume_mesh,
)
from gempy_plugins.volume_mesh.background_grid import background_shape, kuhn_grid
from gempy_plugins.volume_mesh.export import to_unstructured_grid
from gempy_plugins.volume_mesh.field_cut import cut_field_volumes
from gempy_plugins.volume_mesh.quality import dihedral_angles, quality_report

# %%
# The copper project, computed up to its block model, and GemPy's colour of each
# element:

# %%
project = copper_project(upto="block_model")
geo_model, block_model = project.geo_model, project.block_model
extent = np.asarray(geo_model.grid.regular_grid.extent, dtype=float)
colors = {e.name: e.color for e in geo_model.structural_frame.structural_elements}
print(f"elements {project.units}; extent (m) {extent.tolist()}")

# %%
# The choices of this page, in one place:

# %%
CELLS = 12_000  # background cubes of the main mesh
SNAP = 0.15  # fraction of an edge within which a surface moves onto a vertex
MMG_SETTINGS = [(1e-3, 1.4), (1e-3, 2.3), (1e-2, 1.4)]  # (hausd, hgrad) compared below
DEMO_CUBES = 5000  # coarser background grid for the step-by-step cut
THROW_M = 12.0  # drop of the east block in the throw comparison
pd.Series(
    dict(
        CELLS=CELLS,
        DEMO_CUBES=DEMO_CUBES,
        SNAP=SNAP,
        THROW_M=THROW_M,
        MMG_settings_hausd_hgrad=str(MMG_SETTINGS),
    ),
    name="value",
).to_frame()

# %%
# The Kuhn background grid
# ------------------------
# The mesher fills the box with cubes and splits each cube into six tetrahedra. All six
# share the cube diagonal from corner 000 to corner 111. Neighbouring cubes then agree
# on every face, so the grid is conforming before any cut.

# %%
toy_nodes, toy_tets = kuhn_grid([0, 2, 0, 1, 0, 1], (2, 1, 1))  # two unit cubes
toy_angles = np.unique(np.round(dihedral_angles(toy_nodes, toy_tets)))
print(f"{len(toy_tets)} tetrahedra in 2 cubes; dihedral angles (deg): {toy_angles}")
toy = to_unstructured_grid(toy_nodes, toy_tets)

# %%
# The six tetrahedra of the first cube, each pulled away from the cube centre:

# %%
first_cube = np.flatnonzero(toy_nodes[toy_tets].mean(axis=1)[:, 0] < 1)  # its 6 tets
pulled_apart = []
for i in first_cube:
    shift = (toy_nodes[toy_tets[i]].mean(axis=0) - 0.5) * 2.2  # away from the centre
    pulled_apart.append(to_unstructured_grid(toy_nodes + shift, toy_tets[[i]]))

# %%
# Left, the two cubes with their shared diagonal in red. Right, the six tetrahedra of
# one cube, pulled apart.

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(900, 450))
plotter.add_mesh(toy.extract_all_edges(), color="k", line_width=1.5)
for start in (0, 1):
    diagonal_line = pv.Line((start, 0, 0), (start + 1, 1, 1))
    plotter.add_mesh(diagonal_line, color="crimson", line_width=6)
add_title(plotter, "Two cubes, 12 tetrahedra (edges)")
plotter.subplot(0, 1)
for k, piece in enumerate(pulled_apart):
    plotter.add_mesh(piece, color=plt.cm.tab10(k)[:3], show_edges=True)
add_title(plotter, "6 tetrahedra of one cube")
# sphinx_gallery_start_ignore
plotter.subplot(0, 0)
label(plotter, [(0.5, 0.5, 0.5), (1.5, 0.5, 0.5)], ["000-111 diagonal"] * 2, size=10)
frame(plotter, (3.6, -3.2, 2.4), (1, 0.5, 0.5), 0.95)
plotter.subplot(0, 1)
frame(plotter, (3.4, -2.6, 2.2), (0.5, 0.5, 0.5), 1.0)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# On the copper model the cubes are close to 4.4 m. ``background_shape`` picks the grid
# for a requested number of cubes. Before any cut, every angle lies between 44 and 90
# degrees: there are no slivers yet.

# %%
shape = background_shape(extent, DEMO_CUBES)
nodes, tets = kuhn_grid(extent, shape)
diagonals = nodes[tets[:, 3]] - nodes[tets[:, 0]]  # the cube diagonals
longest = np.linalg.norm(diagonals, axis=1).max()
cube_m = np.round((extent[1::2] - extent[::2]) / shape, 2)
print(
    f"grid {shape.tolist()} cubes of {cube_m} m: {len(tets)} tetrahedra; "
    f"longest edge {longest:.2f} m"
)
pd.Series(quality_report(nodes, tets), name="background grid").round(3).to_frame()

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


def block_fields(points, stacks, sides):
    return evaluator(points, stacks, fault_sides=sides)


# %%
# ``cut_grid`` runs one full cut of the background grid for given isovalues and snap.

# %%
def cut_grid(isovalues, snap):
    return cut_field_volumes(
        nodes,
        tets,
        fault_values=evaluator.fault_values,
        stack_isovalues=isovalues,
        block_fields=block_fields,
        fault_stacks=evaluator.fault_stacks,
        snap=snap,
    )


# %%
# Two stages: the fault alone, then the fault and the horizons. The table lists each
# pass of the second stage.

# %%
levels = evaluator.stack_isovalues
fault_only = [lv if g in evaluator.fault_stacks else [] for g, lv in enumerate(levels)]
stages = {
    "fault": cut_grid(fault_only, SNAP),
    "fault and horizons": cut_grid(levels, SNAP),
}

# %%
# The passes of the second stage, one row each:

# %%
passes = []
for p in stages["fault and horizons"].stats["passes"]:
    kind, level = p["surface"][0], p["surface"][1]
    passes.append(
        {
            "surface": "fault" if kind == "fault" else f"horizon, level {level:.3f}",
            "inserted vertices": p["points"],
            "tetrahedra": p["tets"],
        }
    )
pd.DataFrame(passes).set_index("surface")

# %%
# Each tetrahedron of the final cut gets its unit from the fields at its centroid (0, 1
# and 2 for the three units):

# %%
cut = stages["fault and horizons"]
centroids = cut.nodes[cut.tetrahedra].mean(axis=1)
sides = cut.block_sides[cut.blocks].T
_, interval = evaluator.classify_units(centroids, fault_sides=sides)  # 0, 1, 2 = units


def stage_grid(stage, values):
    return to_unstructured_grid(stage.nodes, stage.tetrahedra, dict(c=values))


# %%
# The three stages to draw: the background grid, the fault cut coloured by fault
# block, and the horizon cuts coloured by unit:

# %%
fault_cut = stages["fault"]
block_colors = ["#9ecae1", "#fdae6b"]
background = to_unstructured_grid(nodes, tets, dict(c=np.zeros(len(tets))))
views = [
    ("background grid", background, ["#d9d9d9"]),
    ("after the fault cut", stage_grid(fault_cut, fault_cut.blocks), block_colors),
    (
        "after the horizon cuts",
        stage_grid(cut, interval),
        [colors[n] for n in ("upper", "lower", "basement")],
    ),
]

# %%
# The cut seen from inside: a window around the fault, behind y = 22 m. Each panel adds
# one step. The cuts insert rows of new vertices along the fault and the two horizons;
# the rest of the grid keeps its regular pattern.

# %%
plotter = pv.Plotter(shape=(1, 3), window_size=(1200, 520))
for column, (title, grid, cmap) in enumerate(views):
    plotter.subplot(0, column)
    window = grid.clip_box([36, 64, 22, 40, 36, 88], invert=False, crinkle=True)
    clim = [-0.5, len(cmap) - 0.5]
    plotter.add_mesh(window, scalars="c", cmap=cmap, clim=clim, show_edges=True,
                     show_scalar_bar=False)
    add_title(plotter, title)
# sphinx_gallery_start_ignore
for column, items in {
    1: [((42, 22, 80), "west block"), ((58, 22, 80), "east block")],
    2: [((40, 22, 84), "upper"), ((40, 22, 62), "lower"), ((40, 22, 40), "basement")],
}.items():
    plotter.subplot(0, column)
    label(plotter, [p for p, _ in items], [t for _, t in items], size=11)
plotter.subplot(0, 0)
frame(plotter, (50, -60, 75), (50, 22, 62), 1.25)
plotter.link_views()
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Snapping removes most slivers
# -----------------------------
# A level that crosses an edge very close to a vertex cuts a sliver: a flat
# tetrahedron with a tiny dihedral angle. ``snap`` moves such a crossing onto the vertex
# instead. The surface then shifts by at most ``snap`` times the edge length; the table
# bounds it with the longest edge. The shift also changes unit volumes, so the table
# adds the ``lower`` unit's volume.

# %%
def lower_volume(cut_mesh):
    """Volume (m3) of the tetrahedra whose centroid lies in the ``lower`` unit."""
    centres = cut_mesh.nodes[cut_mesh.tetrahedra].mean(axis=1)
    fault_sides = cut_mesh.block_sides[cut_mesh.blocks].T
    _, units = evaluator.classify_units(centres, fault_sides=fault_sides)
    volumes = to_unstructured_grid(cut_mesh.nodes, cut_mesh.tetrahedra)
    return volumes.compute_cell_sizes()["Volume"][units == 1].sum()


# %%
# One full cut of the coarse grid per snap value, with its quality report and the
# ``lower`` unit's volume:

# %%
SNAPS = (0.0, 0.05, 0.15, 0.3)
sweep, lower_m3 = {}, {}
for snap in SNAPS:
    trial = cut_grid(evaluator.stack_isovalues, snap)
    sweep[snap] = quality_report(trial.nodes, trial.tetrahedra)
    lower_m3[snap] = lower_volume(trial)

# %%
# The sweep as a table, with the poorly shaped tetrahedra as counts:

# %%
quality = pd.DataFrame(sweep).T
n_tets = quality["tetrahedra"]
snap_table = pd.DataFrame(
    {
        "tetrahedra": n_tets.astype(int),
        "min dihedral < 5 deg": (quality["below_5"] * n_tets).round().astype(int),
        "min dihedral < 10 deg": (quality["below_10"] * n_tets).round().astype(int),
        "max dihedral > 165 deg": (quality["above_165"] * n_tets).round().astype(int),
        "min angle (deg)": quality["min_dihedral"].round(4),
        "shift bound (m)": (quality.index * longest).round(2),
        "lower unit (m3)": pd.Series(lower_m3).round(0),
    }
).rename_axis("snap")
snap_table

# %%
# How many slivers remain with the main ``SNAP``, and where they sit:

# %%
slivers = dihedral_angles(cut.nodes, cut.tetrahedra).min(axis=1) < 5
near_fault = np.mean(np.abs(centroids[slivers, 0] - 50) < 3)
print(
    f"snap {SNAP}: {slivers.sum()} tetrahedra below 5 deg, "
    f"{near_fault:.0%} of them within 3 m of the fault plane x = 50 m"
)

# %%
# The poorly shaped tetrahedra of the table, and the change in the ``lower`` unit's
# volume, against the snap:

# %%
fig, (ax, ax_v) = plt.subplots(1, 2)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4)  # two panels with long titles need a wider figure
# sphinx_gallery_end_ignore
poor = ["min dihedral < 5 deg", "min dihedral < 10 deg", "max dihedral > 165 deg"]
for column in poor:
    ax.plot(SNAPS, snap_table[column], "o-", label=column)
ax.set(xlabel="snap (fraction of an edge)", ylabel="number of tetrahedra", yscale="log")
ax.set_title(f"Poorly shaped tetrahedra ({len(tets)} before the cut)")
ax.legend()
change = [100 * (lower_m3[s] / lower_m3[0.0] - 1) for s in SNAPS]
ax_v.plot(SNAPS, change, "o-", color="k")
ax_v.axhline(0, color="grey", lw=0.8)
ax_v.set(xlabel="snap (fraction of an edge)", ylabel="change from snap = 0 (%)")
ax_v.set_title(f"Volume of the lower unit (snap = 0: {lower_m3[0.0]:,.0f} m3)")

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
fields = {}
for f in dataclasses.fields(mesh):
    value = getattr(mesh, f.name)
    if isinstance(value, np.ndarray):
        fields[f.name] = f"array {value.shape} {value.dtype}"
    elif f.name in ("complex", "report"):
        fields[f.name] = type(value).__name__
    else:
        fields[f.name] = str(value)
pd.Series(fields, name="value").to_frame()

# %%
# The unit ids, the report keys and the background grid of this mesh:

# %%
unit_ids = dict(zip(mesh.unit_names, mesh.unit_ids.tolist()))
cube_m = np.round((extent[1::2] - extent[::2]) / mesh.report["background_shape"], 2)
pd.Series(
    {
        "unit ids": str(unit_ids),
        "report keys": str(list(mesh.report)),
        "background": f"{mesh.report['background_shape']} cubes of {cube_m} m",
    },
    name="value",
).to_frame()

# %%
# Units and fault blocks in 3D
# ----------------------------
# ``to_pyvista`` returns the tetrahedra with ``unit``, ``unit_id`` and ``block`` cell
# arrays. Pulling the pieces apart shows the six (unit, fault block) regions. The two
# regions of the ``lower`` unit are the series' two mineralised domains.

# %%
grid, boundary = to_pyvista(mesh)
centres = grid.cell_centers().points
n_blocks = len(mesh.block_sides)
block_x = [centres[mesh.tet_blocks == b, 0].mean() for b in range(n_blocks)]
west_block = int(np.argmin(block_x))

# %%
# Each (unit, fault block) piece is moved 15 m west or east, and 30 m apart per unit
# in z:

# %%
plotter = pv.Plotter(window_size=(900, 650))
pieces = []
for u, name in enumerate(mesh.unit_names):
    for b in range(n_blocks):
        side = "west" if b == west_block else "east"
        cells_ub = np.flatnonzero((mesh.tet_units == u) & (mesh.tet_blocks == b))
        domain = DOMAIN_COLORS[WEST if side == "west" else EAST]
        color = domain if name == "lower" else colors[name]
        offset = (-15 if side == "west" else 15, 0, 30 * (1 - u))
        piece = grid.extract_cells(cells_ub).translate(offset)
        plotter.add_mesh(piece, color=color)
        pieces.append((piece, f"{name}, {side} block"))
add_title(plotter, "Exploded (unit, fault block) regions")
# sphinx_gallery_start_ignore
for piece, text in pieces:
    label(plotter, piece.center + np.array([0, -20, 0]), [text], size=11)
frame(plotter, (-110, -230, 140), (50, 20, 50), 1.0)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Boundary triangles carry a ``kind``. ``interface`` separates units, ``fault`` is a
# fault face between different units and ``fault_internal`` a fault face inside one
# unit. ``extent`` is the model box. This fault has no throw, so nearly all fault faces
# are ``fault_internal``. The ``fault`` triangles are thin strips (red lines) where a
# horizon meets the fault: the small step between the two blocks' horizons.

# %%
counts = mesh.report["complex"]["patch_counts"]
kinds = boundary.cell_data["kind"]
steps = boundary.extract_cells(np.flatnonzero(kinds == "fault"))
fault_z = np.unique(np.round(steps.cell_centers().points[:, 2]))
print(f"'fault' triangles: {steps.area:.2f} m2 in total, at z = {fault_z} m")
pd.Series(counts, name="boundary triangles").to_frame()

# %%
# One colour per kind; the model box and the internal fault faces are drawn
# see-through:

# %%
KIND_COLORS = {
    "interface": "#c98a00",
    "fault": "crimson",
    "fault_internal": "#4c72b0",
    "extent": "#808080",
}
OPACITY = {"extent": 0.12, "fault_internal": 0.6}
box = " x ".join(f"{v:g}" for v in extent[1::2] - extent[::2])

# %%
# All boundary triangles by kind, with the ``fault`` strips outlined in red:

# %%
plotter = pv.Plotter(window_size=(1000, 650))
for kind, color in KIND_COLORS.items():
    faces = boundary.extract_cells(np.flatnonzero(kinds == kind))
    opacity, text = OPACITY.get(kind, 1.0), f"{kind} ({counts[kind]})"
    plotter.add_mesh(faces, color=color, opacity=opacity, label=text)
plotter.add_mesh(steps.extract_all_edges(), color="crimson", line_width=5)
add_title(plotter, f"Boundary triangles by kind; box {box} m")
# sphinx_gallery_start_ignore
plotter.add_legend(bcolor="w", size=(0.24, 0.14), loc="upper left", face="rectangle")
frame(plotter, (-70, -150, 130), (50, 20, 50), 0.85)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# A fault with throw
# ------------------
# :ref:`sphx_glr_tutorials_d_meshing_c03_watertight_and_joint_meshes.py` drops the east
# block by 12 m and moves four horizon contacts off the fault, to x = 45 m. We do the
# same but keep the fault at x = 50 m. The mesher, cubes and snap are unchanged. The
# figure shows a window behind y = 22 m, with the east block pulled 10 m east.

# %%
thrown = copy.deepcopy(geo_model)
points = thrown.structural_frame.surface_points_copy.df
fault_id = thrown.structural_frame.element_name_id_map["fault"]
horizon = (points.id != fault_id).to_numpy()
east = np.where(horizon & (points.X > 50))[0]
on_fault = np.where(horizon & (points.X == 50))[0]
gp.modify_surface_points(thrown, slice=east, Z=points.Z.to_numpy()[east] - THROW_M)
gp.modify_surface_points(thrown, slice=on_fault, X=45.0)  # contacts off the fault
print(
    f"{len(east)} horizon points lowered by {THROW_M:g} m, "
    f"{len(on_fault)} moved from x = 50 m to x = 45 m"
)

# %%
# The thrown model is meshed with the same settings, and the interfaces are read 3 m
# west and east of the fault.

# %%
thrown_mesh = compute_volume_mesh(thrown, cells=CELLS, snap=SNAP, remesh=False)


def interface_heights(m):
    """Median z (m) of each interface 3 m west and east of the fault."""
    faces = to_pyvista(m)[1]
    at, surface = faces.cell_centers().points, faces.cell_data["surface"]
    is_interface = faces.cell_data["kind"] == "interface"
    heights = {}
    for k in (1, 2):
        pick = is_interface & (surface == k)
        heights[m.surface_names[k]] = [
            np.median(at[pick & (np.abs(at[:, 0] - x) < 3), 2]) for x in (47, 53)
        ]
    return heights


# %%
# Quality, ``fault`` triangles, the ``lower`` unit's volume and the interface heights
# of both meshes:

# %%
rows = []
for text, m in (("no throw", mesh), ("12 m throw", thrown_mesh)):
    q = m.report["quality"]
    row = {
        "model": text,
        "min angle (deg)": round(q["min_dihedral"], 4),
        "below 5 deg (%)": round(100 * q["below_5"], 2),
        "fault triangles": m.report["complex"]["patch_counts"]["fault"],
        "lower unit (m3)": round(m.unit_volumes[m.units[1]]),
    }
    for name, (west_z, east_z) in interface_heights(m).items():
        row[f"{name}, z west / east (m)"] = f"{west_z:.1f} / {east_z:.1f}"
    rows.append(row)
pd.DataFrame(rows).set_index("model")

# %%
# ``window_blocks`` cuts out the window behind y = 22 m and pulls the east block 10 m
# east:

# %%
def window_blocks(m):
    """Tetrahedra of ``m`` behind y = 22 m near the fault, east block pulled east."""
    box = [30, 70, 22, 40, 20, 100]
    window = to_pyvista(m)[0].clip_box(box, invert=False, crinkle=True)
    west = window.cell_centers().points[:, 0] < 50
    west_part = window.extract_cells(np.flatnonzero(west))
    east_part = window.extract_cells(np.flatnonzero(~west)).translate((10, 0, 0))
    return west_part, east_part


# %%
# Both meshes side by side, with their ``fault`` triangles in red:

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(1100, 560))
for column, (title, m) in enumerate((("No throw", mesh), ("12 m throw", thrown_mesh))):
    plotter.subplot(0, column)
    for part in window_blocks(m):
        add_tets(plotter, part, m.unit_names)
    faces = to_pyvista(m)[1]
    steps_m = faces.extract_cells(np.flatnonzero(faces.cell_data["kind"] == "fault"))
    step_slice = steps_m.clip("y", origin=(0, 22, 0), invert=False)
    plotter.add_mesh(step_slice.translate((0.2, 0, 0)), color="crimson")
    add_title(plotter, f"{title}: {steps_m.n_cells} 'fault' triangles (red)")
# sphinx_gallery_start_ignore
for column in (0, 1):
    plotter.subplot(0, column)
    label(plotter, [(36, 22, 90), (36, 22, 61), (36, 22, 30)], mesh.unit_names, size=11)
    frame(plotter, (150, -120, 95), (56, 31, 60), 0.95)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# The throw is kept: each horizon sits about 12 m lower east of the fault. The 'fault'
# triangles now cover the whole step, and the share below 5 degrees drops from 0.44 % to
# 0.03 %. With no throw the two blocks' horizons meet the fault face at nearly the same
# height. Its 83 'fault' triangles are strips too thin to see in the left panel. That
# zero-throw case, used in the rest of this page and the resource series, is the worst
# case for slivers.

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
results = {"cut, no remesh": (mesh, None)}
for hausd, hgrad in MMG_SETTINGS:
    remeshed_mesh = compute_volume_mesh(
        geo_model, cells=CELLS, snap=SNAP, remesh=True, hausd=hausd, hgrad=hgrad
    )
    results[f"hausd={hausd:g}, hgrad={hgrad:g}"] = (remeshed_mesh, hausd * diagonal)


# %%
# ``mesh_row`` reads one row of the comparison from the report of a mesh:

# %%
def mesh_row(m, hausd_m):
    """One row of the comparison: quality report, hausd, volume change and time."""
    q = m.report["quality"]
    return {
        "tetrahedra": q["tetrahedra"],
        "shape median": round(q["shape_median"], 3),
        "min < 5 (%)": round(100 * q["below_5"], 2),
        "max > 165 (%)": round(100 * q["above_165"], 2),
        "min (deg)": round(q["min_dihedral"], 4),
        "max (deg)": round(q["max_dihedral"], 2),
        "hausd (m)": None if hausd_m is None else round(hausd_m, 2),
        "volume change": f"{m.report['unit_volume_change']:.1e}",
        "remesh (s)": round(m.report["seconds"].get("remesh", 0.0), 1),
    }


# %%
# The cut mesh and the three MMG settings:

# %%
pd.DataFrame({text: mesh_row(m, h) for text, (m, h) in results.items()}).T

# %%
# The smallest dihedral angle of every tetrahedron, per mesh, as histograms:

# %%
fig, axes = plt.subplots(1, 2)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.8)  # two panels and a four-column legend need the width
# sphinx_gallery_end_ignore
for text, (m, _) in results.items():
    low = dihedral_angles(m.nodes, m.tetrahedra).min(axis=1)
    step = dict(histtype="step", lw=1.8)
    axes[0].hist(low, bins=np.linspace(0, 75, 31), label=f"{text} ({len(low)})", **step)
    axes[1].hist(low, bins=np.linspace(0, 10, 21), **step)
for ax, title in zip(axes, ("All tetrahedra", "The tail below 10 deg")):
    ax.set(
        xlabel="smallest dihedral angle of the tetrahedron (deg)",
        ylabel="number of tetrahedra",
        yscale="log",
        title=title,
    )
fig.legend(title="mesh (tetrahedra)", loc="outside lower center", ncol=4)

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
key = f"hausd={MMG_SETTINGS[0][0]:g}, hgrad={MMG_SETTINGS[0][1]:g}"
remeshed = results[key][0]
interfaces = boundary.extract_cells(np.flatnonzero(kinds == "interface"))
fault_plane = pv.Plane(center=(50, 20, 50), direction=(1, 0, 0), i_size=100, j_size=40)
panels = (("cut", mesh), ("after MMG", remeshed))

# %%
# Top row: the slivers among the horizons and the fault plane. Bottom row: the back
# half of each mesh:

# %%
plotter = pv.Plotter(shape=(2, 2), window_size=(1100, 1000))
for column, (title, m) in enumerate(panels):
    plotter.subplot(0, column)
    low = dihedral_angles(m.nodes, m.tetrahedra).min(axis=1)
    plotter.add_mesh(interfaces, color=KIND_COLORS["interface"], opacity=0.25)
    plotter.add_mesh(fault_plane, color=KIND_COLORS["fault_internal"], opacity=0.2)
    slivers_m = to_unstructured_grid(m.nodes, m.tetrahedra[low < 5])
    plotter.add_mesh(slivers_m, color="crimson")
    plotter.add_mesh(pv.Box(extent), style="wireframe", color="k")
    add_title(plotter, f"{title}: {np.sum(low < 5)} below 5 deg (red)")
    plotter.subplot(1, column)
    back_half(plotter, m, title, m.unit_names)
# sphinx_gallery_start_ignore
for column in (0, 1):
    plotter.subplot(0, column)
    label(plotter, [(5, 20, 62), (50, 0, 20)], ["horizons", "fault plane"], size=11)
    frame(plotter, (-60, -110, 150), (50, 20, 55), 0.95)
    plotter.subplot(1, column)
    label(plotter, [(8, 22, 92), (8, 22, 60), (8, 22, 25)], mesh.unit_names, size=11)
    frame(plotter, (50, -150, 50), (50, 22, 50), 1.2)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Meshing a window with an evaluator you already have
# ---------------------------------------------------
# ``volume_mesh_from_evaluator`` takes any prepared evaluator and any box in its
# coordinates. Here it meshes a window around the fault with no new solve: the same
# number of cubes, so they are smaller. Without the engine's unit values, ``unit_ids``
# stay -1; the names come from the full mesh.

# %%
window = np.array([30.0, 70.0, 0.0, 40.0, 30.0, 100.0])
local = volume_mesh_from_evaluator(
    evaluator, window, cells=CELLS, snap=SNAP, remesh=False
)
local.report["coordinates"] = "model"  # a world-coordinate evaluator

# %%
# The window mesh in numbers, with the sum of its unit volumes against the volume of
# the window:

# %%
names = dict(zip(mesh.units, mesh.unit_names))
size = window[1::2] - window[::2]
summary = {
    "unit_ids": str(local.unit_ids),
    "cubes (m)": str(np.round(size / local.report["background_shape"], 2)),
    "sum of unit volumes (m3)": round(sum(local.unit_volumes.values()), 1),
    "window volume (m3)": round(np.prod(size), 1),
}
for u, v in local.unit_volumes.items():
    summary[f"{names[u]} volume (m3)"] = round(v)
pd.Series(summary, name="window mesh").to_frame()

# %%
# The back half of the full mesh and of the window mesh, with the window outlined in
# red:

# %%
plotter = pv.Plotter(shape=(1, 2), window_size=(1100, 520))
for column, (title, m) in enumerate((("full model", mesh), ("window", local))):
    plotter.subplot(0, column)
    back_half(plotter, m, title, [names[u] for u in m.units])
    plotter.add_mesh(pv.Box(window), style="wireframe", color="crimson", line_width=3)
# sphinx_gallery_start_ignore
plotter.subplot(0, 0)
frame(plotter, (50, -150, 50), (50, 22, 50), 1.2)
plotter.link_views()
# sphinx_gallery_end_ignore
plotter.show()

# %%
# What the mesh means for a resource estimate
# -------------------------------------------
# The mesh splits the units at the fault plane x = 50 m. The block model of the series
# splits them at the cell face x = 52 m, its fault-block boundary. A 2 m slab therefore
# moves from the east to the west domain. The unit totals differ by 0.4 to 1.1 %. The
# block model is not the reference here: with one sample per cell it is the least
# accurate support, as :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py`
# shows. The last column repeats the mesh with ``snap = 0``, to separate the snap from
# the mesh.

# %%
def domain_volumes(m):
    """Mesh volume (m3) of each (unit, west/east fault block)."""
    tets_grid = to_pyvista(m)[0]
    sizes = tets_grid.compute_cell_sizes()["Volume"]
    x = tets_grid.cell_centers().points[:, 0]
    block_x = [x[m.tet_blocks == b].mean() for b in range(len(m.block_sides))]
    west = int(np.argmin(block_x))
    return {
        (u, side): sizes[(m.tet_units == u) & (m.tet_blocks == b)].sum()
        for u in range(len(m.units))
        for side, b in (("west", west), ("east", 1 - west))
    }


# %%
# The domain volumes of the main mesh, of a mesh with ``snap = 0`` and of the block
# model:

# %%
meshed = domain_volumes(mesh)
snap_zero = compute_volume_mesh(geo_model, cells=CELLS, snap=0.0, remesh=False)
unsnapped = domain_volumes(snap_zero)
compare = {}
for u, name in enumerate(mesh.unit_names):
    unit_id = int(mesh.unit_ids[u])
    sides = {}
    for side, fault_block in (("west", 0), ("east", 1)):
        fraction = block_model.volume_fraction[(unit_id, fault_block)].sum()
        in_cells = fraction * block_model.cell_volume
        sides[side] = (meshed[u, side], unsnapped[u, side], in_cells)
    sides["both"] = tuple(np.sum(list(sides.values()), axis=0))
    for side, values in sides.items():
        compare[f"{name}, {side}"] = values

# %%
# The three side by side, with the difference of the block model from each mesh:

# %%
volumes = pd.DataFrame(compare, index=["mesh", "snap 0", "block model"]).T
ratio_mesh = volumes["block model"] / volumes["mesh"]
ratio_snap0 = volumes["block model"] / volumes["snap 0"]
pd.DataFrame(
    {
        "mesh (m3)": volumes["mesh"],
        "block model (m3)": volumes["block model"],
        "block model / mesh - 1 (%)": 100 * (ratio_mesh - 1),
        "mesh, snap 0 (m3)": volumes["snap 0"],
        "block model / snap 0 - 1 (%)": 100 * (ratio_snap0 - 1),
    }
).rename_axis("unit, fault block").round(1)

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
    path = write_volume_mesh(remeshed, Path(folder) / "copper_volume_mesh")
    files = Path(folder).iterdir()
    sizes_mb = {f.name: round(f.stat().st_size / 1e6, 2) for f in files}
    back = pv.read(path)
    print(f"read back: {back.n_cells} tetrahedra, cell arrays {list(back.cell_data)}")
pd.Series(sizes_mb, name="size (MB)").sort_index().to_frame()

# %%
# Choices made here
# -----------------
# * The copper project's model, meshed with 12,000 background cubes of about 3.2 m.
# * ``snap = 0.15``: surfaces move by at most 0.15 of an edge, a bound of 0.85 m on the
#   main mesh. It moves the ``lower`` unit's volume by up to about 0.25 %.
# * Page 2's 12 m throw, with the fault kept at x = 50 m, for one comparison.
# * A coarser grid of 5,000 cubes for the step-by-step cut and the snap comparison.
# * A window around the fault, meshed with the same number of smaller cubes.
# * MMG settings compared: ``hausd`` 0.001 and 0.01 of the diagonal, ``hgrad`` 1.4 and
#   2.3.
# * All of these are CP-defined for this synthetic example, not recommendations.

# %%
# With real data
# --------------
# * A fault with throw gives many more ``fault`` triangles and far fewer slivers. The
#   field evaluator supports independent faults only, and no micro-anisotropy.
# * A fault with little or no throw is the worst case: slivers remain where it meets the
#   horizons, even after MMG. Check the quality report against what the simulator needs.
# * Thin units need cubes smaller than their thickness; a window is one way to get them.
# * MMG is an optional dependency; without it, ``remesh=False`` gives the conforming
#   cut mesh.

# %%
# Exercises
# ---------
# * Mesh with ``cells=5000`` and ``cells=20000``, each with ``snap=0.15`` and
#   ``snap=0``. Which moves the ``lower`` unit's volume more: the mesh size or the snap?
# * Remesh with ``hmax=0.02``. How many tetrahedra result, and how does the histogram
#   change?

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


def built_with(package):
    """The installed metadata version, and the version and folder of the module."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, "__file__", None)
    imported = getattr(module, "__version__", "?") if module else "not imported"
    folder = str(Path(source).parent) if source else "no file"
    return {"installed metadata": installed, "imported": imported,
            "imported from": folder}


# %%
# One row per package:

# %%
packages = ["gempy", "gempy_engine", "gempy_plugins", "mmgpy", "pyvista", "numpy"]
packages.append("matplotlib")
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 4
