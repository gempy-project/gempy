"""
Surface meshes by dual contouring
=================================

GemPy turns every scalar field into a triangle mesh by dual contouring on an octree.
This page builds those meshes step by step on a small folded, faulted model. It covers
octree levels, the refinement, triangulation and masking options, triangle quality, and
marching cubes for comparison. Contact meshes bound the resource domains, so their
accuracy reaches every domain volume.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 30 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install scikit-image \\
        "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the folded example model and the domain
   colours of the resource series), ``gempy_viewer`` (the GemPy section), ``pyvista``
   (3D views and mesh sections), ``scikit-image`` (marching cubes), ``matplotlib``
   (figures)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py` shows the octree this page
   meshes, and :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the
   regular and octree grids. The model is the folded, faulted geometry of the resource
   series (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`).
   :doc:`/meshing_and_field_queries` is the reference for every option used here.
"""

# %%
# A folded, faulted model with an unconformity
# --------------------------------------------
# The resource series uses two folded horizons cut by a vertical fault without throw.
# Here the east side drops 12 m and a flat unconformity erodes the fold crest. Meshes
# therefore meet a fault and an erosion surface.

# %%
import time

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import gempy_viewer as gpv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from gempy.core.data.grid_modules import RegularGrid
from gempy.modules.mesh_extranction.marching_cubes import set_meshes_with_marching_cubes
from gempy_engine.core.data.raw_arrays_solution import RawArraysSolution
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle

# sphinx_gallery_start_ignore
# Figure scaffolding: legends and multi-panel 3D scenes. It runs but is not shown.


def handles(names=None, **style):
    """Legend lines in the colour of each named surface."""
    return [
        plt.Line2D([], [], color=COLORS[n], lw=2, label=n, **style)
        for n in (names or COLORS)
    ]


def legend(plotter, entries, **options):
    """A legend with colour swatches and bold labels, so pale colours stay readable."""
    added = plotter.add_legend(entries, bcolor="w", face="rectangle", **options)
    added.GetEntryTextProperty().BoldOn()


def styled(meshes, **options):
    """(mesh, add_mesh options) pairs: each surface in its colour, edges drawn."""
    base = dict(show_edges=True, edge_color="k", line_width=0.5)
    return [
        (mesh, dict(color=COLORS[n], **base) | options) for n, mesh in meshes.items()
    ]


def show_panels(
    panels, camera, entries=None, window=(1500, 540), zoom=1.0, loc="lower right",
    legend_panel=-1,
):
    """One 3D subplot per (title, [(mesh, add_mesh options), ...]), seen from camera."""
    plotter = pv.Plotter(shape=(1, len(panels)), window_size=window, border=False)
    for col, (title, layers) in enumerate(panels):
        plotter.subplot(0, col)
        for mesh, options in layers:
            plotter.add_mesh(mesh, **options)
        plotter.add_text(title, font_size=11)
        plotter.camera_position = camera
        plotter.camera.zoom(zoom)
    entries = entries or [[n, c] for n, c in COLORS.items()]
    plotter.subplot(0, legend_panel % len(panels))
    legend(plotter, entries, size=(0.2, 0.25), loc=loc)
    plotter.show()


CAMERA = [(-95.0, -150.0, 175.0), (50.0, 20.0, 45.0), (0.0, 0.0, 1.0)]
# sphinx_gallery_end_ignore

# %%
# The example model and the domain colours come from the resource series in
# ``gempy_plugins``:

# %%
from gempy_plugins.property_estimation.examples.geological_models import (
    make_geological_model,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    DOMAIN_COLORS, EAST, WEST,
)

# %%
# The fault position, the throw, the unconformity and the plane of the 2D sections,
# all chosen for this synthetic example:

# %%
FAULT_X_M, THROW_M, UNCONFORMITY_Z_M = 55.0, 12.0, 72.0
Y_SECTION_M = 21.0  # the 2D sections; not on an octree cell face
pd.Series(
    {
        "fault at x (m)": FAULT_X_M,
        "throw, east down (m)": THROW_M,
        "unconformity at z (m)": UNCONFORMITY_Z_M,
        "2D sections at y (m)": Y_SECTION_M,
    },
    name="value",
).to_frame()

# %%
# The folded model of the resource series, with the fault moved and the east side
# dropped:

# %%
model = make_geological_model(
    "faulted", resolution=(50, 10, 50), compute_gradients=False
)
for element in model.structural_frame.structural_elements:
    for data in (element.surface_points.data, element.orientations.data):
        if element.name == "fault":
            data["X"] = FAULT_X_M  # off x = 50 m, where the octree splits the box
        elif element.name in ("upper", "lower"):
            data["Z"][data["X"] > FAULT_X_M] -= THROW_M  # drop the east side

# %%
# The unconformity is a flat surface of six points and one vertical orientation. It
# goes in its own group, youngest of all, which erodes everything below.

# %%
x, y = (a.ravel() for a in np.meshgrid([10.0, 50.0, 90.0], [8.0, 32.0], indexing="ij"))
cover_points = gp.data.SurfacePointsTable.from_arrays(
    x=x, y=y, z=np.full(6, UNCONFORMITY_Z_M), names="unconformity"
)
pole = gp.data.OrientationsTable.from_arrays(
    x=np.array([30.0]), y=np.array([20.0]), z=np.array([UNCONFORMITY_Z_M]),
    G_x=np.zeros(1), G_y=np.zeros(1), G_z=np.ones(1), names="unconformity",
)
cover = gp.data.StructuralElement(
    name="unconformity", color="#9bbf85", surface_points=cover_points, orientations=pole
)
cover_group = gp.data.StructuralGroup(
    name="cover", elements=[cover], structural_relation=gp.data.StackRelationType.ERODE
)
model.structural_frame.insert_group(0, cover_group)

# %%
# The groups, youngest first, and whether the fault offsets the cover:

# %%
frame = model.structural_frame
COLORS = {e.name: e.color for e in frame.structural_elements if e.name != "basement"}
print(f"The fault offsets the cover: {bool(frame.fault_relations[1, 0])}.")
pd.DataFrame(
    [(g.name, g.structural_relation.name) for g in frame.structural_groups],
    columns=["group", "relation"],
)

# %%
# Each comparison changes one evaluation option from this baseline and computes again.
# Overlap handling is off; page 2 covers it. Small helpers turn the meshes into
# ``pyvista`` objects, tabulate their sizes and draw them in a section.

# %%
BASE = dict(
    mesh_extraction=True,
    number_octree_levels=1,
    number_octree_levels_surface=4,
    octree_refinement_mode=gp.data.OctreeRefinementMode.FAST,
    triangulation_method=gp.data.TriangulationMethod.LEGACY,
    mesh_extraction_masking_options=gp.data.MeshExtractionMaskingOptions.INTERSECT,
    mesh_extraction_overlap=gp.data.DualContouringOverlap.none,
)
CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)

# %%
# ``surfaces`` reads the meshes of the last run; ``compute`` runs the model with the
# baseline plus the changes of one comparison.


# %%
def surfaces():
    """One PolyData per surface of the last computation, in world coordinates (m)."""
    return {
        e.name: pv.PolyData(e.vertices, np.insert(e.edges, 0, 3, axis=1).ravel())
        for e in model.structural_frame.structural_elements
        if e.vertices is not None and len(e.edges)
    }


def compute(**changes):
    """Compute with BASE plus ``changes``; return the seconds taken and the meshes."""
    for key, value in {**BASE, **changes}.items():
        setattr(model.interpolation_options.evaluation_options, key, value)
    start = time.perf_counter()
    gp.compute_model(model, CONFIG)
    return time.perf_counter() - start, surfaces()


# %%
# ``sizes`` makes one table row of a run: its time and the vertices and triangles of
# each surface. ``section`` draws where each mesh crosses the plane of the 2D sections.


# %%
def sizes(seconds, meshes):
    """Run time and vertices/triangles per surface, as one table row."""
    row = {("time (s)", ""): round(seconds, 2)}
    for name, mesh in meshes.items():
        row[(name, "vertices")] = mesh.n_points
        row[(name, "triangles")] = mesh.n_cells
    return row


def section(ax, meshes, **style):
    """Draw where each mesh crosses the plane y = Y_SECTION_M."""
    for name, mesh in meshes.items():
        cut = mesh.slice(normal="y", origin=(0.0, Y_SECTION_M, 0.0))
        if cut.n_cells:
            segments = cut.points[cut.lines.reshape(-1, 3)[:, 1:]][:, :, [0, 2]]
            ax.add_collection(LineCollection(segments, colors=COLORS[name], **style))


# %%
# The baseline run:

# %%
seconds, meshes = {}, {}
seconds[4], meshes[4] = compute()
pd.DataFrame.from_dict({"baseline, 4 levels": sizes(seconds[4], meshes[4])}, "index")

# %%
# GemPy draws the inputs and the lithology of its regular grid (2 m cells) in a section.
# The fault offsets the horizons and stops at the unconformity.

# %%
plot = gpv.plot_2d(
    model, direction="y", cell_number=5, show_boundaries=False, show=False
)
plot.axes[0].set(
    xlabel="x (m)", ylabel="z (m)",
    title="GemPy section y = 22 m: inputs and lithology (2 m cells)",
)
# sphinx_gallery_start_ignore
plot.axes[0].get_legend().set_bbox_to_anchor((1.02, 0.0, 1.0, 1.0))  # off the inputs
plot.axes[0].get_legend().set_loc("upper left")
# sphinx_gallery_end_ignore

# %%
# The octree
# ----------
# Dual contouring does not use the regular grid. GemPy evaluates the fields on an
# octree: 2 x 2 x 2 cells over the extent, each split into eight at the next level.
# Below ``octree_min_level`` it splits every cell; above it only cells whose corners
# hold different units or fault blocks.
#
# Two helpers read an octree level: its cells, and those that cross the section, as
# rectangles to draw.


# %%
def cells(level):
    """Centres (m) and size (m) of the cells of one octree level."""
    return (
        model.input_transform.apply_inverse(level.grid.octree_grid.values),
        np.array(level.dxdydz) / model.input_transform.scale,
    )


def in_section(centres, size, **style):
    """The cells that cross y = Y_SECTION_M, as rectangles in the xz plane."""
    near = centres[np.abs(centres[:, 1] - Y_SECTION_M) < size[1] / 2]
    boxes = [
        Rectangle((cx - size[0] / 2, cz - size[2] / 2), size[0], size[2])
        for cx, cz in near[:, [0, 2]]
    ]
    return PatchCollection(boxes, **style)


# %%
# Per level, the cells evaluated against a dense grid of the same cells:

# %%
levels = model.solutions.octrees_output
rows = {}
for i, level in enumerate(levels):
    centres, size = cells(level)
    rows[i] = {"cells evaluated": len(centres), "cells if dense": (2 ** (i + 1)) ** 3}
    rows[i] |= dict(zip(("cell x (m)", "cell y (m)", "cell z (m)"), size.round(3)))
min_level = model.interpolation_options.evaluation_options.octree_min_level
print(f"octree_min_level = {min_level}.")
pd.DataFrame.from_dict(rows, orient="index").rename_axis("level")

# %%
# The cells in 3D, cut away at y = 20 m. Levels 1 and 2 cover the whole model. Level 3
# keeps only cells near a contact or the fault. Each mesh vertex sits in one of them.


# %%
def boxes(level):
    """The cells of one octree level with y < 20 m, as boxes."""
    centres, size = cells(level)
    cube = pv.Cube(x_length=size[0], y_length=size[1], z_length=size[2])
    front = pv.PolyData(centres[centres[:, 1] < 20.0])
    return front.glyph(geom=cube, scale=False, orient=False)


clipped = {n: m.clip("y", origin=(0.0, 20.0, 0.0)) for n, m in meshes[4].items()}

# %%
# One panel per level, from 1 to 3:

# %%
panels = []
for i in (1, 2, 3):
    centres, cell_size = cells(levels[i])
    wire = (boxes(levels[i]), dict(style="wireframe", color="#4d7c0f", line_width=1))
    layers = [wire] + styled(clipped, show_edges=False, opacity=0.85)
    title = f"level {i}: {len(centres)} cells of {cell_size[0]:g} m in x and z"
    panels.append((title, layers))
show_panels(panels, CAMERA)

# %%
# Octree levels for the surfaces
# ------------------------------
# ``number_octree_levels_surface`` sets the level the meshes come from. Each extra
# level halves the cell size and roughly quadruples the triangles.
# ``number_octree_levels`` is the depth of the whole octree; with 5 levels and surfaces
# at 4 the meshes do not change.


# %%
def octree_points():
    """Points evaluated on the octree: cell centres plus eight corners per cell."""
    return sum(
        len(lv.grid.octree_grid.values) + len(lv.grid.corners_grid.values)
        for lv in model.solutions.octrees_output
    )


points = {4: octree_points()}
for n in (3, 5):
    seconds[n], meshes[n] = compute(number_octree_levels_surface=n)
    points[n] = octree_points()
deeper_seconds, deeper = compute(number_octree_levels=5)  # 5 levels, meshes from 4

# %%
# Sizes, run times and octree points evaluated, and whether the deeper octree changed
# the meshes:

# %%
rows = {}
for n in (3, 4, 5):
    rows[f"surfaces from {n} levels"] = sizes(seconds[n], meshes[n])
    rows[f"surfaces from {n} levels"][("octree points", "")] = points[n]
rows["5 levels, surfaces at 4"] = sizes(deeper_seconds, deeper)
same = all(np.array_equal(deeper[n].points, meshes[4][n].points) for n in meshes[4])
print(f"Last row identical to 4 levels: {same}.")
pd.DataFrame.from_dict(rows, orient="index")

# %%
# The meshes of the three surface levels:

# %%
panels = []
for n in (3, 4, 5):
    triangles = sum(m.n_cells for m in meshes[n].values())
    title = f"number_octree_levels_surface = {n}\n{triangles} triangles"
    panels.append((title + f", {seconds[n]:.1f} s", styled(meshes[n])))
show_panels(panels, CAMERA)

# %%
# Refinement modes
# ----------------
# ``octree_refinement_mode`` chooses which neighbours of a refined cell are refined
# too. ``FAST`` adds none, ``BALANCED`` the six face neighbours, ``PRECISE`` all 26.
# Dual contouring needs the four cells around each crossed edge.
# ``mesh.support_report`` counts crossed edges without them; with ``FAST`` it needs
# ``interpolation_options.debug``.
#
# ``same_as_baseline`` compares a run's meshes with the baseline's, triangle for
# triangle; ``unsupported_edges`` reads the support report of each surface.


# %%
def same_as_baseline(mesh_set):
    return all(
        np.array_equal(mesh_set[n].faces, meshes[4][n].faces)
        and np.allclose(mesh_set[n].points, meshes[4][n].points)
        for n in meshes[4]
    )


def unsupported_edges():
    """Crossed edges without their four cells, per surface of the last run."""
    return {
        f"unsupported, {e.name}": e.mesh.support_report[
            "internal_refinement_boundary_edge_count"
        ]
        for e in model.structural_frame.structural_elements
        if e.mesh is not None
    }


# %%
# Each mode, with the crossed edges left without support, per surface:

# %%

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore", message=".*crossing edges lack in-domain")
# sphinx_gallery_end_ignore
model.interpolation_options.debug = True
leaves, rows = {}, {}
for mode in gp.data.OctreeRefinementMode:
    mode_seconds, mode_meshes = compute(octree_refinement_mode=mode)
    leaves[mode] = cells(model.solutions.octrees_output[-1])[0]
    rows[mode.name] = {
        "time (s)": mode_seconds,
        "last-level cells": len(leaves[mode]),
        "same mesh": same_as_baseline(mode_meshes),
        **unsupported_edges(),
    }
model.interpolation_options.debug = False
pd.DataFrame.from_dict(rows, orient="index").round(2)

# %%
# ``FAST`` leaves 36 crossed edges of ``upper`` without support, yet all three meshes
# are the same as the baseline. On this model the support cells only nearly double the
# last level; the figure shows where they go.

# %%

# sphinx_gallery_start_ignore
warnings.filterwarnings("default", message=".*crossing edges lack in-domain")
# sphinx_gallery_end_ignore
fig, axes = plt.subplots(1, 3, sharey=True)
size = cells(levels[-1])[1]
fast = {tuple(c) for c in leaves[gp.data.OctreeRefinementMode.FAST].round(3)}
for ax, (mode, centres) in zip(axes, leaves.items()):
    added = np.array([tuple(c) not in fast for c in centres.round(3)])
    for keep, color in ((~added, "#9aa5b1"), (added, "#d1495b")):
        ax.add_collection(in_section(centres[keep], size, fc=color, ec="w", lw=0.4))
    section(ax, meshes[4], lw=1.8)
    ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal", xlabel="x (m)")
    ax.set_title(f"{mode.name}: {len(centres)} cells")
axes[0].set_ylabel("z (m)")
fig.suptitle(f"Last-level octree cells crossing y = {Y_SECTION_M:g} m, by mode")
# sphinx_gallery_start_ignore
fig.set_size_inches(8, 4.2)
fig.legend(
    handles=[
        Rectangle((0, 0), 1, 1, color="#9aa5b1", label="cells FAST refines"),
        Rectangle((0, 0), 1, 1, color="#d1495b", label="support cells added"),
    ]
    + handles(),
    loc="outside lower center", ncol=3, title="last-level (level 3) cells and meshes",
)
# sphinx_gallery_end_ignore

# %%
# Triangulation
# -------------
# Dual contouring puts one vertex in each crossed cell. The four cells around each
# crossed edge form a quad of two triangles. ``LEGACY`` builds triangles from each
# cell's neighbours; ``QUADS`` emits complete quads only. At 4 levels they agree
# triangle for triangle, so we compare them at 5 levels.

# %%
seconds["quads"], quads = compute(
    number_octree_levels_surface=5,
    triangulation_method=gp.data.TriangulationMethod.QUADS,
)

# %%
# Three helpers compare the two meshes. ``edges_of`` picks the edges of one kind:


# %%
def edges_of(mesh, kind):
    """Border edges (one triangle) or non-manifold edges (three or more triangles)."""
    return mesh.extract_feature_edges(
        boundary_edges=kind == "border",
        non_manifold_edges=kind == "non-manifold",
        feature_edges=False,
        manifold_edges=False,
    )


# %%
# ``key`` turns each triangle into its sorted corners, so ``only_in`` can find the
# triangles of one mesh that the other lacks:

# %%
def key(mesh):
    """Each triangle as its sorted vertex coordinates, so equal triangles match."""
    corners = mesh.faces.reshape(-1, 4)[:, 1:]
    return [tuple(np.sort(mesh.points[f].round(3), axis=0).ravel()) for f in corners]


def only_in(a, b):
    """Triangles of mesh ``a`` missing from mesh ``b``, compared by coordinates."""
    other = set(key(b))
    missing = [i for i, k in enumerate(key(a)) if k not in other]
    return a.extract_cells(np.array(missing, dtype=int))


# %%
# Both triangulations at 5 levels, for the two horizons:

# %%
rows = {}
pairs = (("LEGACY", meshes[5], quads), ("QUADS", quads, meshes[5]))
for label, mesh_set, other in pairs:
    for n in ("upper", "lower"):
        m = mesh_set[n]
        rows[(label, n)] = {
            "triangles": m.n_cells,
            "repeated": m.n_cells - len(set(key(m))),
            "border edges": edges_of(m, "border").n_cells,
            "non-manifold": edges_of(m, "non-manifold").n_cells,
            "more than other": m.n_cells - other[n].n_cells,
            "not in other": only_in(m, other[n]).n_cells,
        }
pd.DataFrame.from_dict(rows, orient="index").rename_axis(["5 levels", "surface"])

# %%
# ``LEGACY`` has two triangles per horizon that ``QUADS`` lacks. They sit on complete
# quads, so their edges are shared by three triangles (non-manifold edges). On ``upper``
# ``LEGACY`` also repeats two more triangles than ``QUADS`` does: 4 more in all. Some
# non-manifold edges remain in both; page 2 counts edges of every kind.
#
# A close-up of the lower horizon: the extra ``LEGACY`` triangles, lifted a little to
# stay visible, and the non-manifold edges of both meshes.

# %%
extra = only_in(meshes[5]["lower"], quads["lower"])
lifted = extra.translate((0.0, 0.0, 0.05))  # drawn just above the triangles it overlaps
panels = []
for label, mesh_set in (("LEGACY", meshes[5]), ("QUADS", quads)):
    lower = mesh_set["lower"]
    layers = styled({"lower": lower}, line_width=1, opacity=0.7)
    yellow = dict(color="#f2b705", line_width=5)
    layers.append((edges_of(lower, "non-manifold"), yellow))
    n_extra = extra.n_cells if label == "LEGACY" else 0
    if label == "LEGACY":
        red = dict(color="#d1495b", show_edges=True, edge_color="k", line_width=2)
        layers.append((lifted, red))
    title = f"{label}, lower horizon: {n_extra} extra triangles"
    panels.append((title + "\ncells 3.125 x 1.25 x 3.125 m", layers))
# sphinx_gallery_start_ignore
spot = extra.extract_cells([0]).points.mean(axis=0)
CLOSE_UP = [spot + np.array([-6.0, -12.0, 14.0]), spot, (0.0, 0.0, 1.0)]
CLOSE_UP_LEGEND = [
    ["lower", COLORS["lower"]],
    ["extra LEGACY triangle", "#d1495b"],
    ["non-manifold edge", "#f2b705"],
]
# sphinx_gallery_end_ignore
show_panels(panels, CLOSE_UP, CLOSE_UP_LEGEND, window=(1400, 560))

# %%
# Masking between stacks
# ----------------------
# ``mesh_extraction_masking_options`` chooses the cells that may hold a mesh of each
# stack. ``INTERSECT`` keeps cells where the stack's rock is present at any corner.
# ``DISJOINT`` also drops cells a younger stack has already used. ``RAW`` keeps every
# cell. Masking acts between stacks: the fault plane is cropped under the cover.

# %%
masked = {"INTERSECT": meshes[4]}
rows = {"INTERSECT": sizes(seconds[4], meshes[4])}
for option in ("DISJOINT", "RAW"):
    masking = gp.data.MeshExtractionMaskingOptions[option]
    mask_seconds, masked[option] = compute(mesh_extraction_masking_options=masking)
    rows[option] = sizes(mask_seconds, masked[option])
pd.DataFrame.from_dict(rows, orient="index")

# %%
# The three masked mesh sets in 3D:

# %%
panels = []
for option, mesh_set in masked.items():
    upper, fault = mesh_set["upper"].n_cells, mesh_set["fault"].n_cells
    title = f"{option}: upper {upper}, fault {fault} triangles"
    panels.append((title + "\ncells 6.25 x 2.5 x 6.25 m", styled(mesh_set)))
# sphinx_gallery_start_ignore
MASK_CAMERA = [(-20.0, -75.0, 115.0), (42.0, 20.0, 68.0), (0.0, 0.0, 1.0)]
# sphinx_gallery_end_ignore
show_panels(panels, MASK_CAMERA, zoom=0.75, loc="upper right", legend_panel=1)

# %%
# In section, ``INTERSECT`` lets ``upper`` run up to one cell past the unconformity.
# ``DISJOINT`` drops the cells the unconformity uses, so ``upper`` stops short of it.
# ``RAW`` also lets the fault through the cover. Horizons appear only where the octree
# was refined.

# %%
fig, axes = plt.subplots(3, 1, sharex=True)
for ax, (option, mesh_set) in zip(axes, masked.items()):
    section(ax, mesh_set, lw=2)
    ax.set(xlim=(10, 90), ylim=(55, 90), aspect="equal", ylabel="z (m)", title=option)
axes[-1].set_xlabel("x (m)")
fig.suptitle(f"Meshes at y = {Y_SECTION_M:g} m by masking option (4 octree levels)")
# sphinx_gallery_start_ignore
fig.set_size_inches(6.5, 7)  # three stacked 80 x 35 m sections need a taller figure
fig.legend(
    handles=handles(["unconformity", "fault", "upper"]),
    loc="outside lower center", ncol=3,
)
# sphinx_gallery_end_ignore

# %%
# Marching cubes on a dense grid
# ------------------------------
# Marching cubes contours a field sampled on a regular grid. GemPy's
# ``set_meshes_with_marching_cubes`` needs dense-grid solutions. A 32 x 32 x 32 grid has
# the cell size of the level-4 octree cells, where 5 levels put the meshes.

# %%
model.grid.dense_grid = RegularGrid(
    extent=model.grid.extent, resolution=np.array([32, 32, 32])
)
model.interpolation_options.block_solutions_type = (
    RawArraysSolution.BlockSolutionType.DENSE_GRID
)
dense_seconds, _ = compute(mesh_extraction=False)
start = time.perf_counter()
set_meshes_with_marching_cubes(model)
dense_seconds += time.perf_counter() - start

# %%
# The flat unconformity shows where the vertices land: its mean height against the
# input, and whether the difference is half a cell.

# %%
grid = model.grid.regular_grid
half_cell = np.array([grid.dx, grid.dy, grid.dz]) / 2
unconformity = model.structural_frame.get_element_by_name("unconformity")
z_mean = unconformity.vertices[:, 2].mean()
offset = UNCONFORMITY_Z_M - z_mean
low = np.isclose(offset, half_cell[2], atol=0.1 * half_cell[2])  # this GemPy version
pd.Series(
    {
        "unconformity vertices at z (m)": round(z_mean, 2),
        "input z (m)": UNCONFORMITY_Z_M,
        "half a cell (m)": half_cell.round(3).tolist(),
        "shift by half a cell": low,
    },
    name="value",
).to_frame()

# %%
# The meshes, shifted back if needed, against dual contouring at 5 levels, with the
# points each method evaluated:

# %%
shift = half_cell if low else 0 * half_cell
cubes = {name: mesh.translate(shift) for name, mesh in surfaces().items()}
rows = {
    "marching cubes, 32^3": sizes(dense_seconds, cubes),
    "dual contouring, 5 lv": sizes(seconds[5], meshes[5]),
}
rows["marching cubes, 32^3"][("points evaluated", "")] = 32**3
rows["dual contouring, 5 lv"][("points evaluated", "")] = points[5]
pd.DataFrame.from_dict(rows, orient="index")

# %%
# This GemPy version's ``set_meshes_with_marching_cubes`` puts vertices half a cell
# low; the code above measures and undoes that. Marching cubes is faster here. The
# octree evaluates eight corners per cell, so on this small model it evaluates more
# points than the dense grid. Its points grow about x4 per level, a dense grid's x8.

# %%
fig, ax = plt.subplots()
for mesh_set, ls in ((meshes[5], "-"), (cubes, "--")):
    pair = {"lower": mesh_set["lower"], "fault": mesh_set["fault"]}
    section(ax, pair, lw=2.5, linestyles=ls)
for axis in (ax.xaxis, ax.yaxis):
    axis.set_ticks(np.arange(0, 101, 3.125), minor=True)
ax.grid(which="minor", color=".7", lw=0.6)
ax.set(xlim=(43, 67), ylim=(29, 51), aspect="equal", xlabel="x (m)", ylabel="z (m)")
ax.set_title(f"The lower horizon at the fault, y = {Y_SECTION_M:g} m")
# sphinx_gallery_start_ignore
METHOD_LINES = (("-", "dual contouring, 5 levels"), ("--", "marching cubes, 32^3"))
ax.legend(
    handles=[
        plt.Line2D(
            [], [], color=COLORS["lower"], lw=2.5, ls=ls, label=f"lower, {label}"
        )
        for ls, label in METHOD_LINES
    ]
    + [plt.Line2D([], [], color=".7", lw=0.6, label="3.125 m cells")]
    + handles(["fault"]),
    loc="upper left", bbox_to_anchor=(1.02, 1.0),
)
# sphinx_gallery_end_ignore

# %%
# Neither method draws a staircase; both give smooth surfaces, unlike the cell contacts
# of a block model. The stratigraphic field jumps across the fault. Both methods
# interpolate between samples on either side of it, so the horizon becomes a ramp
# across the cells that straddle the fault. Page 2 cuts horizons at the fault.

# %%
METHODS = {"dual contouring, 5 levels": meshes[5], "marching cubes, 32^3": cubes}
panels = []
for label, mesh_set in METHODS.items():
    triangles = sum(m.n_cells for m in mesh_set.values())
    cut = {n: m.clip("y", origin=(0.0, 20.0, 0.0)) for n, m in mesh_set.items()}
    title = f"{label}: {triangles} triangles\ncells 3.125 x 1.25 x 3.125 m"
    panels.append((title, styled(cut)))
# sphinx_gallery_start_ignore
SIDE_CAMERA = [(15.0, -45.0, 110.0), (52.0, 20.0, 62.0), (0.0, 0.0, 1.0)]
# sphinx_gallery_end_ignore
show_panels(panels, SIDE_CAMERA, window=(1400, 560), zoom=0.6)

# %%
# Away from the unconformity the two meshes look alike. Dual contouring lets ``upper``
# and the fault reach up to a cell through it (``INTERSECT``). Marching cubes stops
# ``upper`` at the lithology of the samples but does not mask faults: the fault crosses
# the whole cover.

# %%
# Triangle quality
# ----------------
# Dual contouring may put a vertex anywhere in its cell, marching cubes only on lines
# between samples. On this smooth model that shows in the triangle shapes more than in
# the positions. Thin triangles hurt the volume meshes of page 3. Two measures: the
# smallest angle (60 degrees is equilateral) and the aspect ratio (1 is equilateral).
# Both methods use cells of 3.125 x 1.25 x 3.125 m, shortest in y, so triangles are long
# in x and z. A flat quad spans one cell in x and y; its triangles have a smallest angle
# of atan(1.25 / 3.125) = 21.8 degrees, the dashed line below. Both histograms peak
# there: the peak comes from the cell shape, not from the method.


# %%
def quality(mesh_set):
    """Smallest angle (degrees) and aspect ratio of every horizon triangle."""
    horizons = [m for n, m in mesh_set.items() if n in ("upper", "lower")]
    tri = np.vstack([m.points[m.faces.reshape(-1, 4)[:, 1:]] for m in horizons])
    # side lengths, opposite vertices 2, 0 and 1
    a, b, c = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).T
    cosines = np.stack([
        (b**2 + c**2 - a**2) / (2 * b * c),
        (a**2 + c**2 - b**2) / (2 * a * c),
        (a**2 + b**2 - c**2) / (2 * a * b),
    ])
    edge_1, edge_2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(edge_1, edge_2), axis=1)
    longest, perimeter = np.max([a, b, c], axis=0), a + b + c
    min_angle = np.degrees(np.arccos(np.clip(cosines, -1, 1))).min(axis=0)
    return min_angle, longest * perimeter / (4 * np.sqrt(3) * area)


# %%
# Both measures for the two methods, and the smallest angle of a flat quad:

# %%
qualities = {label: quality(mesh_set) for label, mesh_set in METHODS.items()}
rows = {}
for label, (min_angle, aspect) in qualities.items():
    rows[label] = {
        "median smallest angle (deg)": np.median(min_angle),
        "under 10 deg (%)": 100 * np.mean(min_angle < 10),
        "median aspect ratio": np.median(aspect),
        "aspect ratio over 5 (%)": 100 * np.mean(aspect > 5),
    }
CELL_ANGLE = np.degrees(np.arctan(1.25 / 3.125))
print(f"Smallest angle of the triangles of a flat quad: {CELL_ANGLE:.1f} deg.")
pd.DataFrame.from_dict(rows, orient="index").round(2)

# %%
# Both measures as histograms, with the flat-quad angle dashed:

# %%
fig, axes = plt.subplots(1, 2)
for label, (min_angle, aspect) in qualities.items():
    hist = dict(histtype="step", lw=2, label=label)
    axes[0].hist(min_angle, bins=np.linspace(0, 60, 31), **hist)
    axes[1].hist(np.clip(aspect, 1, 10), bins=np.linspace(1, 10, 37), **hist)
flat_quad = f"flat quad, {CELL_ANGLE:.1f} deg"
axes[0].axvline(CELL_ANGLE, color="k", ls="--", lw=1, label=flat_quad)
axes[0].set(xlabel="smallest angle of the triangle (degrees)", ylabel="triangles")
axes[0].set_title("Smallest angle")
axes[1].set(xlabel="aspect ratio (-, values over 10 drawn at 10)", yscale="log")
axes[1].set(ylabel="triangles", title="Aspect ratio")
fig.suptitle("Triangle quality of the upper and lower horizons")
# sphinx_gallery_start_ignore
fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="outside lower center",
           ncol=3)
# sphinx_gallery_end_ignore

# %%
# The contacts bound the resource domains
# ---------------------------------------
# In the resource series copper sits in the ``lower`` unit. In this page's variant its
# top is ``upper`` or, at the eroded crest, the unconformity. The fault splits it into a
# west and an east domain
# (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`).
# Every error in these meshes is an error in a domain boundary.

# %%
# Each horizon is split at the fault plane into its west and east halves:

# %%
halves = []  # (mesh, domain colour)
for name in ("upper", "lower"):
    for side, invert in ((WEST, True), (EAST, False)):
        half = meshes[5][name].clip("x", origin=(FAULT_X_M, 0.0, 0.0), invert=invert)
        halves.append((half, DOMAIN_COLORS[side]))

# %%
# The halves in the domain colours, with the fault and the unconformity:

# %%
plotter = pv.Plotter()
for half, color in halves:
    plotter.add_mesh(half, color=color, show_edges=True, edge_color="k", line_width=0.3)
plotter.add_mesh(meshes[5]["fault"], color=COLORS["fault"], opacity=0.6)
plotter.add_mesh(meshes[5]["unconformity"], color=COLORS["unconformity"], opacity=0.35)
plotter.add_bounding_box(color="grey")
plotter.add_text(
    "Contacts of the lower unit, by fault block (5 levels)\nbox: 100 x 40 x 100 m",
    font_size=11,
)
# sphinx_gallery_start_ignore
DOMAIN_LEGEND = [
    ["west domain", DOMAIN_COLORS[WEST]], ["east domain", DOMAIN_COLORS[EAST]],
    ["fault", COLORS["fault"]], ["unconformity", COLORS["unconformity"]],
]
legend(plotter, DOMAIN_LEGEND, size=(0.22, 0.15), loc="lower right")
plotter.camera_position = CAMERA
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Choices made here
# -----------------
# * The series' fold with a 12 m throw at x = 55 m and an unconformity at z = 72 m,
#   so that meshes meet a fault and an erosion surface.
# * Baseline: surfaces from 4 octree levels, ``FAST``, ``LEGACY``, ``INTERSECT``, no
#   overlap handling. Close-ups and marching cubes use 5 levels.
# * Marching cubes on a 32 x 32 x 32 grid, the cell size of 5 octree levels.

# %%
# With real data
# --------------
# * In larger models contacts fill less of the volume, which is where the octree saves
#   points over a dense grid. Time both on your model.
# * Choose the surface level from the cell size the contacts need. Check
#   ``support_report`` with ``BALANCED`` before using a mesh for volumes.
# * Inputs on round coordinates can put a plane exactly on octree cell faces (x = 50 m
#   here). The fault mesh then gains triangles and area; under ``BALANCED`` its area
#   about doubles while ``support_report`` stays clean. Compare mesh areas there.

# %%
# Exercises
# ---------
# * Set ``FAULT_X_M = 50.`` and compare ``FAST`` and ``BALANCED``. How do the triangle
#   count and ``.area`` of the fault mesh compare with one 40 x 72 m plane?
# * Rerun the masking comparison with ``number_octree_levels_surface=5``. Does the gap
#   of ``DISJOINT`` shrink with the cells?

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

packages = ["gempy", "gempy_engine", "gempy_plugins", "gempy_viewer"]
packages += ["pyvista", "skimage", "numpy", "matplotlib"]
DISTRIBUTIONS = {"skimage": "scikit-image"}  # module -> distribution, if different

# %%
# One row per package:

# %%
rows = {}
for package in packages:
    try:
        installed = version(DISTRIBUTIONS.get(package, package))
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, "__file__", None)
    imported = getattr(module, "__version__", "?") if module else "not imported"
    folder = str(Path(source).parent) if source else "no file"
    rows[package] = (installed, imported, folder)
pd.DataFrame(rows, index=["installed metadata", "imported", "folder"]).T

# sphinx_gallery_thumbnail_number = 11
