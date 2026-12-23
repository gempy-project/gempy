"""
The geological metric
=====================

Grades stay similar along a bed and change quickly across it. This page turns the
gradient of a GemPy scalar field into a *metric*. The metric says how long a step is,
given its direction relative to the bedding. Shortest paths in that metric give a
*geological distance* that follows folds and stops at faults. The resource series
sets its covariance, and so its kriging weights, in an approximation of this distance
(:ref:`sphx_glr_tutorials_e_geological_space_c03_embeddings_and_tetrahedra.py`).

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 7 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[geological-simulation,geological-simulation-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the example models,
   ``GeologicalMetricField`` and ``AnisotropicGraph``, the series choices), ``scipy``
   (graph shortest paths), ``pyvista`` (3D figures), ``matplotlib`` (2D figures),
   ``pandas`` (result tables)

.. admonition:: Before this page
   :class: tip

   You should know how GemPy computes a scalar field and lithology on a regular grid.
   The resource pages
   :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py` and
   :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` use the metric
   built here; this page explains what is inside it.
"""


# %%
# A folded layer with gradients
# -----------------------------
# The example model is a small anticline computed by GemPy: two horizons over a
# basement, 100 m by 40 m by 100 m. We study the ``lower`` unit, 30 m thick.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
from matplotlib.colors import ListedColormap
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.patches import Ellipse

from gempy_plugins.property_estimation.examples.geological_models import (
    make_geological_model,
)
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph,
    GeologicalMetricField,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import CHOICES

# %%
# The choices of this page, in one place:

# %%
RESOLUTION = (50, 12, 50)  # cells of 2 m x 3.3 m x 2 m
UNIT = "lower"
RATIO = 5  # anisotropy ratio of the first sections
CONTINUITY_SCALE = 1.0  # s: distances in metres across bedding
STENCIL_RADIUS = 3  # graph neighbours up to 3 cells away (compared below)
SOURCE = np.array([30.0, 21.7, 58.0])  # figure choice: mid-layer on the west limb
settings = dict(
    RESOLUTION=RESOLUTION, UNIT=UNIT, RATIO=RATIO, CONTINUITY_SCALE=CONTINUITY_SCALE,
    STENCIL_RADIUS=STENCIL_RADIUS, SOURCE=SOURCE.tolist(),
)
pd.Series(settings, name="value").to_frame()

# %%
# ``make_geological_model`` switches on ``compute_scalar_gradient`` before it calls
# ``gp.compute_model``. For your own model, set
# ``model.interpolation_options.evaluation_options.compute_scalar_gradient = True``
# and compute on a dense regular grid.

# %%
model = make_geological_model("folded", resolution=RESOLUTION, compute_gradients=True)
evaluation = model.interpolation_options.evaluation_options
print(f"compute_scalar_gradient is {evaluation.compute_scalar_gradient}.")

# %%
# The grid geometry and the x-z section through the source. Small helpers, hidden
# here but kept in the downloaded script, draw sections and 3D views.

# %%
grid = model.grid.dense_grid
shape, extent = tuple(int(n) for n in grid.resolution), np.asarray(grid.extent)
spacing = (extent[1::2] - extent[::2]) / shape
J = int(SOURCE[1] // spacing[1])  # the section through the source
y_section = extent[2] + (J + 0.5) * spacing[1]
XZ = extent[[0, 1, 4, 5]]
elements = model.structural_frame.structural_elements
unit_color = {e.name: e.color for e in elements}[UNIT]
# sphinx_gallery_start_ignore


def section(values):
    """The x-z section at y_section of a flat C-order array, ready for imshow."""
    return np.asarray(values, float).reshape(shape)[:, J, :].T


def show_section(
    ax, values, title, label=None, mask=None, source=SOURCE, levels=(5, 10), **image_kw
):
    """Unit cells in grey (``mask``, default: the active cells), a field, contours
    and the source."""
    inside = section(metric.active_mask if mask is None else mask)
    grey = ListedColormap(["#c8c8c8"])
    ax.imshow(np.where(inside, 1.0, np.nan), origin="lower", extent=XZ, cmap=grey)
    ax.contour(inside, levels=[0.5], origin="lower", extent=XZ, colors="k",
               linewidths=0.8)
    image = None
    if values is not None:
        image_kw = {"cmap": "magma_r"} | image_kw
        image = ax.imshow(section(values), origin="lower", extent=XZ, **image_kw)
        if levels:
            lines = ax.contour(section(values), levels=levels, origin="lower",
                               extent=XZ, colors="w", linewidths=1.2)
            ax.clabel(lines, fmt="%.0f", fontsize=8)
    if source is not None:
        ax.plot(*source[[0, 2]], "c*", ms=13, mec="k", label="source cell")
    ax.set(xlabel="x (m)", ylabel="z (m)", title=title, ylim=(20, 100),
           aspect="equal")
    if label:
        ax.figure.colorbar(image, ax=ax, shrink=0.75, label=label)
    return image


def cell_grid(values, name):
    """PyVista image whose cells are the model cells, holding one array."""
    image = pv.ImageData(
        dimensions=np.array(shape) + 1, spacing=spacing, origin=extent[::2]
    )
    image.cell_data[name] = np.asarray(values, float).reshape(shape).ravel(order="F")
    return image


def bar(title):
    """Scalar-bar settings: right of the legend, whole-number labels."""
    return dict(title=title, position_x=0.4, width=0.55, fmt="%.0f")


def axes_and_camera(plotter, camera, zoom=1.0, focus=(50, 20, 52), ylabels=True):
    """Labelled axes and an explicit camera."""
    plotter.show_bounds(
        xtitle="x (m)", ytitle="y (m)", ztitle="z (m)", font_size=8, n_ylabels=2,
        show_ylabels=ylabels, fmt="%.0f", location="outer",
    )
    plotter.camera_position = [camera, focus, (0, 0, 1)]
    plotter.camera.zoom(zoom)


# sphinx_gallery_end_ignore

# %%
# The scalar-field gradient
# -------------------------
# The gradient of the scalar field points across the layering. Normalised, it is the
# bedding normal ``n`` of every cell. ``GeologicalMetricField.from_gempy`` reads the
# gradients of the unit's structural group and keeps the normals.

# %%
metric = GeologicalMetricField.from_gempy(
    model, UNIT, anisotropy_ratio=RATIO, continuity_scale=CONTINUITY_SCALE
)
active = metric.active_mask.ravel()
cos_dip = np.clip(np.abs(metric.normals[:, 2]), 0, 1)
dip = np.where(active, np.degrees(np.arccos(cos_dip)), np.nan)
pd.Series(
    {
        f"active cells in '{UNIT}'": active.sum(),
        "with an unusable gradient": metric.invalid_gradient_count,
        "bedding dip, min (degrees)": np.nanmin(dip),
        "bedding dip, max (degrees)": np.nanmax(dip),
    },
    name="value",
).round(1).to_frame()

# %%
# The dip of every cell in the section, with the normal of every third cell drawn
# as an arrow.

# %%
pick = np.zeros(shape, bool)
pick[1::3, J, 1::3] = True
pick = pick.ravel() & active
fig, ax = plt.subplots()
show_section(
    ax, dip, f"Bedding normals from the GemPy gradient, y = {y_section:.1f} m",
    "Bedding dip (degrees)", source=None, levels=None, cmap="viridis",
)
ax.quiver(
    *metric.positions[pick][:, [0, 2]].T, *metric.normals[pick][:, [0, 2]].T,
    scale=25, width=0.004, label="bedding normal n",
)
# sphinx_gallery_start_ignore
_ = ax.legend(loc="upper right")
# sphinx_gallery_end_ignore

# %%
# The metric tensor in one cell
# -----------------------------
# The metric ``M`` measures a step ``d`` as ``sqrt(d^T M d)``. With the anisotropy
# ``ratio`` and the ``continuity_scale`` ``s`` it is
#
# ``M = ((I - n n^T) / ratio^2 + n n^T) / s^2``.
#
# A metre across the bedding (along ``n``) costs ``1 / s``. A metre along it costs
# ``1 / (ratio * s)``. With ``s = 1`` (the default) distances are in metres across
# bedding. We rebuild ``M`` by hand in the source cell and compare. First the cell
# nearest the source and its normal:

# %%
to_source = np.linalg.norm(metric.positions - SOURCE, axis=1)
cell = int(np.argmin(np.where(active, to_source, np.inf)))
n = metric.normals[cell]
pd.DataFrame(
    {"cell centre (m)": metric.positions[cell], "normal n": n}, index=["x", "y", "z"]
).round(4)

# %%
# ``M`` by hand, checked against ``metric.tensors()``:

# %%
across = np.outer(n, n)
by_hand = ((np.eye(3) - across) / RATIO**2 + across) / CONTINUITY_SCALE**2
matches = np.allclose(by_hand, metric.tensors(np.array([cell]))[0])
print(f"M by hand matches metric.tensors(): {matches}.")
pd.DataFrame(by_hand, index=["x", "y", "z"], columns=["x", "y", "z"]).round(4)

# %%
# Its eigenvalues are ``1/(ratio s)^2`` twice (the two directions in the bedding),
# then ``1/s^2`` (across it):

# %%
pd.Series(np.linalg.eigvalsh(by_hand), name="eigenvalue of M").round(4).to_frame()

# %%
# The cost of one metre in three directions:

# %%
along = np.cross(n, [0.0, 1.0, 0.0])  # a unit step along the bedding, in the section
steps = {
    "1 m across bedding (along n)": n,
    "1 m along bedding": along,
    "1 m vertical": np.array([0.0, 0.0, 1.0]),
}
costs = {label: np.sqrt(step @ by_hand @ step) for label, step in steps.items()}
pd.Series(costs, name="cost").round(3).to_frame()

# %%
# The metric as ellipsoids
# ------------------------
# The steps that cost exactly 1 form an ellipsoid: semi-axis ``s`` across the bedding
# and ``ratio * s`` along it. It is ``M^(-1/2)`` applied to a unit sphere, computed
# here from each tensor's eigenvectors. The ellipses lie flat in the beds and bend
# with the fold. They are drawn at 0.9 of their size so that they do not overlap.

# %%
GLYPH = 0.9  # figure choice: drawn size of the unit-cost ellipsoids
subset = np.zeros(shape, bool)
subset[2::5, J, 1::4] = True
subset = np.flatnonzero(subset.ravel() & active)
values, vectors = np.linalg.eigh(metric.tensors(subset))
inverse_root = np.einsum("cij,cj,ckj->cik", vectors, values**-0.5, vectors)  # M^(-1/2)

# %%
# In the section each ellipsoid is an ellipse, long along the bedding tangent.

# %%
fig, ax = plt.subplots()
show_section(
    ax, None,
    f"Unit-cost ellipses (ratio {RATIO}, drawn at {GLYPH:g} of size), "
    f"y = {y_section:.1f} m",
)
semi = GLYPH * CONTINUITY_SCALE
for cell_id in subset:
    tangent = np.cross(metric.normals[cell_id], [0.0, 1.0, 0.0])
    angle = np.degrees(np.arctan2(tangent[2], tangent[0]))
    ax.add_patch(Ellipse(
        metric.positions[cell_id, [0, 2]], 2 * semi * RATIO, 2 * semi, angle=angle,
        fc="tab:orange", ec="k", lw=0.5,
    ))
# sphinx_gallery_start_ignore
ax.add_patch(
    Ellipse((0, 0), 0, 0, fc="tab:orange", ec="k", lw=0.5,
            label="steps that cost 1 (scaled)")
)
_ = ax.legend(loc="upper right")
# sphinx_gallery_end_ignore

# %%
# In 3D each ellipsoid is a flat disc parallel to the bedding. A geological metre
# reaches five times farther along the beds than across them.

# %%
sphere = pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=10)
discs = []
for cell_id, transform in zip(subset, inverse_root):
    disc = sphere.copy()
    disc.points = metric.positions[cell_id] + GLYPH * sphere.points @ transform.T
    disc["dip (degrees)"] = np.full(disc.n_points, dip[cell_id])
    discs.append(disc)
unit_cells = cell_grid(dip, "dip (degrees)").threshold(-1.0)
behind = unit_cells.clip(normal="y", origin=(0, y_section + 4, 0), invert=False)

# %%
plotter = pv.Plotter()
plotter.add_mesh(
    pv.merge(discs), cmap="viridis", smooth_shading=True,
    scalar_bar_args=bar("Bedding dip (degrees)"),
)
plotter.add_mesh(behind, color=unit_color, opacity=0.25)
plotter.add_mesh(unit_cells.outline(), color="k")
plotter.add_title(
    f"Unit-cost ellipsoids of the metric, ratio {RATIO}, at y = {y_section:.1f} m",
    font_size=10,
)
# sphinx_gallery_start_ignore
axes_and_camera(plotter, (-20, -150, 85), 1.05, focus=(50, 20, 46), ylabels=False)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Geological distance from one point
# ----------------------------------
# ``AnisotropicGraph.from_metric`` joins each active cell to its neighbours in the
# same unit and fault block. Each edge costs ``sqrt(d^T M d)``, with ``M`` averaged
# over its two ends. Dijkstra's shortest paths give the geological distance from a
# source cell. Graph nodes count active cells only, so results go back to the grid.


# %%
def geological_distance(metric, source=SOURCE, radius=STENCIL_RADIUS):
    """Shortest-path distance from the active cell nearest ``source``, on the grid."""
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=radius)
    node = int(np.argmin(np.linalg.norm(graph.positions - source, axis=1)))
    full = np.full(metric.active_mask.size, np.nan)
    full[graph.node_indices] = graph.shortest_paths(node)[0]
    full[np.isinf(full)] = np.nan  # unreachable cells
    return full, graph


def metric_at(geomodel, ratio, **kwargs):
    """The metric of UNIT for one anisotropy ratio and this page's continuity scale."""
    return GeologicalMetricField.from_gempy(
        geomodel, UNIT, anisotropy_ratio=ratio, continuity_scale=CONTINUITY_SCALE,
        **kwargs,
    )


# %%
# The geological distance from the source cell, the Euclidean distance for
# comparison, and the size of the graph:

# %%
geo, graph = geological_distance(metric)
from_cell = np.linalg.norm(metric.positions - metric.positions[cell], axis=1)
euclid = np.where(active, from_cell, np.nan)
pd.Series(
    {
        "nodes": len(graph.node_indices),
        "edges": graph.adjacency.nnz // 2,
        "connected component(s)": len(np.unique(graph.component_ids)),
    },
    name="graph",
).to_frame()

# %%
fig, axes = plt.subplots(1, 2)
show_section(
    axes[0], euclid, "Euclidean distance", "Euclidean distance (m)", levels=(5, 10, 15)
)
show_section(
    axes[1], geo, f"Geological distance, ratio {RATIO}",
    "Geological distance (m across bedding)", levels=(5, 10, 15),
)
fig.suptitle(
    f"Distance from one cell, section y = {y_section:.1f} m "
    "(white: 5, 10, 15 m contours)"
)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.6)  # two equal-aspect sections with colorbars side by side
_ = axes[0].legend(loc="upper left")  # empty corner, clear of the unit
# sphinx_gallery_end_ignore

# %%
# The colour scales differ: a geological metre is a metre across bedding, and a metre
# along bedding counts one fifth. The 10 m geological contour runs far along the beds
# and only 10 m across them. In 3D, the red surface is the 12 m isosurface, cut open
# at the source; the cut face carries 4 and 8 m contours. It runs the full 40 m in y:
# that direction lies in the beds, so it is cheap.

# %%
REACH_3D = 12.0  # figure choice: geological metres
points = pv.ImageData(
    dimensions=shape, spacing=spacing, origin=extent[::2] + spacing / 2
)
points["distance"] = np.nan_to_num(geo, nan=1e3).reshape(shape).ravel(order="F")
face = points.slice(normal="y", origin=SOURCE)
face = face.threshold(REACH_3D, scalars="distance", invert=True)
isosurface = points.contour([REACH_3D], scalars="distance")
isosurface = isosurface.clip(normal="y", origin=SOURCE, invert=False)
rest = unit_cells.clip(normal="y", origin=SOURCE, invert=False)
contours = face.contour([4.0, 8.0], scalars="distance")
source_ball = pv.Sphere(radius=1.2, center=metric.positions[cell])

# %%
plotter = pv.Plotter()
plotter.add_mesh(face, scalars="distance", cmap="magma_r", clim=(0, REACH_3D),
                 scalar_bar_args=bar("Geological distance (m across bedding)"))
plotter.add_mesh(contours, color="white", line_width=3)
plotter.add_mesh(isosurface, color="#d9534f", smooth_shading=True,
                 label=f"{REACH_3D:g} m isosurface")
plotter.add_mesh(rest, color=unit_color, opacity=0.12, label=f"rest of '{UNIT}'")
plotter.add_mesh(source_ball, color="cyan", label="source cell")
plotter.add_title(
    f"Cells within {REACH_3D:g} m geological distance (ratio {RATIO}), "
    "cut at the source",
    font_size=10,
)
# sphinx_gallery_start_ignore
plotter.add_legend(bcolor="white", size=(0.22, 0.15), loc="lower left", face="rectangle")
axes_and_camera(plotter, (-60, -160, 130), 1.2, focus=(50, 20, 46), ylabels=False)
# sphinx_gallery_end_ignore
plotter.show()

# %%
# How good is the graph?
# ----------------------
# Graph paths zig-zag along lattice directions, so they overestimate the shortest
# distance. With ratio 1 the metric is Euclidean: on one limb the graph distance
# should match the straight line. Other ratios have no exact answer here, so each
# stencil is compared with radius 4. That checks convergence, not true error.
#
# ``excess`` gives the median and the P90 of a distance quotient minus one, in %.

# %%
RATIOS = (1, 5, 20)
same_limb = np.abs(metric.positions[:, 0] - SOURCE[0]) < 15
near = (euclid > 0) & same_limb  # same limb: straight lines stay inside


def excess(quotient):
    """Median and P90 of a distance quotient minus one, in %."""
    return {
        "median (%)": 100 * np.median(quotient - 1),
        "P90 (%)": 100 * np.percentile(quotient - 1, 90),
    }


# %%
# The distance from the source for every ratio and stencil radius 1 to 4:

# %%
by_ratio = {
    ratio: {
        radius: geological_distance(metric_at(model, ratio), radius=radius)[0]
        for radius in (1, 2, 3, 4)
    }
    for ratio in RATIOS
}
fields = {ratio: by_radius[STENCIL_RADIUS] for ratio, by_radius in by_ratio.items()}

# %%
# Ratio 1 against the straight line, and each ratio against radius 4, for radii 1
# to 3:

# %%
straight = "ratio 1 against the straight line"
results = {
    (straight, k): excess(by_ratio[1][k][near] / euclid[near]) for k in (1, 2, 3)
}
for ratio, by_radius in by_ratio.items():
    ok = by_radius[4] > 0
    for k in (1, 2, 3):
        quotient = by_radius[k][ok] / by_radius[4][ok]
        results[(f"ratio {ratio} against radius 4", k)] = excess(quotient)
table = pd.DataFrame.from_dict(results, orient="index")
table.rename_axis(["comparison", "radius"]).unstack("radius").round(1)

# %%
# The anisotropy ratio
# --------------------
# The ratio sets how much cheaper a step along bedding is. Ratio 1 is isotropic, but
# paths still stay inside the unit. At ratio 20 the whole layer is close along its
# length: distance then measures mostly the position across the layer. The check
# above matters most here: at ratio 20 radius 1 is far off, radius 3 within a few %.

# %%
fig, axes = plt.subplots(1, 3, sharey=True)
for ax, ratio in zip(axes, RATIOS):
    image = show_section(ax, fields[ratio], f"ratio {ratio}", vmin=0, vmax=30)
fig.colorbar(
    image, ax=axes, shrink=0.8, label="Geological distance (m across bedding)",
    extend="max",
)
fig.suptitle(
    f"Geological distance for three anisotropy ratios, y = {y_section:.1f} m "
    "(white: 5 and 10 m contours; star: source)"
)
# sphinx_gallery_start_ignore
fig.set_size_inches(13, 4.2)  # three equal-aspect sections side by side
for ax in axes[1:]:
    ax.set_ylabel("")
# sphinx_gallery_end_ignore

# %%
# Faults as barriers
# ------------------
# The faulted variant has a vertical fault at x = 50 m. It has no vertical offset in
# this model, but it splits each unit into two fault blocks. The metric labels each
# (unit, fault block) pair, and the graph never joins different labels. So the fault
# is a barrier even with ``fault_block=None``; ``fault_block=0`` or ``1`` picks a side.
# The domain keys of the metric are its (lith id, fault block) pairs:

# %%
faulted = make_geological_model(
    "faulted", resolution=RESOLUTION, compute_gradients=True
)
both = metric_at(faulted, RATIO)
FAULT_SOURCE = np.array([44.0, 21.7, 70.0])  # figure choice: just west of the fault
barrier, fault_graph = geological_distance(both, source=FAULT_SOURCE)
pd.DataFrame(both.metadata["domain_keys"], columns=["lith id", "fault block"])

# %%
# The Euclidean distance from the same source, the cells the graph reaches, and the
# size of each connected component of the graph.

# %%
f_active = both.active_mask.ravel()
f_to_source = np.linalg.norm(both.positions - FAULT_SOURCE, axis=1)
f_cell = int(np.argmin(np.where(f_active, f_to_source, np.inf)))
f_from_cell = np.linalg.norm(both.positions - both.positions[f_cell], axis=1)
f_euclid = np.where(f_active, f_from_cell, np.nan)
reached = np.isfinite(barrier)
sizes = np.unique(fault_graph.component_ids, return_counts=True)[1]

# %%
# The cell counts. Some cells within 15 m Euclidean of the source lie across the
# fault; the graph reaches none of them.

# %%
west_only = metric_at(faulted, RATIO, fault_block=0)
pd.Series(
    {
        "cells, fault_block=None": f_active.sum(),
        "cells per connected component": sizes.tolist(),
        "cells, fault_block=0": west_only.active_mask.sum(),
        "cells within 15 m Euclidean of the source": np.sum(f_euclid <= 15),
        "of them across the fault": np.sum((f_euclid <= 15) & ~reached),
        "cells the graph reaches": reached.sum(),
        "farthest reached cell, x (m)": both.positions[reached, 0].max(),
    },
    name="value",
).to_frame()

# %%
fig, axes = plt.subplots(1, 2)
panels = (
    (f_euclid, "Euclidean distance", "Euclidean distance (m)"),
    (barrier, f"Geological distance, ratio {RATIO}",
     "Geological distance (m across bedding)"),
)
for ax, (values, title, label) in zip(axes, panels):
    show_section(ax, values, title, label, mask=both.active_mask,
                 source=FAULT_SOURCE, levels=None)
    ax.axvline(50.0, color="k", ls="--", lw=1, label="fault-block boundary")
fig.suptitle(
    f"Distance across a fault, y = {y_section:.1f} m "
    "(grey: unreachable cells of the unit)"
)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.6)  # two equal-aspect sections with colorbars side by side
for ax in axes:
    ax.legend(loc="upper left")  # empty corner, clear of the unit
# sphinx_gallery_end_ignore

# %%
# In 3D the east fault block of the unit stays grey: no path reaches it.

# %%
reached_or_not = np.where(f_active, np.nan_to_num(barrier, nan=-1.0), np.nan)
f_cells = cell_grid(reached_or_not, "distance").threshold(-2.0)
near_half = f_cells.threshold(0.0).clip(normal="y", origin=(0, y_section, 0),
                                        invert=False)
fault_plane = pv.Plane(center=(50, 20, 55), direction=(1, 0, 0), i_size=90, j_size=40)

# %%
plotter = pv.Plotter()
plotter.add_mesh(near_half, cmap="magma_r",
                 scalar_bar_args=bar("Geological distance (m across bedding)"))
plotter.add_mesh(f_cells.threshold((-2.0, -0.5)), color="#c8c8c8", label="unreachable")
plotter.add_mesh(fault_plane, color="k", opacity=0.25, label="fault")
plotter.add_mesh(pv.Sphere(radius=1.5, center=both.positions[f_cell]), color="cyan",
                 label="source cell")
plotter.add_title("Faulted variant: the fault stops the geological distance",
                  font_size=10)
# sphinx_gallery_start_ignore
plotter.add_legend(bcolor="white", size=(0.2, 0.15), loc="lower left", face="rectangle")
axes_and_camera(plotter, (-80, -170, 150), 0.8, focus=(58, 20, 62))
# sphinx_gallery_end_ignore
plotter.show()

# %%
# What this means for an estimate
# -------------------------------
# An estimate weights the samples by their covariance with a cell. In
# :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` that covariance
# decays with this distance, so it sets the kriging weights. Every composite of a
# domain still informs every cell. The series uses ``CHOICES['anisotropy_ratio']`` per
# fault block, from
# :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py` on. We
# count the cells of the folded unit within 10 geological metres of the source.

# %%
REACH = 10.0  # figure choice: geological metres
series_ratio = CHOICES["anisotropy_ratio"]
fields[series_ratio] = geological_distance(metric_at(model, series_ratio))[0]
print(f"The resource series uses anisotropy_ratio {series_ratio:g}.")


def within(distance):
    """Cells within REACH of the source, and their span in x."""
    inside = distance <= REACH
    return {"cells": inside.sum(), "span in x (m)": np.ptp(metric.positions[inside, 0])}


rows = {"Euclidean": within(euclid)}
rows |= {f"ratio {ratio:g}": within(d) for ratio, d in sorted(fields.items())}
reach = pd.DataFrame.from_dict(rows, orient="index").round(1)
reach.rename_axis(f"within {REACH:g} m of the source")

# %%
# At the series ratio of 2, one sample reaches nearly twice as far along the beds as
# in Euclidean distance (36 m against 20 m in x). It never reaches across a fault.
# The series computes the distance through an embedding:
# :ref:`sphx_glr_tutorials_e_geological_space_c03_embeddings_and_tetrahedra.py`
# measures that approximation.
# :ref:`sphx_glr_tutorials_g_resource_estimation_p16_anisotropy_and_the_estimate.py`
# follows the ratio down to tonnes and metal.

# %%
# Choices made here
# -----------------
# * The ``lower`` unit of the example fold, on a 50 x 12 x 50 grid.
# * ``continuity_scale`` 1, so distances are metres across bedding.
# * Anisotropy ratios 1, 5 and 20 for teaching; the resource series uses 2.
# * Graph edges in all directions up to 3 cells away (``stencil_radius`` 3), from the
#   error check above.
# * Source points and the 10 m and 12 m reaches are figure choices.

# %%
# With real data
# --------------
# * The metric is only as good as the GemPy gradients. Compare the normals with
#   measured dips before trusting distances.
# * The barrier follows the fault-block label of each cell, so its position is only
#   as accurate as the grid. Refine the grid near faults that matter.
# * The ratio is the CP's modelling choice. Directional variograms along and across
#   bedding inform it.
#   :ref:`sphx_glr_tutorials_e_geological_space_b02_local_anisotropy_maps.py` shows
#   them and lets the ratio vary in space.

# %%
# Exercises
# ---------
# * Set ``CONTINUITY_SCALE = 2``. How do the step costs in the table and the
#   distance contours change?
# * Move ``SOURCE`` to the fold crest at x = 50 m. Is the ratio-20 field symmetric?
# * Build the faulted graph with ``fault_block=1`` and a source in the east. How
#   many cells does it hold?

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


def package_row(package):
    """Installed metadata and imported module of one package."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, "__file__", None)
    imported = "not imported" if module is None else getattr(module, "__version__", "?")
    folder = str(Path(source).parent) if source else "no file"
    return {"installed metadata": installed, "imported": imported, "folder": folder}


# %%
# One row per package.

# %%
packages = (
    "gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "pyvista",
    "matplotlib", "pandas",
)
pd.DataFrame({package: package_row(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 5
