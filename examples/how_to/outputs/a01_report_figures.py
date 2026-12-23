"""
Report-Quality Figures: Section and Map
=======================================

A labelled cross-section and geological map with legend, scale bar, vertical exaggeration and print export

``gempy_viewer`` draws figures for looking at a model. A report or a paper asks for more:
a legend in stratigraphic order, unit and fault labels, a scale bar, a stated vertical
exaggeration, a section trace on the map, and a file at a fixed size and resolution. This
page builds a faulted model with topography and shows two routes. The first adjusts a
``plot_2d`` figure. The second draws the section and the map with matplotlib from the arrays
the model already holds, which gives full control. The page ends by saving the figure at
journal size as a 300 dpi PNG, a PDF and an SVG.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 25 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib scipy

   **Beyond core GemPy:** ``gempy_viewer`` (the quick figure), ``matplotlib``
   (the custom figure and the export), ``scipy`` (connected regions for labels and
   the topography profile)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_d04_2d_visualization.py` covers ``plot_2d``.
   The section arrays used in route 2 are explained in
   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.
   :ref:`sphx_glr_tutorials_first_steps_i09_looking_at_results.py` introduces the plots. Terms are
   collected in :doc:`/guides/glossary`.
"""

# %%
# The model
# ---------
# The model is the graben of
# :ref:`sphx_glr_tutorials_b_fundamentals_e05_3d_visualization.py`: two normal faults, six
# stratigraphic units and a basement. The input data are downloaded from ``gempy_data``
# and checked against hashes. The topography is **synthetic**: a seeded random surface,
# so the page needs no DEM file. ``set_topography_from_random`` uses numpy's global
# random generator, so the seed is set right before the call.
#
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.
#
# One section, ``A_A``, is defined *before* the model is computed. Active grids add up,
# so a single ``compute_model`` fills the volume, the section and the geological map.

# %%

# sphinx_gallery_start_ignore
import sys
import time

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import tempfile
from pathlib import Path

import gempy as gp
import gempy_viewer as gpv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

# %%
# The structural data come from two CSV files.

# %%
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/lisa_models/"
hash_points = "8c72af50fc56389b620c6458a6af23915b121b5e655b3ce179a790636dc529a5"
hash_orientations = "87cf30b08b5be03b38c5e6d288fa7bb8855263704efb62c7c3cd77673eaae96d"

geo_model = gp.create_geomodel(
    project_name="Graben", extent=[0, 2000, 0, 2000, 0, 1600],
    resolution=[50, 50, 40], refinement=5,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "foliations7.csv",
        path_to_surface_points=path_to_data + "interfaces7.csv",
        hash_surface_points=hash_points,
        hash_orientations=hash_orientations,
    )
)

# %%
# Each fault gets its own group and is flagged as a fault. The six units share one group.

# %%
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Fault_1": 'Fault_1',
        "Fault_2": 'Fault_2',
        "Strat_Series": ('Sandstone', 'Siltstone', 'Shale', 'Sandstone_2', 'Schist',
                         'Gneiss'),
    }
)
_ = gp.set_is_fault(geo_model, ['Fault_1', 'Fault_2'])

# %%
# The topography and the section are two more grids of the same model.

# %%
np.random.seed(1515)
gp.set_topography_from_random(
    grid=geo_model.grid,
    fractal_dimension=1.2,
    d_z=np.array([1150, 1550]),
    topography_resolution=np.array([200, 200])
)

gp.set_section_grid(geo_model.grid, {'A_A': ([100, 1700], [1900, 300], [400, 200])})

# %%
# The section runs from (100, 1700) to (1900, 300) with 400 by 200 cells.

# %%

t0 = time.time()
gp.compute_model(geo_model)
print(f"compute_model: {time.time() - t0:.1f} s")

# %%
# Route 1: adjust a ``plot_2d`` figure
# ------------------------------------
# ``plot_2d`` accepts ``ve`` (vertical exaggeration) and ``figsize``, and returns an object
# whose ``axes`` and ``fig`` can be edited afterwards. Three things are worth changing
# for a report:
#
# - **The title.** The default title of a named section is the internal section name (here
#   ``A_A``), and for some other panel types it is wrong. Set your own.
# - **The data.** On a section ``plot_2d`` also draws input points and orientations that lie
#   near the plane, and its legend comes with them. For a report that has its own legend
#   (below), switch the data off with ``show_data=False``; this also removes the built-in
#   legend. The viewer's projection of input data onto a section is not reliable
#   (known viewer issue), which is another reason to leave them out of a published section.
# - **The aspect.** ``ve`` sets the axes aspect, so the tick labels stay in true metres
#   while the picture is stretched.

# %%

p = gpv.plot_2d(
    geo_model,
    section_names=['A_A'],
    show_topography=True,
    show_data=False,
    ve=2,
    # sphinx_gallery_start_ignore
    figsize=(9, 5),
    # sphinx_gallery_end_ignore
    show=False,
)
ax = p.axes[0]
ax.set_title("Section A-A', vertical exaggeration x2")
ax.set_xlabel("Position along the section: x, y (m)")
ax.set_ylabel("Elevation (m)")
plt.show()

# %%
# The horizontal tick labels of a section panel are the x, y coordinates of the points on
# the trace, so the axis label says so. The area above the topography is drawn black. This
# is enough for a draft. It has no legend, no labels on the units and faults, no
# scale bar and no statement of the section trace. Route 2 adds them.

# %%
# Route 2: draw from the model's arrays
# -------------------------------------
# The section grid and the geological map are stored in ``solutions.raw_arrays``. The
# lithology id of a cell is the position of its structural element in the frame plus one.
# Here the two faults are elements 1 and 2, so the units are ids 3 to 8 and the basement
# is 9. The ids are stored as floats, so they are rounded to integers.

# %%

elements = geo_model.structural_frame.structural_elements
colors = [e.color for e in elements]
unit_ids = {e.name: i + 1 for i, e in enumerate(elements)
            if not e.name.startswith("Fault")}
fault_names = [e.name for e in elements if e.name.startswith("Fault")]
print(unit_ids)

cmap = ListedColormap(colors)
norm = BoundaryNorm(np.arange(0.5, len(elements) + 1.5), cmap.N)

# %%
# The section. The horizontal axis is the distance along the trace (2280 m), not the x
# range of the model. Cells above the topography profile, which is sampled from the DEM
# along the trace, are masked.

# %%

sections = geo_model.grid.sections
l0, l1 = sections.get_section_args('A_A')
n_h, n_v = sections.df.loc['A_A', 'resolution']
dist = float(sections.df.loc['A_A', 'dist'])
zmin, zmax = 0, 1600

img = np.rint(geo_model.solutions.raw_arrays.sections[l0:l1]).reshape(n_h, n_v).T

# %%
# The ground along the trace is interpolated from the DEM at the centre of each column of
# cells, and everything above it is hidden.

# %%
p0, p1 = np.array([100., 1700.]), np.array([1900., 300.])
# along the trace
u = (p1 - p0) / np.linalg.norm(p1 - p0)
# horizontal normal of the section plane
nrm = np.array([-u[1], u[0]])
s = (np.arange(n_h) + 0.5) / n_h
trace_xy = p0 + s[:, None] * (p1 - p0)
topo = geo_model.grid.topography.values_2d
dem = RegularGridInterpolator((topo[:, 0, 0], topo[0, :, 1]), topo[:, :, 2],
                              bounds_error=False, fill_value=None)
z_topo = dem(trace_xy)
d_axis = s * dist
z_axis = zmin + (np.arange(n_v) + 0.5) * (zmax - zmin) / n_v
img = np.ma.masked_where(z_axis[:, None] > z_topo[None, :], img)

# %%
# The faults are drawn from the meshes of the fault elements. ``vertices`` and ``edges``
# of a structural element are in world coordinates. (The meshes in
# ``solutions.dc_meshes`` are in normalised coordinates.) Each triangle is cut with the
# vertical plane through the trace: on every triangle edge whose end points lie on
# opposite sides of the plane, the crossing point is found by linear interpolation. The
# crossing points are projected on the trace direction. The fault meshes reach above the
# DEM, so the lines are clipped at the topography.

# %%

def cut_triangle(corners, sd):
    """(d, z) points where the edges of one triangle cross the section plane."""
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        if sd[a] * sd[b] < 0:
            P = corners[a] + sd[a] / (sd[a] - sd[b]) * (corners[b] - corners[a])
            pts.append(((P[:2] - p0) @ u, P[2]))
    return pts


def fault_segments(element):
    """Line segments [(d, z), (d, z)] where the fault mesh crosses the section plane."""
    v, tris = element.vertices, element.edges
    # signed distance of each vertex
    sd = (v[:, :2] - p0) @ nrm
    cuts = [cut_triangle(v[tri], sd[tri]) for tri in tris]
    return [pts for pts in cuts if len(pts) == 2]


# %%
# Each segment is sampled, so that only the part below the ground is drawn.

# %%
def clipped_line(a, b, n=30):
    """The part of segment a-b below the topography profile, as masked arrays."""
    t = np.linspace(0, 1, n)
    d = a[0] + t * (b[0] - a[0])
    z = a[1] + t * (b[1] - a[1])
    inside = (d >= 0) & (d <= dist) & (z <= np.interp(d, d_axis, z_topo)) & (z >= zmin)
    return np.ma.masked_where(~inside, d), np.ma.masked_where(~inside, z)


frame_elements = {e.name: e for e in elements}
faults_in_section = {name: fault_segments(frame_elements[name]) for name in fault_names}
print({k: len(v) for k, v in faults_in_section.items()}, "segments")

# %%
# Labels, legend and scale bar are added by functions, so the same drawing can be reused
# for the export. One label per unit is placed in its largest connected region, at the
# cell farthest from the region's edge. (The centre of mass would fall outside a bent
# unit, and a unit offset by a fault can touch its other half.) Units that are too thin
# for a label are skipped; the legend names them anyway.

# %%

VE = 2


def label_position(mask, cell_size, min_half_width):
    """(col, row) where the largest region of ``mask`` is widest, None if too thin."""
    regions, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, regions, index=range(1, n + 1))
    biggest = regions == (int(np.argmax(sizes)) + 1)
    dist_to_edge = ndimage.distance_transform_edt(np.pad(biggest, 1),
                                                  sampling=cell_size)[1:-1, 1:-1]
    if dist_to_edge.max() < min_half_width:
        return None
    # many cells tie for the widest point of a layer: take the one nearest their middle
    rows, cols = np.nonzero(dist_to_edge >= 0.9 * dist_to_edge.max())
    k = np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2)
    return cols[k], rows[k]


# %%
# The position is found in cells; ``to_xy`` turns it into the coordinates of the axes.

# %%
def label_units(ax, ids, to_xy, cell_size, min_half_width=20, label_size="x-small"):
    """One label per unit, inside the largest connected region of ``ids``.

    The label goes where the region is widest (the cells farthest from its edge), so
    it is inside the unit also when the unit is bent or cut by a fault. Units that
    nowhere reach a half width of ``min_half_width`` metres are not labelled.
    """
    for name, uid in unit_ids.items():
        mask = np.ma.filled(ids == uid, False)
        spot = label_position(mask, cell_size, min_half_width)
        if spot is None:
            continue
        x, y = to_xy(*spot)
        ax.text(x, y, name.replace("_", " "), ha="center", va="center",
                size=label_size)


# %%
# Each fault is drawn segment by segment and named above its highest visible point.

# %%
def draw_fault_lines(ax, label_size):
    for name, segs in faults_in_section.items():
        top = None
        for a, b in segs:
            d, z = clipped_line(a, b)
            ax.plot(d, z, color='k', lw=1)
            if z.count() and (top is None or z.max() > top[1]):
                top = (d[np.argmax(z)], z.max())
        if top is not None:
            ax.annotate(name.replace("_", " "), top, xytext=(0, 12),
                        textcoords="offset points",
                        ha="center", size=label_size)


# %%
# The frame of the section holds the limits, the end letters of the trace and a scale
# bar, which the map uses too.

# %%
def add_scale_bar(ax):
    ax.add_artist(AnchoredSizeBar(
        ax.transData, 500, '500 m', 'lower left', frameon=False,
        size_vertical=15, pad=0.6))


def frame_section(ax):
    ax.set_xlim(0, dist)
    ax.set_ylim(zmin, zmax)
    ax.text(0, 1.02, "A", transform=ax.transAxes, ha="center", va="bottom",
            fontweight="bold")
    ax.text(1, 1.02, "A'", transform=ax.transAxes, ha="center", va="bottom",
            fontweight="bold")
    add_scale_bar(ax)
    ax.set_xlabel("Distance along section (m)")
    ax.set_ylabel("Elevation (m)")


# %%
# The complete section puts the units, the ground, the faults and the labels together.

# %%
def draw_section(ax, label_size="x-small"):
    ax.imshow(img, origin='lower', extent=[0, dist, zmin, zmax], cmap=cmap, norm=norm,
              aspect=VE, interpolation='nearest')
    ax.plot(d_axis, z_topo, color='k', lw=1)
    draw_fault_lines(ax, label_size)
    label_units(ax, img, lambda col, row: ((col + 0.5) * dist / n_h,
                                           zmin + (row + 0.5) * (zmax - zmin) / n_v),
                cell_size=((zmax - zmin) / n_v, dist / n_h), label_size=label_size)
    frame_section(ax)


fig, ax = plt.subplots()
draw_section(ax)
ax.set_title(f"Section A-A', vertical exaggeration x{VE}", pad=18)
plt.show()

# %%
# Because the axes aspect is ``VE``, a bar of 500 m on the horizontal axis is half as long
# as a bar of 500 m on the vertical axis. The scale bar is therefore only valid for
# horizontal distances, and the figure must say that the section is exaggerated.
# Dips in an exaggerated section are steeper than in nature: with true dip
# :math:`\delta` in the plane of the section, the drawn (exaggerated) dip is
# :math:`\tan\delta_{drawn} = VE \tan\delta`. The fault lines give both:

# %%

dips = {}
for name, segs in faults_in_section.items():
    pts = np.array([q for seg in segs for q in seg])
    # dz / dd
    slope = np.polyfit(pts[:, 0], pts[:, 1], 1)[0]
    dip = np.degrees(np.arctan(abs(slope)))
    drawn = np.degrees(np.arctan(VE * abs(slope)))
    dips[name] = {"dip in section (deg)": round(dip),
                  f"drawn at VE x{VE} (deg)": round(drawn)}
pd.DataFrame.from_dict(dips, orient="index").rename_axis("fault")

# %%
# The dip measured here is the dip *in the plane of the section* (an apparent dip). It equals the true
# dip only where the section is perpendicular to the fault strike. These faults strike
# along y and the section runs obliquely, so the true dips are steeper.

# %%
# The map
# -------
# The geological map is the model evaluated on the topography. Its array is reshaped to
# the DEM grid and transposed, so that ``origin='lower'`` puts north at the top. A
# hillshade of the DEM, drawn with a low alpha, gives the relief (``dy`` is negative
# because the map is drawn with ``origin='lower'``, while ``hillshade`` takes row 0 as the
# top; with the sign flipped the light comes from the north-west).  The shading darkens
# the unit colours somewhat, so they differ a little from the legend patches. The trace of the section
# and its end labels go on top.

# %%

gmap = np.rint(geo_model.solutions.raw_arrays.geological_map)
gmap = gmap.reshape(topo[:, :, 2].shape).T
hill = LightSource(azdeg=315, altdeg=40).hillshade(topo[:, :, 2].T, vert_exag=3, dx=10,
                                                   dy=-10)


# %%
# Two things are added on top of the units: the trace of the section and a north arrow.

# %%
def draw_trace(ax):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color='k', lw=1, ls='--')
    ax.text(p0[0], p0[1] + 40, "A", ha="center", va="bottom", fontweight="bold")
    ax.text(p1[0], p1[1] - 40, "A'", ha="center", va="top", fontweight="bold")


def draw_north_arrow(ax):
    ax.annotate("", xy=(0.93, 0.95), xytext=(0.93, 0.80), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))
    ax.text(0.93, 0.96, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontweight="bold")


# %%
# The map stacks the units, the hillshade and these additions, with the same scale bar as
# the section.

# %%
def draw_map(ax):
    extent = [0, 2000, 0, 2000]
    ax.imshow(gmap, origin='lower', extent=extent, cmap=cmap, norm=norm,
              interpolation='nearest')
    ax.imshow(hill, origin='lower', extent=extent, cmap='gray', alpha=0.3)
    draw_trace(ax)
    draw_north_arrow(ax)
    add_scale_bar(ax)
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)", xlim=(0, 2000),
           ylim=(0, 2000))


fig, ax = plt.subplots()
draw_map(ax)
ax.set_title("Geological map (synthetic topography)")
plt.show()

# %%
# The map has no fault lines. A fault trace on the map would be the intersection of the
# fault surface with the DEM, which this page does not compute. The faults show as
# offsets of the contacts. At the time of writing
# ``plot_2d(section_names=['topography'])`` fails with an ``IndexError`` (a known viewer
# issue). ``show_boundaries`` is on by default, so pass ``show_boundaries=False`` for a
# quick look, and take a report map from the array as above.

# %%
# One figure, ready for print
# ---------------------------
# A journal figure has a fixed width, and its text must be readable at that width. A
# double-column figure is about 174 mm wide, a single-column one about 84 mm. Pages in
# this gallery otherwise leave figure size and fonts to the gallery style; **this export cell
# is the one exception**, because print size and a 7 to 8 pt font at final size are the
# point of the page. The settings are limited to one ``rc_context`` around the export
# figure.
#
# The legend lists the units in stratigraphic order, youngest first and the basement
# last, with one entry for faults. It sits outside the axes, below the panels. Setting
# only ``font.size`` is not enough here, because the gallery style gives axis labels and
# titles their own sizes; the dictionary below sets them relative to the base size. The
# figure is saved three times into a temporary folder.

# %%

legend_items = [Patch(facecolor=colors[unit_ids[n] - 1], edgecolor='k', linewidth=0.5,
                      label=n.replace("_", " ")) for n in list(unit_ids)]
legend_items.append(Line2D([0], [0], color='k', lw=1, label="Fault"))

export_style = {
    "font.size": 8, "axes.labelsize": "medium", "axes.titlesize": "medium",
    "axes.titleweight": "normal", "axes.labelweight": "normal",
    "xtick.labelsize": "medium", "ytick.labelsize": "medium",
    "legend.fontsize": "medium", "legend.title_fontsize": "medium",
    # keep the exact figure size, no cropping
    "savefig.bbox": "standard",
}

# %%
# Both panels are redrawn by the same two functions, now 174 mm wide, and saved before
# the settings are released.

# %%
with plt.rc_context(export_style):
    fig = plt.figure(layout="constrained")
    fig.set_size_inches(174 / 25.4, 140 / 25.4)
    ax_map, ax_sec = fig.subplots(1, 2, width_ratios=[1, 1.15])
    draw_map(ax_map)
    draw_section(ax_sec, label_size=7)  # points: at least 7 pt at final size
    ax_map.set_title("a  Geological map", loc="left")
    ax_sec.set_title(f"b  Section A-A' (VE x{VE})", loc="left", pad=14)
    fig.legend(handles=legend_items, loc="outside lower center",
               ncols=len(legend_items), frameon=False, columnspacing=1.0,
               handlelength=1.2)
    plt.show()

    out_dir = Path(tempfile.mkdtemp(prefix="gempy_report_figure_")).resolve()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"graben.{ext}", dpi=300)

# %%
# Check the pixel size of the raster file and the sizes of all three.

# %%
png = plt.imread(out_dir / "graben.png")
print(f"graben.png: {png.shape[1]} x {png.shape[0]} px")
sizes = pd.Series({f.name: round(f.stat().st_size / 1024)
                   for f in sorted(out_dir.iterdir())}, name="size (kB)")
# sphinx_gallery_start_ignore
import shutil

shutil.rmtree(out_dir, ignore_errors=True)
# sphinx_gallery_end_ignore
sizes.rename_axis("file").to_frame()

# %%
# The files were written to a temporary folder. 174 mm at 300 dpi is about 2055 pixels.
# The raster image (``imshow``) stays a raster inside the PDF and the SVG; only text
# and lines are vector. A ``pcolormesh`` drawn with ``rasterized=True`` keeps file sizes
# small in the same way. Journals often ask for the fonts embedded or converted to
# outlines, which is a setting of the PDF or SVG backend and not covered here.

# %%
# What to remember
# ----------------
# - ``plot_2d`` is fast for a draft; set the title and axis labels yourself, and use
#   ``show_data=False`` for a clean section.
# - For control, take the section and map from ``solutions.raw_arrays``, round them, and
#   take colours from the structural elements.
# - Fault lines come from ``element.vertices`` and ``element.edges``, cut with the
#   section plane and clipped at the topography.
# - State the vertical exaggeration, and the fact that the drawn dips are exaggerated.
# - Set the size in millimetres, save at 300 dpi, and keep a vector copy.
#
# To use a real DEM, see
# :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`; to draw the map
# symbols for strike and dip, see
# :ref:`sphx_glr_how_to_data_a01_field_map.py`. Pages of this documentation
# follow their own figure style, described in :doc:`/guides/writing_docs`.

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with.

# %%
import pandas as pd
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "matplotlib", "scipy")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 4
