"""
From a Field Map: Contacts and Strike/Dip
=========================================

Turning contact traces and strike/dip measurements from a map into a model of a fold

A field map holds two kinds of data: contact traces, where a boundary between two units
crosses the ground, and strike/dip measurements, where a boundary was measured. GemPy
takes the same two kinds of data, called *surface points* and *orientations*, but in a
different form: points need a 3D position, and an orientation is a dip direction and dip.
This page converts a small synthetic map, step by step, into a model of a plunging fold,
and then draws the computed geological map next to the input.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 20 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas scipy

   **Beyond core GemPy:** ``gempy_viewer`` (map and section plots), ``matplotlib``
   (the input map), ``pandas`` (tables), ``scipy`` (sampling the elevation grid)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` introduces surface points,
   orientations and structural elements.
   :ref:`sphx_glr_tutorials_first_steps_b02_points_and_orientations.py` covers the two
   kinds of data in detail,
   :ref:`sphx_glr_tutorials_first_steps_g07_your_own_data.py` shows how to load them from
   a spreadsheet, and :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`
   covers the DEM as topography. Terms are collected in :doc:`/guides/glossary`.
"""

# %%
# The map
# -------
# The data are made up, so the page needs no downloads. The area is 1000 m by 1000 m,
# in map coordinates where x is east and y is north, with elevations in metres. There are
# three units: *Upper*, *Middle* and the *Basement* below them. The map shows two contacts
# (Upper over Middle, and Middle over Basement), a digital elevation model (DEM) and ten
# strike/dip measurements.

# %%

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
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_dilation

CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
EXTENT = [0, 1000, 0, 1000, 0, 400]  # xmin, xmax, ymin, ymax, zmin, zmax in metres

# %%
# The DEM is a regular grid of ground elevations, one value every 10 m. Here it is
# computed from a formula, standing in for a raster you would load from a file.

# %%
dem_x = np.linspace(0, 1000, 101)
dem_y = np.linspace(0, 1000, 101)
dem_xx, dem_yy = np.meshgrid(dem_x, dem_y, indexing="ij")
dem_z = (
    200
    + 30 * np.cos(2 * np.pi * dem_xx / 1000 + 1.0)
    + 30 * np.sin(2 * np.pi * dem_yy / 1200 + 0.5)
)
print(f"Ground elevation: {dem_z.min():.0f} to {dem_z.max():.0f} m")

# %%
# Contact traces were digitised from the map as polylines. Each line is a list of
# ``(x, y)`` vertices about 100 m apart, rounded to 5 m. They carry no elevation: that
# comes from the DEM.

# %%
traces = {
    "Upper": [  # the contact at the base of the Upper unit
        [(350, 0), (335, 110), (315, 220), (280, 325), (250, 440), (210, 535),
         (155, 630), (85, 720), (0, 675)],
        [(1000, 675), (965, 780), (925, 870), (865, 905), (835, 805), (790, 710),
         (750, 610), (720, 515), (680, 415), (640, 315), (620, 205), (610, 105),
         (600, 0)],
    ],
    "Middle": [  # the contact at the base of the Middle unit
        [(725, 1000), (725, 900), (705, 795), (680, 690), (655, 595), (615, 495),
         (570, 395), (520, 315), (425, 320), (370, 410), (325, 495), (295, 600),
         (250, 695), (230, 790), (220, 895), (205, 995)],
    ],
}

# %%
# The strike/dip measurements are in the format a field book uses: location (x, y),
# strike as an azimuth in degrees from north, and dip in degrees. Strike follows the
# right-hand rule, which is explained below.

# %%
measurements = pd.DataFrame(
    [
        (150, 200, 155, 17), (250, 650, 166, 31), (380, 300, 170, 32),
        (420, 850, 162, 26), (620, 250, 16, 30), (700, 600, 10, 35),
        (860, 300, 39, 13), (880, 800, 52, 10), (520, 150, 54, 11),
        (60, 500, 31, 12),
    ],
    columns=["x", "y", "strike", "dip"],
)
measurements

# %%
# This is the input map: elevation contours from the DEM, the traces, and a strike/dip
# symbol at each station. The symbol is a line along the strike with a short tick toward
# the dip direction, labelled with the dip. The same symbols are drawn on the result
# further down.

# %%
UNIT_COLORS = {"Upper": "#e5a03c", "Middle": "#a1c349", "Basement": "#015482"}

# %%

# sphinx_gallery_start_ignore
def plot_strike_dip(ax, table, length=70.0):
    """Draw strike/dip symbols: strike line, tick toward the dip direction, dip label."""
    for row in table.itertuples():
        strike, tick_dir = np.radians(row.strike), np.radians(row.strike + 90)
        along = np.array([np.sin(strike), np.cos(strike)]) * length / 2
        across = np.array([np.sin(tick_dir), np.cos(tick_dir)]) * length / 4
        centre = np.array([row.x, row.y])
        ax.plot(*np.c_[centre - along, centre + along], color="C3", lw=1.5, zorder=5)
        ax.plot(*np.c_[centre, centre + across], color="C3", lw=1.5, zorder=5)
        ax.annotate(f"{row.dip:.0f}", centre + 2.2 * across, ha="center", va="center",
                    zorder=5)


def plot_traces(ax, color=None, **kwargs):
    for name, lines in traces.items():
        for i, line in enumerate(lines):
            ax.plot(*np.array(line).T, color=color or UNIT_COLORS[name], lw=2.5,
                    zorder=8,
                    label=f"Base of {name}" if i == 0 else None, **kwargs)


def map_axes(ax):
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.set_aspect("equal")
    ax.set_xlabel("x (east, m)")
    ax.set_ylabel("y (north, m)")


# sphinx_gallery_end_ignore
fig, ax = plt.subplots()
contours = ax.contour(dem_xx, dem_yy, dem_z, levels=np.arange(150, 270, 20),
                      cmap="Greys", linewidths=0.8)
ax.clabel(contours, fmt="%d m")
plot_traces(ax)
plot_strike_dip(ax, measurements)
map_axes(ax)
ax.set_title("Input map")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0));

# %%
# Strike and dip to dip direction and azimuth
# -------------------------------------------
# Where a dipping plane is cut by a horizontal plane, the line of intersection is
# horizontal; its azimuth is the *strike*. The *dip* is the steepest angle the plane
# makes with the horizontal, measured at right angles to the strike. The right-hand rule
# fixes which way the plane goes down: look along the strike azimuth, and the plane dips
# to your right. The *dip direction* is the azimuth of that downward slope, so it is the
# strike plus 90 degrees. A plane with strike 000 (north) dips east, and one with strike
# 180 (south) dips west.
#
# GemPy asks for the dip direction, and calls it ``azimuth`` (as the dip direction, not
# the strike). It also asks for a *polarity*: ``+1`` when the beds are right way up: the
# gradient points up, away from the plane toward the younger beds. ``-1`` flips it, for
# overturned beds whose younger side faces down. Use ``-1`` only when you know the beds
# are upside down.

# %%
measurements["azimuth"] = (measurements["strike"] + 90) % 360
measurements["polarity"] = 1
measurements

# %%
# Inside the model, the orientation is the *gradient* of the scalar field: a vector
# that stands at right angles to the surface and points toward younger rock. Its
# components follow from the dip :math:`\delta` and azimuth :math:`\alpha`:
#
# .. math::
#
#    G = (\sin\delta\,\sin\alpha,\; \sin\delta\,\cos\alpha,\; \cos\delta)
#
# multiplied by the polarity. The horizontal part points toward the dip direction, which
# is why a tilted surface needs the azimuth to be the dip direction and not the strike. A
# flat surface has dip 0 and a gradient straight up, :math:`(0, 0, 1)`.
# ``gp.add_orientations`` makes this conversion when it is given ``orientation`` as
# (azimuth, dip, polarity) columns. The same formula in NumPy gives the numbers to
# check against:

# %%
alpha, delta = np.radians(measurements["azimuth"]), np.radians(measurements["dip"])
gradients = np.c_[
    np.sin(delta) * np.sin(alpha), np.sin(delta) * np.cos(alpha), np.cos(delta)
] * measurements[["polarity"]].to_numpy()
pd.DataFrame(gradients, columns=["G_x", "G_y", "G_z"]).head(3)

# %%
# Contact traces to surface points
# --------------------------------
# A surface point needs x, y and z. The traces have x and y, and the DEM supplies z
# because a contact trace lies on the ground. Two steps get there. First, resample each
# polyline at regular spacing along its length, so that the points are evenly spread
# whatever the number of digitised vertices. Second, read the elevation at each point
# from the DEM, with bilinear interpolation.

# %%
dem = RegularGridInterpolator((dem_x, dem_y), dem_z)


def resample(line, spacing):
    """Points every ``spacing`` metres along a polyline (the end vertices included)."""
    line = np.asarray(line, dtype=float)
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    along = np.linspace(0, length[-1], max(int(length[-1] // spacing) + 1, 2))
    return np.c_[np.interp(along, length, line[:, 0]),
                 np.interp(along, length, line[:, 1])]


# %%
# Every trace is resampled every 50 m and draped on the DEM. The table gives the number
# of points and the range of elevation of each contact.

# %%
surface_points = {}
for name, lines in traces.items():
    xy = np.vstack([resample(line, spacing=50.0) for line in lines])
    surface_points[name] = np.c_[xy, dem(xy)]  # columns x, y, z

pd.DataFrame(
    {name: {"points": len(xyz), "z min (m)": xyz[:, 2].min(),
            "z max (m)": xyz[:, 2].max()}
     for name, xyz in surface_points.items()}
).T

# %%
# The elevations are not constant along a trace. A contact that wanders over a hill
# sits at the elevation of the hill at every point, and this is the evidence for how the
# contact dips. A trace that follows the contours around valleys and spurs (the rule of
# Vs) is a horizontal contact, and a trace that crosses contours tells how steep the
# contact is. If the traces were put at one elevation the model would see a flat
# contact, whatever the strikes said.

# %%
# Building the model
# ------------------
# One structural group holds the two contacts, because the units are conformable. The
# group lists elements from the youngest unit to the oldest; each element is a unit,
# and the surface points of an element lie on the *base* of that unit. Below the last
# element GemPy adds the basement. (Older pages and API names call a group a "series";
# a group is also a "stack", as in ``map_stack_to_surfaces``.)
#
# All orientations of a group share one scalar field, so they can be attached to any of
# its elements. They go to the *Upper* element here.

# %%
elements = [
    gp.data.StructuralElement(
        name=name,
        color=UNIT_COLORS[name],
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], names=name
        ),
        orientations=gp.data.OrientationsTable.initialize_empty(),
    )
    for name, xyz in surface_points.items()
]

# %%
# The group and the model extent complete the set-up. Nothing is computed yet.

# %%
frame = gp.data.StructuralFrame(
    structural_groups=[gp.data.StructuralGroup(
        name="Stratigraphy",
        elements=elements,
        structural_relation=gp.data.StackRelationType.ERODE,
    )],
    color_gen=gp.data.ColorsGenerator(),
)
geo_model = gp.create_geomodel(
    project_name="field_map",
    extent=EXTENT,
    resolution=[60, 60, 40],
    structural_frame=frame,
)

# %%
# The orientations sit on the ground at the measurement stations, so their elevations
# also come from the DEM.

# %%
stations = measurements[["x", "y"]].to_numpy()
gp.add_orientations(
    geo_model=geo_model,
    x=stations[:, 0],
    y=stations[:, 1],
    z=dem(stations),
    elements_names=["Upper"] * len(measurements),
    orientation=measurements[["azimuth", "dip", "polarity"]].to_numpy(),
)

# %%
# The check promised above: the gradients that GemPy stored agree with the formula.

# %%
stored = geo_model.orientations_copy.grads
print("Gradients agree with the formula:", np.allclose(stored, gradients))

# %%
# The topography is the DEM, given to GemPy as a list of ``(x, y, z)`` vertices. With the
# topography set, ``compute_model`` also evaluates the model on the ground surface,
# which gives the geological map. GemPy resamples the vertices onto the model's x-y
# resolution, using the nearest vertex, so the ``resolution`` argument also sets the map
# resolution: 60 by 60 cells here (about 17 m), not the 101 by 101 of the 10 m DEM. The
# surface point elevations above were interpolated from the finer DEM, so they can differ
# slightly from the ground the model uses.

# %%
vertices = np.c_[dem_xx.ravel(), dem_yy.ravel(), dem_z.ravel()]
gp.set_topography_from_arrays(geo_model.grid, vertices)
gp.compute_model(geo_model, CONFIG)

# %%
# The folded model
# ----------------
# A section across the fold shows the structure that the map data
# imply: the three units are folded into an anticline in the middle with synclines on
# both sides, and the core of the anticline is eroded down to the basement. GemPy names
# the unit it adds below the last element ``basement``.
#
# The section is drawn without the viewer's data points. The viewer's data projection
# does not select a band on both sides of the section today, so this page selects the
# band itself: the surface points within 50 m of the section, on either side, are
# drawn as circles over the section. The section is the middle cell, at about y = 500 m.

# %%
p2d = gpv.plot_2d(
    geo_model, direction="y", cell_number="mid", show_topography=True,
    show_data=False, show=False
)
ax = p2d.axes[0]
n_near, n_all = 0, 0
for name, xyz in surface_points.items():
    near = np.abs(xyz[:, 1] - 500) <= 50
    n_near += near.sum()
    n_all += len(xyz)
    ax.scatter(xyz[near, 0], xyz[near, 2], color=UNIT_COLORS[name], edgecolor="white",
               zorder=10, label=f"Base of {name}, within 50 m")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
print(f"Surface points within 50 m of the section: {n_near} of {n_all}")
plt.show()

# %%
# The same model in 3D, with the ground surface as a map:

# %%
gpv.plot_3d(geo_model, show_topography=True, show_data=False)

# %%
# The geological map
# ------------------
# The geological map is the model's unit at the elevation of the ground, evaluated on
# the topography grid. Compare it with the input map above. The circles are the surface
# points sampled from the traces, the dashed dark lines are the input traces and the
# symbols are the strike/dip stations. The computed boundaries should run through the
# circles, because they are the data.

# %%
p2d = gpv.plot_2d(
    geo_model, section_names=["topography"], show_boundaries=False, show=False
)
ax = p2d.axes[0]
plot_traces(ax, color="k", ls="--")
plot_strike_dip(ax, measurements)
ax.set_title("Computed geological map and input data")
plt.show()

# %%
# Because the data here are synthetic, the true geology is known and the map can be
# scored. The truth is a cosine fold with a plunge, and the ground is the DEM above.

# %%
def true_unit(x, y, z):
    """Unit of the synthetic fold at (x, y, z): 0 Upper, 1 Middle, 2 Basement."""
    fold = 90 * np.cos(2 * np.pi * (x - 500) / 800) + 0.15 * (y - 500)
    return np.where(z > 230 + fold, 0, np.where(z > 150 + fold, 1, 2))


ground = geo_model.grid.topography.values_2d  # (nx, ny, 3): x, y, z of the ground
geological_map = geo_model.solutions.raw_arrays.geological_map
truth = true_unit(ground[..., 0], ground[..., 1], ground[..., 2])
computed = geological_map.reshape(truth.shape)
computed_unit = computed.astype(int) - 1  # ids 1, 2, 3 are Upper, Middle, Basement

# %%
# A wrong cell matters less if it is beside a true contact, so the two are counted apart.

# %%
wrong = computed_unit != truth
# a cell is next to a true contact if the true unit changes within one cell of it
contact = np.zeros_like(wrong)
contact[1:, :] |= truth[1:, :] != truth[:-1, :]
contact[:-1, :] |= truth[:-1, :] != truth[1:, :]
contact[:, 1:] |= truth[:, 1:] != truth[:, :-1]
contact[:, :-1] |= truth[:, :-1] != truth[:, 1:]
contact_zone = binary_dilation(contact)
print(f"Unit ids in the computed map: {np.unique(computed)}",
      f"Map cells with the right unit: {np.mean(computed_unit == truth):.1%}",
      f"Wrong cells: {wrong.sum()} of {wrong.size}; "
      f"within one cell of a true contact: {(wrong & contact_zone).sum()}", sep="\n")

# %%
# The computed map has the right unit in nearly all cells. The map has 60 by 60 cells,
# each about 17 m across, so the cells that differ are the ones along the contacts, where
# a small shift of the line changes the unit. The printed numbers above give the count
# of wrong cells and how many of them lie within one cell of a true contact. With real
# data there is no truth to compare with, so keep some measurements out of the model
# and compare them with the computed dip afterwards, or check that the contacts match
# traces you did not use.

# %%
# What to watch for with real map data
# ------------------------------------
# - **Elevation of the traces.** The contact z values come from the DEM. A DEM that is
#   coarse or shifted against the map moves the points vertically, and the contact dips
#   differently as a result. Traces in steep terrain constrain the dip far better than
#   traces on flat ground.
# - **Dip direction against strike.** Passing the strike where GemPy expects the dip
#   direction rotates every orientation by 90 degrees. The gradient check above cannot
#   catch this, because it uses the same azimuth column on both sides. The strike/dip
#   symbols plotted over the computed map do.
# - **Polarity.** The orientations here are all upright. If part of a fold is
#   overturned, use polarity ``-1`` for those measurements.
# - **Data near the edge.** Traces and measurements close to the model boundary
#   have less data on the outer side, and the interpolation there is less constrained.
#
# If the map is already digitised,
# :ref:`sphx_glr_how_to_data_b02_gis_layers_to_gempy.py` reads the
# contacts, the dips and the DEM from GIS files.

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "pandas", "scipy")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 4
