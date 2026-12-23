"""
Digitised Cross-Sections to 3D Points
=====================================

Placing lines digitised on 2D sections along their map traces, and checking what a model built from them knows

Interpreted cross-sections, from a scanned report, a published paper or a seismic line, are drawings
in a plane: distance along the line on one axis, elevation on the other. GemPy needs
points with x, y and z. This page converts a digitised table into 3D points using the
map trace of each section (a straight one and one with a kink), recovers a true dip
where two sections cross, builds a model from the result, and plots it back along the
same sections. It ends with a measurement of how well a model built from two sections
predicts a horizon away from them. The data are synthetic, so the true answer is known.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 25 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer shapely pandas scipy matplotlib

   **Beyond core GemPy:** ``shapely`` (positions along a trace), ``pandas`` (tables),
   ``scipy`` (hull and interpolation for the accuracy check), ``matplotlib``
   (figures), ``gempy_viewer`` (section plots)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_b02_cross_section.py` shows sections of a
   computed model. :ref:`sphx_glr_how_to_data_a01_field_map.py` converts map
   data in the same way, and :ref:`sphx_glr_how_to_data_d04_compass_readings.py`
   covers dip and azimuth conventions. Terms are collected in :doc:`/guides/glossary`.
"""

# %%
# The digitised sections
# ----------------------
# The area is 4000 m by 4000 m, in local projected coordinates in metres (x east, y
# north). Two sections were interpreted across it. Section A is a straight line.
# Section B has a kink: it runs south-east, then bends towards the east. Each section
# shows two horizons, *H1* and *H2*, and the topographic profile.
#
# The cell after the imports makes the two input tables. It is hidden on the rendered page because
# in your project the tables come from the digitising software. Digitisers and QGIS
# can export this kind of table, with the trace of each section drawn on the map as
# well. **The data are synthetic**: the horizons are a known formula, so that the model
# can be compared with the truth at the end. Digitising noise is added: 5 m in
# elevation and 10 m in distance. The tables are written to a temporary folder and
# read back, as you would read your own files; nothing is written to the source tree.

# %%

# sphinx_gallery_start_ignore
import sys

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
import shapely
from shapely.geometry import LineString

CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
EXTENT = [0, 4000, 0, 4000, -1200, 1000]  # xmin, xmax, ymin, ymax, zmin, zmax in metres
# small input files go here
OUT = Path(tempfile.mkdtemp(prefix="gempy_sections_")).resolve()

# %%

# sphinx_gallery_start_ignore
_S150, _C150 = np.sin(np.radians(150)), np.cos(np.radians(150))
_S60, _C60 = np.sin(np.radians(60)), np.cos(np.radians(60))


def _truth_h1(x, y):
    """The synthetic horizon H1: a plane dipping 15 degrees to azimuth 150, plus a gentle
    undulation (amplitude 60 m, wavelength 3000 m)."""
    s = (x - 2000) * _S150 + (y - 2000) * _C150
    t = (x - 2000) * _S60 + (y - 2000) * _C60
    return 100 - np.tan(np.radians(15)) * s + 60 * np.cos(2 * np.pi * t / 3000)


_rng = np.random.default_rng(5)
_vertices = {"A": [(300, 500), (3700, 3000)],
             "B": [(500, 3500), (2000, 2000), (3500, 1200)]}
_digitised, _traces = [], []
for _name, _v in _vertices.items():
    _line = LineString(_v)
    for _i, (_x, _y) in enumerate(_v):
        _traces.append((_name, _i, _x, _y))
    _d_true = np.arange(0, _line.length, 50.0)
    _xy = shapely.get_coordinates(shapely.line_interpolate_point(_line, _d_true))
    for _horizon, _offset in (("H1", 0.0), ("H2", -250.0)):
        _z = _truth_h1(_xy[:, 0], _xy[:, 1]) + _offset + _rng.normal(0, 5, len(_d_true))
        _d = np.clip(_d_true + _rng.normal(0, 10, len(_d_true)), 0, _line.length)
        _digitised += [(_name, _horizon, a, b) for a, b in zip(_d, _z)]
    _z = 250 + 40 * np.sin(_d_true / 600.0 + (0.0 if _name == "A" else 2.0))
    _digitised += [(_name, "ground", a, b) for a, b in zip(_d_true, _z)]

pd.DataFrame(_traces, columns=["section", "vertex", "x", "y"]).to_csv(
    OUT / "section_traces.csv", index=False)
pd.DataFrame(_digitised,
             columns=["section", "horizon", "distance_m",
                      "elevation_m"]).round(1).to_csv(
    OUT / "digitised.csv", index=False)

# Section B is drawn at a vertical exaggeration of 2. The two dips written on the
# drawing were measured with a protractor on the paper: tan(paper) = VE * tan(true).
_LB1 = LineString(_vertices["B"][:2]).length


def _app_dip(line, d0, d1):
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, [d0, d1]))
    return np.degrees(np.arctan(-(_truth_h1(*p[1]) - _truth_h1(*p[0])) / (d1 - d0)))


_B = LineString(_vertices["B"])
_paper = [np.degrees(np.arctan(2 * np.tan(np.radians(_app_dip(_B, a, b)))))
          for a, b in ((600, 1000), (2150, 2550))]
pd.DataFrame(
    {"section": ["B", "B", "B"],
     "note": ["drawn at VE 2", "paper dip of H1, d = 600 to 1000 m",
              "paper dip of H1, d = 2150 to 2550 m"],
     "value": [2, round(_paper[0]), round(_paper[1])]}
).to_csv(OUT / "section_notes.csv", index=False)
# sphinx_gallery_end_ignore

# %%
# Reading the tables
# ------------------
# ``section_traces.csv`` holds the map trace of each section: its vertices in order,
# with x and y. ``digitised.csv`` holds the lines: a section, a horizon, a distance
# along the section in metres and an elevation in metres.

# %%
trace_table = pd.read_csv(OUT / "section_traces.csv")
digitised = pd.read_csv(OUT / "digitised.csv")
print(f"Digitised rows per horizon: {digitised['horizon'].value_counts().to_dict()}")
digitised.head(4)

# %%
# The ``ground`` rows are the topographic profile, which the digitiser traced because
# it is also a line on the drawing. The ground is not a geological boundary: it is
# where the model is cut off, and as a horizon it would force a surface that follows
# the topography. The rows are dropped.

# %%
digitised = digitised[digitised["horizon"] != "ground"].copy()
print(f"Horizons kept: {sorted(digitised['horizon'].unique())}")

# %%
# From distance to a position on the map
# --------------------------------------
# Each trace becomes a ``shapely.LineString``. ``shapely.line_interpolate_point`` returns
# the point at a given distance along the line, and it follows the line through its
# kinks, so a section drawn with several segments needs no special treatment. Before
# using the distances, check that none is longer than the trace: a longer distance means
# a trace drawn in the wrong place or distances in the wrong unit.

# %%
traces = {
    name: LineString(group.sort_values("vertex")[["x", "y"]].to_numpy())
    for name, group in trace_table.groupby("section")
}
for name, line in traces.items():
    longest = digitised.loc[digitised["section"] == name, "distance_m"].max()
    print(f"Section {name}: trace {line.length:7.1f} m, largest digitised distance "
          f"{longest:7.1f} m, fits: {longest <= line.length}")

# %%
# The function below adds the map position of each row. The elevation read off the
# axis is the true elevation of the horizon, so it is used as z as it is.

# %%
def place_on_traces(table, traces, distance_column="distance_m"):
    """Add x and y columns: the map position of each row on the trace of its section."""
    table = table.copy()
    table["x"], table["y"] = np.nan, np.nan
    for name, line in traces.items():
        rows = table["section"] == name
        distances = table.loc[rows, distance_column].to_numpy()
        points = shapely.line_interpolate_point(line, distances)
        table.loc[rows, ["x", "y"]] = shapely.get_coordinates(points)
    return table


digitised = place_on_traces(digitised, traces).rename(columns={"elevation_m": "z"})
digitised.head(4)

# %%
# **Distance origin and direction.** A section drawn from A' to A has its distance
# counted from the right-hand end, and placing the distances on the trace as drawn
# puts every point at the mirror position. Two equal ways to correct it: reverse the
# trace with ``line.reverse()``, or turn the distances into ``length - distance``. As
# an example, take the points of section A as if they had been digitised from A' to A.
# The next cell checks that the two corrections agree, and shows how far the points move
# between the corrected and the uncorrected placement.

# %%
line = traces["A"]
distances = digitised.loc[digitised["section"] == "A", "distance_m"].to_numpy()
uncorrected = shapely.get_coordinates(shapely.line_interpolate_point(line, distances))
by_reversing = shapely.get_coordinates(shapely.line_interpolate_point(
    line.reverse(), distances))
by_subtracting = shapely.get_coordinates(
    shapely.line_interpolate_point(line, line.length - distances))
print(f"reverse() and length - distance agree: "
      f"{np.allclose(by_reversing, by_subtracting)}",
      f"Mean displacement of the uncorrected placement: "
      f"{np.hypot(*(uncorrected - by_reversing).T).mean():.0f} m "
      f"(section length {line.length:.0f} m)", sep="\n")

# %%
# The points move by up to the whole length of the section (zero only at its middle),
# with no warning from GemPy. Compare the section with the map at known
# points, such as a river crossing or a well, before trusting the direction.
#
# The map of the traces and the placed points:

# %%
horizon_colors = {"H1": "#e5a03c", "H2": "#a1c349"}
crossing = traces["A"].intersection(traces["B"])
fig, ax = plt.subplots()
for name, line in traces.items():
    ax.plot(*np.array(line.coords).T, "-", color="0.55", lw=3, zorder=1)
    ax.annotate(f"{name}", line.coords[0], xytext=(-12, 4), textcoords="offset points")
    ax.annotate(f"{name}'", line.coords[-1], xytext=(4, 4), textcoords="offset points")
for horizon, color in horizon_colors.items():
    sel = digitised["horizon"] == horizon
    ax.plot(digitised.loc[sel, "x"], digitised.loc[sel, "y"], "o", color="k", mfc=color,
            ms=4, mew=0.5, zorder=3, label=f"{horizon} points")
ax.plot(*crossing.coords[0], "k*", ms=14, zorder=4, label="crossing of A and B")
ax.plot(*traces["B"].coords[1], "kD", ms=7, zorder=4, label="kink of B")
# sphinx_gallery_start_ignore
ax.set(xlim=EXTENT[:2], ylim=EXTENT[2:4], aspect="equal",
       xlabel="x (east, m)", ylabel="y (north, m)",
       title="Section traces and digitised points on the map")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0));
# sphinx_gallery_end_ignore

# %%
# Both horizons share their map positions, as they come from the same trace, and sit
# at different elevations. The crossing of the two traces is the one place where two
# vertical drawings give two different views of one location.
#
# Vertical exaggeration
# ---------------------
# Section B is drawn at a vertical exaggeration (VE) of 2: one metre of elevation takes
# twice the paper length of one metre of distance. Reading elevations against the axis
# ticks removes the exaggeration, so the digitised table above is correct as it is.
# Dips measured on the drawing with a protractor are different: they are steeper than
# the true apparent dips, with
#
# .. math::
#
#    \tan(\delta_\mathrm{paper}) = \mathrm{VE}\,\tan(\delta_\mathrm{true})
#
# Two paper dips are written on the drawing of section B. The conversion back, and a
# check against the dip of the digitised points over the same distances:

# %%
notes = pd.read_csv(OUT / "section_notes.csv")
notes

# %%
# The fitted slopes use two 400 m windows of H1, one for each paper dip, in the
# order of the notes.

# %%
ve = float(notes.loc[0, "value"])
paper = notes.loc[1:, "value"].to_numpy(dtype=float)
converted = np.degrees(np.arctan(np.tan(np.radians(paper)) / ve))
h1_b = digitised[(digitised["section"] == "B") & (digitised["horizon"] == "H1")]
slopes = []
for lo, hi in ((600, 1000), (2150, 2550)):
    window = h1_b[h1_b["distance_m"].between(lo, hi)]
    slopes.append(np.polyfit(window["distance_m"], window["z"], 1)[0])
from_points = np.degrees(np.arctan(-np.array(slopes)))
pd.DataFrame({"paper dip (deg)": paper,
              "true apparent dip (deg)": np.round(converted, 1),
              "apparent dip from points (deg)": np.round(from_points, 1)},
             index=["600 to 1000 m", "2150 to 2550 m"])

# %%
# The two agree to within about 2 degrees, the rounding of the protractor reading plus the
# digitising noise in the fitted slope.
# The paper dip is not an input to the model. It matters when you use a dip written on
# a drawing in place of a measurement. Divide the *tangent* of the paper dip by the
# exaggeration, not the angle: a 60 degree paper dip at VE 2 is 41 degrees, not 30.
#
# An apparent dip is not a true dip
# ---------------------------------
# A section shows the dip of a surface along the section line only. If the line makes an
# angle :math:`\theta` with the dip direction of the surface, then
#
# .. math::
#
#    \tan(\delta_\mathrm{apparent}) = \tan(\delta_\mathrm{true})\,\cos\theta
#
# A section along the dip direction shows the true dip, and one along the strike shows a
# flat line. One section alone fixes one component of the dip and leaves the other
# open. Two sections that cross give two directions in the same plane, and the true
# dip follows from their cross product.
#
# For each section, fit a straight line to H1 within 200 m on each side of the
# crossing, and take the slope. On section B the crossing is only 224 m past the kink,
# so the fit stops at the kink: fitting across a kink mixes two different apparent
# dips, because each segment has its own angle with the dip direction.

# %%
h1 = digitised[digitised["horizon"] == "H1"]
kink_distance = LineString(traces["B"].coords[:2]).length


def apparent_slope(section, centre, lo=None, hi=None):
    """Slope dz/d of H1 on one section, fitted to the points between lo and hi."""
    pts = h1[h1["section"] == section]
    lo = centre - 200 if lo is None else lo
    hi = centre + 200 if hi is None else hi
    window = pts[pts["distance_m"].between(lo, hi)]
    slope, intercept = np.polyfit(window["distance_m"], window["z"], 1)
    return slope, np.polyval([slope, intercept], centre), len(window)


# %%
# The cross product needs two directions lying in the surface. Each is the horizontal
# direction of a trace at that place, with the fitted slope as its vertical part.

# %%
def direction_at(line, distance):
    """Unit horizontal direction (east, north) of a trace at a distance."""
    a, b = shapely.get_coordinates(shapely.line_interpolate_point(
        line, [distance - 1, distance + 1]))
    return (b - a) / np.hypot(*(b - a))


def dip_from_two_sections(u1, slope1, u2, slope2):
    """True dip direction and dip (degrees) from two directions in one plane."""
    v1, v2 = np.r_[u1, slope1], np.r_[u2, slope2]
    normal = np.cross(v1, v2)
    # make the normal point up
    normal *= np.sign(normal[2])
    return (np.degrees(np.arctan2(normal[0], normal[1])) % 360,
            np.degrees(np.arctan2(np.hypot(normal[0], normal[1]), normal[2])))


# %%
# The fits at the crossing give the apparent dip on each section, and the side of the
# section it falls toward:

# %%
d_a = traces["A"].project(crossing)
d_b = traces["B"].project(crossing)
slope_a, z_a, n_a = apparent_slope("A", d_a)
slope_b, z_b, n_b = apparent_slope("B", d_b, lo=kink_distance + 30)
print(f"Crossing at x, y = {crossing.x:.0f}, {crossing.y:.0f} m")
apparent = np.abs(np.degrees(np.arctan(-np.array([slope_a, slope_b]))))
pd.DataFrame({"distance along section (m)": [round(d_a), round(d_b)],
              "apparent dip (deg)": np.round(apparent, 1),
              "toward": ["end" if m < 0 else "start" for m in (slope_a, slope_b)],
              "points": [n_a, n_b]}, index=["section A", "section B"])

# %%
# Neither of these is the dip of the horizon. Combining the two gives it:

# %%
az_true, dip_true = dip_from_two_sections(
    direction_at(traces["A"], d_a), slope_a, direction_at(traces["B"], d_b), slope_b)
print(f"True dip direction / dip at the crossing: {az_true:.0f} / {dip_true:.1f} deg")

# %%
# The synthetic horizon has a known gradient, so the result can be compared with the
# truth at the same point. It is not exactly the 150 / 15 of the plane alone, because of
# the undulation. The undulation mainly turns the dip direction (by about 7 degrees at this point); the dip hardly changes.

# %%
def true_h1(x, y):
    """The synthetic H1 again, as a function, to score the results."""
    s = (x - 2000) * np.sin(np.radians(150)) + (y - 2000) * np.cos(np.radians(150))
    t = (x - 2000) * np.sin(np.radians(60)) + (y - 2000) * np.cos(np.radians(60))
    return 100 - np.tan(np.radians(15)) * s + 60 * np.cos(2 * np.pi * t / 3000)


def true_dip(x, y, e=1.0):
    """Dip direction and dip (degrees) of the synthetic H1, by finite differences."""
    fx = (true_h1(x + e, y) - true_h1(x - e, y)) / (2 * e)
    fy = (true_h1(x, y + e) - true_h1(x, y - e)) / (2 * e)
    return (np.degrees(np.arctan2(-fx, -fy)) % 360,
            np.degrees(np.arctan(np.hypot(fx, fy))))


# %%
# At the crossing, the dip recovered from the two sections and the dip of the truth
# are:

# %%
az_ref, dip_ref = true_dip(crossing.x, crossing.y)
pd.DataFrame({"dip direction (deg)": [az_true, az_ref],
              "dip (deg)": [dip_true, dip_ref]},
             index=["from the two sections", "truth"])

# %%
# Section A runs close to the strike of the surface, so it shows only a small apparent
# dip (and tilts the other way than B). Taken alone, it would suggest an almost flat
# horizon. This is the reason a section on its own cannot give an orientation to the
# model.
#
# **The kink.** The two segments of B could in principle give a second true dip at the
# kink, from the same cross product. The directions of the two segments differ by only
# about 17 degrees, so the cross product amplifies the noise of the two fits. The
# next cell tries it:

# %%
slope_b1, _, _ = apparent_slope("B", kink_distance - 200, lo=kink_distance - 400,
                                hi=kink_distance - 30)
slope_b2, _, _ = apparent_slope("B", kink_distance + 200, lo=kink_distance + 30,
                                hi=kink_distance + 400)
kink_xy = np.array(traces["B"].coords[1])
az_kink, dip_kink = dip_from_two_sections(
    direction_at(traces["B"], kink_distance - 200), slope_b1,
    direction_at(traces["B"], kink_distance + 200), slope_b2)
az_k_ref, dip_k_ref = true_dip(*kink_xy)
print(f"Apparent dips on the two segments: {np.degrees(np.arctan(-slope_b1)):.1f} and "
      f"{np.degrees(np.arctan(-slope_b2)):.1f} deg (they differ: each segment has "
      f"its own angle with the dip direction)",
      f"Dip direction / dip from B alone at the kink: {az_kink:.0f} / "
      f"{dip_kink:.1f} deg; truth {az_k_ref:.0f} / {dip_k_ref:.1f} deg", sep="\n")

# %%
# The estimate from this run may be close to the truth, but one noise draw says little.
# The next cell repeats the two segment fits and the cross product for 200 other noise
# draws of the same size as the digitising noise of section B (5 m in elevation, 10 m in
# distance, the same as the synthetic table was made with).

# %%
def kink_dip_for_noise(seed):
    """Dip direction and dip at the kink, from section B picked with new noise."""
    rng = np.random.default_rng(seed)
    d_true = np.arange(0, traces["B"].length, 50.0)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(traces["B"], d_true))
    z = true_h1(xy[:, 0], xy[:, 1]) + rng.normal(0, 5, len(d_true))
    d = np.clip(d_true + rng.normal(0, 10, len(d_true)), 0, traces["B"].length)

    def slope_between(lo, hi):
        keep = (d >= lo) & (d <= hi)
        return np.polyfit(d[keep], z[keep], 1)[0]

    return dip_from_two_sections(
        direction_at(traces["B"], kink_distance - 200),
        slope_between(kink_distance - 400, kink_distance - 30),
        direction_at(traces["B"], kink_distance + 200),
        slope_between(kink_distance + 30, kink_distance + 400))


# %%
# The range between the 5th and 95th percentile of the 200 results shows how much the
# estimate depends on the noise:

# %%
draws = np.array([kink_dip_for_noise(seed) for seed in range(200)])
spread = pd.DataFrame(np.percentile(draws, [5, 50, 95], axis=0).T,
                      columns=["5 %", "median", "95 %"],
                      index=["dip direction (deg)", "dip (deg)"])
spread["truth"] = [az_k_ref, dip_k_ref]
spread.round(1)

# %%
# The spread is wide and the median is off the truth, so the page does not trust the
# kink on its own. The model below places a second orientation at the kink with the dip
# of the crossing, at the elevation of H1 read from section B. This assumes the dip
# varies little over the roughly 220 m between the two places. That is not exact: the
# truth differs by a few degrees in dip direction between them (shown above for the
# crossing and the kink), and on real data it has to be a geological judgement.
#
# The model
# ---------
# Both horizons go into one ``ERODE`` group: one scalar field, the conformable
# stratigraphy of the field map page. The points are thinned to one every 100 m on
# each section (the digitised table has one every 50 m), which is plenty for a smooth
# horizon and keeps the interpolation light. The extent is the 4000 m square, from
# -1200 m to 1000 m in elevation. The next cell checks that both horizons stay within it
# in the region of the truth formula.

# %%
gx = np.linspace(*EXTENT[:2], 401)
zz = true_h1(*np.meshgrid(gx, gx))
print(f"True H1 over the extent: {zz.min():.0f} to {zz.max():.0f} m; "
      f"H2: {zz.min() - 250:.0f} to {zz.max() - 250:.0f} m; "
      f"model z range {EXTENT[4]} to {EXTENT[5]} m")

# %%
ordered = digitised.sort_values(["section", "horizon", "distance_m"])
# every 2nd row
thinned = ordered[ordered.groupby(["section", "horizon"]).cumcount() % 2 == 0]
print(f"Surface points: {thinned['horizon'].value_counts().to_dict()}")

# %%
# Each horizon becomes one structural element, filled with its thinned points. The
# orientation tables start empty, as the two orientations are added afterwards.

# %%
elements = [
    gp.data.StructuralElement(
        name=horizon,
        color=horizon_colors[horizon],
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=pts["x"].to_numpy(), y=pts["y"].to_numpy(), z=pts["z"].to_numpy(),
            names=horizon),
        orientations=gp.data.OrientationsTable.initialize_empty(),
    )
    for horizon, pts in thinned.groupby("horizon")
]

# %%
# The elements go into the ``ERODE`` group, and the model is created on that frame.

# %%
frame = gp.data.StructuralFrame(
    structural_groups=[
        gp.data.StructuralGroup(
            name="Horizons", elements=elements,
            structural_relation=gp.data.StackRelationType.ERODE)
    ],
    color_gen=gp.data.ColorsGenerator(),
)
geo_model = gp.create_geomodel(
    project_name="two_sections", extent=EXTENT, refinement=5, structural_frame=frame
)

# %%
# A horizon element in GemPy holds the points of the surface at the base of the unit
# of the same name: the orange unit above H1, and the green unit between H1 and H2.
#
# The two orientations go on H1. The first is the true dip at the crossing, with z
# from the two fits. The second is the same dip at the kink, with z from the fit to
# section B on the segment before it.

# %%
z_kink = np.polyval(np.polyfit(
    h1[(h1["section"] == "B") & h1["distance_m"].between(
        kink_distance - 400, kink_distance)]["distance_m"],
    h1[(h1["section"] == "B") & h1["distance_m"].between(
        kink_distance - 400, kink_distance)]["z"], 1),
    kink_distance)
gp.add_orientations(
    geo_model=geo_model,
    x=[crossing.x, kink_xy[0]],
    y=[crossing.y, kink_xy[1]],
    z=[(z_a + z_b) / 2, z_kink],
    elements_names=["H1", "H1"],
    orientation=np.array([[az_true, dip_true, 1.0], [az_true, dip_true, 1.0]]),
)

# %%
# Sections to compare with
# ------------------------
# To look at the model along the sections it was built from, add a *section grid* before
# computing. A custom section is a straight line, so the kinked B becomes two sections,
# B1 and B2. Each is given as a start, an end and a resolution (cells along the
# section, cells in depth). The section grid has to exist before ``compute_model``,
# otherwise the model must be computed again.

# %%
sections = {
    "A": (traces["A"].coords[0], traces["A"].coords[1], [200, 100]),
    "B1": (traces["B"].coords[0], traces["B"].coords[1], [200, 100]),
    "B2": (traces["B"].coords[1], traces["B"].coords[2], [200, 100]),
}
gp.set_section_grid(geo_model.grid, sections)
gp.compute_model(geo_model, CONFIG)

# %%
# The model along the sections, with the digitised points drawn over it. A custom
# section is plotted with its own distance as the x axis, from 0 at its start to its
# length at its end, so the data of B2 are drawn at their distance minus the length of
# B1. The viewer's own data display is switched off (``show_data=False``) because it
# projects the data onto custom sections incorrectly; it also removes the legend, so one is
# drawn by hand. The x axis is in metres along the section; the viewer labels its ticks
# with the map x, y coordinates of those points, which is why the axis reads "X,Y".

# %%
p2d = gpv.plot_2d(geo_model, section_names=["A", "B1", "B2"], show_data=False,
                  show=False)
windows = {"A": ("A", 0.0), "B1": ("B", 0.0), "B2": ("B", kink_distance)}
for ax, (label, (section, origin)) in zip(p2d.axes, windows.items()):
    length = LineString(sections[label][:2]).length
    for horizon, color in horizon_colors.items():
        pts = thinned[(thinned["section"] == section) & (thinned["horizon"] == horizon)]
        d = pts["distance_m"] - origin
        keep = d.between(0, length)
        ax.plot(d[keep], pts["z"][keep], "o", color="k", mfc=color, ms=6, mew=1,
                zorder=5)
    ax.set_title(f"Section {label}")
# sphinx_gallery_start_ignore
for horizon, color in horizon_colors.items():
    p2d.axes[0].plot([], [], "o", color="k", mfc=color, ms=6,
                     label=f"{horizon} digitised")
p2d.axes[0].legend(loc="lower left", frameon=True, facecolor="white", framealpha=1)
# sphinx_gallery_end_ignore
plt.show()

# %%
# The modelled boundaries follow the digitised points on all three sections, which
# they should, as those points are the data. The check that matters is elsewhere, as the
# next part shows.
#
# How good is a model from two sections?
# --------------------------------------
# Agreement with the data it was built from says nothing about the rest of the
# volume. Here the truth is known, so the surface can be compared everywhere. The cell
# below reads the vertices of the H1 surface, interpolates them onto a 50 m grid, and
# subtracts the true elevation. Only cells where the model has an H1 surface are counted
# (the first line of output gives their share).

# %%
from scipy.interpolate import griddata
from scipy.spatial import Delaunay

h1_element = next(e for e in geo_model.structural_frame.structural_elements
                  if e.name == "H1")
vertices = h1_element.vertices
gx = np.arange(0, 4001, 50.0)
GX, GY = np.meshgrid(gx, gx, indexing="ij")
modelled = griddata(vertices[:, :2], vertices[:, 2], (GX, GY), method="linear")
difference = modelled - true_h1(GX, GY)
valid = np.isfinite(difference)

# %%
# The error is summarised over the whole map, and separately inside and outside the
# convex hull of the digitised points, which separates interpolation from
# extrapolation.

# %%
data_xy = digitised[["x", "y"]].to_numpy()
inside = Delaunay(data_xy).find_simplex(np.c_[GX.ravel(), GY.ravel()]).reshape(
    GX.shape) >= 0


def rms(values):
    return np.sqrt(np.mean(values ** 2))


print(f"Cells with an H1 surface: {valid.mean():.0%} of the grid; "
      f"largest error {np.abs(difference[valid]).max():.0f} m")
regions = {"whole map": valid,
           "inside the data hull": valid & inside,
           "outside the data hull": valid & ~inside}
pd.Series({name: rms(difference[cells]) for name, cells in regions.items()},
          name="RMS error (m)").round(1)

# %%
fig, axs = plt.subplots(1, 2)
limit = max(30, np.nanpercentile(np.abs(difference), 99))
image = axs[0].pcolormesh(GX, GY, np.ma.masked_invalid(difference), cmap="RdBu_r",
                          vmin=-limit, vmax=limit, shading="auto")
fig.colorbar(image, ax=axs[0], label="modelled minus true H1 (m)", shrink=0.8)
for name, line in traces.items():
    axs[0].plot(*np.array(line.coords).T, "k-", lw=2)
    axs[0].annotate(name, line.coords[0], xytext=(-12, 4), textcoords="offset points")
axs[0].contour(GX, GY, inside, levels=[0.5], colors="k", linestyles="--", linewidths=1)
axs[1].hist(difference[valid], bins=50)
# sphinx_gallery_start_ignore
axs[0].set(aspect="equal", xlabel="x (east, m)", ylabel="y (north, m)",
           title="Error of H1 (dashed: data hull)")
axs[1].set(xlabel="modelled minus true H1 (m)", ylabel="map cells",
           title="Histogram of the error")
# sphinx_gallery_end_ignore
plt.show()

# %%
# The model is good near the sections and an extrapolation elsewhere. The error is
# smooth, with no isolated spikes, and it is largest along the edges of the map that are
# far from every digitised point, where the numbers above give the size. This is
# expected: two sections and two orientations tell the model nothing about the horizon a
# kilometre or more from them, so it continues the dip it has learned from the data
# nearby. A dip that is wrong by one degree moves the surface by about 17 m per
# kilometre of extrapolation (the tangent of one degree), and the dip at the crossing
# above is a degree or so from the truth. The undulation of the truth, 60 m in amplitude,
# cannot be seen from the sections everywhere either.
#
# These numbers belong to this synthetic example. The shape of the result does
# not: an interpretation from sections is a good model where the sections are and a
# plausible one elsewhere, and a statement about the accuracy of a real model needs
# data that were left out of it.
#
# .. admonition:: Exercise (not run)
#    :class: note
#
#    Add one orientation in each corner of the map, at the elevation and dip you would
#    expect from the regional trend, with ``gp.add_orientations`` as above. Compute
#    again and compare the three RMS values. The corners should improve most; try the
#    orientation with a wrong dip as well, to see how far a bad interpretation travels.
#
# What to watch for with digitised sections
# -----------------------------------------
# - **The topographic profile is not a horizon.** Drop the ground line, or the model is
#   forced to follow the topography.
# - **Time and depth sections.** A seismic section in two-way time needs a conversion
#   to depth with a velocity model before the elevations are used. Mixing a
#   depth section and a time section in one table gives surfaces that do not meet at
#   the crossing.
# - **Kilometres and metres.** Elevation in metres and distance in kilometres (or the
#   reverse) is common in published sections. The check of the largest distance against
#   the trace length above catches a wrong distance unit but not a wrong elevation
#   unit: look at the range of the elevations against the extent.
# - **Direction of the section.** Sections drawn looking the other way have the distance
#   measured from the other end of the trace.
# - **Vertical exaggeration.** Elevations read against the axis are true; dips read with a
#   protractor are not. Divide the tangent of the dip by the exaggeration, not the angle.
# - **Kinks.** Do not fit a dip across a kink, and do not use the cross product of two
#   nearly parallel segments.
# - **Faults drawn on the sections.** Digitise the fault trace as its own surface (points
#   plus an orientation) in a group of its own and set that group as a fault (see
#   :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py`). Keep the horizon points
#   on both sides of the fault in the same element, so that the fault offsets them,
#   rather than drawing one smooth line through the offset. The offset needs horizon
#   data on both sides.
# - **Coverage.** The model is only as good as the volume the sections cover.
#
# To draw sections through the finished model, see
# :ref:`sphx_glr_tutorials_first_steps_i09_looking_at_results.py` and, for sections as
# grids, :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`. For a real model with
# many more data, see :ref:`sphx_glr_examples_real_Moureze.py`.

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


packages = ("gempy", "gempy_engine", "gempy_viewer", "pandas", "scipy", "shapely")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 3
