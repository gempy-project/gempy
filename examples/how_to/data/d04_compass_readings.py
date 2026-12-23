"""
Compass Readings to Orientations
================================

Notations, magnetic declination, grid convergence, overturned beds and lineations

A field notebook rarely holds one notation. Planes are written as dip direction/dip, as
right-hand-rule strike/dip, as quadrant readings such as ``N45E 40SE`` or as poles, and
the azimuths are measured from magnetic north on a compass. GemPy takes planes as a dip
direction (called ``azimuth``), a dip and a polarity, measured from the model's +Y axis. This
page converts a mixed notebook with one function, corrects for declination and grid
convergence, enters overturned bedding, checks the readings on a stereonet and builds a
fold model from them. Lineations cannot go into GemPy, so they serve as a check on the
model.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 15 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer matplotlib pandas mplstereonet pyproj

   **Beyond core GemPy:** ``mplstereonet`` (stereonets and the fold-axis fit),
   ``pyproj`` (grid convergence), ``gempy_viewer`` (section plot), ``matplotlib`` and
   ``pandas``

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_first_steps_b02_points_and_orientations.py` introduces
   orientations and polarity, and :ref:`sphx_glr_tutorials_first_steps_g07_your_own_data.py`
   loads a table of your own. Terms are collected in :doc:`/guides/glossary`.
"""

# %%
# The notebook
# ------------
# The data are synthetic: a made-up notebook of 24 bedding readings, 6 cleavage readings
# and 6 lineations, taken on a made-up asymmetric, west-verging anticline with an overturned
# west limb.
# The hidden cell below writes the notebook, and a table of contact points, as CSV files
# to a temporary folder, so that nothing is written into the source tree. The readings were
# generated from the model's true orientations, shifted by a magnetic declination and
# a grid convergence, perturbed by 3 degrees of random error and written in mixed notations.

# %%

# sphinx_gallery_start_ignore
import sys
import tempfile
from pathlib import Path

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
import mplstereonet
import numpy as np
import pandas as pd
import pyproj

OUT = Path(tempfile.mkdtemp(prefix="compass_readings_")).resolve()


def _make_notebook(out_dir):
    """Write notebook.csv and contacts.csv for a synthetic cylindrical fold."""
    rng = np.random.default_rng(3)
    extent_x = (0, 2000)

    def phi(x, y, z):
        zp = z - 0.18 * y
        return zp - 250 * np.cos(2 * np.pi * (x + 1.6 * zp) / 1600)

    def grad(p, h=1.0):
        x, y, z = p
        return np.array([(phi(x + h, y, z) - phi(x - h, y, z)) / (2 * h),
                         (phi(x, y + h, z) - phi(x, y - h, z)) / (2 * h),
                         (phi(x, y, z + h) - phi(x, y, z - h)) / (2 * h)])

    # contact points on four traverses
    contacts, pts = [], {}
    for name, c in [("Upper", 600.0), ("Middle", 450.0)]:
        rows = []
        for y in (250.0, 750.0, 1250.0, 1750.0):
            u = np.arange(-1600.0, 3200.0, 80.0)
            zp = c + 250 * np.cos(2 * np.pi * u / 1600)
            x, z = u - 1.6 * zp, zp + 0.18 * y
            keep = (x >= extent_x[0]) & (x <= extent_x[1]) & (z >= 0) & (z <= 1000)
            rows += [(name, xi, y, zi) for xi, zi in zip(x[keep], z[keep])]
        pts[name] = np.array([r[1:] for r in rows])
        contacts += rows
    pd.DataFrame(contacts, columns=["formation", "x", "y", "z"]).round(1).to_csv(
        out_dir / "contacts.csv", index=False)

    # site: grid north is not true north, compass north is not true north
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
    e0, n0 = to_utm.transform(10.5, 50.0)
    e1, n1 = to_utm.transform(10.5, 50.001)
    north_in_grid, declination = np.degrees(np.arctan2(e1 - e0, n1 - n0)), 2.5

    def mag_azimuth(az_grid):  # grid azimuth -> compass azimuth
        return (az_grid - north_in_grid - declination) % 360

    letters = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

    def text(notation, az, dip):
        """Write a plane (dip direction az, dip <= 90) in one of the notations."""
        a, d = int(round(az)) % 360, int(round(dip))
        if notation == "dipdir":
            return f"{a:03d}/{d:02d}"
        if notation == "rhr":
            return f"{(a - 90) % 360:03d}/{d:02d}"
        if notation == "quadrant":
            s = (a - 90) % 360 % 180
            strike = f"N{s}E" if s <= 90 else f"N{180 - s}W"
            return f"{strike} {d}{letters[int(round(a / 45)) % 8]}"
        if notation == "pole":
            return f"{(a + 180) % 360:03d}/{90 - d:02d}"
        if notation == "overturned_dip":
            return f"{(a + 180) % 360:03d}/{180 - d:03d}"
        raise ValueError(notation)

    rows = []
    # bedding: 3 stations per contact and traverse
    upright_notations = ["dipdir", "rhr", "quadrant", "pole"]
    n_over = 0
    k = 0
    for y in (250.0, 750.0, 1250.0, 1750.0):
        for name in ("Upper", "Middle"):
            p_all = pts[name][pts[name][:, 1] == y]
            for i in np.linspace(0, len(p_all) - 1, 5).astype(int)[1:4]:
                p = p_all[i]
                g = grad(p)
                g /= np.linalg.norm(g)
                pol = -1 if g[2] < 0 else 1
                az = np.degrees(np.arctan2(pol * g[0], pol * g[1])) % 360
                dip = np.degrees(np.arccos(abs(g[2])))
                az += rng.normal(0, 3)
                dip = float(np.clip(dip + rng.normal(0, 3), 2, 88))
                az_m = mag_azimuth(az)
                if pol == 1:
                    feature, notation = "bedding", upright_notations[k % 4]
                else:
                    if n_over % 2 == 0:
                        feature, notation = "bedding_overturned", [
                            "dipdir", "rhr", "quadrant"][(n_over // 2) % 3]
                    else:
                        feature, notation = "bedding", "overturned_dip"
                    n_over += 1
                k += 1
                rows.append((
                    feature, notation, p[0], p[1], p[2], text(notation, az_m, dip)))

    # cleavage: axial-plane cleavage, normal (1, -0.288, 1.6) in the model frame
    nc = np.array([1.0, -0.18 * 1.6, 1.6])
    nc /= np.linalg.norm(nc)
    for i in range(6):
        p = pts["Upper" if i % 2 else "Middle"]
        p = p[rng.integers(len(p))]
        az = np.degrees(np.arctan2(nc[0], nc[1])) % 360 + rng.normal(0, 3)
        dip = float(np.clip(np.degrees(np.arccos(nc[2])) + rng.normal(0, 3), 2, 88))
        rows.append(("cleavage", ["dipdir", "rhr", "quadrant"][i % 3], p[0], p[1], p[2],
                     text(["dipdir", "rhr", "quadrant"][i % 3], mag_azimuth(az), dip)))

    # lineations: fold axis (0, 1, 0.18), plunge ~10 degrees toward grid south
    for i in range(6):
        p = pts["Upper" if i % 2 else "Middle"]
        p = p[rng.integers(len(p))]
        plunge = np.degrees(np.arctan(0.18)) + rng.normal(0, 3)
        trend = mag_azimuth(180.0 + rng.normal(0, 3))
        rows.append(("lineation", "plunge_trend", p[0], p[1], p[2],
                     f"{int(round(plunge)):02d}/{int(round(trend)) % 360:03d}"))

    table = pd.DataFrame(rows,
                         columns=["feature", "notation", "x", "y", "z", "reading"])
    table.insert(0, "station", [f"S{i + 1:02d}" for i in range(len(table))])
    table.round(1).to_csv(out_dir / "notebook.csv", index=False)


_make_notebook(OUT)
# sphinx_gallery_end_ignore

# %%
# The folder is temporary and small. The coordinates ``x``, ``y`` and ``z`` are metres in
# the model frame, in a box of 2000 m by 2000 m by 1000 m. The model frame is the UTM 32N
# grid shifted to the origin, not rotated, so its +Y axis is grid north.

# %%
import mplstereonet
import numpy as np
import pandas as pd
import pyproj

# %%
notebook = pd.read_csv(OUT / "notebook.csv", dtype={"reading": str})
print(f"Notebook written to {OUT}")
notebook.head(12)

# %%
# The ``reading`` column is text, as typed in the field. Five notations occur for planes:

# %%
notebook.groupby(["feature", "notation"]).agg(count=("station", "size"),
                                              example=("reading", "first"))

# %%
# One function for all notations
# ------------------------------
# Each notation gets one branch, and all branches return the *dip direction* and the dip.
#
# * ``dipdir``: dip direction/dip, used as it is.
# * ``rhr``: right-hand-rule strike/dip. The plane dips 90 degrees clockwise from the
#   strike, so the dip direction is the strike plus 90 (see
#   :ref:`sphx_glr_how_to_data_a01_field_map.py` for the strike explanation).
# * ``quadrant``: ``N45E 40SE``. The strike is 45 degrees from north towards east. The dip
#   direction is at a right angle to it, on the side that the letters after the dip name.
# * ``pole``: trend/plunge of the pole to the plane. The pole is the line normal to the
#   plane, pointing down, so the dip direction is the trend plus 180 and the dip is 90
#   minus the plunge.
# * ``overturned_dip``: a dip over 90 degrees, as some geologists write a plane they know
#   is overturned. It is kept as it is: GemPy accepts a dip over 90, as shown below.
#
# The azimuth returned here is still measured from magnetic north.

# %%
COMPASS = {"N": 0, "E": 90, "S": 180, "W": 270}


def quadrant_to_dipdir_dip(strike, dip):
    """``"N45E", "40SE"`` becomes (135, 40)."""
    start, towards = COMPASS[strike[0]], COMPASS[strike[-1]]
    turn = 1 if (towards - start) % 360 == 90 else -1
    azimuth = start + turn * float(strike[1:-1])
    side = dip.lstrip("0123456789.")  # the letters after the dip
    sides = np.radians([COMPASS[letter] for letter in side])
    on_the_right = np.cos(sides - np.radians(azimuth + 90)).sum() > 0
    return (azimuth + (90 if on_the_right else -90)) % 360, float(dip[:-len(side)])


# %%
def to_dipdir_dip(row):
    """Return (dip direction, dip) in degrees for one row of planar readings."""
    notation, reading = row["notation"], row["reading"].strip()
    if notation == "quadrant":
        return quadrant_to_dipdir_dip(*reading.split())
    if notation not in ("dipdir", "overturned_dip", "rhr", "pole"):
        raise ValueError(f"unknown notation {notation!r}")
    a, b = (float(v) for v in reading.split("/"))  # two numbers around a slash
    if notation in ("dipdir", "overturned_dip"):
        return a % 360, b  # a dip > 90 is kept as it is
    if notation == "rhr":  # a is the strike
        return (a + 90) % 360, b
    return (a + 180) % 360, 90 - b  # pole: a is the trend, b the plunge


# %%
# One example of each notation, with the output next to the input:

# %%
planes = notebook[notebook["feature"] != "lineation"].copy()
planes[["azimuth_mag", "dip"]] = planes.apply(to_dipdir_dip, axis=1,
                                              result_type="expand")
examples = planes.drop_duplicates("notation")[["feature", "notation", "reading",
                                                "azimuth_mag", "dip"]]
examples.round(1).reset_index(drop=True)

# %%
# Magnetic declination
# --------------------
# A compass points to magnetic north. The *declination* is the angle from true north to
# magnetic north, positive when magnetic north is east of true north. A true azimuth is
# the compass azimuth plus the declination. Look up the declination for the site and the
# date of the survey, for example with the NOAA magnetic field calculator or the BGS
# World Magnetic Model calculator, because it changes by a fraction of a degree per
# year. Some compasses are set to the declination, so check whether yours was. Here the
# compass is not corrected and the declination is +2.5 degrees east, a made-up value.

# %%
DECLINATION = 2.5  # degrees east, made up for this page
planes["azimuth_true"] = (planes["azimuth_mag"] + DECLINATION) % 360

# %%
# Grid convergence
# ----------------
# GemPy measures azimuth from the model's +Y axis. If the model coordinates are a projected
# coordinate system (UTM, for example), +Y is *grid north*, which differs from true north by
# the *grid convergence*: a few degrees, depending on how far the site is from the central
# meridian of the projection. Strictly, one value is valid at one point; over 2 km it
# changes by far less than the reading error, so one value for the site centre does.
#
# Here the site is made up: 10.5 E, 50.0 N, in EPSG:25832 (UTM 32N, central meridian
# 9 E). The grid azimuth of true north comes from projecting the site and a point
# 0.001 degrees to the north, and taking the angle of the vector between them. A true azimuth
# measured clockwise from true north is then that angle larger in the grid frame:
# ``azimuth_grid = azimuth_true + north_in_grid``.

# %%
site_lon, site_lat = 10.5, 50.0
to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
east0, north0 = to_utm.transform(site_lon, site_lat)
east1, north1 = to_utm.transform(site_lon, site_lat + 0.001)
north_in_grid = np.degrees(np.arctan2(east1 - east0, north1 - north0))
print(f"Declination used: {DECLINATION:+.2f} deg (east)",
      f"Grid azimuth of true north: {north_in_grid:+.3f} deg",
      f"Grid convergence: {-north_in_grid:+.2f} deg "
      f"(grid north is {'east' if north_in_grid < 0 else 'west'} of true north)",
      sep="\n")

# %%
# The sign is a common source of errors, so check it with numbers: a reading of 000 true, turned
# into a grid azimuth, must point at the projected northern point.

# %%
grid_azimuth = np.radians((0.0 + north_in_grid) % 360)
direction = np.array([np.sin(grid_azimuth), np.cos(grid_azimuth)])
to_north_point = np.array([east1 - east0, north1 - north0])
to_north_point /= np.linalg.norm(to_north_point)
print(f"Direction of a 000 true reading in the grid: {direction.round(5)}",
      f"Direction of the projected northern point:  {to_north_point.round(5)}",
      sep="\n")
assert np.allclose(direction, to_north_point, atol=1e-6)

planes["azimuth"] = (planes["azimuth_true"] + north_in_grid) % 360

# %%
# Polarity: overturned beds
# -------------------------
# Readings in ``bedding`` written with a dip of at most 90 degrees are right way up. Beds
# that the geologist found upside down, from graded bedding or cross-bedding, are either
# marked ``bedding_overturned`` (plane written in a normal notation) or written with a dip
# over 90 degrees (notation ``overturned_dip``). The flagged rows
# need polarity -1: the gradient of the scalar field points toward younger rock, which is
# downward for an overturned bed.
#
# A plane with a dip over 90 degrees says the same thing without a flag. With
# :math:`G = p\,(\sin\delta\sin\alpha,\ \sin\delta\cos\alpha,\ \cos\delta)` for polarity
# :math:`p`, dip :math:`\delta` and azimuth :math:`\alpha`, the plane dipping 60 degrees toward
# 090 with polarity -1 and the plane dipping 120 degrees toward 270 with polarity +1 are the
# same orientation:

# %%


def gradient(azimuth, dip, polarity):
    a, d = np.radians(azimuth), np.radians(dip)
    return polarity * np.array([np.sin(d) * np.sin(a), np.sin(d) * np.cos(a),
                                np.cos(d)])


print(f"60 toward 090, polarity -1 : {gradient(90, 60, -1).round(3)}",
      f"120 toward 270, polarity +1: {gradient(270, 120, 1).round(3)}", sep="\n")

# %%
planes["polarity"] = np.where(planes["feature"] == "bedding_overturned", -1, 1)
bedding = planes[planes["feature"].isin(["bedding", "bedding_overturned"])].reset_index(
    drop=True)
print(f"{len(bedding)} bedding readings, of which "
      f"{(bedding['polarity'] == -1).sum()} flagged overturned and "
      f"{(bedding['dip'] > 90).sum()} written with a dip over 90")
bedding[["station", "feature", "notation", "reading", "azimuth", "dip",
         "polarity"]].round(1).head(8)

# %%
# Cleavage, and why it stays out
# ------------------------------
# Cleavage readings are planes, but they are not bedding: they do not follow the stratigraphy.
# They never go into the orientations of a stratigraphic group, where they would bend the
# contacts toward the cleavage. Only the ``bedding`` and ``bedding_overturned`` rows are kept
# for the model. Lineations are lines, and GemPy 3 takes only surface points and planar
# orientations as input, so they are kept for the check at the end of the page.

# %%
cleavage = planes[planes["feature"] == "cleavage"].reset_index(drop=True)
lineations = notebook[notebook["feature"] == "lineation"].copy()
lineations[["plunge", "trend_mag"]] = lineations["reading"].str.split(
    "/", expand=True).astype(float)
lineations["trend"] = (lineations["trend_mag"] + DECLINATION + north_in_grid) % 360
print(f"{len(bedding)} bedding, {len(cleavage)} cleavage, {len(lineations)} lineations")

# %%
# Checking the readings on a stereonet
# ------------------------------------
# A stereonet shows whether the readings make geological sense before any model is built. The
# plot below uses the corrected, grid-frame azimuths. Overturned readings are converted to
# the real plane (a dip over 90 becomes the opposite azimuth and 180 minus the dip), because a
# stereonet shows planes, whatever their way up. Poles to bedding on a fold lie on a great
# circle (a *pi-girdle*), and the pole to that circle is the fold axis.
# ``mplstereonet.fit_girdle`` fits it and returns the strike and dip of the girdle plane; its
# pole, from
# ``mplstereonet.pole2plunge_bearing``, is the fold axis. The measured lineations should
# plot close to it. Stereonet basics, and one stereonet per unit, are
# in :ref:`sphx_glr_how_to_data_e05_check_data_before_computing.py`.


# %%


def true_plane(table):
    """Right-hand-rule strike and dip of the physical plane, dip at most 90."""
    over = table["dip"] > 90
    azimuth = np.where(over, (table["azimuth"] + 180) % 360, table["azimuth"])
    dip = np.where(over, 180 - table["dip"], table["dip"])
    return (azimuth - 90) % 360, dip


bed_strike, bed_dip = true_plane(bedding)
overturned = ((bedding["polarity"] == -1) | (bedding["dip"] > 90)).to_numpy()
cleav_strike, cleav_dip = true_plane(cleavage)

# %%
# The girdle is fitted to all bedding poles, upright and overturned together.

# %%
girdle_strike, girdle_dip = (float(v) for v in mplstereonet.fit_girdle(
    bed_strike, bed_dip))
axis_plunge, axis_bearing = (float(np.squeeze(v)) for v in
                             mplstereonet.pole2plunge_bearing(
                                 girdle_strike, girdle_dip))
print(f"Girdle plane: strike {girdle_strike:.1f}, dip {girdle_dip:.1f}",
      f"Fold axis from the pi-girdle: plunge {axis_plunge:.1f}, "
      f"bearing {axis_bearing:.1f}", sep="\n")


# %%
# How close are the measured lineations to the fitted axis? Each line becomes a unit
# vector, and the angle between two lines follows from the dot product, whichever way
# the vectors point.

# %%
def line_vector(plunge, bearing):
    p, b = np.radians(plunge), np.radians(bearing)
    return np.array([np.cos(p) * np.sin(b), np.cos(p) * np.cos(b), -np.sin(p)])


axis = line_vector(axis_plunge, axis_bearing)
angles = [np.degrees(np.arccos(abs(axis @ line_vector(p, t))))
          for p, t in zip(lineations["plunge"], lineations["trend"])]
print(f"Angle between the fitted axis and each lineation (deg): {np.round(angles, 1)}",
      f"Mean: {np.mean(angles):.1f} deg", sep="\n")

# %%
fig, ax = mplstereonet.subplots()
ax.pole(bed_strike[~overturned], bed_dip[~overturned], marker="o",
        label="Bedding, upright")
ax.pole(bed_strike[overturned], bed_dip[overturned], marker="s",
        label="Bedding, overturned")
ax.pole(cleav_strike, cleav_dip, marker="^", label="Cleavage")
ax.plane(girdle_strike, girdle_dip, linewidth=1, color="0.4")
for i, (plunge, trend) in enumerate(zip(lineations["plunge"], lineations["trend"])):
    ax.line(plunge, trend, marker="d", color="C4",
            label="Lineations" if i == 0 else None)
ax.line(axis_plunge, axis_bearing, marker="*", markersize=14,
        label="Fold axis (girdle)")
ax.grid()
ax.annotate("N (grid)", (0.5, 1.0), xycoords="axes fraction", ha="center", va="bottom")
ax.set_azimuth_ticks([])
# sphinx_gallery_start_ignore
ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0))
# sphinx_gallery_end_ignore

# %%
# The upright and overturned poles share one girdle, as they should on a single fold, and the
# lineations plot at the pole to the girdle. The cleavage poles lie near the girdle too, which
# means that the cleavage planes contain the fold axis, as axial-plane cleavage does.

# %%
# Pitfalls
# --------
# * **Strike or dip direction.** A strike and a dip direction differ by 90 degrees. Read the
#   notebook's convention before converting, and see which notations occur (the table above).
# * **Longitude/latitude or grid.** Station coordinates and azimuths must be in the same
#   frame as the model. Azimuths from a compass are in true or magnetic north, not grid north.
# * **Cleavage and joints mixed with bedding.** Filter by ``feature``, as above. A single
#   cleavage reading in the stratigraphic group pulls the contact toward the cleavage.
# * **Overturned beds without a flag.** An overturned bed entered as upright has the right
#   plane but the wrong younging direction, so the younger unit ends up on the wrong side.
#   The model consequence in a fold is shown in
#   :ref:`sphx_glr_how_to_structures_a01_folds.py`.
# * **Dip of 90 degrees.** A vertical plane has two equal dip directions, so the dip
#   direction and the polarity together say which side is younger. Decide it from the
#   way-up evidence.
# * **Several readings at one station.** Average them first (as vectors, not as angles).
#   Identical locations make the interpolation matrix singular; see
#   :doc:`/numerical_robustness`.

# %%
# Into GemPy
# ----------
# Only bedding goes into the stratigraphic group, with the corrected azimuth, the dip and the
# polarity. The contacts come from the other file. They are mapped on four traverses, each
# row naming the unit whose base it lies on. Both contacts are in one group, so they share one
# scalar field and are conformable. The relation (``ERODE``) only matters toward older groups,
# and there are none here.

# %%
import gempy as gp
import gempy_viewer as gpv

CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)
contacts = pd.read_csv(OUT / "contacts.csv")
UNIT_COLORS = {"Upper": "#e5a03c", "Middle": "#a1c349"}

# %%
# Each unit becomes one element with its mapped contact points and, for now, no
# orientations.

# %%
elements = [
    gp.data.StructuralElement(
        name=name,
        color=color,
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=g["x"].to_numpy(), y=g["y"].to_numpy(), z=g["z"].to_numpy(), names=name
        ),
        orientations=gp.data.OrientationsTable.initialize_empty(),
    )
    for (name, color) in UNIT_COLORS.items()
    for g in [contacts[contacts["formation"] == name]]
]

# %%
# The two elements go into one group, and the model box covers the mapped area.

# %%
frame = gp.data.StructuralFrame(
    structural_groups=[
        gp.data.StructuralGroup(
            name="Stratigraphy",
            elements=elements,
            structural_relation=gp.data.StackRelationType.ERODE,
        )
    ],
    color_gen=gp.data.ColorsGenerator(),
)
geo_model = gp.create_geomodel(
    project_name="compass_readings", extent=[0, 2000, 0, 2000, 0, 1000],
    refinement=4,
    structural_frame=frame,
)

# %%
# All orientations of a group share one scalar field, so they are attached to the
# *Upper* element. ``gp.add_orientations`` converts azimuth, dip and polarity into gradients.
# The rows that are overturned, in either way of writing it, are printed below.

# %%
gp.add_orientations(
    geo_model,
    x=bedding["x"].to_numpy(), y=bedding["y"].to_numpy(), z=bedding["z"].to_numpy(),
    elements_names=["Upper"] * len(bedding),
    orientation=bedding[["azimuth", "dip", "polarity"]].to_numpy(),
)
grads = geo_model.orientations_copy.grads
is_over = (bedding["polarity"] == -1) | (bedding["dip"] > 90)
print("Stored gradients of the overturned readings (G_x, G_y, G_z):",
      np.round(grads[is_over.to_numpy()], 3),
      "All have G_z < 0 (the younger side faces down): "
      f"{bool((grads[is_over.to_numpy(), 2] < 0).all())}", sep="\n")

# %%
gp.compute_model(geo_model, CONFIG)

# %%
# The section is the middle cell row of the grid, y = 1031 m (printed below). The black lines
# are the true contacts of the synthetic fold,
# which exist only because the data are made up. The model reproduces the overturned limb
# on the left, where a vertical line through the limb crosses each contact more than once. It
# is coarse (refinement 4) and
# follows the noisy readings, so contacts are off by up to a few tens of metres. The basement
# patch in the top-right corner is extrapolation at the edge of the box, where there are no
# data.

# %%


def phi_true(x, y, z):
    zp = z - 0.18 * y
    return zp - 250 * np.cos(2 * np.pi * (x + 1.6 * zp) / 1600)


y_sec = float(np.unique(geo_model.grid.regular_grid.values[:, 1])[
    geo_model.grid.regular_grid.resolution[1] // 2])
print(f"Section at y = {y_sec:.1f} m")
p = gpv.plot_2d(geo_model, direction="y", cell_number="mid", show_data=False,
                show=False)
xs, zs = np.linspace(0, 2000, 400), np.linspace(0, 1000, 200)
XX, ZZ = np.meshgrid(xs, zs)
p.axes[0].contour(XX, ZZ, phi_true(XX, y_sec, ZZ), levels=[450, 600], colors="k",
                  linewidths=1.5)
p.axes[0].set_title(f"Section at y = {y_sec:.0f} m")

# %%
# Checking the model against the lineations
# -----------------------------------------
# A lineation on a bedding plane lies in that plane, so the angle between the lineation and
# the modelled bedding plane should be small where the readings agree with the model. The
# normal of the modelled bedding at a station is the gradient of the scalar field. It
# comes from central differences of ``gp.evaluate_fields`` with a step of 5 m; only its
# direction is used.

# %%
h = 5.0
stations = lineations[["x", "y", "z"]].to_numpy()
offsets = np.vstack([np.eye(3) * h, -np.eye(3) * h])  # +x +y +z -x -y -z
query = np.vstack([s + offsets for s in stations])
field = np.asarray(gp.evaluate_fields(geo_model, np.ascontiguousarray(query)))
print("evaluate_fields output shape (one row per structural group):", field.shape)

# %%
values = field.reshape(-1)[: len(query)].reshape(len(stations), 6)
normals = np.c_[values[:, 0] - values[:, 3], values[:, 1] - values[:, 4],
                values[:, 2] - values[:, 5]]
normals /= np.linalg.norm(normals, axis=1)[:, None]
line_dirs = np.array([
    line_vector(p, t) for p, t in zip(lineations["plunge"], lineations["trend"])])
angle_to_normal = np.degrees(np.arccos(np.abs((normals * line_dirs).sum(axis=1))))
check = pd.DataFrame({"station": lineations["station"].to_numpy(),
                      "angle to bedding plane (deg)": 90 - angle_to_normal}).round(1)
print(check.to_string(index=False))

# %%
# Small angles mean that the model agrees with the fold axis. Here they range from about 1 to
# 13 degrees: reading error (3 degrees in each lineation and bedding reading) plus the error of
# a coarse model fitted to noisy readings. A much larger angle at one station would point to
# a bad lineation reading or to a
# part of the model that the data do not constrain.

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_viewer", "mplstereonet", "pyproj", "matplotlib", "pandas")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 2
