"""
Deviated Drillholes
===================

From collar, survey and lithology logs of curving holes to exact 3D contacts and a model

Angled exploration holes bend as they go down. A collar table says where each hole
starts, a downhole survey says which way it points at each depth, and a lithology log
says which rock the hole passes between two depths along the hole. This page
desurveys such holes with ``subsurface`` (survey angles to 3D positions), turns the
logged contacts into exact 3D surface points, removes a logged unit that is not
stratigraphy (a dyke), builds a model and checks it in 3D. Vertical holes need no survey;
see :ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py` for those. Terms such as
*surface points* and *orientations* are defined in the :doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 5 s`

   .. code-block:: bash

      pip install subsurface-terra wellpathpy pandas gempy_viewer pyvista

   **Beyond core GemPy:** ``subsurface`` (table readers, desurveying, borehole
   sets), ``wellpathpy`` (minimum curvature, used by ``subsurface``), ``pandas``,
   ``pyvista`` and ``gempy_viewer`` (3-D plot), ``matplotlib``
"""

# %%
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyvista as pv

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import warnings

_quiet = warnings.catch_warnings()  # closed at the end of the page
_quiet.__enter__()
warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore

# %%
# The table readers, the desurveying and the conversion to PyVista come from
# ``subsurface``.

# %%
import subsurface as ss
from subsurface.core.geological_formats import Collars, Survey, BoreholeSet
from subsurface.core.geological_formats.boreholes._combine_trajectories import (
    MergeOptions)
from subsurface.core.reader_helpers.readers_data import GenericReaderFilesHelper
from subsurface.core.structs.base_structures.base_structures_enum import SpecialCellCase
from subsurface.modules.reader.wells.read_borehole_interface import (
    read_collar, read_survey, read_lith)
from subsurface.modules.visualization import to_pyvista_line

# sphinx_gallery_start_ignore
# subsurface prints a harmless xarray message through print(); silence it in that module only
import subsurface.core.structs.base_structures.unstructured_data as _ud

_ud.print = lambda *a, **k: None
# sphinx_gallery_end_ignore

# %%
# The three tables
# ----------------
# The data are **synthetic**: ten holes in a local mine grid (metres) are drilled
# toward azimuth 270 (west) at 60 degrees below horizontal, 270 to 390 m long. They
# curve as real holes do: the azimuth drifts clockwise, the dip flattens
# with depth, and the survey angles carry a little random noise. Below a thin cover
# the units dip 35 degrees to the east (toward azimuth 090), so the holes are drilled
# against the dip and cut the beds at nearly right angles. The data are generated into three CSV files in a temporary
# folder, not in the source tree. Only the files matter for the rest of the page. The
# ground truth is not used below.

# %%

# sphinx_gallery_start_ignore
OUT = Path(tempfile.mkdtemp(prefix="gempy_drillholes_")).resolve()


def _desurvey_for_generation(collars_df, survey_df, lith_df):
    """Same subsurface call as the page uses later (used to place the logged contacts)."""
    s = read_survey(GenericReaderFilesHelper(
        file_or_buffer=str(OUT / "survey_all.csv"), index_col="hole_id",
        columns_map={"depth": "md", "azimuth": "azi"}))
    s = Survey.from_df(s, attr_df=lith_df)
    s.update_survey_with_lith(lith_df)
    c = Collars(ids=collars_df["hole_id"].tolist(), collar_loc=ss.PointSet(
        data=ss.UnstructuredData.from_array(
            vertex=collars_df[["x", "y", "z"]].values, cells=SpecialCellCase.POINTS)))
    return BoreholeSet(collars=c, survey=s, merge_option=MergeOptions.INTERSECT), s


_rng = np.random.default_rng(7)
_n = 10
_ids = [f"DH{i + 1:02d}" for i in range(_n)]
_x = _rng.uniform(1000, 1400, _n).round(1)
_y = _rng.uniform(2000, 2300, _n).round(1)
_z = (315 + 0.03 * (_x - 1200) + _rng.normal(0, 2, _n)).round(1)
_collars = pd.DataFrame({"hole_id": _ids, "x": _x, "y": _y, "z": _z})

# survey stations every 30 m down to 420 m, with drift, flattening and noise
_rows = []
for _h in _ids:
    _md = np.arange(0, 421, 30.0)
    _azi = 270 + _md / 30 + _rng.normal(0, 0.3, len(_md))
    _dip = -60 + _md / 50 + _rng.normal(0, 0.3, len(_md))
    _azi[0], _dip[0] = 270.0, -60.0
    _rows += [(_h, m, round(a, 1), round(d, 1)) for m, a, d in zip(_md, _azi, _dip)]
_survey_all = pd.DataFrame(_rows, columns=["hole_id", "depth", "azimuth", "dip"])
_survey_all.to_csv(OUT / "survey_all.csv", index=False)

# pass 1: a trajectory without logged depths, to find where each plane is crossed
_dummy = pd.DataFrame(
    {"top": 0.0, "base": 420.0, "component lith": pd.Categorical(["A"] * _n),
     "lith_ids": 1},
    index=pd.Index(_ids, name="hole_id"))
_bs1, _s1 = _desurvey_for_generation(_collars, _survey_all, _dummy)
_v1 = _bs1.combined_trajectory.data.vertex
_a1 = _bs1.combined_trajectory.data.points_attributes
# z at x=1200 of each base
_planes = {"Volcanics": 160.0, "Shale": 115.0, "Ore_Horizon": 90.0}
_tan = np.tan(np.radians(35))
_crossing = {}
for _wid, _h in _s1.id_to_well_id.items():
    _m = _a1["well_id"].values == _wid
    _md1, _p1 = _a1["measured_depths"].values[_m].astype(float), _v1[_m]
    _crossing[_h] = {}
    for _u, _c in _planes.items():
        _g = _p1[:, 2] - (_c - _tan * (_p1[:, 0] - 1200))
        _i = np.where((_g[:-1] > 0) & (_g[1:] <= 0))[0]
        _t = _g[_i[0]] / (_g[_i[0]] - _g[_i[0] + 1])
        _crossing[_h][_u] = _md1[_i[0]] + _t * (_md1[_i[0] + 1] - _md1[_i[0]])

# logged intervals: cover, the units that are present, runs of 2-15 m, some dykes
_lith_rows = []
_td = {}
for _h in _ids:
    _cover = round(_rng.uniform(8, 15), 1)
    _td[_h] = float(np.clip(
        round((_crossing[_h]["Ore_Horizon"] + _rng.uniform(25, 50)) / 30) * 30, 270,
        390))
    _bounds = [("Cover", _cover)]
    _bounds += [(u, round(_crossing[_h][u], 1)) for u in _planes if _crossing[_h][
        u] > _cover + 1]
    _bounds.append(("Footwall", _td[_h]))
    _top = 0.0
    _dyke = _rng.random() < 0.4
    for _unit, _base in _bounds:
        _runs = []
        _t = _top
        while _base - _t > 15:
            _r = round(_rng.uniform(2, 15), 1)
            _runs.append((_t, round(_t + _r, 1)))
            _t = round(_t + _r, 1)
        _runs.append((_t, _base))
        if _runs[-1][1] - _runs[-1][0] < 2 and len(_runs) > 1:
            _runs[-2] = (_runs[-2][0], _base)
            _runs.pop()
        for _k, (_f, _to) in enumerate(_runs):
            _name = _unit
            if _unit == "Shale" and _dyke and _k == len(_runs) // 2:
                _name = "Dyke"
            _lith_rows.append((_h, _f, _to, _name))
        _top = _base
_lith = pd.DataFrame(_lith_rows, columns=["hole_id", "from", "to", "lith"])
# keep dykes only where they fit (4 holes at most)
_dyke_holes = _lith.loc[_lith["lith"] == "Dyke", "hole_id"].unique()[:4]
_lith.loc[(_lith["lith"] == "Dyke") & ~_lith["hole_id"].isin(_dyke_holes),
          "lith"] = "Shale"

_survey = _survey_all[_survey_all.apply(lambda r: r["depth"] <= _td[r["hole_id"]],
                                        axis=1)]
_collars.to_csv(OUT / "collars.csv", index=False)
_survey.to_csv(OUT / "survey.csv", index=False)
_lith.to_csv(OUT / "lithology.csv", index=False)
(OUT / "survey_all.csv").unlink()
# sphinx_gallery_end_ignore

# %%
# The collar table has the hole name and the x, y, z of the mouth. The survey table
# has a row per survey station: the depth along the hole (measured depth, not vertical
# depth), the azimuth (degrees clockwise from north) and the **dip**, which is
# negative when the hole points down. The lithology table has the depth where each logged
# interval starts and ends (``from``, ``to``) and its lithology.

# %%
print(sorted(p.name for p in OUT.glob("*.csv")))
pd.read_csv(OUT / "collars.csv")

# %%
pd.read_csv(OUT / "survey.csv").head(8)

# %%
pd.read_csv(OUT / "lithology.csv").query("hole_id == 'DH01'").head(12)

# %%
# Reading the tables with subsurface
# ----------------------------------
# ``read_collar``, ``read_survey`` and ``read_lith`` read a file into a table
# and rename the columns to the names ``subsurface`` expects: ``md`` (measured depth),
# ``azi``, ``top`` and ``base``, and ``component lith`` for the rock. ``read_lith``
# also numbers the lithologies in ``lith_ids``, **alphabetically** by name, not in
# the order of the log. ``index_col`` makes the hole name the index.

# %%
collar_df = read_collar(GenericReaderFilesHelper(
    file_or_buffer=str(OUT / "collars.csv"),
    index_col="hole_id", usecols=["hole_id", "x", "y", "z"]))

survey_df = read_survey(GenericReaderFilesHelper(
    file_or_buffer=str(OUT / "survey.csv"),
    index_col="hole_id", columns_map={"depth": "md", "azimuth": "azi"}))

lith_df = read_lith(GenericReaderFilesHelper(
    file_or_buffer=str(OUT / "lithology.csv"),
    index_col="hole_id",
    columns_map={"from": "top", "to": "base", "lith": "component lith"}))

lith_ids = lith_df.groupby("component lith",
                           observed=True)["lith_ids"].first().astype(int)
print(lith_ids.to_dict())
survey_df.head(4)

# %%
# Survey angle conventions
# ------------------------
# The survey table was written with a ``dip`` column, and ``read_survey`` has turned it
# into ``inc``: ``inc = 90 - dip``. A dip of -60 (pointing 60 degrees below horizontal)
# becomes an ``inc`` of 150. In ``subsurface``, ``inc`` is measured from the vertical
# **upward** direction: 0 points straight up, 90 is horizontal and 180 points straight
# down. This is not the oil-and-gas convention, where the inclination is measured from
# vertical **downward** (0 is straight down). A survey in that convention has to be
# converted to a dip, ``dip = inclination - 90``, before reading. The same hole in the oil-and-gas
# convention has an inclination of 30 (60 below horizontal is 30 from straight down), so
# ``dip = 30 - 90 = -60``.
#
# Passing the oil-and-gas inclination as ``inc`` does not raise an error. The hole
# points the wrong way. The helper below desurveys one hole and returns the elevation
# of its end point for both readings, so you can see the difference.

# %%
def desurvey_hole(hole, survey_table, lith_table):
    """Trajectory of a single hole from a table with ``md``, ``azi`` and ``inc``."""
    one_survey = Survey.from_df(survey_table.loc[[hole]].copy(),
                                attr_df=lith_table.loc[[hole]])
    one_survey.update_survey_with_lith(lith_table.loc[[hole]])
    row = collar_df.loc[[hole]]
    one_collar = Collars(ids=[hole], collar_loc=ss.PointSet(
        data=ss.UnstructuredData.from_array(vertex=row[["x", "y", "z"]].values,
                                            cells=SpecialCellCase.POINTS)))
    one = BoreholeSet(collars=one_collar, survey=one_survey,
                      merge_option=MergeOptions.INTERSECT)
    return one.combined_trajectory.data.vertex


# %%
# DH01 is desurveyed twice: once from the table as read, and once with its ``inc``
# column overwritten by the oil-and-gas inclination. Compare the two end
# elevations with the collar.

# %%
hole = "DH01"
# oil-and-gas inclination (from vertical down) is 180 - inc
inclination_down = 180 - survey_df.loc[[hole], "inc"]
correct = desurvey_hole(hole, survey_df, lith_df)
wrong_table = survey_df.copy()
wrong_table["inc"] = 180 - survey_df["inc"]      # oil-and-gas numbers passed as 'inc'
wrong = desurvey_hole(hole, wrong_table, lith_df)
inc_up = survey_df.loc[hole, "inc"].iloc[0].round(1)
print(f"inc (from vertical up) at the collar: {inc_up} "
      f"-> inclination from vertical down: {inclination_down.iloc[0].round(1)}",
      f"{hole} collar z = {collar_df.loc[hole, 'z']:.1f} m",
      f"end z when read as dip: {correct[-1, 2]:.1f} m  (goes down, as drilled)",
      f"end z with inclination passed as 'inc': {wrong[-1, 2]:.1f} m  "
      "(ends above the collar)", sep="\n")

# %%
# Desurveying
# -----------
# ``Survey.from_df`` joins the survey with the lithology table, so that every logged
# depth (every ``top`` and ``base``) becomes a node of the trajectory. ``subsurface``
# computes the positions with the minimum curvature method (through ``wellpathpy``): the
# hole is a smooth arc between two survey stations, not a polyline. The result
# is a ``BoreholeSet`` that holds the collars and one trajectory per hole. The lithology
# table here **includes the dyke rows**, so that the dyke boundaries become nodes as well.

# %%
survey = Survey.from_df(survey_df, attr_df=lith_df)
survey.update_survey_with_lith(lith_df)

collars = Collars(
    ids=collar_df.index.to_list(),
    collar_loc=ss.PointSet(data=ss.UnstructuredData.from_array(
        vertex=collar_df[["x", "y", "z"]].values, cells=SpecialCellCase.POINTS)))

boreholes = BoreholeSet(collars=collars, survey=survey,
                        merge_option=MergeOptions.INTERSECT)

traj = boreholes.combined_trajectory.data
nodes = pd.DataFrame(traj.vertex, columns=["x", "y", "z"])
nodes["hole"] = traj.points_attributes["well_id"].map(survey.id_to_well_id).values
nodes["md"] = traj.points_attributes["measured_depths"].astype(float).values
print(f"{len(nodes)} nodes on {nodes['hole'].nunique()} holes")
nodes.groupby("hole").agg(nodes=("md", "size"), length=("md", "max"),
                          end_z=("z", "last")).round(1)

# %%
# In plan view, a hole that kept the collar azimuth and dip would follow the dashed
# line (drawn with the length of that straight hole). The real traces swing away from it
# to the north, which is the clockwise azimuth drift when drilling west, and run further
# west than the dashed line because the dip flattens with depth.

# %%
fig, ax = plt.subplots()
for name, hole_nodes in nodes.groupby("hole"):
    line, = ax.plot(hole_nodes["x"], hole_nodes["y"], label=name)
    x0, y0 = hole_nodes[["x", "y"]].iloc[0]
    length = hole_nodes["md"].iloc[-1]
    ax.plot([x0, x0 - length * np.cos(np.radians(60))], [y0, y0], ls="--", lw=0.8,
            color=line.get_color(), alpha=0.7)
ax.scatter(collar_df["x"], collar_df["y"], color="black", zorder=3, s=14)
ax.set_xlabel("x (m, local mine grid)")
ax.set_ylabel("y (m)")
ax.set_aspect("equal")
ax.set_title("Hole traces in plan (dashed: straight at the collar azimuth and dip)")
ax.legend(ncols=2)
plt.show()

# %%
# Contacts from the log
# ---------------------
# GemPy surface points mark the **bottom** of a unit. The log has two things that
# are not stratigraphy and that must go before the contacts are read. First, the dyke: it
# cuts the shale and its boundaries are not the shale contacts, so
# the ``Dyke`` rows are dropped. Second, a unit logged in several consecutive runs has
# a contact only at the end of the last run. After the dyke is gone, the shale
# above and below it becomes consecutive runs of the same unit, which are merged. The contact
# is then the ``base`` depth of a merged run when the next run in the same hole is a
# different unit. The last run of a hole ends at the end of the hole and is not a contact. (This is the
# logic of :ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py`, here for
# depths along the hole.)

# %%
log = lith_df.reset_index().rename(columns={"component lith": "unit"})
log["unit"] = log["unit"].astype(str)
print("rows in the log:", len(log), "-> rows that are dykes:",
      int((log["unit"] == "Dyke").sum()),
      "in holes", sorted(log.loc[log["unit"] == "Dyke", "hole_id"].unique()))

log = log[log["unit"] != "Dyke"].sort_values(["hole_id", "top"])
# a new run starts where the unit differs from the one above it in the same hole
log["run"] = (log["unit"] != log.groupby("hole_id")["unit"].shift()).cumsum()
runs = log.groupby("run").agg(hole_id=("hole_id", "first"), unit=("unit", "first"),
                              top=("top", "min"),
                              base=("base", "max")).reset_index(drop=True)

# %%
# Each contact keeps the unit above it and the unit below it, at the depth along
# the hole where the upper run ends.

# %%
runs["next_unit"] = runs.groupby("hole_id")["unit"].shift(-1)
contacts = (runs[runs["next_unit"].notna()]
            .rename(columns={"unit": "unit_above", "base": "md"})
            [["hole_id", "unit_above", "next_unit", "md"]]
            .reset_index(drop=True))
print(f"{len(runs)} runs, {len(contacts)} contacts")
contacts.head(10)

# %%
# Exact positions of the contacts
# -------------------------------
# Every logged depth is a node of the trajectory, so each contact depth is a node and
# its position is stored. ``np.interp`` of the node coordinates over the measured
# depth of each hole returns it, and would also give a position that is not a node.

# %%
well_of = {name: i for i, name in survey.id_to_well_id.items()}


def position_at(hole, md):
    """x, y, z of a point at measured depth ``md`` along ``hole``."""
    h = nodes[nodes["hole"] == hole]
    return np.array([np.interp(md, h["md"], h[c]) for c in ("x", "y", "z")])


xyz = np.array([
    position_at(h, md) for h, md in zip(contacts["hole_id"], contacts["md"])])
contacts[["x", "y", "z"]] = xyz
gaps = [np.abs(nodes.loc[nodes['hole'] == h, 'md'] - md).min()
        for h, md in zip(contacts['hole_id'], contacts['md'])]
print(f"largest distance of a contact depth from a node: {max(gaps):.2e} m")

# %%
# A check by hand on one straight segment: DH01 between the node at its first contact
# and the next node. A depth 1 m below the contact is not a node. Its position is the
# first node plus the fraction of the step along the segment.

# %%
row = contacts.iloc[0]
h = nodes[nodes["hole"] == row["hole_id"]].reset_index(drop=True)
i = int(np.searchsorted(h["md"], row["md"], side="right") - 1)
md_query = row["md"] + 1.0
p0, p1 = h.loc[[i, i + 1], ["x", "y", "z"]].to_numpy(float)
fraction = (md_query - h.loc[i, "md"]) / (h.loc[i + 1, "md"] - h.loc[i, "md"])
by_hand = p0 + fraction * (p1 - p0)

# %%
# The same depth goes through ``np.interp``, and the straight chord between the two
# nodes is compared with the difference of their measured depths.

# %%
interpolated = position_at(row["hole_id"], md_query).round(3)
step = h.loc[i + 1, "md"] - h.loc[i, "md"]
print(f"{row['hole_id']}: md {md_query} m is in segment {i} -> {i + 1} "
      f"(md {h.loc[i, 'md']:.1f} to {h.loc[i + 1, 'md']:.1f}), fraction {fraction:.3f}",
      f"by hand : {by_hand.round(3)}  np.interp: {interpolated}",
      f"chord {np.linalg.norm(p1 - p0):.3f} m vs md step {step:.3f} m "
      "(the arc and the chord differ by less than a millimetre on this short segment)",
      sep="\n")

# %%
# The shortcut and its offset
# ---------------------------
# ``gp.structural_elements_from_borehole_set`` builds structural elements
# directly from a ``BoreholeSet``. It places a unit's surface points at the **last node
# inside the unit** in every hole. That is not on the contact: the contact is the
# next node (the logged ``base``), so the point sits one node short, up the hole. The
# dictionary is keyed by name and its ``id`` has to be the ``lith_ids`` number that
# ``read_lith`` gave, which is alphabetical, so look the numbers up rather
# than counting the units in stratigraphic order. The shortcut also does not know which
# logged units are stratigraphy, so it cannot be told to skip a dyke. Here the dyke
# only splits the shale and the shale is not the last unit, but the shortcut makes no
# check of that.

# %%
palette = {"Volcanics": "#c9a227", "Shale": "#6b7f8c", "Ore_Horizon": "#b5483a"}
elements_dict = {name: {"id": int(lith_ids[name]), "color": color} for name,
                 color in palette.items()}
shortcut = gp.structural_elements_from_borehole_set(boreholes, elements_dict)

# %%
# To measure the offset, each shortcut point is paired with the exact contact of the
# same unit in the same hole.

# %%
offsets = []
for el in shortcut:
    holes_with = sorted(log.loc[log["unit"] == el.name, "hole_id"].unique(),
                        key=lambda n: well_of[n])
    exact = (contacts[contacts["unit_above"] == el.name].set_index("hole_id").loc[
        holes_with, ["x", "y", "z"]]
             .to_numpy(float))
    d = np.linalg.norm(el.surface_points.xyz - exact, axis=1)
    offsets.append(pd.Series(d, index=holes_with, name=el.name))
offsets = pd.concat(offsets, axis=1)
print("distance from the shortcut points to the exact contacts (m):",
      offsets.sort_index().round(1).to_string(), sep="\n")

# %%
# Here the shortcut points are between a few decimetres and about 10 m from the
# contacts, because the distance is the gap to the next node of the trajectory. When the
# offset matters, use the exact positions.

# %%
# The surface points and one orientation per surface
# --------------------------------------------------
# The drillholes alone contain no orientations: the contacts fix where each surface
# crosses a hole, not how it dips. We fit one plane per surface to its contact points with
# ``gp.create_orientations_from_surface_points_coords``, which returns a plane
# through the centroid with its normal, and add it with ``gp.add_orientations``. The
# fitted dip describes the surface only if the surface is planar across the
# holes, and away from the holes it is an assumption. A fold between the holes would
# still give a plane. The residual of the fit is the first check.

# %%
units = ["Cover", "Volcanics", "Shale", "Ore_Horizon"]
fits, rows = {}, []
for unit in units:
    pts = contacts.loc[contacts["unit_above"] == unit, ["x", "y", "z"]].to_numpy(float)
    ori = gp.create_orientations_from_surface_points_coords(pts)
    normal = np.array([ori.data["G_x"][0], ori.data["G_y"][0], ori.data["G_z"][0]])
    dist = (pts - pts.mean(axis=0)) @ normal
    dip = np.degrees(np.arccos(normal[2]))
    azimuth = np.degrees(np.arctan2(normal[0], normal[1])) % 360
    fits[unit] = dict(center=pts.mean(axis=0), normal=normal)
    rows.append({"unit": unit, "points": len(pts), "dip (deg)": round(dip, 1),
                 "toward (deg)": round(azimuth, 1),
                 "rms residual (m)": round(np.sqrt(np.mean(dist ** 2)), 2)})
pd.DataFrame(rows).set_index("unit")

# %%
# The cover is a thin sheet that follows the ground, so it dips little. The other
# three surfaces dip about 35 degrees to the east with an rms residual of about 2 cm,
# because the synthetic contacts lie exactly on planes. With real logs expect decimetres
# to metres. The 2 m of the cover is its relief: it follows the ground.

# %%
# The model
# ---------
# The cover lies on the older units over an erosion surface, so it has its own
# **erode** group, youngest first. The three dipping units share a second group; the
# footwall is the basement below the last surface. The extent is the collars, the contacts and every
# node of every hole, plus 100 m on each side in x and y, and below. The top is 10 m above the highest collar:
# the model has no topography, so a higher box would only add cover.
#
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.

# %%
all_xyz = np.vstack([
    nodes[["x", "y", "z"]].to_numpy(float), contacts[["x", "y", "z"]].to_numpy(float),
                     collar_df[["x", "y", "z"]].to_numpy(float)])
lo, hi = all_xyz.min(axis=0) - 100, all_xyz.max(axis=0) + 100
extent = [lo[0], hi[0], lo[1], hi[1], lo[2], collar_df['z'].max() + 10]
print("extent:", np.round(extent, 0))

name_id_map = {name: i + 1 for i, name in enumerate(units)}
used = contacts[contacts["unit_above"].isin(units)]
surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=used["x"].to_numpy(float), y=used["y"].to_numpy(float),
    z=used["z"].to_numpy(float), names=used["unit_above"].to_numpy(),
    name_id_map=name_id_map)

# %%
# The frame starts from the surface points only. The fitted orientations are added
# to the model once the two groups are set.

# %%
frame = gp.data.StructuralFrame.from_data_tables(
    surface_points, gp.data.OrientationsTable.initialize_empty())

geo_model = gp.create_geomodel(project_name="deviated_drillholes", extent=extent,
                               refinement=5, structural_frame=frame)
_ = gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={"Cover": ("Cover",),
                    "Dipping units": ("Volcanics", "Shale", "Ore_Horizon")})

# %%
# The orientation of each surface sits at the centre of its contacts, with the
# normal of the fitted plane as its pole.

# %%
gp.add_orientations(
    geo_model=geo_model,
    x=[fits[u]["center"][0] for u in units],
    y=[fits[u]["center"][1] for u in units],
    z=[fits[u]["center"][2] for u in units],
    elements_names=units,
    pole_vector=np.array([fits[u]["normal"] for u in units]))
geo_model.structural_frame

# %%
# A section along the drilling direction
# --------------------------------------
# A custom section from the east end of the collars to a point beyond the west end of the
# traces, at the mean collar ``y``, shows the model along the drilling azimuth. The section
# grid has to exist before ``compute_model``. On a section the horizontal axis is the
# distance from the section start (the tick labels show the matching x). The traces are
# projected onto it by hand: the distance is ``x_start - x`` because the section runs
# west, and holes up to about 150 m off the plane are projected along ``y``. The
# synthetic surfaces do not change along ``y``, so projected contacts fall on the
# surfaces of the section. With real data, holes away from the section line would
# scatter around them.

# %%
x_start = collar_df["x"].max() + 50
x_end = max(nodes["x"].min() - 50, extent[0])
y_mid = collar_df["y"].mean()
gp.set_section_grid(
    grid=geo_model.grid,
    section_dict={"along_drilling": ([x_start, y_mid], [x_end, y_mid], [120, 80])})
engine_config = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy,
                                          dtype="float64")
gp.compute_model(geo_model, engine_config=engine_config)

# %%
gpv.plot_2d(geo_model, section_names=["along_drilling"], show_data=False)
ax = plt.gcf().axes[0]
for name, h in nodes.groupby("hole"):
    ax.plot(x_start - h["x"], h["z"], color="black", lw=1.2)
    ax.plot(x_start - h["x"].iloc[0], h["z"].iloc[0], "k^", ms=5)
cs = contacts[contacts["unit_above"].isin(units)]
ax.plot(x_start - cs["x"], cs["z"], "o", mfc="white", mec="black", ms=7,
        label="logged contacts")
ax.legend(loc="lower right")
plt.show()

# %%
# The white circles are the logged contacts of all ten holes. They lie on the boundaries
# between the colours. The cover fills the top of the box down to its base, because the model has
# no topography: above the ground the cover colour is not a prediction. The dark lines are
# the desurveyed holes, with a triangle at each collar.

# %%
# The holes in 3D
# ---------------
# ``plot_3d(..., show=False)`` returns an object whose ``.p`` is the PyVista
# plotter. The combined trajectory converts to a PyVista line and is coloured by
# ``lith_ids``, the logged rock of every node. The dykes appear as their own colour inside the shale.
# The tubes have a radius of 3 m, the surfaces are half transparent so that the holes stay visible.

# %%
p = gpv.plot_3d(geo_model, show_lith=False, show_data=True,
                kwargs_plot_surfaces={"opacity": 0.5}, show=False)
tubes = to_pyvista_line(boreholes.combined_trajectory, active_scalar="lith_ids",
                        radius=3)
p.p.add_mesh(tubes, cmap="viridis", show_scalar_bar=True,
             scalar_bar_args={"title": "lith_ids (see printed map)"})
p.p.camera_position = [(1900, 1500, 700), (1165, 2190, 160), (0, 0, 1)]
p.p.show()

# %%
# Not covered here
# ----------------
# * Assays, compositing and grades: see
#   :ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`.
# * Oriented core (alpha and beta angles) as orientations: neither GemPy nor ``subsurface``
#   converts them. Compute the dip and dip direction yourself and add them with ``gp.add_orientations``.
# * Writing the holes to other formats: see :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py`.
#
# See also: :ref:`sphx_glr_how_to_data_h08_formation_tops.py` for a
# table with one row per formation top, and
# :ref:`sphx_glr_how_to_questions_e05_plan_a_deviated_well.py` to predict
# the log of a hole that is not drilled yet.

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with. The survey conversion, the
# numbering of lithologies and the borehole shortcut belong to ``subsurface``, so
# compare these against your own environment.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "subsurface-terra", "wellpathpy",
            "pandas", "pyvista")

# sphinx_gallery_start_ignore
# undo the two overrides of the first cell, so that they do not reach the next page
del _ud.print
_quiet.__exit__(None, None, None)
# sphinx_gallery_end_ignore

pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 2
