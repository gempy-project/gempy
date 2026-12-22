"""
Boreholes to a Model with pandas
================================

From a collar table and a lithology-interval table to surface points and a GemPy model

Drillers hand over two tables: a *collar* table (where each hole starts) and an
*interval* table (which unit the hole passes through between two depths). This page
turns them into GemPy input with pandas only, for vertical holes. It derives one
contact per unit and hole, estimates the orientations that boreholes alone cannot
give, builds the model and draws the holes with it. Terms such as *surface points*
and *orientations* are defined in the :doc:`/guides/glossary`.
"""

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyvista as pv

import gempy as gp
import gempy_viewer as gpv

# %%
# The two tables
# --------------
# The collar table has one row per hole: its name and the x, y, z of the hole
# mouth. The interval table has one row per logged run, with the depth below the collar
# where the run starts (``from_``) and ends (``to``). Both tables are typed in here,
# so the page needs no data files. Holes ``BH05`` and ``BH08`` were stopped inside the
# limestone, the others reached the granite.

# %%
collars = pd.DataFrame(
    [
        ("BH01", 150, 150, 2), ("BH02", 150, 500, 2), ("BH03", 150, 850, 15),
        ("BH04", 500, 250, 9), ("BH05", 500, 750, 6), ("BH06", 850, 150, 0),
        ("BH07", 850, 500, 18), ("BH08", 850, 850, 1),
    ],
    columns=["hole_id", "x", "y", "z"],
)
collars

# %%
rows = [
    ("BH01", 0, 37, "Sandstone"), ("BH01", 37, 148, "Shale"),
    ("BH01", 148, 281, "Limestone"), ("BH01", 281, 450, "Granite"),
    ("BH02", 0, 41, "Sandstone"), ("BH02", 41, 166, "Shale"),
    ("BH02", 166, 291, "Limestone"), ("BH02", 291, 450, "Granite"),
    ("BH03", 0, 54, "Sandstone"), ("BH03", 54, 183, "Shale"),
    ("BH03", 183, 315, "Limestone"), ("BH03", 315, 450, "Granite"),
    ("BH04", 0, 84, "Sandstone"), ("BH04", 84, 205, "Shale"),
    ("BH04", 205, 333, "Limestone"), ("BH04", 333, 450, "Granite"),
]

# %%
# The other four holes complete the table. ``BH05`` and ``BH08`` have no granite
# row, because they stop in the limestone.

# %%
rows += [
    ("BH05", 0, 94, "Sandstone"), ("BH05", 94, 211, "Shale"),
    ("BH05", 211, 300, "Limestone"),
    ("BH06", 0, 107, "Sandstone"), ("BH06", 107, 230, "Shale"),
    ("BH06", 230, 363, "Limestone"), ("BH06", 363, 450, "Granite"),
    ("BH07", 0, 138, "Sandstone"), ("BH07", 138, 254, "Shale"),
    ("BH07", 254, 391, "Limestone"), ("BH07", 391, 450, "Granite"),
    ("BH08", 0, 130, "Sandstone"), ("BH08", 130, 256, "Shale"),
    ("BH08", 256, 350, "Limestone"),
]
intervals = pd.DataFrame(rows, columns=["hole_id", "from_", "to", "unit"])
intervals.head(8)

# %%
# Contacts: the bottom of each unit
# ---------------------------------
# GemPy surface points mark the **bottom** of a unit (see
# :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`). In an interval table the
# bottom of a unit in one hole is the ``to`` depth of its interval, but only when
# a *different* unit follows in the same hole. The last interval of a hole ends
# where the drilling stopped, which is not a contact. A unit that is logged in
# several consecutive runs also has contacts only at the end of its last run, not
# between its runs. For vertical holes the contact is at ``z = z_collar - depth``,
# below the collar.
#
# The steps are: look up the unit of the next interval in the same hole, keep the
# rows where it exists and differs, merge in the collars, and convert depth to
# elevation. (Gaps in the log, where ``from_`` is not the previous ``to``, would
# need a separate decision and are not handled here.)

# %%
intervals = intervals.sort_values(["hole_id", "from_"]).reset_index(drop=True)
next_unit = intervals.groupby("hole_id")["unit"].shift(-1)
intervals["is_contact"] = next_unit.notna() & (next_unit != intervals["unit"])

contacts = (
    intervals[intervals["is_contact"]]
    .merge(collars, on="hole_id")
    .assign(z_contact=lambda df: df["z"] - df["to"])
    [["hole_id", "x", "y", "z_contact", "unit"]]
)
contacts.head(6)

# %%
# The unit of a row is the unit *above* the contact, which is the element the
# contact belongs to. The deepest unit, granite, never gets a contact: it is the
# rock below the lowest surface, which GemPy fills in as the basement. How many
# contacts each surface has:

# %%
contacts.groupby("unit")["hole_id"].count()

# %%
# Orientations from boreholes alone
# ---------------------------------
# Surface points fix where a surface is, not how it dips. The interpolation also
# needs at least one orientation per structural group (see the
# :doc:`/guides/glossary`). Vertical holes carry no dip, so you have two options.
#
# 1. **Estimate the dip from the contacts.** Three holes that hit the same surface
#    fix a plane. With more holes, a least-squares plane uses all of them. The
#    units here are conformable, so they share one plane tilt and differ only in
#    depth. That is one fit with a common slope in x and y and one intercept per
#    unit. The estimate is only as good as the assumption that the surfaces are
#    planar across the holes. A fold or a fault between holes still returns a
#    dip. The warning sign is a large residual of the fit compared with the unit
#    thickness or the logging precision, which the next cell prints.
# 2. **Use one horizontal orientation.** This needs no fit, but zero dip is also
#    an assumption, and here it is off by the dip of the fitted plane. The single
#    orientation sets the gradient only at its own location. Where contacts are
#    dense they decide the shape of the surfaces, and the orientation matters
#    where holes are sparse or far apart.
#
# First the fit.

# %%
units = ["Sandstone", "Shale", "Limestone"]
design = np.column_stack(
    [contacts["x"], contacts["y"]]
    + [(contacts["unit"] == u).astype(float) for u in units]
)
coef, *_ = np.linalg.lstsq(design, contacts["z_contact"].to_numpy(), rcond=None)
slope_x, slope_y = coef[:2]

residual = contacts["z_contact"] - design @ coef
print(f"slope in x: {slope_x:.3f}, slope in y: {slope_y:.3f}",
      f"dip: {np.degrees(np.arctan(np.hypot(slope_x, slope_y))):.1f} degrees",
      f"largest residual of the fit: {residual.abs().max():.1f} m", sep="\n")

# %%
# The surfaces are ``z = slope_x * x + slope_y * y + c``. Their gradient points up
# along ``(-slope_x, -slope_y, 1)``, whose three numbers are the
# gradient components (``G_x``, ``G_y``, ``G_z``) that the orientations table takes
# (``add_orientations`` calls them ``pole_vector``). We place one orientation at the mean contact of the
# shale, in the middle of the holes. All units share a structural group, so
# one orientation serves all of them.

# %%
shale = contacts[contacts["unit"] == "Shale"]
fitted_orientation = dict(
    x=[shale["x"].mean()],
    y=[shale["y"].mean()],
    z=[shale["z_contact"].mean()],
    pole_vector=np.array([[-slope_x, -slope_y, 1.0]]),
)
horizontal_orientation = dict(fitted_orientation,
                              pole_vector=np.array([[0.0, 0.0, 1.0]]))

# %%
# Building the model
# ------------------
# ``create_geomodel`` needs a structural frame. We build it from the two tables
# in a function, so that we can build the same model with either orientation.
# The surface points table takes the unit name of each point and
# ``map_stack_to_surfaces`` puts the three units in one group, youngest first.
# (Older pages and API names call a group a *series* or a *stack*.)

# %%
NAME_IDS = {"Sandstone": 1, "Shale": 2, "Limestone": 3}


def surface_points_table():
    """One surface point per contact, named after the unit above it."""
    return gp.data.SurfacePointsTable.from_arrays(
        x=contacts["x"].to_numpy(),
        y=contacts["y"].to_numpy(),
        z=contacts["z_contact"].to_numpy(),
        names=contacts["unit"].to_numpy(),
        name_id_map=NAME_IDS,
    )


# %%
# The orientations table holds the single orientation passed in, attached to the
# shale. It uses the same name-to-id map as the points.

# %%
def orientations_table(orientation: dict):
    pole = orientation["pole_vector"]
    return gp.data.OrientationsTable.from_arrays(
        x=np.array(orientation["x"]), y=np.array(orientation["y"]),
        z=np.array(orientation["z"]),
        G_x=pole[:, 0], G_y=pole[:, 1], G_z=pole[:, 2],
        names=["Shale"],
        name_id_map=NAME_IDS,
    )


# %%
# The model itself is the same for both options. The fitted orientation goes first.

# %%
def build_model(orientation: dict, name: str) -> gp.data.GeoModel:
    frame = gp.data.StructuralFrame.from_data_tables(
        surface_points_table(), orientations_table(orientation))
    model = gp.create_geomodel(
        project_name=name,
        extent=[0, 1000, 0, 1000, -600, 50],
        refinement=5,
        structural_frame=frame,
    )
    gp.map_stack_to_surfaces(
        gempy_model=model,
        mapping_object={"Strata": ("Sandstone", "Shale", "Limestone")},
    )
    return model


# %%
# First the model with the fitted orientation.

# %%
geo_model = build_model(fitted_orientation, "boreholes_fitted")
gp.compute_model(geo_model)

# %%
# A section through the holes
# ---------------------------
# The section near ``y = 500`` is the middle cell row of the grid, at about
# ``y = 516``, so ``BH02`` and ``BH07`` (at ``y = 500``) lie about 16 m off the plane.
# We draw the
# logged intervals on it as thick vertical bars, coloured by the unit colours of
# the model, with a black outline so that they stand out from it, and short black
# ticks at the logged contact depths. The bars are plain matplotlib on the axes that
# ``plot_2d`` returns. The lithology blocks step by one octree cell (20 to 30 m), so
# compare the ticks with the smooth contact lines between the blocks.

# %%
unit_colors = {el.name: el.color
               for el in geo_model.structural_frame.structural_elements}
unit_colors["Granite"] = geo_model.structural_frame.basement_color


# %%
# ``overlay_holes`` is reused for the second model further down, so the two
# sections are drawn the same way.

# %%
def overlay_holes(ax, hole_ids, width=14):
    """Draw the logged intervals of vertical holes as bars on an x-z section."""
    for hole in hole_ids:
        collar = collars[collars["hole_id"] == hole].iloc[0]
        for row in intervals[intervals["hole_id"] == hole].itertuples():
            args = (collar["x"], collar["z"] - row.to, collar["z"] - row.from_)
            ax.vlines(*args, colors="black", linewidth=width + 3)  # outline
            ax.vlines(*args, colors=unit_colors[row.unit], linewidth=width)
        for depth in intervals.loc[intervals["hole_id"] == hole].query("is_contact")[
            "to"]:
            ax.hlines(collar["z"] - depth, collar["x"] - width, collar["x"] + width,
                      colors="black", linewidth=2)
        ax.text(collar["x"], collar["z"] + 8, hole, ha="center", va="bottom")


# %%
gpv.plot_2d(geo_model, direction="y", cell_number="mid", show_data=False)
overlay_holes(plt.gcf().axes[0], ["BH02", "BH07"])

# %%
# The input data is left out of this view: only two holes lie near the plane
# ``y = 500``, so most contacts would be projected from other positions.
# The surfaces still pass through the other six holes.

# %%
# What the orientation choice changes
# -----------------------------------
# The same contacts with one horizontal orientation instead of the fitted one.
# The contacts still pull the surfaces through the holes, but between and beyond
# the holes the dip comes from the interpolation, not from the data.

# %%
flat_model = build_model(horizontal_orientation, "boreholes_horizontal")
gp.compute_model(flat_model)

# %%
gpv.plot_2d(flat_model, direction="y", cell_number="mid", show_data=False)
overlay_holes(plt.gcf().axes[0], ["BH02", "BH07"])

# %%
# The two sections look alike: in this dataset eight holes pin the surfaces down well,
# and the contacts dominate the result. The orientation matters more where holes
# are few or far apart.

# %%
# In both cases the dip away from the holes is an assumption. The fitted plane is
# the better-informed one only when the surfaces really are planar across the
# holes. If you have outcrop or map measurements, use them as the orientation
# instead of either option.

# %%
# Plotting the holes in 3D
# ------------------------
# As in :ref:`sphx_glr_tutorials_b_fundamentals_e05_3d_visualization.py`,
# ``plot_3d(..., show=False)`` returns an object whose ``.p`` is the PyVista
# plotter, so each logged interval can be added as a tube coloured by its unit.
# We show half-transparent surfaces instead of the lithology volume, so the tubes
# stay visible below the first surface.

# %%
p = gpv.plot_3d(geo_model, show_lith=False, show_data=False,
                    kwargs_plot_surfaces={'opacity': 0.5}, show=False)
for row in intervals.merge(collars, on="hole_id").itertuples():
    top = (row.x, row.y, row.z - row.from_)
    bottom = (row.x, row.y, row.z - row.to)
    p.p.add_mesh(pv.Line(top, bottom).tube(radius=12), color=unit_colors[row.unit])
p.p.show()

# %%
# Where to go next
# ----------------
# This page handles vertical holes, where the position of a contact follows from
# the collar and the depth. Deviated holes need a survey table (depth, inclination
# and azimuth) and a desurvey step. The ``subsurface`` package does that and
# GemPy builds the structural elements from the result; see
# :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py`, and
# :ref:`sphx_glr_how_to_data_i09_deviated_drillholes.py` for a worked
# example. If your table lists formation tops instead of intervals, see
# :ref:`sphx_glr_how_to_data_h08_formation_tops.py`. For the same tables
# taken further, with assays, into a resource estimate, see
# :ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`.

# sphinx_gallery_thumbnail_number = 3
