"""
Your Own Data from a Spreadsheet
================================

Going from a table with your own column names to a computed model

Field data rarely arrives with the column names GemPy expects. A spreadsheet
from a field campaign might have ``Easting``, ``Northing``, ``Elevation`` and
``Formation`` columns, and dip measurements recorded as a dip and a dip
direction. This page builds such a table, converts it to the layout GemPy
reads, writes it to CSV, and loads it into a model. It then checks the
imported data in a plot before computing anything.

New terms (surface points, orientations, unit, group) are explained in the
:doc:`/guides/glossary`.
"""

# %%
import numpy as np
import pandas as pd

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))
# sphinx_gallery_end_ignore

# %%
# A table that looks like a field spreadsheet
# -------------------------------------------
# The two tables below are typed in by hand so that the page needs no
# download. In practice you would read them with ``pd.read_excel`` or
# ``pd.read_csv``.
#
# *Surface points* are locations known to lie on a surface. GemPy takes each
# set of points as the **bottom** of a unit, so the surface named
# ``Sandstone`` below is the base of the sandstone. *Orientations* are dip
# measurements taken on a surface. Here all layers dip 10 degrees towards the
# east.

# %%
tan10 = np.tan(np.deg2rad(10))


def base_points(name, z_at_x0):
    """Four points on a surface that dips 10 degrees towards the east."""
    easting = [100, 100, 900, 900]
    northing = [100, 900, 100, 900]
    return pd.DataFrame({
        "Easting"  : easting,
        "Northing" : northing,
        "Elevation": [z_at_x0 - x * tan10 for x in easting],
        "Formation": name,
    })


points = pd.concat([
    base_points("Sandstone", 450),
    base_points("Shale", 350),
    base_points("Limestone", 250),
], ignore_index=True).round(1)

points

# %%
# The orientation table has the same location columns plus ``Dip`` and
# ``DipDir``. Each orientation sits on one surface, and it is good practice
# to measure the dip of each surface at least once.

# %%
orientations = pd.DataFrame({
    "Easting"  : [500, 500, 500],
    "Northing" : [500, 500, 500],
    "Elevation": [450 - 500 * tan10, 350 - 500 * tan10, 250 - 500 * tan10],
    "Formation": ["Sandstone", "Shale", "Limestone"],
    "Dip"      : [10, 10, 10],
    "DipDir"   : [90, 90, 90],
}).round(1)

orientations

# %%
# Matching GemPy's column conventions
# -----------------------------------
# GemPy's CSV reader looks for a few column names. The coordinate columns can
# have any name, because the reader accepts the names you give it (see below).
# The surface column can also have any name, which you pass as
# ``surface_name``, for example ``surface_name="Lithology"``. The exception is
# the spellings the reader recognises and renames first: ``formation``,
# ``Formation`` and ``surface``. Those are found automatically and must keep
# the default ``surface_name``. The same goes for lowercase ``x``, ``y`` and
# ``z`` columns, which are renamed to ``X``, ``Y`` and ``Z``: with those, leave
# the coordinate names at their defaults.
#
# The angle columns are found by name only, and these spellings are recognised:
# ``dip`` or ``Dip``, ``azimuth`` or ``Azimuth``, and ``polarity`` or
# ``Polarity``. GemPy computes the orientation gradient only when all three are
# present.
#
# Our ``Formation`` and ``Dip`` columns already qualify. Two things are
# missing from the orientation table: ``DipDir`` has to become ``azimuth`` and
# there is no ``polarity`` column.
#
# **Azimuth is the dip direction.** It is the compass direction in which the
# surface dips downhill, measured clockwise from north: 0 is north, 90 is east,
# 180 is south. If your spreadsheet records the *strike* with the right-hand
# rule (the surface dips to the right of the strike direction) instead, the dip
# direction is the strike plus 90 degrees, wrapped to 0-360.
#
# **Polarity** says which way the orientation vector points. A polarity of 1
# means the vector points up, to the younger side of the surface, which is the
# normal case for a layer that is the right way up. Use -1 for an overturned
# measurement.

# %%
orientations_gempy = orientations.rename(columns={"DipDir": "azimuth"})
orientations_gempy["polarity"] = 1

# If your table holds strike (right-hand rule) instead of dip direction:
#     orientations["azimuth"] = (orientations["Strike"] + 90) % 360

orientations_gempy

# %%
# Writing to CSV and reading it back
# ----------------------------------
# GemPy's importer reads CSV files, so we write the two tables next to this
# script. The files are an intermediate step, and your own spreadsheet can
# serve as the CSV directly once its columns are named as above.

# %%
points.to_csv("g07_surface_points.csv", index=False)
orientations_gempy.to_csv("g07_orientations.csv", index=False)

pd.read_csv("g07_surface_points.csv").head(3)

# %%
# Loading the files into a model
# ------------------------------
# ``ImporterHelper`` tells GemPy where the files are and which columns hold
# the coordinates. The coordinate names are the only arguments we need to set.
# The surface column keeps its default name ``formation`` even though ours is
# written ``Formation``, because the reader recognises the capitalised
# spelling and renames it first.
#
# The ``extent`` is the box the model fills, in the order
# ``[x_min, x_max, y_min, y_max, z_min, z_max]``, and has to enclose all the
# data. The ``refinement`` sets how finely the surfaces are resolved.

# %%
extent = [0, 1000, 0, 1000, 0, 500]

geo_model = gp.create_geomodel(
    project_name="own_data",
    extent=extent,
    refinement=5,
    importer_helper=gp.data.ImporterHelper(
        path_to_surface_points="g07_surface_points.csv",
        path_to_orientations="g07_orientations.csv",
        coord_x_name="Easting",
        coord_y_name="Northing",
        coord_z_name="Elevation",
    ),
)

# %%
# Putting the units in a group
# ----------------------------
# The importer puts all surfaces into a single *structural group* called
# ``default_formation``, in alphabetical order. Here that would be Limestone,
# Sandstone, Shale, which makes the limestone the youngest. That is not the
# real sequence, so ``map_stack_to_surfaces`` sets the order and gives the
# group a name. (Older pages and API names call a group a "series" or a
# "stack".) The first surface listed is the youngest. Surfaces in one group are
# interpolated together as one conformable sequence, so they follow the same
# trend and do not cross.

# %%
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={"Strat": ("Sandstone", "Shale", "Limestone")},
)

# %%
# Checking the import
# -------------------
# Check the data before computing. First confirm in the tables that every
# coordinate lies inside the extent. Then plot the data: the surface points
# should fall on three parallel lines sloping down to the east, which is the
# right-hand side of this section, with an orientation on each surface. The
# section is at ``y = 500``, where the orientations are. A map view
# (``direction="z"``) shows the same data from above and helps to catch swapped
# Easting and Northing columns, although points overlap there.

# %%
for table_name, table in [("points", points), ("orientations", orientations)]:
    for column, (low, high) in zip(["Easting", "Northing", "Elevation"],
                                   [extent[0:2], extent[2:4], extent[4:6]]):
        inside = table[column].between(low, high).all()
        print(f"{table_name}, {column}: all inside extent = {inside}")

# %%
gpv.plot_2d(geo_model, position=500, direction="y", show_data=True)
legend_outside()

# %%
gpv.plot_2d(geo_model, direction="z", show_data=True)
legend_outside()

# %%
# Computing the model
# -------------------
# With the data in the right place, computing the model is a single call.

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, position=500, direction="y", show_data=True)
legend_outside()

# %%
# The three units follow the measured 10 degree dip, with the sandstone on
# top. Everything below the base of the limestone is filled with an extra
# unit called basement, which GemPy adds for the rock under the last surface.
# The blocky edges come from the grid cell size, and the lines are the
# interpolated surfaces. They are not a problem in the data.
#
# Common problems when importing a table are a column name that does not match
# (the reader stops with a ``KeyError`` naming the missing column), a
# surface in the orientation table that has no surface points (every
# orientation needs a surface with points), and coordinates outside the extent.
# The data plot catches the last one.
#
# **Another route.** If you build a model in code, ``gp.add_surface_points``
# and ``gp.add_orientations`` take the columns directly, for example
# ``x=points["Easting"]`` and ``elements_names=points["Formation"]``. The
# surfaces must already exist in the model, which is why the CSV route is the
# shorter one for a table of field data.
#
# If your dips come from a field notebook,
# :ref:`sphx_glr_tutorials_h1_how_to_data_d04_compass_readings.py` covers the notations,
# the magnetic declination and overturned beds.

# sphinx_gallery_thumbnail_number = 3
