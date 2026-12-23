"""
Editing a Model
===============

The everyday edits after the first compute: move data, rename and recolour units, reorder groups, resize the model

A model is rarely right the first time. You compute it, look at it, and change something:
a contact that sits too high, a unit with the wrong name, a group in the wrong place. This
page builds a small model from inline data and then edits it one step at a time,
recomputing after each step. It ends by saving the edited model and loading it back.

Terms are explained in :doc:`/guides/glossary`. Briefly: *surface points* lie on a
surface, *orientations* are dip measurements, a *unit* is the rock between two surfaces,
and a *structural group* (``group`` for short) holds units that are interpolated
together. Older pages and API names call groups "series" or "stacks", for example
``map_stack_to_surfaces``. The first group in the model is the youngest.
"""

# %%
import numpy as np

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
import warnings
from pathlib import Path

# The serialization note in "Save and reload" says this in prose; skip the repeated warning.
warnings.filterwarnings(
    "ignore", message="GemPy model serialization is still in development"
)


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))
# sphinx_gallery_end_ignore

# %%
# A starting model
# ----------------
# The model has two units, ``Sand`` above ``Clay``. Each has five surface points on a
# flat contact, ``Sand`` at 700 m and ``Clay`` at 450 m, and one orientation pointing
# up (a ``G_z`` of 1 means the surface is horizontal). An orientation is stored as the
# gradient of the surface: a vector perpendicular to it that normally points up,
# towards younger rock, with components ``G_x``, ``G_y`` and ``G_z``.
# ``map_stack_to_surfaces`` then puts each unit in its own group, ``Cover`` above
# ``Bedrock``, and the colours are set on the elements.

# %%
xy = np.array([[100, 100], [900, 100], [100, 900], [900, 900], [500, 500]], dtype=float)

surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=np.tile(xy[:, 0], 2),
    y=np.tile(xy[:, 1], 2),
    z=np.repeat([700.0, 450.0], len(xy)),
    names=["Sand"] * len(xy) + ["Clay"] * len(xy),
)
orientations = gp.data.OrientationsTable.from_arrays(
    x=np.array([500.0, 500.0]), y=np.array([500.0, 500.0]), z=np.array([700.0, 450.0]),
    G_x=np.array([0.0, 0.0]), G_y=np.array([0.0, 0.0]), G_z=np.array([1.0, 1.0]),
    names=["Sand", "Clay"],
)

# %%
# The two tables make the structural frame of the model, which covers a cube of 1000 m.

# %%
geo_model = gp.create_geomodel(
    project_name="editing",
    extent=[0, 1000, 0, 1000, 0, 1000],
    refinement=5,
    structural_frame=gp.data.StructuralFrame.from_data_tables(
        surface_points, orientations),
)
gp.map_stack_to_surfaces(geo_model, {"Cover": ("Sand",), "Bedrock": ("Clay",)})

geo_model.structural_frame.get_element_by_name("Sand").color = "#b08968"
geo_model.structural_frame.get_element_by_name("Clay").color = "#7a9e5a"

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# Move a surface point
# --------------------
# :func:`gp.modify_surface_points <gempy.modify_surface_points>` overwrites fields of
# existing points. ``slice`` picks rows of the table returned by
# ``geo_model.surface_points_copy``, which lists all units one after another. Edits to
# that copy do not reach the model; use the modify functions or the unit's own table
# (shown below). Here the centre point of ``Sand`` (row 4) is raised by 150 m.

# %%
geo_model.surface_points_copy.df

# %%
gp.modify_surface_points(geo_model, slice=4, Z=850.0)
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# The ``Sand`` surface now bulges up to the moved point. Fields are ``X``, ``Y``, ``Z``
# and ``nugget``. The values can be one number for every selected row or an array with
# one value per selected row. Instead of ``slice`` you can pass
# ``elements_names=["Sand"]`` to edit every point of a unit.

# %%
# Delete a surface point
# ----------------------
# ``gp.delete_surface_points`` and ``gp.delete_orientations`` exist in the namespace
# but are not implemented yet: they raise ``NotImplementedError``. Until they are, you
# remove rows from the unit's own table. Each element holds its data in
# ``element.surface_points.data``, a NumPy structured array, so a boolean mask removes
# the bulge point again. Every surface needs at least one surface point to be computed.
# To delete a whole unit, use :func:`gp.remove_element_by_name <gempy.remove_element_by_name>`.

# %%
sand = geo_model.structural_frame.get_element_by_name("Sand")
keep = sand.surface_points.data["Z"] < 800
sand.surface_points.data = sand.surface_points.data[keep]
len(sand.surface_points.data)

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# Change an orientation
# ---------------------
# :func:`gp.modify_orientations <gempy.modify_orientations>` works like the point
# version, except that it takes ``slice`` but no ``elements_names`` argument.
#
# To tilt ``Clay``, we first lower its two eastern points by 90 m, which is a slope of
# about 6.4 degrees over 800 m. The centre point stays at 450 m, so the surface is only
# roughly a plane. We then set the orientation to match the overall west-to-east slope.
# A surface dipping east by 6.4 degrees has the gradient
# ``(sin(6.4 deg), 0, cos(6.4 deg))``.

# %%
points = geo_model.surface_points_copy.data
clay_id = geo_model.structural_frame.get_element_by_name("Clay").id
east_clay = (points["id"] == clay_id) & (points["X"] == 900)
gp.modify_surface_points(geo_model, slice=east_clay, Z=360.0)

# the orientation table lists Sand first, then Clay: row 1 is the Clay orientation
dip = np.deg2rad(6.4)
gp.modify_orientations(
    geo_model, slice=1, G_x=np.sin(dip), G_y=0.0, G_z=np.cos(dip)
)
geo_model.orientations_copy.df

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# Orientations are added with :func:`gp.add_orientations <gempy.add_orientations>` and
# deleted like points, with a mask on ``element.orientations.data``. Every group needs at
# least one orientation.

# %%
# Rename a unit and change its colour
# -----------------------------------
# The name and the colour are properties of the element, so we set them directly. The
# colour setter checks that the value is a hex string.

# %%
element = geo_model.structural_frame.get_element_by_name("Sand")
element.name = "Sandstone"
element.color = "#d9822b"
geo_model.structural_frame.elements_names

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# The unit below the last surface is different. GemPy creates the basement element anew
# each time it is read, always with the name ``basement``, so setting ``name`` on
# ``structural_frame.structural_elements[-1]`` has no effect. Its colour can be changed
# with ``geo_model.structural_frame.basement_color = "#..."``. To show your own name for
# it, rename it in your table or legend.

# %%
# Reorder groups
# --------------
# ``geo_model.structural_frame.structural_groups`` is an ordinary Python list. Its
# order is the age order: the first group is the youngest; with the default erode
# relation, older groups only appear below its surface. Units inside a group follow the
# same rule through ``group.elements``, where the first unit is the youngest. Order
# matters, so swapping the two groups changes the result. With ``Bedrock`` first, the
# clay fills everything above its base, no ``Sandstone`` cells remain, and only its data
# points are left in the section.

# %%
groups = geo_model.structural_frame.structural_groups
groups.reverse()
[group.name for group in groups]

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# That order is wrong for this model, so we restore it: younger groups go first.

# %%
groups.reverse()
[group.name for group in groups]

# %%
# Add a unit to an existing group
# -------------------------------
# A new unit joins a group with ``group.append_element``. There is no public function
# that adds a unit to a frame, so this is the one place where we build a
# ``StructuralElement`` by hand: a name, a colour, and the two tables. The unit sits in
# ``Bedrock`` below ``Clay``. ``gp.map_stack_to_surfaces`` can also move existing units
# between groups by name.

# %%
silt_points = gp.data.SurfacePointsTable.from_arrays(
    x=xy[:, 0], y=xy[:, 1], z=np.full(len(xy), 250.0), names="Silt"
)
silt_orientation = gp.data.OrientationsTable.from_arrays(
    x=np.array([500.0]), y=np.array([500.0]), z=np.array([250.0]),
    G_x=np.array([0.0]), G_y=np.array([0.0]), G_z=np.array([1.0]), names="Silt",
)
silt = gp.data.StructuralElement(
    name="Silt", color="#8a5a9e",
    surface_points=silt_points, orientations=silt_orientation,
)
geo_model.structural_frame.get_group_by_name("Bedrock").append_element(silt)
geo_model.structural_frame.elements_names

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# Change the extent or the resolution
# -----------------------------------
# The model uses an octree grid, which refines only near the surfaces. Its size is the
# extent, and its detail is the number of octree levels, set by ``refinement`` in
# ``create_geomodel``. The extent lives in the grid. The number of levels lives in both
# the grid and the interpolation options, so replace both together. Do not assign
# ``geo_model.grid.regular_grid.extent`` alone: the grid points are not rebuilt and the
# next compute fails.
#
# We extend the model 200 m deeper, so that more basement shows below ``Silt``, and
# raise the refinement from 5 to 6 levels.

# %%
def resize(model, extent, refinement):
    """Replace the octree grid and the matching interpolation options."""
    model.grid = gp.data.Grid.init_octree_grid(extent=extent, octree_levels=refinement)
    model.interpolation_options = gp.data.InterpolationOptions.init_octree_options(
        refinement=refinement
    )


resize(geo_model, extent=[0, 1000, 0, 1000, -200, 1000], refinement=6)
geo_model.grid.extent

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)
legend_outside()

# %%
# The section now reaches 200 m deeper, and the cells along the contacts are smaller;
# the small steps along the contacts are cells of the finest level. Replacing
# ``geo_model.grid`` also drops any topography, sections or custom grid added to it
# before. A higher refinement costs time and memory, so keep it low while you are
# editing and raise it for the final model. ``init_octree_options`` resets the options
# to their defaults, so set any option you changed by hand again afterwards.

# %%
# Save and reload the edited model
# --------------------------------
# :func:`gp.save_model <gempy.save_model>` writes the definition of the edited model to
# a ``.gempy`` file, and :func:`gp.load_model <gempy.load_model>` reads it back. The
# file holds the data and the structure, including the new name, the colour, the
# group order and the grid, but not the computed solution, so the loaded model is
# computed again. The ``.gempy`` format may change between GemPy versions, so treat it
# as a working file rather than an archive. :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`
# covers the file format and its limits.

# %%
saved_path = gp.save_model(geo_model, path="edited_model")
reloaded = gp.load_model(saved_path)
gp.compute_model(reloaded)

# %%
print(reloaded.structural_frame.elements_names, reloaded.grid.extent, sep="\n")

# %%
gpv.plot_2d(reloaded, direction="y", show_data=True)
legend_outside()

# sphinx_gallery_start_ignore
Path(saved_path).unlink()
# sphinx_gallery_end_ignore

# %%
# Next steps
# ----------
# - :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py` saves several model
#   versions and compares them.
# - :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` explains the grid types and
#   how resolution and refinement relate.

# sphinx_gallery_thumbnail_number = 7
