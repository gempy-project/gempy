"""
Model 1 - Horizontal Stratigraphy
====================================

Two flat surfaces, one structural group.

All the points lie on two flat planes, so one group and two horizontal orientations are enough.
"""

# Import necessary libraries
import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_thumbnail_number = 2

# %%
# What makes this geometry
# -------------------------
# A *structural group* ("group" for short) holds the units that share one scalar field, the continuous
# function whose iso-surfaces are the geological surfaces; see :doc:`/guides/glossary`. Older pages and API
# names such as ``map_stack_to_surfaces`` call groups "series" or "stacks".
#
# The input is 12 surface points and 2 orientations on a 1000 m cube. Six surface points lie on ``rock1``
# at z = 400 and six on ``rock2`` at z = 600, at x = 100, 500, 900 and y = 200, 800. The two orientations
# sit at x = y = 500, one on each surface, with a dip of 0, so the gradient points straight up.
#
# Both surfaces go into a single group, ``Strat_Series``, because the layers are conformable and one scalar
# field can describe both. The group lists ``rock2`` first because the first entry is the youngest, and
# GemPy adds a ``basement`` unit below the lowest surface.
#
# To try it, download ``model1_surface_points.csv``, set the Z of all six ``rock2`` points to 700 and point
# ``path_to_data`` at your copy. The upper contact should move up by 100 m and ``rock1`` becomes 300 m
# thick.

# %%
# Generate the model
# -------------------
# Define the path to the input data
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"

# Create a GeoModel instance
geo_model = gp.create_geomodel(
    project_name='horizontal',
    extent=[0, 1000, 0, 1000, 0, 1000],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model1_orientations.csv",
        path_to_surface_points=path_to_data + "model1_surface_points.csv"
    )
)

# %%
# Map the surfaces to groups, then compute the model.
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={"Strat_Series": ('rock2', 'rock1')}
)

# Compute the geological model
gp.compute_model(geo_model)

# %%
# 2D visualization
# -----------------
# Plot the initial input data in the y direction, without computed results
gpv.plot_2d(geo_model, direction=['y'], show_results=False)

# %%
# Plot the computed result in the x and y directions, with data
gpv.plot_2d(geo_model, direction=['x'], show_data=True)
gpv.plot_2d(geo_model, direction=['y'], show_data=True)

# %%
# 3D visualization
# -----------------
# Display the computed model in 3D
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)
