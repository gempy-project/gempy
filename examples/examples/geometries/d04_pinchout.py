"""
Model 4 - Pinchout
====================

Two surfaces that converge until the unit between them is thin.

The thinning comes from two surfaces that tilt toward each other inside one group.
"""

# Import necessary libraries
import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_thumbnail_number = 3

# %%
# What makes this geometry
# -------------------------
# The input is 12 surface points and 6 orientations. ``rock2`` runs from z = 700 at x = 0 down to z = 550
# at x = 1000, and ``rock1`` runs from z = 300 up to z = 450 over the same range, so the unit between them
# thins from about 400 m to about 100 m. Each surface has three orientations at y = 200, 500 and 800,
# dipping 8.54 degrees in opposite senses (8.54 and 351.46; 351.46 is 8.54 tilted the other way, so the
# horizontal part of the gradient flips and both still point up) to match the converging trend. Both surfaces are in one group: the contacts then come from
# one scalar field and cannot cross, so the unit gets thin but does not disappear inside this extent. A
# true pinchout needs the top of the unit in a separate group with an erode or onlap relation.
#
# To try it, download ``model4_surface_points.csv``, set the Z of the ``rock1`` points at x = 1000 from 450
# to 500 and point ``path_to_data`` at your copy. The unit should thin to about 50 m at the east edge.

# %%
# Generate the model
# -------------------
# Define the path to the input data
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"

# Create a GeoModel instance
geo_model = gp.create_geomodel(
    project_name='pinchout',
    extent=[0, 1000, 0, 1000, 0, 1000],
    resolution=[50, 50, 50],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model4_orientations.csv",
        path_to_surface_points=path_to_data + "model4_surface_points.csv"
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
