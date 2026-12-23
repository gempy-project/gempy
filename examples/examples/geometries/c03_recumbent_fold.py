"""
Model 3 - Recumbent Fold
=========================

A fold whose limbs close around a nose, built from many points and two orientations.

The fold closes because two orientations point in opposite vertical directions on its limbs.
"""

# Import necessary libraries
import gempy as gp
import gempy_viewer as gpv


# %%
# What makes this geometry
# -------------------------
# The input is 105 surface points (55 on ``rock1``, 50 on ``rock2``) and 2 orientations. The points sit in
# the left 700 m of the model: ``rock1`` runs from the left edge to a fold nose at x = 700, z = 500, and
# ``rock2`` forms a smaller nose inside it, up to x = 400. Both orientations are on ``rock1`` at x = 200, y
# = 500, one at z = 780 and one at z = 220. 185.73 has a negative cosine, so
# that gradient points down (the upper limb); 354.27 is close to 360, so its gradient points up (the lower
# limb); both lean slightly toward -x. That is what a closing fold needs. Both
# surfaces share one group, so these two orientations also constrain ``rock2``. 
#
# To try it, download ``model3_surface_points.csv``, move the five ``rock1`` points at x = 700 to x = 550
# and point ``path_to_data`` at your copy. The nose should shorten to about x = 550.

# %%
# Generate the model
# -------------------
# Define the path to the input data
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"

# Create a GeoModel instance
geo_model = gp.create_geomodel(
    project_name='recumbent',
    extent=[0, 1000, 0, 1000, 0, 1000],
    resolution=[50, 50, 50],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model3_orientations.csv",
        path_to_surface_points=path_to_data + "model3_surface_points.csv"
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
# Plot the computed result in the y direction, with data
gpv.plot_2d(geo_model, direction=['y'], show_data=True)

# %%
# 3D visualization
# -----------------
# Display the computed model in 3D
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)

# sphinx_gallery_thumbnail_number = 3
