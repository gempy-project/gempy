"""
Model 6 - Unconformity
========================

A flat surface that truncates an older anticline.

Two groups give two independent scalar fields, so the younger flat surface can cut the older fold.
"""

# Import necessary libraries
import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_thumbnail_number = 2

# %%
# What makes this geometry
# -------------------------
# The input is 39 surface points and 5 orientations. ``rock1`` (18 points, z = 400 to 600) and ``rock2``
# (12 points, z = 600 to 700) form an anticline, with four limb orientations at x = 100 and x = 900 whose
# dips are 315 and 45 (315 is a 45-degree dip tilted toward -x, so the two limbs lean in opposite directions). ``rock3`` has 9 points on a
# flat plane at z = 701 and one horizontal orientation.
#
# The folded units are one group, ``Strat_Series2``, and ``rock3`` is a second group, ``Strat_Series1``,
# listed first because it is younger. Groups use the erode relation by default, so the younger group cuts
# what lies below its base and the anticline is truncated at ``rock3``. Two groups also mean two scalar
# fields, so the fold and the flat surface do not influence each other.
#
# To try it, replace the mapping with ``{"Strat_Series": ('rock3', 'rock2', 'rock1')}``. Without a separate
# field, ``rock3`` has to follow the fold and the unconformity should disappear.

# %%
# Generate the model
# -------------------
# Define the path to the input data
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"

# Create a GeoModel instance
geo_model = gp.create_geomodel(
    project_name='unconformity',
    extent=[0, 1000, 0, 1000, 0, 1000],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model6_orientations.csv",
        path_to_surface_points=path_to_data + "model6_surface_points.csv"
    )
)

# %%
# Map the surfaces to groups, then compute the model.
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Strat_Series1": 'rock3',
        "Strat_Series2": ('rock2', 'rock1')
    }
)

# Compute the geological model
gp.compute_model(geo_model)

# %%
# 2D visualization
# -----------------
# Plot the initial input data in the y direction, without computed results
gpv.plot_2d(geo_model, direction=['y'], show_results=False)

# %%
# Plot the computed result in the y and x directions, with data
gpv.plot_2d(geo_model, direction='y', show_data=True)
gpv.plot_2d(geo_model, direction='x', show_data=True)

# %%
# 3D visualization
# -----------------
# Display the computed model in 3D
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)
