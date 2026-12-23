"""
Model 5 - Fault
=================

A fault with a constant offset, defined as its own group.

The fault is a separate group that offsets the layers by a fixed throw.
"""

# Import necessary libraries
import gempy as gp
import gempy_viewer as gpv


# %%
# What makes this geometry
# -------------------------
# The input is 22 surface points and 5 orientations. The layers have 8 points each on ``rock1`` and
# ``rock2``: flat at z = 600 and 800 on the left (x = 0 and 200) and at z = 200 and 400 on the right (x =
# 800 and 1000), with two dip-0 orientations (one per surface) at x = 100 and at x = 900. The contacts are therefore 400 m lower on
# the right. The fault has 6 points at x = 450 to 500 and one orientation at the centre with a dip of 60.
#
# The fault gets its own group, ``Fault_Series``, listed first because a fault is younger than the layers
# it cuts, and ``gp.set_is_fault`` gives that group the fault relation. The strata group stays at the
# default erode relation.
#
# To try it, change the dip of the fault orientation from 60 to 80 in ``model5_orientations.csv`` (download
# it and point ``path_to_data`` at your copy). The fault plane should become slightly steeper while the 400
# m offset stays the same. Moving the fault points changes the plane more clearly.

# %%
# Generate the model
# -------------------
# Define the path to the input data
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"

# Create a GeoModel instance
geo_model = gp.create_geomodel(
    project_name='fault',
    extent=[0, 1000, 0, 1000, 0, 1000],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model5_orientations.csv",
        path_to_surface_points=path_to_data + "model5_surface_points.csv"
    )
)

# %%
# Map the surfaces to groups, then compute the model.
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Fault_Series": 'fault',
        "Strat_Series": ('rock2', 'rock1')
    }
)

# Define the youngest structural group as a fault
gp.set_is_fault(geo_model, ["Fault_Series"])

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

# sphinx_gallery_thumbnail_number = 4
