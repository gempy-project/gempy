"""
Model 7 - Combination
=======================

A fold, an unconformity and a fault in one model.

A fold, a flat unconformity and a fault are kept apart by three groups.
"""

# Import necessary libraries
import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_thumbnail_number = 2

# %%
# What makes this geometry
# -------------------------
# The input is 102 surface points and 8 orientations on a 2500 x 1000 x 1000 m extent. ``rock1`` (45
# points) and ``rock2`` (39) are folded layers, with six orientations at x = 0 (dip 335, one per surface at
# each of three y values). ``rock3`` (15 points, z = 650 to 800) has one flat orientation at z = 800 and
# forms the unconformity. The fault has 3 points at x = 2000, z = 400 and one orientation with a dip of 55.
#
# Three groups give three scalar fields. ``Fault_Series`` is first, so it is the youngest and offsets
# everything else, including ``rock3``. ``Strat_Series1`` holds ``rock3`` and erodes ``Strat_Series2``,
# which holds the folded layers. The octree surface level is raised to 5 so the surface meshes, including
# the fault, are extracted at a finer level; the 20 x 20 x 20 grid makes the 2D lithology plots blocky.
#
# To try it, set the dip of the fault orientation to 75 in the CSV (download it and point ``path_to_data`` at it).
# The fault should become steeper, so it crosses fewer x values between the top and the bottom of the
# model.

# %%
# Generate the model
# -------------------
# Define the path to the input data
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"

# Create a GeoModel instance
geo_model = gp.create_geomodel(
    project_name='combination',
    extent=[0, 2500, 0, 1000, 0, 1000],
    resolution=[20, 20, 20],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model7_orientations.csv",
        path_to_surface_points=path_to_data + "model7_surface_points.csv"
    )
)

# %%
# Map the surfaces to groups, then compute the model.
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Fault_Series": 'fault',
        "Strat_Series1": 'rock3',
        "Strat_Series2": ('rock2', 'rock1'),
    }
)

# Define the youngest structural group as a fault
gp.set_is_fault(geo_model, ["Fault_Series"])

# Increase octree surface resolution for a more accurate fault surface
geo_model.interpolation_options.number_octree_levels_surface = 5

# Compute the geological model
gp.compute_model(geo_model)

# %%
# 2D visualization
# -----------------
# Plot the initial input data in the y direction, without computed results
gpv.plot_2d(geo_model, direction=['y'], show_results=False)

# %%
# Plot the computed result in the y and x directions, with data
gpv.plot_2d(geo_model, direction='y', show_data=True, show_boundaries=True)
gpv.plot_2d(geo_model, direction='x', show_data=True)

# %%
# Plot the lithology blocks accounting for fault offsets
gpv.plot_2d(
    model=geo_model,
    override_regular_grid=geo_model.solutions.raw_arrays.litho_faults_block,
    show_data=True,
    kwargs_lithology={'cmap': 'Set1', 'norm': None}
)

# %%
# 3D visualization
# -----------------
# Display the computed model in 3D
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)
