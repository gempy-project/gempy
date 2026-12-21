"""
Video Tutorial "code-along": Onlap relations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
"""


# %%
# This tutorial shows how to add onlap relations to a model, step by step. It follows
# the video series on the `GemPy YouTube channel <https://www.youtube.com/@GemPy3D>`_,
# but you do not need to watch the videos: each code cell has a short note on what it
# does and why. The code is the same as in the videos. It assumes the basics from
# :ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_1.py`, :ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_2_faults.py` and
# :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`. Terms are explained in the
# :doc:`/guides/glossary`.

# %%
# Video tutorial 11: Basic onlap scenario
# """"""""""""""""""""""""""""""""""""""""


# %%
# .. raw:: html
#
#     <iframe width="560" height="315"
#             src="https://www.youtube.com/embed/80QjnrFxubQ"
#             title="YouTube video player"
#             frameborder="0"
#             allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
#             allowfullscreen>
#     </iframe>
#
#

# %%
# ``numpy`` is used at the end to build a topography.

# %%

# Required imports
import gempy as gp
import gempy_viewer as gpv
import numpy as np

# %%
# The input data are CSV files in the ``gempy_data`` repository.

# %%

# Path to input data
data_path = "https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/"
path_to_data = data_path + "/data/input_data/video_tutorials_v3/"

# %%
# Create the first model, a basin that is filled with younger layers. The CSV files
# contain two surfaces of the basin (``basin_top`` and ``basin_bottom``) and two
# fill surfaces (``basin_fill_1`` and ``basin_fill_2``).

# %%

# Create instance of geomodel
geo_model_onlap = gp.create_geomodel(
    project_name = 'tutorial_model_onlap_1',
    extent=[0,2000,0,1000,0,1000],
    resolution=[100,50,50],
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data+"tutorial_model_onlap_1_orientations.csv",
        path_to_surface_points=path_to_data+"tutorial_model_onlap_1_surface_points.csv"
    )
)


# %%
# The two fill surfaces go in the youngest group and the basin surfaces in the
# older one. The first entry is the youngest group. (Older pages and API names such
# as ``map_stack_to_surfaces`` call groups "series" or "stacks".) The commented
# block shows another valid split, with ``basin_top`` and ``basin_bottom`` in
# separate groups.

# %%

# Map geological series to surfaces
gp.map_stack_to_surfaces(
    gempy_model=geo_model_onlap,
    mapping_object={
        "Young_Series": ("basin_fill_2", "basin_fill_1"),
        "Old_Series": ("basin_top", "basin_bottom")
    }
)

# Alternative way of mapping geological series to surfaces
# gp.map_stack_to_surfaces(
#     gempy_model=geo_model_onlap,
#     mapping_object={
#         "Young_Series": ("basin_fill_2", "basin_fill_1"),
#         "Onlap_Series": ("basin_top"),
#         "Old_Series": ("basin_bottom")
#     }
# )

# %%
# Plot the input data. The fill surfaces are flat, and the basin surfaces form a
# bowl.

# %%

# Display a basic cross section of input data
gpv.plot_2d(geo_model_onlap, show_data=True)

# %%
# Compute the model with the default relation between the groups, which is
# *erode*: the youngest group cuts the older units, as if the fill came after an
# erosion event.

# %%

# Compute a solution for the model
gp.compute_model(geo_model_onlap)

# %%
# The fill truncates the top of the basin: the basin units stop at the flat base of
# the fill. That is not what an onlap looks like, so the relation is changed next.

# %%

# Display the result in 2d section
gpv.plot_2d(geo_model_onlap, show_boundaries=False)

# %%
# With the *onlap* relation, the surfaces of the youngest group end against the
# older surface instead of cutting it. The relation belongs to the group, so it is
# set on the first group of the structural frame. ``StackRelationType`` is
# available as ``gp.data.StackRelationType``.

# %%

# Set the relation of the youngest group to Onlap
onlap_groups = geo_model_onlap.structural_frame.structural_groups
onlap_groups[0].structural_relation = gp.data.StackRelationType.ONLAP

# %%
# The structural frame now shows the new relation of the youngest group.

# %%

# Display updated structural frame
geo_model_onlap.structural_frame

# %%
# Compute again with the onlap relation.

# %%

# Compute a solution for the model
gp.compute_model(geo_model_onlap)

# %%
# The fill layers now pinch out against the sides of the basin, which stays intact.

# %%

# Display the result in 2d section
gpv.plot_2d(geo_model_onlap, show_boundaries=False)

# %%
# Video tutorial 12: Advanced onlap - Subduction zone
# """""""""""""""""""""""""""""""""""""""""""""""""""

# %%
# .. raw:: html
#
#     <iframe width="560" height="315"
#             src="https://www.youtube.com/embed/R-vUld4V-OQ"
#             title="YouTube video player"
#             frameborder="0"
#             allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
#             allowfullscreen>
#     </iframe>
#
#

# %%
# The second model is a subduction zone with an oceanic plate that dives below a
# continental one, on which a younger unit onlaps. It has two onlap relations.

# %%

# Create instance of geomodel
geo_model_subduction = gp.create_geomodel(
    project_name = 'tutorial_model_onlap_2',
    extent=[0,2000,0,1000,0,1000],
    resolution=[100,50,50],
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data+"tutorial_model_onlap_2_orientations.csv?",
        path_to_surface_points=path_to_data+"tutorial_model_onlap_2_surface_points.csv?"
    )
)

# %%
# Plot the input data.

# %%

# Display a basic cross section of input data
gpv.plot_2d(geo_model_subduction)

# %%
# Three groups, from youngest to oldest: the top of the continent, the continental
# units, and the oceanic units.

# %%

# Map geological series to surfaces
gp.map_stack_to_surfaces(
    gempy_model=geo_model_subduction,
    mapping_object={
        "Top": ("continental_top"),
        "Continental_Series": ("continental_shallow", "continental_deep"),
        "Oceanic_Series": ("oceanic_top", "oceanic_bottom")
    }
)

# %%
# Both of the two youngest groups are set to onlap. A group that onlaps ends against
# the older surfaces below it instead of cutting them.

# %%

# Set the relation of the youngest and second youngest group to Onlap
subduction_groups = geo_model_subduction.structural_frame.structural_groups
subduction_groups[0].structural_relation = gp.data.StackRelationType.ONLAP
subduction_groups[1].structural_relation = gp.data.StackRelationType.ONLAP

# %%
# Check the relations in the structural frame.

# %%

# Display updated structural frame
geo_model_subduction.structural_frame

# %%
# This model also gets a topography. The next cell builds a regular grid of x and y
# points and assigns an elevation to each, giving a ridge in the middle: it is flat
# at 590 m, rises to 810 m near x=1000 and falls to 540 m beyond x=1300.

# %%

# Create a simple topography using numpy

# Define grid spacing
spacing = 20

# Generate grid
extent = geo_model_subduction.grid.regular_grid.extent
x = np.arange(extent[0], extent[1] + spacing, spacing)
y = np.arange(extent[2], extent[3] + spacing, spacing)
X, Y = np.meshgrid(x, y)

# Define elevation (z) based on x, creating a simple mountain range
Z = np.ones_like(X) * 590  # Default elevation
Z[(X >= 570) & (X < 1000)] = 590 + (200 * (X[(X >= 570) & (X < 1000)] - 600) / 400)
Z[(X >= 1000) & (X < 1300)] = 810 - (250 * (X[(X >= 1000) & (X < 1300)] - 1000) / 300)
Z[X >= 1300] = 540

# Flatten the data into (N,3) shape
topography_points = np.vstack((X.ravel(), Y.ravel(), Z.ravel())).T

# %%
# ``set_topography_from_arrays`` takes the points as an (N, 3) array. The topography
# becomes part of the model's grid.

# %%

# Set topography from numpy array
gp.set_topography_from_arrays(
    grid=geo_model_subduction.grid,
    xyz_vertices=topography_points
)

# %%
# Compute the model, now including the topography.

# %%

# Compute a solution for the model
gp.compute_model(geo_model_subduction)

# %%
# With ``show_topography=True`` the section is cut at the topography.

# %%

# Display the result in 2d section
gpv.plot_2d(geo_model_subduction, show_topography=True, show_boundaries=False)

# %%
# The final model in 3D.

# %%

# Display 3d plot of final model
gpv.plot_3d(geo_model_subduction, show_topography=True)

# sphinx_gallery_thumbnail_number = -1

