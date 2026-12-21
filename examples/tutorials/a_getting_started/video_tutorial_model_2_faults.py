"""
Video Tutorial "code-along": Faults
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
"""


# %%
# This tutorial adds faults to a model, step by step. It follows the video series on the
# `GemPy YouTube channel <https://www.youtube.com/@GemPy3D>`_, but you do not need to
# watch the videos: each code cell has a short note on what it does and why. The code
# is the same as in the videos. It assumes the basics from
# :ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_1.py` and
# :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`. Terms are explained in the
# :doc:`/guides/glossary`.


# %%
# Video tutorial 8: Introduction to faults
# """"""""""""""""""""""""""""""""""""""""
#
# The first video introduces the concept of modeling faults with GemPy. It is
# optional.
#

# %%
# .. raw:: html
# 
#     <iframe width="560" height="315" 
#             src="https://www.youtube.com/embed/LAaL_2feAiA?si=wyMorsZLts7hXB2S" 
#             title="YouTube video player" 
#             frameborder="0" 
#             allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#             allowfullscreen>
#     </iframe>
# 
# 

# %%
# ``numpy`` is used further down to define arrays for new points and for the fault
# relation matrix.

# %%

# Required imports
import gempy as gp
import gempy_viewer as gpv
import numpy as np

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside():
    """Move the input-data legend of the last 2D plot to the right of the section."""
    legend = plt.gcf().axes[0].get_legend()
    legend.set_loc("upper left")
    legend.set_bbox_to_anchor((1.01, 1.0))
# sphinx_gallery_end_ignore


# %%
# The input data are CSV files in the ``gempy_data`` repository.

# %%

# Path to input data
data_path = "https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/"
path_to_data = data_path + "/data/input_data/video_tutorials_v3/"


# %%
# Create the model from the CSV files, as in the first tutorial. This model is
# 3000 m long in x and contains one fault and three stratigraphic surfaces.

# %%

# Create instance of geomodel
geo_model = gp.create_geomodel(
    project_name = 'tutorial_model_faults',
    extent=[0,3000,0,1000,0,1000],
    resolution=[90,30,30],
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "tutorial_model_faults_1_orientations.csv",
        path_to_surface_points=(
            path_to_data + "tutorial_model_faults_1_surface_points.csv"
        )
    )
)


# %%
# Plot the input data. The fault is the surface on the right that cuts across the
# others, and the layers are displaced along it, so the surface points of one layer
# sit at different heights on either side.

# %%


# Display a basic cross section of input data
gpv.plot_2d(geo_model);


# %%
# A fault is interpolated in a *structural group* of its own, with its own scalar field. This call puts the fault in the
# youngest group, ``rock3`` in the next one, and ``rock1`` and ``rock2`` in the
# oldest. The first entry is the youngest group. (Older pages and API names such as
# ``map_stack_to_surfaces`` call groups "series" or "stacks".) Group names are
# free text; they are not what makes a group a fault.

# %%


# Map geological series to surfaces
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Fault_Series1" : ('fault'),
        "Strat_Series1": ('rock3'),
        "Strat_Series2": ('rock2', 'rock1'),
    }
)


# %%
# This is what makes a group a fault: ``set_is_fault`` changes the relation of the
# named group to *fault*. A fault group offsets the older groups it affects. By default a fault offsets every
# stratigraphic (non-fault) group below it; other faults are not offset unless you
# set the relation matrix.

# %%


# Define youngest structural group as fault
gp.set_is_fault(geo_model, ["Fault_Series1"])


# %%
# Compute the model. The result shows the layers displaced along the fault.

# %%


# Compute a solution for the model
gp.compute_model(geo_model)


# %%
# Plot the result on section 20 along y.

# %%


# Display the result in 2d section
gpv.plot_2d(geo_model, cell_number=20)
# gpv.plot_3d(geo_model)


# %%
# Each group has its own scalar field, and the surfaces are isolines of it. These
# three plots show the fields of the fault (``series_n=0``), of ``rock3`` (1) and of
# ``rock1`` and ``rock2`` (2). The field of the older groups is displaced across the
# fault, which is how the offset enters the model.

# %%


# Display the scalar field of the fault in 2d section
gpv.plot_2d(geo_model, show_scalar=True, show_lith=False, series_n=0)
gpv.plot_2d(geo_model, show_scalar=True, show_lith=False, series_n=1)
gpv.plot_2d(geo_model, show_scalar=True, show_lith=False, series_n=2)


# %%
# Video tutorial 9: Fault relations
# """""""""""""""""""""""""""""""""

# %%
# .. raw:: html
# 
#     <iframe width="560" height="315" 
#             src="https://www.youtube.com/embed/AKpEefP9Ff0?si=7Jeiz5pfHQhXH4jF" 
#             title="YouTube video player" 
#             frameborder="0" 
#             allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#             allowfullscreen>
#     </iframe>
# 
# 

# %%
# .. warning::
#    In the following section we will make several changes to the existing model.
#    This includes adding new elements, groups, surface points and orientation and
#    reordering the structural frame. Executing these cells more than once can lead to
#    errors as things will be added twice.

# %%
# The next steps add a second fault from code, and then change how the faults and
# the layers relate. First, the surface points and the orientation of the new fault
# (its name is ``fault0``), as tables with one row per point.

# %%


# First, the surface points and the orientation of a new fault element
fault0_points = gp.data.SurfacePointsTable.from_arrays(
    x=np.array([2750, 2750, 2750]),
    y=np.array([0, 500, 1000]),
    z=np.array([400, 400, 400]),
    names=['fault0']*3
)

fault0_orientation = gp.data.OrientationsTable.from_arrays(
    x=np.array([2750]),
    y=np.array([500]),
    z=np.array([400]),
    G_x=np.array([0.8]),
    G_y=np.array([0]),
    G_z=np.array([0.6]),
    names=['fault0']
)

# %%
# They are combined into a new *structural element*: one surface together with its
# data and a colour. The colour is replaced when the group becomes a fault.

# %%

# Creating a new structural element with surface point and orientation data
new_element = gp.data.StructuralElement(
    name='fault0',
    color=next(geo_model.structural_frame.color_generator),
    surface_points=fault0_points,
    orientations=fault0_orientation
)

# %%
# Next, the element is put in a new structural group. The group is created with the relation
# *erode*, the relation of an ordinary stratigraphic group, and is turned into a
# fault in the next cell. ``insert_group`` places it at index 0, which makes it the
# youngest group in the structural frame.

# %%

# Creating a new structural group that contains the new element
group_fault0 = gp.data.StructuralGroup(
    name='Fault_Series0',
    elements=[new_element],
    structural_relation=gp.data.StackRelationType.ERODE,
)

# Insert the fault group into the structural frame at first position (index 0)
geo_model.structural_frame.insert_group(index=0, group=group_fault0);


# %%
# Mark the new group as a fault, as before.

# %%


# Define youngest structural group as fault
gp.set_is_fault(geo_model, ["Fault_Series0"])


# %%
# The new fault cuts the layers on the right side of the model, so the layers need
# data on that side too. Otherwise the interpolation would have to extrapolate the
# layers across the fault. This cell adds three surface points on the right side of
# the fault for ``rock2``.

# %%


# Add additional information for existing elements on other side of fault
gp.add_surface_points(
    geo_model=geo_model,
    x=[2950, 2950, 2950],
    y=[0, 500, 1000],
    z=[500, 500, 500],
    elements_names=['rock2']*3
);

# %%
# The same for ``rock1``, with three surface points.

# %%

# ... for rock1
gp.add_surface_points(
    geo_model=geo_model,
    x=[2950, 2950, 2950],
    y=[0, 500, 1000],
    z=[350, 350, 350],
    elements_names=['rock1']*3
);

# %%
# And for ``rock3``.

# %%

# ... for rock3
gp.add_surface_points(
    geo_model=geo_model,
    x=[2950, 2950, 2950],
    y=[0, 500, 1000],
    z=[550, 500, 500],
    elements_names=['rock3']*3
);


# %%
# Check the input data. Hiding the units and boundaries makes the points easier to see.

# %%


# Display input data with the new fault and the additional input data
# for the other elements
gpv.plot_2d(geo_model, show_data=True, show_boundaries=False, show_lith=False)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore


# %%
# Compute again with the new fault and data.

# %%


# Recompute the model with the new information
gp.compute_model(geo_model)


# %%
# Plot the result.

# %%


# Display the new result
gpv.plot_2d(geo_model)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore


# %%
# To show that the order matters, ``rock3`` is made younger than both faults, so
# they no longer offset it. To change the order, a new group with ``rock3`` is added at index 0 (the
# youngest position), and the old group that held ``rock3`` is removed. The element
# is moved, not copied, so its data stay with it.

# %%


# Switching the order by adding a new group containing rock3 on top
gp.add_structural_group(
    model=geo_model,
    group_index=0,
    structural_group_name="Strat_Series0",
    elements=[
        geo_model.structural_frame.get_element_by_name("rock3")
    ],
    structural_relation=gp.data.StackRelationType.ERODE
)

# Removing the old group that contained rock3
gp.remove_structural_group_by_name(geo_model, group_name="Strat_Series1")


# %%
# Compute with the new order.

# %%


# Recompute the model with new order
gp.compute_model(geo_model)


# %%
# Plot the result with the new order.

# %%


# Display the new result
gpv.plot_2d(geo_model)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore


# %%
# By default a fault offsets every stratigraphic group below it, and no other
# fault. The *fault relation matrix* sets the relations explicitly. Rows and columns follow the order of the groups from youngest to
# oldest (now ``Strat_Series0``, ``Fault_Series0``, ``Fault_Series1``,
# ``Strat_Series2``). A 1 in row *i*, column *j* means that the fault in group *i*
# offsets group *j*. Here the only 1 says that ``Fault_Series1``, the original
# fault, offsets ``Strat_Series2``, and no other relations are active.

# %%


# Set fault relations manually
gp.set_fault_relation(
    frame=geo_model.structural_frame,
    rel_matrix=np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ]
    )
)


# %%
# Compute with the new relations.

# %%


# Recompute model
gp.compute_model(geo_model)


# %%
# Plot the result.

# %%


# Display result
gpv.plot_2d(geo_model)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore


# %%
# Video tutorial 10: Fault groups and cross-cutting faults
# """"""""""""""""""""""""""""""""""""""""""""""""""""""""

# %%
# .. raw:: html
# 
#     <iframe width="560" height="315" 
#             src="https://www.youtube.com/embed/PuxoH5EKUrQ?si=P8OhnXEUS8ZWVrGp" 
#             title="YouTube video player" 
#             frameborder="0" 
#             allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#             allowfullscreen>
#     </iframe>
# 
# 

# %%
# The last example uses a different model with three faults: two younger ones
# (in one group) that cut and offset an older one.

# %%


# Create instance of new geomodel
geo_model_cross = gp.create_geomodel(
    project_name = 'tutorial_model_faults_2',
    extent=[0,1000,0,500,0,1000],
    resolution=[50,25,50],
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "tutorial_model_faults_2_orientations.csv",
        path_to_surface_points=(
            path_to_data + "tutorial_model_faults_2_surface_points.csv"
        )
    )
)


# %%
# Two fault groups are used here. ``Fault_Series2`` holds ``fault3`` and ``fault2``,
# and ``Fault_Series1`` holds ``fault1``. Surfaces in the same group share one
# scalar field, so the two faults of ``Fault_Series2`` are interpolated together.
# Both groups are marked as faults. The last lines change colours so the surfaces
# can be told apart; colours have no effect on the computation.

# %%


# Map geological series to surfaces
gp.map_stack_to_surfaces(
    gempy_model=geo_model_cross,
    mapping_object={
        "Fault_Series2" : ('fault3', 'fault2'),
        "Fault_Series1" : ('fault1'),
        "Strat_Series": ('rock3', 'rock2', 'rock1'),
    }
)

# Define youngest structural group as fault
gp.set_is_fault(geo_model_cross, ["Fault_Series1", "Fault_Series2"])

# Change color of basement for better visibility
geo_model_cross.structural_frame.basement_color="#F7B529" 
geo_model_cross.structural_frame.structural_elements[0].color = '#000000'
geo_model_cross.structural_frame.structural_elements[1].color = '#36454F'
geo_model_cross.structural_frame.structural_elements[2].color = '#D3D3D3'


# %%
# Display the structural frame to check the groups and the relation matrix.

# %%


geo_model_cross.structural_frame


# %%
# Here ``Fault_Series2`` offsets ``Fault_Series1`` and the stratigraphic group, and
# ``Fault_Series1`` offsets the stratigraphic group. This is what makes the faults
# cross-cutting: a younger fault may displace an older one.

# %%


# Set fault relations manually
gp.set_fault_relation(
    frame=geo_model_cross.structural_frame,
    rel_matrix=np.array([
        [0, 1, 1],
        [0, 0, 1],
        [0, 0, 0],
    ]
    )
)


# %%
# Plot the input data of the cross-cutting model.

# %%


# Display input data on cross section
gpv.plot_2d(geo_model_cross)


# %%
# Compute the model.

# %%


# Compute model
gp.compute_model(geo_model_cross)


# %%
# The layers are displaced by the faults. Through the relation matrix,
# ``Fault_Series2`` is also allowed to offset ``Fault_Series1``.

# %%


# Display result on cross section
gpv.plot_2d(geo_model_cross)

# sphinx_gallery_thumbnail_number = 2
