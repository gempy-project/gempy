"""
Video Tutorial "code-along": Modeling step by step
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
"""


# %%
# This tutorial builds a small geological model step by step with the ``gempy`` and
# ``gempy_viewer`` packages. It follows the video series on the
# `GemPy YouTube channel <https://www.youtube.com/@GemPy3D>`_, but you do not need to
# watch the videos: each code cell has a short note on what it does and why. The code
# is the same as in the videos, so you can also code along.
#
# If you want a shorter introduction first, start with
# :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`.


# %%
# Video tutorial 1: Introduction
# """"""""""""""""""""""""""""""
#
# The first video is an introduction to GemPy. It is optional; the rest of this page
# does not depend on it.
#

# %%
# .. raw:: html
#
#    <iframe width="560" height="315" 
#            src="https://www.youtube.com/embed/3elCCHhARsU" 
#            title="YouTube video player" 
#            frameborder="0" 
#            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#            allowfullscreen>
#    </iframe>


# %%
# Video tutorial 2: Input data
# """"""""""""""""""""""""""""

# %%
# Every step below uses two packages. ``gempy`` builds and computes the model;
# ``gempy_viewer`` draws it. The next cell imports them.

# %%
# .. raw:: html
#
#    <iframe width="560" height="315" 
#            src="https://www.youtube.com/embed/yYwJVYy8ilw" 
#            title="YouTube video player" 
#            frameborder="0" 
#            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#            allowfullscreen>
#    </iframe>



# Required imports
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
# The input data are two CSV files with *surface points* (points on the boundary
# between two units) and *orientations* (dip measurements, that is, the gradient of
# the surface). They are read from the ``gempy_data`` repository on GitHub, so the
# cell only needs the base URL. Terms such as *surface point* and *structural group*
# are explained in the :doc:`/guides/glossary`.

# %%

# Path to input data
data_path = "https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/"
path_to_data = data_path + "/data/input_data/video_tutorials_v3/"

# %%
# ``gp.create_geomodel`` creates the model from the extent (``xmin, xmax, ymin, ymax,
# zmin, zmax``), the resolution of the regular grid on which the result is computed,
# and the two CSV files. The resolution is the number of cells along x, y and z; a
# coarse grid keeps this tutorial fast.

# %%

# Create instance of geomodel
geo_model = gp.create_geomodel(
    project_name = 'tutorial_model',
    extent=[0,2500,0,1000,0,1000],
    resolution=[100,40,40],
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data+"tutorial_model_orientations.csv",
        path_to_surface_points=path_to_data+"tutorial_model_surface_points.csv"
    )
)
# %%
# Before computing anything, plot the input data on a cross section. Each colour is
# one surface; circles are surface points and arrows are orientations. At this point
# all surfaces are still in one default group, and the model has not been computed.

# %%

# Display a basic cross section of input data
gpv.plot_2d(geo_model)

# %%
# Data can also be added from code. This call adds one surface point at
# ``(2250, 500, 750)`` to the surface ``rock1``. The surface is identified by name.

# %%

# Manually add a surface point
gp.add_surface_points(
    geo_model=geo_model,
    x=[2250],
    y=[500],
    z=[750],
    elements_names=['rock1']
)

# %%
# Plotting again shows the new point on the section.

# %%

# Show added point in cross section
gpv.plot_2d(geo_model)

# %%
# Video tutorial 3: Structural frame
# """"""""""""""""""""""""""""""""""

# %%
# The *structural frame* holds everything that describes the geology: the
# *structural elements* (one per surface, with its own data) and how they are
# grouped. Printing it in a notebook shows the groups, their relations and the
# fault relation matrix.

# %%
# .. raw:: html
#
#    <iframe width="560" height="315" 
#            src="https://www.youtube.com/embed/4rav3lb2AR8" 
#            title="YouTube video player" 
#            frameborder="0" 
#            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#            allowfullscreen>
#    </iframe>

# View structural frame
geo_model.structural_frame

# %%
# The elements can also be listed on their own.

# %%

# View structural elements
geo_model.structural_frame.structural_elements

# %%
# Surfaces that belong to the same depositional sequence are interpolated together
# in one *structural group*. This call assigns surfaces to named groups. The first
# entry is the youngest group, and surfaces inside a group are listed from
# young to old by convention (GemPy reorders them after computing). Here ``rock3`` gets its own group and ``rock1`` and ``rock2`` share
# another one. Older pages and some API names (such as ``map_stack_to_surfaces``)
# call groups "series" or "stacks".

# %%

# Define structural groups and age/stratigraphic relationship
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Strat_Series2": ("rock3"),
        "Strat_Series1": ("rock2", "rock1")
    }
)

# %%
# Video tutorial 4: Computation and results
# """""""""""""""""""""""""""""""""""""""""

# %%
# The interpolation options control the kernel and the octree refinement used by the
# engine. The defaults are fine for this tutorial, so the cell only displays them.

# %%
# .. raw:: html
#
#    <iframe width="560" height="315" 
#            src="https://www.youtube.com/embed/lrz1DeHrrBk" 
#            title="GemPy Tutorial Video 4" 
#            frameborder="0" 
#            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#            allowfullscreen>
#    </iframe>


# View interpolation options
geo_model.interpolation_options

# %%
# ``gp.compute_model`` interpolates one scalar field per group and turns it into
# the units of the model. The result is stored in ``geo_model.solutions``.

# %%

# Compute a solution for the model
gp.compute_model(geo_model)

# %%
# Plot the computed units on the middle cross section of the grid.

# %%

# Display the result in 2d section
gpv.plot_2d(geo_model, cell_number=20)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The raw results are NumPy arrays. ``lith_block`` holds the id of the unit in every
# cell of the regular grid, in the same order as the grid coordinates printed next.

# %%

# Some examples of how to access results: the lithology id of every cell
geo_model.solutions.raw_arrays.lith_block

# %%
# These are the x, y, z coordinates of the cell centres that the ids above refer to.

# %%

# ... and the coordinates of the grid cells they belong to
geo_model.grid.dense_grid.values

# %%
# Video tutorial 5: 2D visualization
# """"""""""""""""""""""""""""""""""

# %%
# ``plot_2d`` has many options. This call hides the units and shows the scalar field
# of one group instead (``series_n`` selects the group by position; 0 is the youngest, so 1 is the
# older group with ``rock1`` and ``rock2``). The surfaces are isolines of this field.

# %%
# .. raw:: html
#
#    <iframe width="560" height="315" 
#            src="https://www.youtube.com/embed/nMms0JYn98o" 
#            title="GemPy tutorial video 5" 
#            frameborder="0" 
#            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#            allowfullscreen>
#    </iframe>


# 2d plotting options
gpv.plot_2d(
    geo_model,
    show_lith=False,
    show_scalar=True,
    series_n=1,
    cell_number=25
)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Cross sections other than the default ones are defined by their end points in x, y
# and the resolution along the section. This adds two sections to the grid.

# %%

# Create custom section lines
gp.set_section_grid(
    grid=geo_model.grid,
    section_dict={
        'section1': ([0, 0], [2500, 1000], [100, 50]),
        'section2': ([1000, 1000], [1500, 0], [100, 100]),
    }
)

# %%
# A map view shows where the two sections run.

# %%

# Show custom cross-section traces
gpv.plot_section_traces(geo_model)

# %%
# The sections are part of the grid, so the model has to be computed again before
# they contain results.

# %%

# Recompute model as a new grid was added
gp.compute_model(geo_model)

# %%
# Plot the two sections by name. The input data are hidden to keep the sections
# readable.

# %%

# Display custom cross-sections
gpv.plot_2d(geo_model, section_names=['section1', 'section2'], show_data=False)

# %%
# Video tutorial 6: 3D visualization
# """"""""""""""""""""""""""""""""""

# %%
# ``plot_3d`` opens an interactive PyVista view. In the documentation it is
# rendered to a static image.

# %%
# .. raw:: html
#
#    <iframe width="560" height="315" 
#            src="https://www.youtube.com/embed/MHEUQpVeSoQ" 
#            title="YouTube video player" 
#            frameborder="0" 
#            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#            allowfullscreen>
#    </iframe>


# Display the result in 3d
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)

# %%
# The surfaces are also computed as triangle meshes (with dual contouring). They are
# stored in ``solutions.dc_meshes``. Mesh vertices are in the internal, transformed
# coordinates of the model; ``input_transform.apply_inverse`` brings them back to the
# coordinates of the input data.

# %%

# How to access DC meshes
geo_model.solutions.dc_meshes[0].dc_data

# transform mesh vertices to original coordinate system

back_transformed_vertices = geo_model.input_transform.apply_inverse(
    geo_model.solutions.dc_meshes[0].vertices
)

# %%
# Video tutorial 7: Topography
# """""""""""""""""""""""""""""""


# %%
# A topography is a surface on which the model is cut. This call generates a random
# fractal one for demonstration; ``d_z`` gives the elevation range and
# ``topography_resolution`` the number of points. Topography from your own data is set with
# ``gp.set_topography_from_arrays`` (see :ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_3_onlap.py`).

# %%
# .. raw:: html
#
#    <iframe width="560" height="315" 
#            src="https://www.youtube.com/embed/FtAbUhwhiXE" 
#            title="YouTube video player" 
#            frameborder="0" 
#            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
#            allowfullscreen>
#    </iframe>


# Setting a randomly generated topography
import numpy as np

gp.set_topography_from_random(
    grid=geo_model.grid,
    fractal_dimension=1.2,
    d_z=np.array([700, 900]),
    topography_resolution=np.array([250, 100])
)

# %%
# The topography is another grid, so the model is computed again.

# %%

# Recompute model as a new grid was added
gp.compute_model(geo_model)

# %%
# With ``show_topography=True`` the section is cut at the topography,
# and the part above the topography is masked (drawn in black).

# %%

# Display a cross-section with topography
gpv.plot_2d(geo_model, show_topography=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The section named ``'topography'`` is the geological map: the units where the
# topography cuts through them.

# %%

# Displaying a geological map
gpv.plot_2d(
    geo_model,
    show_topography=True,
    section_names=['topography'],
    show_boundaries=False,
    show_data=False
)

# %%
# The same in 3D.

# %%

# Display the 3d model with topography
gpv.plot_3d(geo_model, show_lith=True, show_topography=True)

# sphinx_gallery_thumbnail_number = -1
