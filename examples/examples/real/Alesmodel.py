"""
Alès Basin, France
=====================

Cross-sections, topography, and geological maps of the Tertiary Alès basin

This model covers the Alès basin (Gard, southern France), a Tertiary onshore basin with
Triassic, Liassic, and Carboniferous series offset by three faults.
"""

# %%
# .. admonition:: Explanation
#
#       This model is generally quite unstable and requires float64 precision to
#       determine a solution. The lack of data in one corner for the TRIAS and LIAS
#       series causes the model to bend unrealistically, eroding the CARBO layer, which
#       disappears in that section.
#

import gempy as gp
import gempy_viewer as gpv
import os

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside():
    """Move the data legend of each open section to the right of its axes."""
    for num in plt.get_fignums():
        for ax in plt.figure(num).axes:
            legend = ax.get_legend()
            if legend is None:
                continue
            labels = [text.get_text() for text in legend.get_texts()]
            ax.legend(
                legend.legend_handles,
                labels,
                loc='upper left',
                bbox_to_anchor=(1.01, 1.0),
                ncols=2 if len(labels) > 8 else 1,
                frameon=False
            )
# sphinx_gallery_end_ignore

# %%
# Setting up paths
cwd = os.getcwd()
data_path = (
    os.path.join(cwd, 'examples') if 'examples' not in cwd
    else os.path.join(cwd, '../..')
)

path_interf = os.path.join(data_path, "data/input_data/AlesModel/2018_interf.csv")
path_orient = os.path.join(
    data_path, "data/input_data/AlesModel/2018_orient_clust_n_init5_0.csv"
)
path_dem = os.path.join(data_path, "data/input_data/AlesModel/_cropped_DEM_coarse.tif")

# %%
# Creating the geological model
geo_model = gp.create_geomodel(
    project_name='Ales',
    extent=[729550.0, 751500.0, 1913500.0, 1923650.0, -1800.0, 800.0],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_orient,
        path_to_surface_points=path_interf,
    )
)

# %%
# Setting up the section grid
gp.set_section_grid(
    grid=geo_model.grid,
    section_dict={
            'section1': ([732000, 1916000], [745000, 1916000], [200, 150])
    }
)

# %%
# Sorting lithologies
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
            'fault_left': 'fault_left',
            'fault_right': 'fault_right',
            'fault_lr': 'fault_lr',
            'Trias_Series': ('TRIAS', 'LIAS'),
            'Carbon_Series': 'CARBO',
            'Basement_Series': 'basement'
    },
    remove_unused_series=True
)

# %%
# Changing colors
geo_model.structural_frame.get_element_by_name("LIAS").color = "#015482"
geo_model.structural_frame.get_element_by_name("TRIAS").color = "#9f0052"
geo_model.structural_frame.get_element_by_name("CARBO").color = "#ffbe00"

# %%
# Plotting the 2D model
gpv.plot_2d(geo_model, direction='y')
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Plotting section traces
gpv.plot_section_traces(geo_model)

# %%
# Setting faults
gp.set_is_fault(
    geo_model,
    [
            geo_model.structural_frame.get_group_by_name('fault_left'),
            geo_model.structural_frame.get_group_by_name('fault_right'),
            geo_model.structural_frame.get_group_by_name('fault_lr')
    ]
)

# %%
# Setting topography from file
gp.set_topography_from_file(
    grid=geo_model.grid,
    filepath=path_dem,
    crop_to_extent=[729550.0, 751500.0, 1913500.0, 1923650.0]
)

# Plotting 3D model with topography
gpv.plot_3d(geo_model, show_topography=True, ve=1)

# %%
# Getting the Carbon Series
carbo = geo_model.structural_frame.get_group_by_name("Carbon_Series")

# %%
# Modifying interpolation options for better model fitting
geo_model.interpolation_options.number_octree_levels_surface = 4
geo_model.interpolation_options.kernel_options.range = 0.8
gp.modify_surface_points(
    geo_model=geo_model,
    elements_names=["CARBO", "LIAS", "TRIAS"],
    nugget=0.005
)

# %%
# Displaying the structural frame
geo_model.structural_frame

# %%
# Explanation of model characteristics and adjustments
#
# This model is large, and we want high resolution. To handle that:
#
# - Reduce the chunk size during evaluation to trade speed for memory
# - Reduce the std of the error parameter in octree refinement, which evaluates fewer
#   voxels but may leave some without refinement
#
# Enable debugging options to help tune these parameters. We also compute
# the condition number of each series for information. It grows with the
# amount of data (1e6 to 1e8 is normal for 100 or more data) and only values
# above about 1e12 mean the system is close to singular. It does not show
# whether the model is accurate in float32.

# %%
# Setting verbose and condition number options for debugging
geo_model.interpolation_options.evaluation_options.verbose = True
geo_model.interpolation_options.kernel_options.compute_condition_number = True

# %%
# Observations and parameter adjustments
# The octree refinement is making the octree grid almost dense, and smaller chunks are
# needed to avoid running out of memory.
# Adjusting parameters accordingly:

geo_model.interpolation_options.evaluation_options.octree_error_threshold = 0.5
geo_model.interpolation_options.evaluation_options.evaluation_chunk_size = 50_000

# %%
# Computing the model with the adjusted settings. The octree root follows the model's
# 22 x 10 x 2.6 km extent, so the finest level holds millions of cells: PyKeOps evaluates
# the kernel without building it in memory, which is what makes this model practical.
geo_model.interpolation_options.mesh_extraction = False
gp.compute_model(
    geo_model,
    engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.PYTORCH,
        use_gpu=True,
        use_pykeops=True,
        dtype="float64"
    )
)

# %%
# Plotting the 2D model with and without topography
gpv.plot_2d(
    geo_model,
    show_topography=False,
    section_names=['topography'],
    show_lith=True,
    show_boundaries=False
)
gpv.plot_2d(
    geo_model, cell_number=[4], direction=['y'], show_topography=True, show_data=True
)
gpv.plot_2d(
    geo_model, cell_number=[-4], direction=['y'], show_topography=True, show_data=True
)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Setting thumbnail number for Sphinx-Gallery
gpv.plot_3d(
    geo_model,
    show_lith=True,
    show_topography=True,
    kwargs_plot_structured_grid={'opacity': 0.8}
)

# sphinx_gallery_thumbnail_number = 7
