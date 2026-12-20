"""
Hecho, Spanish Pyrenees
==========================

The Hecho Group turbidites, Spanish Pyrenees

This model is part of a geomodeling benchmarking effort; a full publication describing
the benchmark suite is still pending. It is defined on a local, outcrop-scale grid a few
meters across, with nine stratigraphic horizons offset by three faults.
"""

import os

import numpy as np
# %% 

# Aux imports
import pandas as pn

# Importing gempy
import gempy as gp
import gempy_viewer as gpv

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
# Loading surface points from repository:
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 
# With pandas we can do it directly from the web and with the right args
# we can directly tidy the data in gempy style:
# 

# %% 

data_path = os.path.abspath('../../data/input_data/Hecho')
dfs = []

# First stratigraphic data
for letter in range(1, 10):
    dfs.append(pn.read_csv(
        filepath_or_buffer=data_path + '/H' + str(letter) + '.csv',
        sep=';',
        names=['X', 'Y', 'Z', 'surface', '_'],
        header=0
    ))

# %%
# Also faults: each of the three comes from its own file, with one surface name per
# fault.

# %%
for f in range(1, 4):
    fault_df = pn.read_csv(
        filepath_or_buffer=data_path + '/F' + str(f) + 'Line.csv',
        sep=';',
        names=['X', 'Y', 'Z'],
        header=0
    )
    fault_df['surface'] = 'f' + str(f)
    dfs.append(fault_df)

# %%
# We put all the surface points together, since that's how gempy likes it:

# %%
surface_points = pn.concat(dfs, sort=True)
surface_points.reset_index(inplace=True, drop=False)
surface_points.tail()

# %%
# Now we do the same with the orientations:
# 

# %% 
orientations = pn.read_csv(
    filepath_or_buffer=data_path + '/Dips.csv',
    sep=';',
    names=['X', 'Y', 'Z', 'G_x', 'G_z', '_'],
    header=0
)
# Orientation needs to belong to a surface. This is mainly to categorize to which
# series belong and to use the same color
orientations['surface'] = 0

# We fill the missing direction with a dummy value:
orientations['G_y'] = 0

# Replace -99999.00000 with NaN
orientations.replace(-99999.00000, np.nan, inplace=True)

# Drop irrelevant columns
orientations.drop(columns=['_'], inplace=True)

# Remove rows containing NaN
orientations.dropna(inplace=True)

# %%
# Data initialization:
# ~~~~~~~~~~~~~~~~~~~~
# 
# Suggested size of the axis-aligned modeling box: Origin: 0 -0.5 0
# Maximum: 16 0.5 4.5
# 
# Suggested resolution: 0.05m (grid size 321 x 21 x 91)
# 
# %%
# The points and orientations go into GemPy tables, which share one name-to-id map:

# %%
surface_points_table = gp.data.SurfacePointsTable.from_arrays(
    x=surface_points['X'].values,
    y=surface_points['Y'].values,
    z=surface_points['Z'].values,
    names=surface_points['surface'].values.astype(str)
)

# %%
# The orientations table reuses the map of the surface points table:

# %%
orientations_table = gp.data.OrientationsTable.from_arrays(
    x=orientations['X'].values,
    y=orientations['Y'].values,
    z=orientations['Z'].values,
    G_x=orientations['G_x'].values,
    G_y=orientations['G_y'].values,
    G_z=orientations['G_z'].values,
    names=orientations['surface'].values.astype(str),
    # ! Make sure that ids and names are shared
    name_id_map=surface_points_table.name_id_map
)

# %%
# The tables build the structural frame, and the frame builds the model:

# %%
structural_frame = gp.data.StructuralFrame.from_data_tables(
    surface_points=surface_points_table,
    orientations=orientations_table
)

geo_model = gp.create_geomodel(
    project_name='Hecho',
    extent=[0, 16, -0.5, 0.5, 0, 4.5],
    resolution=[321, 21, 91],
    structural_frame=structural_frame
)

# %%
# A section grid along the model gives a vertical slice to plot later:

# %%
gp.set_section_grid(
    grid=geo_model.grid,
    section_dict={
            'section': ((0., 0.), (16., 0.), (321, 91))
    },
)

# %%
# We need an orientation per series/fault. Faults do not have an orientation,
# so the easiest approach is to create one from the surface points available:
#

# %% 
f_names = ['f1', 'f2', 'f3']
for fn in f_names:
    element = geo_model.structural_frame.get_element_by_name(fn)
    new_orientations = gp.create_orientations_from_surface_points_coords(
        xyz_coords=element.surface_points.xyz
    )
    gp.add_orientations(
        geo_model=geo_model,
        x=new_orientations.data['X'],
        y=new_orientations.data['Y'],
        z=new_orientations.data['Z'],
        pole_vector=new_orientations.grads,
        elements_names=fn,
        name_id_map=element.surface_points.name_id_map 
    )

# %%
# Now we can see how the data looks so far:
# 

# %% 
gpv.plot_2d(geo_model)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# By default all surfaces belong to one unique series.
# 

# %% 
geo_model.structural_frame

# %%
# We need to specify which surface belongs to each series:
#

# %%
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={'Fault1': 'f1', 'Fault2': 'f2', 'Fault3': 'f3'}
)

# %%
# However, if we want the faults to offset the "Default series", they will
# need to be more recent (higher on the pile). We can modify the order by:
#

# %%
# Lastly, so far we have not specified which series/faults are actual faults:
#

# %% 
gp.set_is_fault(geo_model, ['Fault1', 'Fault2', 'Fault3'])

# %%
# The default range is long compared with the distances between the data.
# Here we choose a shorter range, 20% of the default, so that the field
# follows the closely spaced data more locally. This is a modelling choice
# and it changes the model; it is not a fix for numerical precision. This
# example computes in float64, where a short range is safe. In float32 a
# range much shorter than the distances between the data can fail with the
# default cubic kernel; there, prefer the ``cubic_cut`` kernel, which stays
# safe down to about half the largest distance between the data (see
# :doc:`/numerical_robustness`).
#

# %%
geo_model.interpolation_options.kernel_options.range *= 0.2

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
geo_model.interpolation_options.kernel_options.compute_condition_number = True


# %% 
gp.compute_model(
    gempy_model=geo_model,
    engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.PYTORCH,
        dtype='float64'
    ),
    validate_serialization=True
)

# %% 
gpv.plot_2d(geo_model, cell_number=[10], series_n=3, show_scalar=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %% 
gpv.plot_2d(geo_model, cell_number=[10], show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
gpv.plot_2d(geo_model, section_names=['section'], show_data=True)
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%

# sphinx_gallery_start_ignore
# the whole 613,000-cell grid: too heavy for the interactive view
PYVISTA_GALLERY_FORCE_STATIC = True
# sphinx_gallery_end_ignore
gpv.plot_3d(geo_model, kwargs_plot_structured_grid={'opacity': .2})

# sphinx_gallery_thumbnail_number = 5
