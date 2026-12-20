"""
Mourèze, France
==================

A karst/dolomite terrain model from the Cirque de Mourèze, Hérault, southern France

This model is part of a geomodeling benchmarking effort; a full publication describing
the benchmark suite is still pending. It is built from a dense point cloud, split into
surface points and orientations by their gradient values.
"""

import os

# Importing gempy
import gempy as gp
import gempy_viewer as gpv

# Aux imports
import numpy as np
import pandas as pd

# %%
# Loading surface points from repository:
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 
# With pandas we can do it directly from the web and with the right args
# we can directly tidy the data in gempy style:
# 

# %% 

data_path = os.path.abspath('../../data/input_data/Moureze')
Moureze_points = pd.read_csv(
    filepath_or_buffer=data_path + '/Moureze_Points.csv',
    sep=';',
    names=['X', 'Y', 'Z', 'G_x', 'G_y', 'G_z', '_'],
    header=0,
)

# %%
# The two section files are read the same way and the empty rows dropped:

# %%
Sections_EW = pd.read_csv(
    filepath_or_buffer=data_path + '/Sections_EW.csv',
    sep=';',
    names=['X', 'Y', 'Z', 'ID', '_'], header=1
).dropna()

Sections_NS = pd.read_csv(
    filepath_or_buffer=data_path + '/Sections_NS.csv',
    sep=';',
    names=['X', 'Y', 'Z', 'ID', '_'], header=1
).dropna()

# %%
# Extracting the orientations:
#

# %% 
mask_surfpoints = Moureze_points['G_x'] < -9999
surface_points = Moureze_points[mask_surfpoints][::10]
orientations = Moureze_points[~mask_surfpoints][::10]

# %%
# Giving an arbitrary value name to the surface
# 

# %% 
surface_points['surface'] = '0'
orientations['surface'] = '0'

# %% 
surface_points.tail()

# %% 
orientations.tail()

# %%
# Data initialization:
# ~~~~~~~~~~~~~~~~~~~~
# 
# Suggested size of the axis-aligned modeling box:
# 
# Origin: -5 -5 -200
# 
# Maximum: 305 405 -50
# 
# Suggested resolution: 2m (grid size 156 x 206 x 76)
# 


# %%
# Only using one orientation, otherwise it gets messy
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#

# %% 
# Number voxels
np.array([156, 206, 76]).prod()

# %% 
resolution_requ = [156, 206, 76]
resolution = [77, 103, 38]
resolution_low = [45, 51, 38]

# %%
# The surface points go into a gempy table:

# %%
surface_points_table = gp.data.SurfacePointsTable.from_arrays(
    x=surface_points['X'].values,
    y=surface_points['Y'].values,
    z=surface_points['Z'].values,
    names=surface_points['surface'].values.astype(str)
)

# %%
# The orientations go into a second table that reuses the name-to-id map of the
# surface points:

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
    project_name='Moureze',
    extent=[-5, 305, -5, 405, -200, -50],
    # resolution=resolution_low,
    refinement=5,
    structural_frame=structural_frame
)

# %%
# Now we can see how the data looks so far:
# 

# %% 
gpv.plot_2d(geo_model, direction='y')


# %%
# The default range is long compared with the distances between the data.
# Here we choose a shorter range, 20% of the default, so that the field
# follows the closely spaced data more locally. This is a modelling choice
# and it changes the model; it is not a fix for numerical precision. In
# float64 a short range is safe. This example computes in float32 (below),
# where a range much shorter than the distances between the data can fail
# with the default cubic kernel; if the result looks broken, use the
# ``cubic_cut`` kernel, which stays safe down to about half the largest
# distance between the data (see :doc:`/numerical_robustness`).
#

# %% 
geo_model.interpolation_options.kernel_options.range *= 0.2
geo_model.interpolation_options.evaluation_options.verbose = True
geo_model.interpolation_options.evaluation_options.octree_error_threshold = 1.5
geo_model.interpolation_options.evaluation_options.number_octree_levels_surface = 5

# %%
gp.compute_model(
    gempy_model=geo_model,
    engine_config=gp.data.GemPyEngineConfig(
        use_gpu=False,
        dtype='float32',
        backend=gp.data.AvailableBackends.PYTORCH
    )
)


# %%
# Time
# ~~~~
# 
# 300k voxels 3.5k points
# ^^^^^^^^^^^^^^^^^^^^^^^
# 
# -  Nvidia 2080: 500 ms ± 1.3 ms per loop (mean ± std. dev. of 7 runs, 1
#    loop each), Memory 1 Gb
# -  CPU 14.2 s ± 82.4 ms per loop (mean ± std. dev. of 7 runs, 1 loop
#    each), Memory: 1.3 Gb
# 
# 2.4 M voxels, 3.5k points
# ^^^^^^^^^^^^^^^^^^^^^^^^^
# 
# -  CPU 2min 33s ± 216 ms per loop (mean ± std. dev. of 7 runs, 1 loop
#    each) Memory: 1.3 GB
# -  Nvidia 2080: 1.92 s ± 6.74 ms per loop (mean ± std. dev. of 7 runs, 1
#    loop each) 1 Gb
# 
# 2.4 M voxels, 3.5k points 3.5 k orientations
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# 
# -  Nvidia 2080: 2.53 s ± 1.31 ms per loop (mean ± std. dev. of 7 runs, 1
#    loop each)
# 

# %% 

gpv.plot_2d(geo_model, cell_number='mid', series_n=0, show_scalar=True)
# %% 
gpv.plot_2d(geo_model, cell_number='mid', show_data=True, direction='y')

# %%

# sphinx_gallery_thumbnail_number = 4
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)
