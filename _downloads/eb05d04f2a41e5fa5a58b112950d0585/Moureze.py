"""
Mourèze, France
==================

A karst/dolomite terrain model from the Cirque de Mourèze, Hérault, southern France

This model is part of a geomodeling benchmarking effort; a full publication describing
the benchmark suite is still pending. It is built from a dense point cloud, split into
surface points and orientations by their gradient values.

The Cirque de Mourèze is a natural amphitheatre of eroded dolomite rock in the Hérault.
The data ship with ``gempy_data``; apart from the benchmark note above we do not have a
citation for them. The model has one structural group (see
:doc:`/guides/glossary`; older pages and API names call groups series or stacks) and a
single surface, so it has two units, one on each side of the surface. It is a useful
case for seeing how GemPy interpolates one dense, irregular scalar field with no
stratigraphic logic around it.
"""

import os

# Importing gempy
import gempy as gp
import gempy_viewer as gpv

# Aux imports
import numpy as np
import pandas as pd

# %%
# Loading surface points from the data folder:
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 
# The file ``Moureze_Points.csv`` is a point cloud. Each row has a position (X, Y, Z)
# and a gradient (G_x, G_y, G_z). With pandas we read it with the right arguments, so
# that the columns have the names GemPy expects:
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
# Rows where the gradient is the placeholder value (below -9999) have no dip
# measurement; they are surface points. The others are orientations. We keep every
# tenth row of each, to reduce the number of data so that the page runs quickly.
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
# Resolution
# ~~~~~~~~~~
#
# The benchmark suggests the resolution above. The resolutions defined below are lower
# and are not used: the model is computed on an octree with refinement 4. The page also
# keeps only every tenth orientation, as set above.
#
# With refinement 4 the finest cells measure about 10 x 9 x 9 m (310 / 32, 410 / 48 and
# 150 / 16 cells). The benchmark suggests cells of about 2 m, and an earlier version of
# this page used refinement 5 (about 5 m); the coarser level keeps the run short.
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
    refinement=4,
    structural_frame=structural_frame
)

# %%
# Now we can see how the data looks so far. The section in the y direction shows the
# surface points and the orientations (the arrows) projected on it. The points spread
# over a wide range of depth, roughly from -180 m to -80 m, and are denser around
# -160 to -140 m. Most of the orientations point upwards.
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
# What the figures show
# ~~~~~~~~~~~~~~~~~~~~~
#
# The first section shows the scalar field of the only group in the middle of the model.
# The surface is the contour line of the field at the value of the data. Away from the
# data the field is an extrapolation and its values should not be read as a geological
# result. The second section shows the two units: the one labelled ``0`` is named after
# the surface and the other is the ``basement``. The block edges are stepped because the
# model is computed on an octree with refinement 4, and the cells are coarser away from
# the surface. The last figure is the 3D view of the units and the surface.

# %% 

gpv.plot_2d(geo_model, cell_number='mid', series_n=0, show_scalar=True)
# %% 
gpv.plot_2d(geo_model, cell_number='mid', show_data=True, direction='y')

# %%

# sphinx_gallery_thumbnail_number = 4
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)
