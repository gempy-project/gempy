"""
Forward Gravity Modeling
========================

Computing the gravity response of a geological model at a map of devices

GemPy computes the vertical gravity attraction of a model at any set of measurement
points. This page does it for the Sandstone Greenstone Belt model: it places a grid of
devices, assigns a density to each unit, computes the response and reads the resulting
map. It states the units of every number and ends with the limits of the method:
kernel resolution, kernel radius and the edges of the model.

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_c_advanced_a01_centered_grids.py` explains the centered grid
   and the precomputed kernel ``tz`` used here.
"""

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import os

import gempy as gp
import gempy_viewer as gpv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
# What GemPy computes
# -------------------
# For each device, GemPy returns the vertical component of the gravitational attraction of
# all rock in a block of space below the device, in **mGal** (1 mGal is
# :math:`10^{-5}` m/s\ :sup:`2`). The inputs it expects are:
#
# - lengths (model coordinates) in metres;
# - densities in g/cm\ :sup:`3`;
# - ``tz``, the geometric kernel from ``gp.calculate_gravity_gradient``, which holds the
#   gravitational constant and the sign.
#
# The result is the attraction of the *total* density of the rock in the block, not an
# anomaly: no background density is subtracted. Values are also negative, because the
# z axis points up and the pull is downward. Both points are worked out below.
#
# The model
# ---------
# The model is the Sandstone Greenstone Belt model from the earlier tutorials: four
# units on a basement, built from surface points and orientations in two CSV files.

# %%
data_path = os.path.abspath('../../data/input_data/tut_SandStone')

geo_model = gp.create_geomodel(
    project_name='Greenstone',
    extent=[696000, 747000, 6863000, 6930000, -20000, 200],
    refinement=4,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=data_path + "/SandStone_Foliations.csv",
        path_to_surface_points=data_path + "/SandStone_Points.csv",
        hash_surface_points=None,
        hash_orientations=None
    )
)

# %%
# Units are grouped into structural groups (older pages and API names call them
# "series" or "stacks", as in ``map_stack_to_surfaces``). The first group is the youngest.

# %%
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "EarlyGranite_Series": 'EarlyGranite',
        "BIF_Series": ('SimpleMafic2', 'SimpleBIF'),
        "SimpleMafic_Series": 'SimpleMafic1'
    }
)

# %%
gpv.plot_2d(geo_model)

# %%
# Placing the devices
# -------------------
# Devices are points in model coordinates. Here they form a regular map of 12 x 12
# stations, 3.8 km apart in x and 5.6 km in y, at z = 300 m. The model top is at
# z = 200 m, so each device sits 100 m above the model, like a low airborne survey. The
# kernel does not start at the device, though: it leaves a gap below it (see "Gap below
# the device" under the limits), so the near-surface rock is not counted. The model has
# no topography.

# %%
grav_res = 12
X = np.linspace(705000, 747000, grav_res)
Y = np.linspace(6863000, 6925000, grav_res)
Z = 300
xyz = np.meshgrid(X, Y, Z)
devices = np.vstack(list(map(np.ravel, xyz))).T
print(devices.shape, " (x, y, z) per device")

# %%
gpv.plot_2d(geo_model, direction='z', show=False)
plt.scatter(devices[:, 0], devices[:, 1], s=4)
plt.show()

# %%
# Attaching a kernel to every device
# ----------------------------------
# ``gp.set_centered_grid`` places the same kernel around every device. ``resolution`` is
# the number of voxels along each axis and ``radius`` the reach of the kernel in metres.
# Voxels are small near the device and grow geometrically with distance; the
# :ref:`centered-grid page <sphx_glr_tutorials_c_advanced_a01_centered_grids.py>` explains
# why. The kernel only extends *downward* from the device.

# %%
radius = np.array([5000, 5000, 5000])
gp.set_centered_grid(
    grid=geo_model.grid,
    centers=devices,
    resolution=np.array([10, 10, 15]),
    radius=radius
)
centered_grid = geo_model.grid.centered_grid
n_vox = centered_grid.get_number_of_voxels_per_device()
print(f"{n_vox} voxels per device, {n_vox * len(devices)} in total")

# %%
# The kernel weight ``tz`` is computed once for the kernel and used for every device.
# It has the size of the kernel.

# %%
tz = gp.calculate_gravity_gradient(centered_grid)
print(tz.shape)

# %%
# Densities per unit
# ------------------
# ``GeophysicsInput`` holds ``tz`` and one density per unit, in g/cm\ :sup:`3`. The
# engine labels each voxel with the unit it falls in and looks up that unit's density
# by position: unit *i* in the model's element order (the order of
# ``structural_frame.elements_names``, which follows the group order, youngest first,
# with the basement last) uses ``densities[i - 1]``. There must be one value per unit,
# basement included. The array is not matched by name, so a table keeps the order
# visible:

# %%
density_table = pd.DataFrame({
    "unit": geo_model.structural_frame.elements_names,
    "density (g/cm3)": [2.61, 2.92, 3.10, 2.92, 2.61],
})
density_table.index = density_table.index + 1
density_table.index.name = "id"
density_table

# %%
geo_model.geophysics_input = gp.data.GeophysicsInput(
    tz=tz,
    densities=density_table["density (g/cm3)"].to_numpy(),
)

# %%
# The densities here are typical values for granite (2.61) and mafic and iron-rich
# rocks (2.92 to 3.10). They are inputs chosen for this page; the numbers in the CSV files
# do not contain densities.
#
# Computing the response
# ----------------------
# Gravity is computed inside ``compute_model``, in the same call as the geology. The mesh
# extraction is switched off because it is not needed here.

# %%
geo_model.interpolation_options.mesh_extraction = False
sol = gp.compute_model(
    gempy_model=geo_model,
    engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.numpy,
        dtype='float64'
    )
)
grav = sol.gravity
print(grav.shape, f"min {grav.min():.1f}, max {grav.max():.1f} mGal")

# %%
# ``sol.gravity`` has one value per device, in the order of ``devices``, in mGal. The
# values are negative; the attraction itself is ``-sol.gravity``. They are of the order
# of hundreds of mGal because the sum includes all rock in the kernel, about 13.4 km wide
# and reaching about 7.1 km below the device (from 270 m to 7141 m below it), at densities near 3 g/cm\ :sup:`3`. For scale, an infinite
# Bouguer slab of 6.87 km at 2.7 g/cm\ :sup:`3` gives 0.042 x 2.7 x 6870, or about 780 mGal;
# the finite kernel gives about 60 % of that. Measured surveys remove such a regional trend
# and report anomalies, which is why the *differences* on the map are the interesting
# part: they span about 60 mGal here.
#
# The gravity map
# ---------------
# Each device gives one value. To draw the values as an image we reshape them to the
# device layout (``Y`` rows by ``X`` columns, since ``meshgrid`` varies x fastest) and let
# each pixel cover the half-spacing around its device.

# %%
dx = X[1] - X[0]
dy = Y[1] - Y[0]
gravity_extent = (X.min() - dx / 2, X.max() + dx / 2, Y.min() - dy / 2,
                  Y.max() + dy / 2)
attraction = -grav.reshape(grav_res, grav_res)

# %%
gpv.plot_2d(geo_model, direction=['z'], show_results=False, show_data=True, show=False)
plt.scatter(devices[:, 0], devices[:, 1], s=4)
plt.imshow(attraction, extent=gravity_extent, origin='lower', cmap='viridis_r')
plt.colorbar(label='vertical attraction (mGal)')
plt.show()

# %%
# What the map means
# ------------------
# Each pixel is the downward attraction of the rock inside one device's kernel (from 270 m below the
# device down to about 7.1 km, not the rock above that), as GemPy models it. It is high where dense units (the iron formation at 3.10 and the mafic
# units at 2.92 g/cm\ :sup:`3`) lie close below the devices and low where the light
# granite and basement (2.61) are. The map follows the geology under the stations, but
# not pixel for pixel: each device integrates rock out to several kilometres, so the
# map is a smoothed version of the geology and shows no sharp contacts. To compare it with
# the geology, look at the surface geology on the same extent:

# %%
gpv.plot_2d(
    geo_model,
    cell_number=[-1],
    direction=['z'],
    show=False,
    kwargs_regular_grid={'alpha': .5}
)
plt.scatter(devices[:, 0], devices[:, 1], s=4)
plt.imshow(attraction, extent=gravity_extent, origin='lower', cmap='viridis_r',
           alpha=.7)
plt.colorbar(label='vertical attraction (mGal)')
plt.show()

# %%
gpv.plot_2d(geo_model, cell_number=['mid'], direction='x')

# %%
# Limits of the method
# --------------------
# **Voxel resolution.** Each voxel gets the density of the unit at its *center*. A body
# that is small compared with the voxels at its distance can fall between centers and be
# missed completely, and a contact is only resolved to the size of the voxels it crosses.
# Voxels are fine near a device and coarse far from it, so this error is largest for
# small bodies far from a device. Raising ``resolution`` makes the kernel finer but
# increases the number of voxels per device, and each device needs the model evaluated
# at all of them.
#
# **Gap below the device.** The kernel does not start at the device. In
# ``CenteredGrid.create_irregular_grid_kernel`` the z offsets are shifted by 0.05 and
# scaled by 1.2, so the top edge of the kernel lies 0.054 times the z radius below the
# device. With a radius of 5000 m that is 270 m: for devices at z = 300 m the kernel
# starts at z = 30 m, and the top 170 m of the model (z = 200 m down to 30 m) is in no
# device's kernel. A near-surface body in that layer has no effect on the result.
# ``gp.set_centered_grid`` does not expose this shift.
#
# **Kernel radius.** Rock outside the kernel is not counted. The kernel reaches about
# 1.3 times ``radius`` sideways and about 1.4 times ``radius`` below the device. The page on the
# centered grid shows that a large part of the total comes from the outer voxels. We can
# see how much of each device's value comes from voxels laterally farther than half the
# radius by splitting the sum we already have. The ids and the density mapping are those
# the engine used:

# %%
ids = sol.octrees_output[0].outputs[-1].ids_geophysics_grid.astype(int)
rho = density_table["density (g/cm3)"].to_numpy()[ids - 1].reshape(len(devices), n_vox)
weights = tz.reshape(1, -1) * rho
kernel_xy = np.linalg.norm(centered_grid.kernel_grid_centers[:, :2], axis=1)
outer = kernel_xy > radius[0] / 2

outer_share = weights[:, outer].sum(axis=1) / weights.sum(axis=1)
print(f"check, matches sol.gravity: {np.allclose(weights.sum(axis=1), grav)}",
      f"share from voxels more than {radius[0] / 2:.0f} m away laterally: "
      f"{outer_share.min():.0%} to {outer_share.max():.0%}", sep="\n")

# %%
# For this model the outer voxels carry about a third of each value. This means the
# absolute value depends on the kernel radius, and a response computed with a smaller
# radius would have a different level. What carries information about the geology is
# the spatial change. The next figure shows the map of the part of each value that comes
# from nearby voxels only, which is the part sensitive to the geology close to the device.

# %%
near = weights[:, ~outer].sum(axis=1).reshape(grav_res, grav_res)
plt.figure()
plt.imshow(-near, extent=gravity_extent, origin='lower', cmap='viridis_r')
plt.colorbar(label='attraction from voxels within half the radius (mGal)')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

# %%
# **Edges of the model.** The kernel of a device near the edge of the model reaches
# beyond the extent. GemPy does not clip the kernel: it evaluates the interpolated
# scalar fields at those voxels, so the unit assigned there is an extrapolation of the
# data, not information. The same holds above the surface points and below the data. The
# figure below counts, per device, the share of its kernel voxels that lie outside the
# model extent in x or y.

# %%
extent = np.array(geo_model.grid.extent).reshape(3, 2)
all_voxels = centered_grid.values.reshape(len(devices), n_vox, 3)
outside = ((all_voxels[..., 0] < extent[0, 0]) | (all_voxels[..., 0] > extent[0, 1]) |
           (all_voxels[..., 1] < extent[1, 0]) | (all_voxels[..., 1] > extent[1, 1]))
outside_share = outside.mean(axis=1).reshape(grav_res, grav_res)
print(f"voxels outside the extent, per device: "
      f"{outside_share.min():.0%} to {outside_share.max():.0%}")

plt.figure()
plt.imshow(outside_share, extent=gravity_extent, origin='lower')
plt.colorbar(label='share of kernel voxels outside the model extent')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

# %%
# Devices along the south and east sides of the map have up to 70 % of the kernel
# outside the model, and their values rest partly on
# extrapolated geology. Place devices at least about
# 1.3 times ``radius`` inside the extent if the whole kernel should sit on constrained
# geology, or accept the edge devices as less reliable.
#
# Other limits to keep in mind: the model has no topography, so devices are at a fixed
# height above a flat top; the gravity is the vertical component only; and each unit has
# one constant density, with no gradients within a unit.
#
# To use gravity for choosing between two interpretations, see
# :ref:`sphx_glr_how_to_questions_d04_gravity_profile.py`.

# sphinx_gallery_thumbnail_number = 3
