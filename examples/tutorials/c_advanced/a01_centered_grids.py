"""
Centered Grids for Geophysics
=============================

Why the gravity kernel is a geometric grid, and what it costs

Forward gravity needs the geology on a small grid around every measurement point. GemPy
builds that grid once, as a *kernel* that is reused at every point, and precomputes the
part of the gravity formula that depends only on geometry. This page builds one kernel,
shows why its voxels grow geometrically with distance, and checks the units of the result.
The next page, :ref:`sphx_glr_tutorials_c_advanced_b02_gravity.py`, uses the kernel on a
geological model.

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` introduces the grid types.
"""

# %%
# What the kernel is for
# ----------------------
# The vertical attraction of a rock volume at a point above it is the sum over small
# voxels of density times a geometric weight. For a rectangular voxel with corners
# :math:`(x_1, x_2)`, :math:`(y_1, y_2)` and :math:`(z_1, z_2)`, measured from the point,
# the weight has a closed form:
#
# .. math::
#
#     t_z = \Big|\Big|\Big| \, x \ln(y+r) + y \ln(x+r) - z \arctan\!\Big(\frac{x y}{z r}\Big)
#     \Big|^{x_2}_{x_1} \Big|^{y_2}_{y_1} \Big|^{z_2}_{z_1},
#     \qquad r = \sqrt{x^2 + y^2 + z^2}
#
# The attraction of the voxel is then :math:`F_z = G \, \rho \, t_z` with :math:`G` the
# gravitational constant and :math:`\rho` the density. In GemPy the constant and the sign
# are folded into :math:`t_z`, so the engine only multiplies :math:`t_z` by the density
# of each voxel and sums. :math:`t_z` depends on voxel geometry and nothing else. If every
# measurement point uses the same voxel layout relative to itself, :math:`t_z` is computed
# once and reused. That shared layout is the *centered grid kernel*.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gempy_engine.core.data.centered_grid import CenteredGrid
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

# %%
# Building a kernel
# -----------------
# (In a model you build this with ``gp.set_centered_grid``; the class is used directly
# here to inspect it.)
# A ``CenteredGrid`` takes the measurement points (``centers``), the number of voxels
# along each axis (``resolution``) and the ``radius`` of the kernel in each axis, in model
# units (metres here). The kernel is built relative to a point at the origin, so a single
# center is enough to inspect it. The numbers below are chosen for this page, not
# recommended defaults.

# %%
radius = 1000.0
centered_grid = CenteredGrid(
    centers=np.array([0, 0, 0]),
    resolution=[10, 10, 20],
    radius=radius,
)

centers = centered_grid.kernel_grid_centers
left_edges = centered_grid.left_voxel_edges
right_edges = centered_grid.right_voxel_edges
print(f"voxels per device: {centers.shape[0]}  "
      f"(= {centered_grid.get_number_of_voxels_per_device()}, 11 x 11 x 21)")

# %%
# The grid has 11 x 11 x 21 voxels, not 10 x 10 x 20. In x and y the resolution counts
# resolution // 2 voxels on each side plus one at the center (10 gives 5 + 1 + 5 = 11). In z it counts voxels
# below the device plus one. Nothing is placed above the device: the kernel looks
# downward only.
#
# Where the voxels sit
# --------------------
# The x coordinates of the voxel centers show the pattern. Each center is a constant
# factor farther out than the one before it.

# %%
x_positive = np.unique(centers[:, 0])
x_positive = x_positive[x_positive > 0]
ratios = x_positive[1:] / x_positive[:-1]
print(f"x centers (m):           {np.round(x_positive, 1)}",
      f"ratio between neighbors: {np.round(ratios, 2)}", sep="\n")

# %%
# This is a geometric progression: the offsets are ``radius`` times a geometric series
# from 0.01 up to 1 (``numpy.geomspace``), mirrored for negative x and y. The nearest
# voxel beside the device is 1 % of the radius away and the farthest is at the radius.
# In z the series is shifted by 0.05 and scaled by 1.2, so the depth *offset* is
# (u + 0.05) x 1.2 x radius, which is why the kernel reaches about 1.4 times the radius
# in depth. The top edge of the kernel is 0.054 times the z radius below the device (54 m
# here, as the printed z extent shows; 270 m on the gravity page). The rock in that layer
# directly under the sensor is not counted. The edges of each voxel are halfway to
# its neighbors, so the voxels tile the kernel without gaps. The outer voxels extend
# beyond the nominal radius:

# %%
corners = np.concatenate([centers - left_edges, centers + right_edges])
x_lo, x_hi = corners[:, 0].min().round(), corners[:, 0].max().round()
z_lo, z_hi = corners[:, 2].min().round(), corners[:, 2].max().round()
print(f"kernel x extent (m): {x_lo} to {x_hi}",
      f"kernel z extent (m): {z_lo} to {z_hi}", sep="\n")

# %%
# A slice through the device, in the x-z plane, shows the voxels themselves.

# %%
on_slice = np.isclose(centers[:, 1], 0)
boxes = []
for c, le, re in zip(centers[on_slice], left_edges[on_slice], right_edges[on_slice]):
    x0, x1 = c[0] - le[0], c[0] + re[0]
    # z edges are negative: top is c - left
    z_top, z_bottom = c[2] - le[2], c[2] + re[2]
    boxes.append(Rectangle((x0, z_bottom), x1 - x0, z_top - z_bottom))

# %%
# The same rectangles are drawn twice, with different axis limits, so the whole kernel
# and the voxels next to the device can both be seen.

# %%
fig, axes = plt.subplots(1, 2)
for ax, lim in zip(axes, [1500, 150]):
    ax.add_collection(PatchCollection(
        boxes, facecolor="none", edgecolor=plt.rcParams["axes.edgecolor"],
        linewidth=.6))
    ax.plot(0, 0, "^", markersize=10, label="device")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 1.1, lim * .1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
axes[0].set_title("Whole kernel")
axes[1].set_title("Ten times closer")
axes[0].legend(loc="lower right")
plt.show()

# %%
# The left panel shows the whole kernel: large voxels at the edge, small ones near the
# device. The right panel zooms in by a factor of ten. The pattern of columns repeats:
# in x (and in y) the voxel layout looks the same at every scale.
#
# Why geometric
# -------------
# The weight :math:`t_z` of a voxel falls off roughly as the voxel volume divided by the
# square of its distance. A voxel of size :math:`s` at distance :math:`d` has
# :math:`t_z \propto s^3 / d^2`, and it is seen from the device under an angle of about
# :math:`s / d`. If :math:`s` grows in proportion to :math:`d`, every voxel is seen under
# the same angle, so the geology is resolved equally well, relative to its distance, at
# every distance. That is what a geometric progression gives. It also makes each voxel's
# weight grow roughly in proportion to its distance (:math:`s^3 / d^2 \propto d` when
# :math:`s \propto d`), so no ring of voxels is negligible. A uniform grid has one voxel
# size everywhere. With the same 2541 voxels spread over the same box, its voxels near
# the device would be as large as those at the edge (the dashed line below).

# %%
width_x = left_edges[:, 0] + right_edges[:, 0]
distance = np.linalg.norm(centers, axis=1)
uniform_width = (corners[:, 0].max() - corners[:, 0].min()) / 11

fig, ax = plt.subplots()
ax.loglog(np.abs(centers[:, 0][centers[:, 0] != 0]), width_x[centers[:, 0] != 0], "o",
          alpha=.5, label="geometric kernel")
ax.axhline(uniform_width, linestyle="--", label="uniform grid, 11 voxels across")
ax.set_xlabel("distance from device along x (m)")
ax.set_ylabel("voxel width in x (m)")
ax.legend()
plt.show()

# %%
# On log axes the voxel width follows a straight line of slope one, which is width
# proportional to distance. The outermost voxel falls below the line because the
# kernel ends there. The uniform grid is a horizontal line.
#
# Computing :math:`t_z`
# ---------------------
# ``gp.calculate_gravity_gradient`` evaluates the closed form above for every voxel. The
# result has one value per kernel voxel, in the same order as ``kernel_grid_centers``.

# %%
tz = gp.calculate_gravity_gradient(centered_grid)
print(tz.shape, f"largest |tz|: {np.abs(tz).max():.3g}", f"sum: {tz.sum():.3f}")

# %%
# All values are negative. The z axis points up and the rock is below the device, so
# the downward pull has a negative sign in this convention. The next page flips the
# sign before plotting.
#
# Units
# -----
# ``calculate_gravity_gradient`` is written for density in g/cm\ :sup:`3` and lengths
# in metres, and returns :math:`G t_z` in **mGal per (g/cm**\ :sup:`3`\ **)**. The sum of
# ``tz`` is the attraction of a kernel filled with rock of density 1 g/cm\ :sup:`3`.
# Its parameter ``ugal=True`` suggests microgal, but the constant it selects
# (:math:`6.674 \times 10^{-3}`) gives milligal for these input units. We can check
# that against a direct numerical integration of :math:`G \rho \, z / r^3` over the same
# box, in SI units.

# %%
lo = corners.min(axis=0)
hi = corners.max(axis=0)
n = 200
axes_mid = [lo[i] + (np.arange(n) + .5) * (hi[i] - lo[i]) / n for i in range(3)]
cell_volume = np.prod((hi - lo) / n)
X, Y, Z = np.meshgrid(*axes_mid, indexing="ij")
r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
G_si = 6.674e-11  # m^3 kg^-1 s^-2
density_si = 1000.0  # 1 g/cm^3 in kg/m^3
gz_si = G_si * density_si * np.sum(-Z / r ** 3) * cell_volume  # m/s^2
print(f"numerical integration: {gz_si * 1e5:.3f} mGal   (1 mGal = 1e-5 m/s^2)",
      f"-tz.sum():             {-tz.sum():.3f}", sep="\n")

# %%
# The two agree to the printed precision. A uniform half-space slab gives a second sanity
# check: the Bouguer slab formula :math:`2 \pi G \rho h` is about 0.042 mGal per metre
# of thickness for 1 g/cm\ :sup:`3`, and the kernel, about 1.3 km thick, returns a
# value of the same order (the kernel is a finite box, so it is smaller than the
# infinite slab would be).
#
# Which voxels carry the signal
# -----------------------------
# For a uniform density, the share of the total that comes from voxels within a given
# distance of the device shows how far the kernel has to reach.

# %%
order = np.argsort(distance)
cumulative = np.cumsum(np.abs(tz[order])) / np.abs(tz).sum()

fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.loglog(distance, np.abs(tz), ".", alpha=.5)
ax1.set_xlabel("distance of voxel center from device (m)")
ax1.set_ylabel(r"$|t_z|$ (mGal per g/cm$^3$)")
ax2.plot(distance[order] / radius, cumulative)
ax2.set_xlabel("distance / radius")
ax2.set_ylabel("share of total |tz|")
plt.show()

# %%
# Read off the cumulative curve, these are the distances that hold half and 90 % of
# the total:

# %%
within = {}
for share in (.5, .9):
    d_share = distance[order][np.searchsorted(cumulative, share)]
    within[f"{share:.0%} of the signal"] = round(d_share / radius, 2)
pd.Series(within, name="within (x radius)")

# %%
# Single voxels weigh more the farther away they are (left panel), because they are
# larger. The sum is therefore spread out to the edge of the kernel: about half of it
# comes from beyond 0.87 times the radius, and the cumulative curve keeps rising to the
# outermost voxels. This has a practical consequence: whatever lies outside the kernel is not counted at all, and
# the density you assign to the outer voxels matters as much as the density below the
# device. The kernel's ``radius`` is therefore a modelling choice, not only a speed
# setting. The next page applies the kernel to a geological model and discusses the
# limits of the approach.
#
# Using the kernel with a model
# -----------------------------
# In a model, ``gp.set_centered_grid`` places the same kernel at every measurement
# point, and the model is evaluated at all those voxels to get a rock unit for each.
# The ``tz`` values are then stored in a ``GeophysicsInput`` together with the density of
# each unit. See :ref:`sphx_glr_tutorials_c_advanced_b02_gravity.py`.

# sphinx_gallery_thumbnail_number = 1
