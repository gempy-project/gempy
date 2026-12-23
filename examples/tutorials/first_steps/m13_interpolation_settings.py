"""
Interpolation Settings You Can See
==================================

What the few user-facing interpolation settings do to a model

GemPy turns surface points and orientations into a continuous field with an
interpolator, and the interpolator has settings. Most are best left alone. A few
change the result in ways you can see on a cross-section: the kernel range, and the
nugget of the surface points and of the orientations. This page builds one small
model and changes those settings one at a time, so you can compare the sections.
Terms such as *surface points*, *orientations* and *group* are defined in the
:doc:`/guides/glossary`.
"""

# %%
import numpy as np

import gempy as gp
import gempy_viewer as gpv

CONFIG = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
)

# %%
# Where the settings live
# -----------------------
# Every ``GeoModel`` carries its settings in ``geo_model.interpolation_options``.
# The ones on this page are in ``interpolation_options.kernel_options``, an object
# from the ``gempy_engine`` package that GemPy uses for the computation. The nugget is
# the exception: it is a column of the input data, next to the coordinates, and is set
# per surface point and per orientation (the first point of each surface is the
# reference point; with the default settings its own nugget is not used).
#
# The model below has one group with two surfaces, ``upper`` and ``lower``, which
# separate three units. Each surface is defined by seven surface points and one
# orientation. One point of
# ``upper`` (at x = 500 m) sits 70 m above where the others suggest the surface should
# be. It stands in for a measurement error, and it is what the nugget comparison reacts
# to. The function ``build``, defined below, makes the model and accepts the settings we
# want to vary.

# %%
X = np.array([100, 500, 900, 250, 750, 250, 750.0])
Y = np.array([500, 500, 500, 200, 200, 800, 800.0])


def surface_points_table():
    """Seven points per surface, with the outlier on ``upper``."""
    upper_z = 300 + 0.05 * (X - 500)
    upper_z[1] += 70  # the outlier at x = 500 m
    lower_z = 150 + 0.05 * (X - 500)

    names = np.array(["upper"] * 7 + ["lower"] * 7)
    points = gp.data.SurfacePointsTable.from_arrays(
        x=np.tile(X, 2), y=np.tile(Y, 2), z=np.concatenate([upper_z, lower_z]),
        names=names
    )
    return points, upper_z, lower_z


# %%
# Each surface gets one orientation at x = 200 m. ``tilt`` is its ``G_x``, which is
# changed in the last comparison.

# %%
def orientations_table(upper_z, lower_z, tilt):
    return gp.data.OrientationsTable.from_arrays(
        x=np.array([200.0, 200.0]), y=np.array([500.0, 500.0]),
        z=np.array([upper_z[0], lower_z[0]]),
        G_x=np.array([tilt, tilt]), G_y=np.array([0.0, 0.0]), G_z=np.array([1.0, 1.0]),
        names=np.array(["upper", "lower"]),
    )


# %%
# The three settings are applied to a finished model, and only when a value is given.
# Otherwise the default stays.

# %%
def apply_settings(model, range_, sp_nugget, ori_nugget):
    if range_ is not None:
        model.interpolation_options.kernel_options.range = float(range_)
    if sp_nugget is not None:
        gp.modify_surface_points(model, nugget=sp_nugget)
    if ori_nugget is not None:
        gp.modify_orientations(model, nugget=ori_nugget)


# %%
# Every call to ``build`` starts from fresh tables, so one comparison cannot leak into
# the next. ``section`` draws the same cross-section each time.

# %%
def build(range_=None, sp_nugget=None, ori_nugget=None, tilt=-0.05):
    """A two-surface model; the keywords change one setting each."""
    points, upper_z, lower_z = surface_points_table()
    frame = gp.data.StructuralFrame.from_data_tables(
        points, orientations_table(upper_z, lower_z, tilt))
    model = gp.create_geomodel(
        project_name="settings", extent=[0, 1000, 0, 1000, 0, 500],
        resolution=[80, 3, 40], structural_frame=frame)
    apply_settings(model, range_, sp_nugget, ori_nugget)
    gp.compute_model(model, CONFIG)
    return model


def section(model):
    gpv.plot_2d(model, direction="y", cell_number=1, show_data=True)


# %%
# The default settings first. The surface ``upper`` bends up to reach the outlier,
# because by default it has to pass almost exactly through every surface point.

# %%
default = build()
section(default)

# %%
# The default values can be read from the options object. ``range`` and ``c_o`` are
# the two numbers of the kernel; ``kernel_function`` is the shape of the kernel.

# %%
kernel = default.interpolation_options.kernel_options
print(f"range: {kernel.range}", f"c_o: {kernel.c_o}",
      f"kernel_function: {kernel.kernel_function!s}", sep="\n")

# %%
# Kernel range
# ------------
# The interpolator sums one bump-shaped function per data point. ``range`` sets how far
# each bump reaches. It is not a distance in metres: GemPy rescales the coordinates
# internally, so read the value relative to the default of 1.7.
#
# With a small range, each data point only influences its immediate surroundings. Between
# data points the field falls back to its average trend, and the surfaces can swing away
# from the data. With a large range, every point influences the whole model and the
# surfaces are smooth. Here is a short range:

# %%
short_range = build(range_=0.2)
section(short_range)

# %%
# and here is a long one, which looks almost the same as the default for this data. A
# range much larger than the model is rarely better than the default; the differences
# show up in the numerical conditioning of the problem, not in the picture.

# %%
long_range = build(range_=8.0)
section(long_range)

# %%
# The short range is the visible one: between the data the surfaces swing away from
# them. The lower surface peaks at about 220 m near x = 750 m, where the nearby points are
# at about 160 m, and both surfaces drop steeply toward the right edge of the model. Data
# that are dense compared with the range avoid this. If you see rounded swells between
# data points, a range that is too short for the data spacing is the first thing to
# check.

# %%
# Nugget on surface points
# ------------------------
# The nugget is a number added to the diagonal of the interpolation system for one
# data point. A tiny nugget forces the surface through the point. A larger nugget lets
# the surface miss the point when other data disagree with it, so it acts as an
# uncertainty on that measurement. The defaults are 0.00002 for surface points and
# 0.01 for orientations.
#
# The default nugget is already tiny, so the first section above shows the outlier
# honoured almost exactly. Compare it with a nugget of 0.1 on every surface point. The
# surface ``upper`` no longer chases the outlier; it settles close to the other points and passes above and below some of
# them:

# %%
smooth_points = build(sp_nugget=0.1)
section(smooth_points)

# %%
# The nugget is an absolute number, and its effect grows with the range, so a value
# that works for one model may do nothing or too much for another. Use it for a
# measurement you know is uncertain.

# %%
# Nugget on orientations
# ----------------------
# Orientations have a nugget too. To see it, the orientations here are steeper than the
# surface points suggest: they dip about 31 degrees (``G_x`` = -0.6, ``G_z`` = 1), while the
# points sit on a surface dipping about 3 degrees. With a very small orientation nugget the
# interpolator obeys the orientations closely:

# %%
exact_orientations = build(ori_nugget=1e-6, tilt=-0.6)
section(exact_orientations)

# %%
# With a large orientation nugget the interpolator gives them less weight and the surfaces
# follow the points:

# %%
smooth_orientations = build(ori_nugget=10.0, tilt=-0.6)
section(smooth_orientations)

# %%
# Each orientation uses its own nugget value; here all of them share one.

# %%
# Settings to leave alone
# -----------------------
# ``kernel_options`` and ``interpolation_options`` hold many more fields. For a first
# model, leave these as they are:
#
# - ``c_o``: the variance of the kernel. It scales the field and rarely changes the
#   surfaces.
# - ``kernel_function``: the family of the kernel (cubic by default).
# - ``uni_degree``: the degree of the drift, the trend the field falls back to between
#   data points. The default of 1 is a linear trend.
# - ``kernel_solver``, ``fault_drift_*``, ``symmetric_equilibration_*``,
#   ``drift_*`` and the condition-number flags: numerical controls for the linear solve.
# - ``i_res`` and ``gi_res``: weights of the surface-point terms against the gradient
#   terms.
# - ``nugget_implementation``: how the nugget enters the matrix.
# - ``sigmoid_slope``, ``cache_mode`` and ``debug``: internals of the lithology
#   evaluation and caching.
#
# Octree refinement and mesh extraction are also in the options; they are about
# resolution and not about the fit, and the :ref:`octrees page
# <sphx_glr_tutorials_d_meshing_a01_octrees.py>` covers them. In practice, adjust the
# range if the surfaces show blobs, use nuggets for data you distrust, and change
# nothing else without a reason you can name. Never change the range or the
# nuggets to lower the condition number; :doc:`/numerical_robustness` covers that
# case. On a regional model with widely spaced wells the default range can be too
# short, so the surfaces fall back to the trend between the wells; the
# :ref:`cross-validation page
# <sphx_glr_how_to_questions_b02_cross_validation_boreholes.py>` picks
# the range from the data.

# sphinx_gallery_thumbnail_number = 2
