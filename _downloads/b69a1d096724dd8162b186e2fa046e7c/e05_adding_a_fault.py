"""
Adding a Fault
==============

Adding one fault to a layered model, and what each step does

A fault is a surface across which the rock has moved. In GemPy a fault is built
like any other surface, from points and an orientation, but it is placed in a
group of its own and marked with ``set_is_fault``. This page starts from two
horizontal layers, adds one fault, and checks the offset in a 2D section and in
3D. It ends with the two most common mistakes.

Terms used here (surface, unit, group, orientation) are defined in the
:doc:`/guides/glossary`.
"""

# %%
import numpy as np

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
# The data
# --------
# The model is a box 1000 m on each side. It has three surfaces:
#
# - ``Sandstone`` and ``Shale`` are layer boundaries. A *surface point* of a
#   layer marks the **bottom** of the unit with that name, and the rock below
#   the lowest surface is the basement.
# - ``Fault`` is the fault surface itself. It dips steeply and crosses the box
#   at about ``x = 500``.
#
# The fault moves the right-hand block down by 200 m. We describe that offset
# only through the data: the points of each layer on the right sit 200 m lower
# than the points of the same layer on the left. GemPy does not take a "throw"
# number. It reads the offset from the points.
#
# The fault needs surface points (on the fault plane) and an orientation, like
# any other surface. An *orientation* is a measurement of the gradient of the
# surface: a vector perpendicular to it. For the layers the vector points up.
# For the fault it is nearly horizontal.

# %%
# The tables are built by small functions, so that we can build the same data
# again, with a change, in the mistakes section at the end. The first one types
# in the layers, which have two points on the left of the fault (``x`` below 500)
# and two on the right. With ``both_sides=False`` only the left points are kept.

# %%
def layer_data(both_sides):
    # Layer points as (x, z). Left of the fault (x < 500):
    sandstone = [(100, 650), (300, 650)]
    shale = [(100, 350), (300, 350)]
    # Layer orientations as (x, z, name). All point up: (0, 0, 1).
    layer_orientations = [(200, 650, "Sandstone"), (200, 350, "Shale")]
    if both_sides:
        # Right of the fault the same layers sit 200 m lower.
        sandstone += [(700, 450), (900, 450)]
        shale += [(700, 150), (900, 150)]
        layer_orientations += [(800, 450, "Sandstone"), (800, 150, "Shale")]
    return sandstone, shale, layer_orientations


# %%
# The surface points repeat each (x, z) on two lines along y, which gives the
# surface a third dimension. The points of the fault are added to the same table.

# %%
def point_table(sandstone, shale):
    rows = [(x, y, z, name)
            for name, layer in (("Sandstone", sandstone), ("Shale", shale))
            for x, z in layer for y in (250, 750)]
    # Surface points of the fault: a plane that leans a little, x = 500 + 0.2 (z - 500)
    rows += [(500 + 0.2 * (z - 500), y, z, "Fault")
             for y in (250, 750) for z in (200, 500, 800)]
    xs, ys, zs, names = zip(*rows)
    return gp.data.SurfacePointsTable.from_arrays(
        x=np.array(xs, dtype=float), y=np.array(ys, dtype=float),
        z=np.array(zs, dtype=float), names=list(names),
    )


# %%
# The fault gets one orientation of its own, after those of the layers.

# %%
def orientation_table(layer_orientations, name_id_map):
    # The layer orientations point up, (0, 0, 1). The plane of the fault is
    # x - 0.2 z = const, so its normal is (1, 0, -0.2).
    ori_x = [x for x, _, _ in layer_orientations] + [500]
    ori_z = [z for _, z, _ in layer_orientations] + [500]
    ori_names = [n for _, _, n in layer_orientations] + ["Fault"]
    n_ori = len(ori_x)
    return gp.data.OrientationsTable.from_arrays(
        x=np.array(ori_x, dtype=float), y=np.full(n_ori, 500.0),
        z=np.array(ori_z, dtype=float),
        G_x=np.array([0.0] * (n_ori - 1) + [1.0]), G_y=np.zeros(n_ori),
        G_z=np.array([1.0] * (n_ori - 1) + [-0.2]),
        names=ori_names, name_id_map=name_id_map,
    )


# %%
# Both tables must use the same map from names to ids, so the orientations take
# it from the points.

# %%
def make_tables(both_sides=True):
    sandstone, shale, layer_orientations = layer_data(both_sides)
    points = point_table(sandstone, shale)
    orientations = orientation_table(layer_orientations, points.name_id_map)
    return points, orientations


# %%
# Building the model
# ------------------
# The two tables become a structural frame, and the frame becomes a model. At
# this point every surface sits in one group, ``default_formation``.

# %%
def make_model(project_name, both_sides=True):
    points, orientations = make_tables(both_sides)
    frame = gp.data.StructuralFrame.from_data_tables(
        surface_points=points, orientations=orientations
    )
    return gp.create_geomodel(
        project_name=project_name,
        extent=[0, 1000, 0, 1000, 0, 1000],
        refinement=5,
        structural_frame=frame,
    )


geo_model = make_model("adding_a_fault")
gpv.plot_2d(geo_model, direction="y", cell_number=1, show_data=True)
legend_outside()

# %%
# The input data already shows the offset: both layers are higher on the left
# of the fault than on the right.

# %%
# The fault is its own group
# --------------------------
# Units in one group share one continuous scalar field, so a fault cannot be
# in the same group as a layer. ``map_stack_to_surfaces`` puts each surface in a
# group. The order of the dictionary is the order of the groups, and the
# **first group is the youngest**. A fault must be younger than the layers it
# cuts, so it goes first.
#
# Older pages and API names call groups *series* or *stacks*, which is why the
# function is called ``map_stack_to_surfaces``.

# %%
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Fault_Group": "Fault",
        "Strat_Group": ("Sandstone", "Shale"),
    },
)

# %%
# ``set_is_fault``
# ----------------
# A new group is an ordinary group: its surface erodes the groups below it.
# ``set_is_fault`` changes its relation to *fault*, so that the group offsets
# the groups below it instead of eroding them.

# %%
gp.set_is_fault(geo_model, ["Fault_Group"])

# %%
# ``set_is_fault`` also fills ``fault_relations``, a matrix that says which
# groups each fault offsets. It is a groups-by-groups matrix in frame order: row
# *i*, column *j* is ``True`` when group *i* offsets group *j*. By default a
# fault offsets every group below it that is not itself a fault. Here the only
# ``True`` is in the ``Fault_Group`` row, ``Strat_Group`` column.

# %%
geo_model.structural_frame.fault_relations

# %%
# A fault should offset only groups that have data on both of its sides.
# Our ``Strat_Group`` does.

# %%
# Computing and plotting
# ----------------------

# %%
gp.compute_model(geo_model)

# %%
# In the 2D section the two layers step down by 200 m across the fault, which
# matches the offset we put in the points. The fault itself is drawn as the
# line that separates the two blocks.

# %%
gpv.plot_2d(geo_model, direction="y", cell_number=1, show_data=True)
legend_outside()

# %%
# The 3D view shows the same offset on the surfaces. The fault is a plane
# that the layer surfaces meet, and each layer surface steps down where it
# meets the fault.

# %%
gpv.plot_3d(geo_model, show_lith=False, show_boundaries=True, show_data=False)

# %%
# The scalar field of the fault group is a different field from the one of the
# layers. Plotting it for the first group (``series_n=0``) shows that field.
# The fault is the contour of this field that passes through the fault's surface
# points.

# %%
gpv.plot_2d(geo_model, direction="y", cell_number=1, show_scalar=True,
            show_lith=False, series_n=0)
legend_outside()

# %%
# Common mistake 1: the fault group comes after the layers
# --------------------------------------------------------
# If ``Fault_Group`` is listed after ``Strat_Group``, the fault is older than the
# layers, and a fault can only offset groups that are older than itself. The
# ``set_is_fault`` call still works and the model still computes, so the problem
# shows up only in the plot: the layers bend smoothly from one side of the
# input data to the other instead of stepping, and below Shale, part of
# the model is assigned to the fault group as if it were a layer.

# %%
wrong_order = make_model("fault_after_layers")
gp.map_stack_to_surfaces(
    gempy_model=wrong_order,
    mapping_object={
        "Strat_Group": ("Sandstone", "Shale"),
        "Fault_Group": "Fault",
    },
)
gp.set_is_fault(wrong_order, ["Fault_Group"])
gp.compute_model(wrong_order)
gpv.plot_2d(wrong_order, direction="y", cell_number=1, show_data=True)
legend_outside()

# %%
# Common mistake 2: data on one side of the fault only
# -----------------------------------------------------
# The offset exists only because the layers have points on both sides of the
# fault. Here we keep only the left-hand points of the layers. The group order
# is correct this time.

# %%
one_sided = make_model("one_sided", both_sides=False)
gp.map_stack_to_surfaces(
    gempy_model=one_sided,
    mapping_object={
        "Fault_Group": "Fault",
        "Strat_Group": ("Sandstone", "Shale"),
    },
)
gp.set_is_fault(one_sided, ["Fault_Group"])
# the engine warns that the fault does not separate the data
gp.compute_model(one_sided)

# %%
# The engine warns that the fault does not separate the data of the layer group.
# It drops the relation, so the fault no longer offsets the layers and they run
# straight through it. A fault can only offset a group whose data lie on both of
# its sides.

# %%
gpv.plot_2d(one_sided, direction="y", cell_number=1, show_data=True)
legend_outside()

# %%
# Both mistakes are visible before computing: plot the input data (the first
# figure on this page) and check that each layer has points on both sides of the
# fault, and that the fault group is listed before the groups it cuts.

# %%

# sphinx_gallery_thumbnail_number = 3
