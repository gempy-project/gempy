"""
Perth Basin, Western Australia
=================================

Regional stratigraphy and major normal faults of the northern Perth Basin

This model covers the northern Perth Basin, Western Australia, including eight major
normal faults (among them the Darling Fault) offsetting a Permian-to-Cretaceous
sedimentary sequence.

The Perth Basin is a long, narrow sedimentary basin on the western edge of Australia.
Its eastern boundary is the Darling Fault, a large normal fault that separates the
basin from the Yilgarn Craton. The data ship with ``gempy_data``; we do not have a
citation for their original source. This example shows how to set up a model in which
every fault is its own group, and how to read the result in sections.
"""
import os

# Importing GemPy
import gempy as gp
import gempy_viewer as gpv

# Importing auxiliary libraries
import pandas as pd

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside():
    """Move the element legend of the current figure to the right of the axes."""
    for ax in plt.gcf().axes:
        legend = ax.get_legend()
        if legend is not None:
            legend.set_loc("upper left")
            legend.set_bbox_to_anchor((1.08, 1.0))
# sphinx_gallery_end_ignore

# %%
# The data
# --------
#
# The input is a table of surface points and a table of orientations. Surface points
# lie on the formation boundaries and on the fault planes; the column ``formation``
# gives the surface each point belongs to. The extent is in projected map coordinates
# (metres) and reaches 18 km below sea level, deep enough for the basin fill, while the
# top is 1000 m above sea level.

cwd = os.getcwd()
if 'examples' not in cwd:
    data_path = os.getcwd() + '/examples'
else:
    data_path = cwd + '/../..'

# %%
# The model is computed on an octree with refinement 5, so the finest cells measure
# about 660 x 550 x 590 m (63 km / 96, 70 km / 128 and 19 km / 32 cells). The original
# model used refinement 6 (about 330 x 270 x 300 m), which takes several minutes on a
# CPU; this page uses the coarser level to keep the run short.

# %%
perth_dir = "/data/input_data/perth_basin/"
orientations_file = perth_dir + "Paper_GU2F_sc_faults_topo_Foliations.csv"
points_file = perth_dir + "Paper_GU2F_sc_faults_topo_Points.csv"

geo_model = gp.create_geomodel(
    project_name='Perth_Basin',
    extent=[337000, 400000, 6640000, 6710000, -18000, 1000],
    refinement=5,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=data_path + orientations_file,
        path_to_surface_points=data_path + points_file,
    )
)

# %%
geo_model.structural_frame

# %%
# The file also holds three surfaces with almost no data: ``Cadda`` and ``Cattamarra``
# have one point each and ``Woodada_Kockatea`` has two. None of the three is used in the
# sedimentary group mapped below, so we remove these three elements from the model.

# %% 
del_surfaces = ['Cadda', 'Woodada_Kockatea', 'Cattamarra']
for s in del_surfaces:
    gp.remove_element_by_name(geo_model, s)

geo_model.structural_frame

# %%
# Setting up the groups
# ---------------------
#
# By default, ``set_is_fault`` makes a fault offset the non-fault groups below it in the
# order. Each of the eight faults has its own group (see :doc:`/guides/glossary`; older
# pages and API names such as ``map_stack_to_surfaces`` call groups series or stacks),
# because each fault has its own scalar field. The faults come first in the order so
# that they act on the sedimentary group, which comes last. Putting all faults in one
# group would force one field to describe eight differently oriented planes.

# %%
series_map = {
    "fault_Abrolhos_Transfer": ["Abrolhos_Transfer"],
    "fault_Coomallo": ["Coomallo"],
    "fault_Eneabba_South": ["Eneabba_South"],
    "fault_Hypo_fault_W": ["Hypo_fault_W"],
    "fault_Hypo_fault_E": ["Hypo_fault_E"],
    "fault_Urella_North": ["Urella_North"],
    "fault_Darling": ["Darling"],
    "fault_Urella_South": ["Urella_South"],
}

# %%
# The sediments share one group. They are conformable, so one scalar field describes
# all the boundaries between them, from the youngest (``Cretaceous``) to the oldest
# (``Permian``):

# %%
series_map["Sedimentary_Series"] = [
    'Cretaceous', 'Yarragadee', 'Eneabba', 'Lesueur', 'Permian'
]
gp.map_stack_to_surfaces(gempy_model=geo_model, mapping_object=series_map)

# %%
# Select which groups are faults
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 

gp.set_is_fault(
    geo_model,
    [
        "fault_Abrolhos_Transfer",
        "fault_Coomallo",
        "fault_Eneabba_South",
        "fault_Hypo_fault_W",
        "fault_Hypo_fault_E",
        "fault_Urella_North",
        "fault_Darling",
        "fault_Urella_South"
    ],
)

# %%
# The fault relations show which groups each fault offsets. A row is the group
# that offsets, a column the group that is offset:

# %%
series_names = [group.name for group in geo_model.structural_frame.structural_groups]
pd.DataFrame(
    geo_model.structural_frame.fault_relations,
    index=series_names,
    columns=series_names,
)

# %%
# The map view shows the input data. Most points lie along two lines running roughly
# east-north-east, at about y = 6.65e6 to 6.66e6 m and y = 6.69e6 m, which is where the
# formation boundaries are constrained. Many fault points lie on the lines too, and
# others are scattered between them. Everything between and beyond the lines is
# interpolated.

# %%
gpv.plot_2d(geo_model, direction=['z'])

# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The data repository has no topography for this model. We create a synthetic one with
# ``set_topography_from_random`` so that the model has a surface to be cut by. It is
# random: it does not represent the real relief of the Perth Basin.

# %% 
gp.set_topography_from_random(geo_model.grid)

# %%
# The 3D view of the input data, before computing, shows the points and orientations
# of the faults and formations over the synthetic topography.

# %% 
gpv.plot_3d(geo_model)

# %% 
gp.compute_model(
    gempy_model=geo_model,
    engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.PYTORCH,
        dtype="float64",
    )
)

# %%
# What the figures show
# ---------------------
#
# The first section is a cut through the middle of the model in the y direction. The
# formations dip and curve across the section, and the steep fault planes cross them.
# The offsets are small at this scale, so look closely near the faults. The deep fill
# below the Permian is the basement, which is drawn in a green close to the Eneabba
# green; the section legends do not list it.

# %% 
gpv.plot_2d(geo_model, cell_number="mid")

# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# ``series_n=-1`` selects the last group, the sediments, and ``show_scalar=True`` draws
# its scalar field instead of the units. The boundaries are contour lines of this
# field. The stepped bands at the bottom come from the octree: the cells there are
# coarse because they are far from any unit boundary, where the octree does not
# refine.

# %% 
gpv.plot_2d(geo_model, cell_number="mid", series_n=-1, show_scalar=True)

# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# A section in the y direction at cell 12 shows the data together with the synthetic
# topography.

# %% 
gpv.plot_2d(
    geo_model,
    cell_number=[12],
    direction=["y"],
    show_data=True,
    show_topography=True
)

# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%

# sphinx_gallery_thumbnail_number = 6
gpv.plot_3d(
    geo_model,
    show_lith=True,
    show_boundaries=True,
    show_topography=True,
    ve=None
)