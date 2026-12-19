"""
Perth Basin, Western Australia
=================================

Regional stratigraphy and major normal faults of the northern Perth Basin

This model covers the northern Perth Basin, Western Australia, including eight major
normal faults (among them the Darling Fault) offsetting a Permian-to-Cretaceous
sedimentary sequence.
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
cwd = os.getcwd()
if 'examples' not in cwd:
    data_path = os.getcwd() + '/examples'
else:
    data_path = cwd + '/../..'

# %%
perth_dir = "/data/input_data/perth_basin/"
orientations_file = perth_dir + "Paper_GU2F_sc_faults_topo_Foliations.csv"
points_file = perth_dir + "Paper_GU2F_sc_faults_topo_Points.csv"

geo_model = gp.create_geomodel(
    project_name='Perth_Basin',
    extent=[337000, 400000, 6640000, 6710000, -18000, 1000],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=data_path + orientations_file,
        path_to_surface_points=data_path + points_file,
    )
)

# %%
geo_model.structural_frame

# %% 
del_surfaces = ['Cadda', 'Woodada_Kockatea', 'Cattamarra']
for s in del_surfaces:
    gp.remove_element_by_name(geo_model, s)

geo_model.structural_frame

# %%
# Each fault gets a series of its own:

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
# The sediments share one series:

# %%
series_map["Sedimentary_Series"] = [
    'Cretaceous', 'Yarragadee', 'Eneabba', 'Lesueur', 'Permian'
]
gp.map_stack_to_surfaces(gempy_model=geo_model, mapping_object=series_map)

# %%
# Select which series are faults
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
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
# The fault relations show which series each fault offsets. A row is the series
# that offsets, a column the series that is offset:

# %%
series_names = [group.name for group in geo_model.structural_frame.structural_groups]
pd.DataFrame(
    geo_model.structural_frame.fault_relations,
    index=series_names,
    columns=series_names,
)

# %%
gpv.plot_2d(geo_model, direction=['z'])

# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %% 
gp.set_topography_from_random(geo_model.grid)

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
gpv.plot_2d(geo_model, cell_number="mid")

# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %% 
gpv.plot_2d(geo_model, cell_number="mid", series_n=-1, show_scalar=True)

# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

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