"""
Sandstone Greenstone Belt, Western Australia
===============================================

An Archean greenstone belt model from the Yilgarn Craton, WA

This model covers the Sandstone Greenstone Belt in the Yilgarn Craton of Western
Australia, combining an early granite intrusion, banded iron formation (BIF), and mafic
units above a basement.
"""
import os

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
data_path = os.path.abspath('../../data/input_data/tut_SandStone')

# Importing the data from csv
geo_model = gp.create_geomodel(
    project_name='Greenstone',
    # * Here we define the extent of the model
    extent=[696000, 747000, 6863000, 6930000, -20000, 200],
    refinement=6,
    # * Here we define the number of octree levels. If octree levels are defined, the
    #   resolution is ignored.
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=data_path + "/SandStone_Foliations.csv",
        path_to_surface_points=data_path + "/SandStone_Points.csv",
        hash_surface_points=None,
        hash_orientations=None
    )
)

# %% 
gpv.plot_2d(geo_model, direction=['z'])
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %% 
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "EarlyGranite_Series": 'EarlyGranite',
        "BIF_Series": ('SimpleMafic2', 'SimpleBIF'),
        "SimpleMafic_Series": 'SimpleMafic1', 'Basement': 'basement'
    }
)

# %% 
gp.compute_model(geo_model)

# %% 
gpv.plot_2d(geo_model, cell_number=[-1], direction=['z'], show_data=False)

# %% 
gpv.plot_2d(geo_model, cell_number=['mid'], direction='x')
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)

# sphinx_gallery_thumbnail_number = 4
