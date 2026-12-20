"""
Set of more complex examples
-----------------------------

A set of more complex examples

"""

# %%
# Importing gempy
import gempy as gp
import gempy_viewer as gpv

# Aux imports
import os

# %%
# Choose a model and load the corresponding data set in the line below
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 
# Model 1: Discordant layering
# 
# Model 2: Anticlinal layering
# 
# Model 3: Parallel steep dipping layers
# 
# Model 5: Normal faulting
# 
# Model 6: Synclinal layering
# 
# Model 7: Graben structure with two faults
# 
# Model 8: Similar to Model 5
# 
# Model 9: Parallel flat dipping layers
# 

# %%
# The data sets of these models ship with the GemPy examples. Their file names end in
# the number of the model.

data_path = os.path.abspath('../..')
LISA_DATA = data_path + "/data/input_data/lisa_models/"
MODELS = ['Model 1', 'Model 2', 'Model 3', 'Model 4', 'Model 5',
          'Model 6', 'Model 7', 'Model 8', 'Model 9']

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside(fig):
    """Move the legend of a section to the right of its axes, off the data."""
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            legend.set_loc('upper left')
            legend.set_bbox_to_anchor((1.02, 1), transform=ax.transAxes)
# sphinx_gallery_end_ignore


# %%
# The first helper checks the name of the model and loads its data into a ``GeoModel``.


def load_example(name_model):
    """Create a GeoModel from one of the example data sets; the name is in MODELS."""
    assert name_model in MODELS, f'Name model must be in the following list: {MODELS}'
    n_model = name_model[-1]  # Extract number of the model

    # Load the right gempy geodata
    return gp.create_geomodel(
        project_name=name_model,
        extent=[0, 2000, 0, 2000, 0, 1600],
        resolution=[50, 50, 50],
        # For this model it is better not to use octrees, because we want to see what
        # is happening in the scalar fields
        refinement=6,
        importer_helper=gp.data.ImporterHelper(
            path_to_orientations=LISA_DATA + "foliations" + n_model + ".csv",
            path_to_surface_points=LISA_DATA + "interfaces" + n_model + ".csv",
        )
    )


# %%
# Each model needs its sequential pile: which surfaces form which series. Model 1 has
# two discordant series. Models 5 and 8 have one normal fault and Model 7, a graben,
# has two. Models 2, 3, 6 and 9 share a single series: Model 2 is an uplift (perhaps
# over a salt dome), Models 3 and 9 are parallel NNE layering without a fault and
# Model 6 is a syncline.

strata = ('Sandstone', 'Siltstone', 'Shale', 'Sandstone_2', 'Schist', 'Gneiss')
discordant = {
    "Strat_Series_1": ('Sandstone', 'Siltstone', 'Shale'),
    "Strat_Series_2": ('Sandstone2', 'Siltstone2', 'Shale2'),
}
one_fault = {"Fault_Series": 'Main_Fault', "Strat_Series": strata}
graben = {"Fault_1": 'Fault_1', "Fault_2": 'Fault_2', "Strat_Series": strata}
one_series = {"Strat_Series": strata}

# %%
# Each model then gets its pile and the list of its fault series.

PILES = {
    'Model 1': (discordant, []),
    'Model 2': (one_series, []),
    'Model 3': (one_series, []),
    'Model 5': (one_fault, ['Fault_Series']),
    'Model 6': (one_series, []),
    'Model 7': (graben, ['Fault_1', 'Fault_2']),
    'Model 8': (one_fault, ['Fault_Series']),
    'Model 9': (one_series, []),
}

# %%
# ``set_pile`` maps the series of a model to its surfaces and marks its faults.


def set_pile(geo_model, name_model):
    """Set the right sequential pile of one example model."""
    if name_model not in PILES:
        raise ValueError('You would never reach this point. Look for the bug')
    mapping, faults = PILES[name_model]
    gp.map_stack_to_surfaces(gempy_model=geo_model, mapping_object=mapping)
    if faults:
        gp.set_is_fault(geo_model, faults)


# %%
# ``create_example`` loads a model, sets its pile and computes it. With
# ``plot_section=True`` it also plots the middle section and the 3D view.


def create_example(name_model, plot_section=True):
    """Compute one example model and, if asked, plot it."""
    geo_model = load_example(name_model)
    set_pile(geo_model, name_model)

    # Interpolation and Computation
    gp.compute_model(
        gempy_model=geo_model,
        engine_config=gp.data.GemPyEngineConfig(
            backend=gp.data.AvailableBackends.PYTORCH
        )
    )

    if plot_section is True:
        # 2D Plot
        gpv.plot_2d(geo_model, cell_number=['mid'], direction='y', show_data=True)
        # sphinx_gallery_start_ignore
        legend_outside(plt.gcf())
        # sphinx_gallery_end_ignore
        gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)

    return geo_model.structural_frame


# %%
# Discordant layering 1
# =====================

create_example('Model 1')

# %%
# Discordant layering 2
# =====================

create_example('Model 2')

# %%
# Discordant layering 3
# =====================

create_example('Model 3')

# %%
# One normal Fault 1
# ==================

create_example('Model 5')

# %%
# Fold
# ====

create_example('Model 6')

# %%
# Graben
# ======

create_example('Model 7')

# %%
#  One normal Fault 2
# ===================

create_example('Model 8')

# %%
# Horizontal tilted
# =================

create_example('Model 9')

# %%

# generate_all_models(['Model 1', 'Model 2', 'Model 3',
#                     'Model 5', 'Model 6', 'Model 7',
#                     'Model 8', 'Model 9'])

# sphinx_gallery_thumbnail_number = 3
