"""
More example geometries
=======================

Eight small models of common structures: discordance, anticline, syncline, faults, graben

Each model is a 2 km by 2 km by 1.6 km block, built from a set of surface points and
orientations that ship with ``gempy_data``. We do not have a citation for the source of
these data sets. They are a good way to see how a structural group, a fault and the
group order change the result: the data are small and clean, and the structures are the
ones you meet most often in real models. The page defines three helper functions, then
computes and plots each model with the same code. A group (see
:doc:`/guides/glossary`; older pages and API names call it a series or a stack) is a
set of surfaces that share one scalar field. Models 3 and 9 use the same data, so the
page has eight different models and nine sections.

"""

# %%
# Importing gempy
import gempy as gp
import gempy_viewer as gpv

# Aux imports
import os

# %%
# The models
# ----------
#
# The numbers below are the ones in the file names; there is no Model 4 in this page.
#
# - Model 1: Discordant layering
# - Model 2: Anticlinal layering
# - Model 3: Parallel layers dipping about 35 degrees to the south-east
# - Model 5: Normal faulting
# - Model 6: Synclinal layering
# - Model 7: Graben structure with two faults
# - Model 8: Normal fault with layers that bend from flat to dipping
# - Model 9: The same data as Model 3

# %%
# The data sets of these models ship with ``gempy_data``. Their file names end in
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
        # The 50x50x50 dense grid gives the 2D sections. ``refinement`` still sets
        # the octree that is used for the 3D surfaces, so we keep it low.
        refinement=4,
        importer_helper=gp.data.ImporterHelper(
            path_to_orientations=LISA_DATA + "foliations" + n_model + ".csv",
            path_to_surface_points=LISA_DATA + "interfaces" + n_model + ".csv",
        )
    )


# %%
# Each model needs a group setup: which surfaces form which group. Model 1 has
# two discordant groups. Models 5 and 8 have one normal fault and Model 7, a graben,
# has two. Models 2, 3, 6 and 9 share a single group: Model 2 is an uplift (perhaps
# over a salt dome), Models 3 and 9 are parallel layers without a fault and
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
# Each model then gets its group setup and the list of its fault groups.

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
# ``set_pile`` maps the groups of a model to its surfaces and marks its faults.


def set_pile(geo_model, name_model):
    """Set the groups of one example model."""
    if name_model not in PILES:
        raise ValueError('You would never reach this point. Look for the bug')
    mapping, faults = PILES[name_model]
    gp.map_stack_to_surfaces(gempy_model=geo_model, mapping_object=mapping)
    if faults:
        gp.set_is_fault(geo_model, faults)


# %%
# ``create_example`` loads a model, sets its groups and computes it. With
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
# What to look at
# ---------------
#
# Each model below produces two figures: a section through the middle of the block in
# the y direction, with the input data on top, and a 3D view of the units and their
# boundaries. In the section, check that the colours follow the dips of the
# orientations and that the units are cut where a fault or an erosive group is
# expected.
#
# Discordant layering
# -------------------
#
# Model 1 has two groups. The older one is cut by the younger one, which is the default
# relation between groups (erosion), so the lower layers end against the unconformity.

create_example('Model 1')

# %%
# Anticline
# ---------
#
# Model 2 has a single group, so the surfaces fold together as one field.

create_example('Model 2')

# %%
# Parallel dipping layers
# -----------------------
#
# Model 3: parallel layers dipping about 35 degrees to the south-east, in one group,
# without a fault.

create_example('Model 3')

# %%
# Normal fault 1
# --------------
#
# Model 5 has one fault. The fault is a group of its own and comes first, so it offsets
# the stratigraphic group.

create_example('Model 5')

# %%
# Syncline
# --------
#
# Model 6 is a syncline, again in a single group.

create_example('Model 6')

# %%
# Graben
# ------
#
# Model 7 has two faults, each in its own group. Between them the block has dropped.

create_example('Model 7')

# %%
# Normal fault 2
# --------------
#
# Model 8 has the same group setup and the same fault (same points and orientation) as
# Model 5. What changes is the layering: in the west the layers are flat, and they
# bend to dip about 35 degrees in the east.

create_example('Model 8')

# %%
# Model 3 again
# -------------
#
# Model 9 repeats Model 3: its surface points and orientations are identical (dip 35,
# azimuth 146), so the figures are the same.

create_example('Model 9')

# sphinx_gallery_thumbnail_number = 3
