"""
Combination Model: Fault and Unconformity
=========================================

Building a model with a fault and an unconformity, saving it as JSON and computing the loaded copy

This page builds a folded model with an unconformity and a fault from CSV
data, writes its definition to JSON with ``JsonIO.save_model_to_json``, loads
the file again and computes it. Part 1 creates and saves the model; part 2
loads, computes and plots it.

JSON describes the input data only and can be written by any program. To
store a configured GemPy model for reuse, use ``gp.save_model`` (``.gempy``
files); see :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`.
"""

# %%
import os

import numpy as np

import gempy as gp
import gempy_viewer as gpv
from gempy.modules.json_io import JsonIO

# %% 
# Part 1: Create and save the initial model structure
# ---------------------------------------------------

# Define paths
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"
json_file = "combination_model.json"
computed_json_file = "combination_model_computed.json"

# Create the model with data import. The model uses a 20 x 20 x 20 regular grid.
model = gp.create_geomodel(
    project_name='Combination Model',
    extent=[0, 2500, 0, 1000, 0, 1000],
    resolution=[20, 20, 20],
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model7_orientations.csv",
        path_to_surface_points=path_to_data + "model7_surface_points.csv"
    )
)

# Set metadata
model.meta.creation_date = "2024-03-24"
model.meta.last_modification_date = "2024-03-24"

# Map surfaces to structural groups (the API calls them stacks or series)
gp.map_stack_to_surfaces(
    gempy_model=model,
    mapping_object={
        "Fault_Series": ('fault',),
        "Strat_Series1": ('rock3',),
        "Strat_Series2": ('rock2', 'rock1'),
    }
)

# Set structural relations
model.structural_frame.structural_groups[0].structural_relation = gp.data.StackRelationType.FAULT
model.structural_frame.fault_relations = np.array([
    [0, 1, 1],
    [0, 0, 0],
    [0, 0, 0]
])

# Set colors for visualization
model.structural_frame.get_element_by_name("fault").color = "#015482"
model.structural_frame.get_element_by_name("rock3").color = "#9f0052"
model.structural_frame.get_element_by_name("rock2").color = "#ffbe00"
model.structural_frame.get_element_by_name("rock1").color = "#728f02"

# Set interpolation options
model.interpolation_options.number_octree_levels_surface = 5

# Save the model data to a JSON file
JsonIO.save_model_to_json(model, json_file)
print(f"\nSaved initial model to: {os.path.abspath(json_file)}")

# %% 
# Part 2: Load the model and compute
# ----------------------------------

print("\nLoading model from JSON...")
model = JsonIO.load_model_from_json(json_file)

print("\nModel Metadata:")
print(f"Name: {model.meta.name}")
print(f"Creation Date: {model.meta.creation_date}")
# The date comes from the file: the model saved in part 1 has its dates set explicitly.
print(f"Last Modified: {model.meta.last_modification_date}")

print("\nStructural Groups:")
print(model.structural_frame)

# Compute the model
print("\nComputing the model...")
s = gp.compute_model(
    gempy_model=model,
    engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.numpy
    )
)

# Save the model again. The JSON holds the input definition only, so this file
# has the same content as the one saved before computing.
JsonIO.save_model_to_json(model, computed_json_file)
print(f"\nSaved model to: {os.path.abspath(computed_json_file)}")

# %%

# Plot the results
print("\nGenerating plots...")


# 2D plots
gpv.plot_2d(model, direction='y', show_results=False)
gpv.plot_2d(model, direction='y', show_data=True, show_boundaries=True)
gpv.plot_2d(model, direction='x', show_data=True)

# Plot the blocks accounting for fault blocks
gpv.plot_2d(
    model=model,
    override_regular_grid=model.solutions.raw_arrays.litho_faults_block,
    show_data=True, kwargs_lithology={'cmap': 'Set1', 'norm': None}
)

# 3D plot
gpv.plot_3d(model)

# sphinx_gallery_thumbnail_number = 3
