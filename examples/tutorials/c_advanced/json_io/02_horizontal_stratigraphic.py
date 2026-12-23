"""
Horizontal Stratigraphy from JSON
=================================

Loading a model with two horizontal surfaces from a JSON file

This page writes a small JSON file with surface points and orientations for
two horizontal surfaces (``layer1`` and ``layer2``), loads it with ``JsonIO.load_model_from_json``, computes
it and plots the result.

JSON describes the input data only and can be written by any program. To store
a configured GemPy model for reuse, use ``gp.save_model`` (``.gempy`` files),
see :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`.
"""

# %%
from datetime import datetime
from pathlib import Path
import json

import gempy as gp
import gempy_viewer as gpv
from gempy.modules.json_io import JsonIO

# %%
# Define the model data
# ---------------------
#
# The grid extent is wider than the surfaces in z (-0.5 to 1.5), so the two
# surfaces lie inside the model and bound three units.
model_data = {
    "metadata": {
        "name": "Horizontal Stratigraphic Model",
        "creation_date": "2024-03-24",
        "last_modification_date": datetime.now().strftime("%Y-%m-%d"),
        "owner": "GemPy Team"
    },
    "surface_points": [
        {"x": 0.0, "y": 0.0, "z": 0.0, "id": 1, "nugget": 0.0},
        {"x": 1.0, "y": 0.0, "z": 0.0, "id": 1, "nugget": 0.0},
        {"x": 0.0, "y": 1.0, "z": 0.0, "id": 1, "nugget": 0.0},
        {"x": 1.0, "y": 1.0, "z": 0.0, "id": 1, "nugget": 0.0},
        {"x": 0.0, "y": 0.0, "z": 1.0, "id": 2, "nugget": 0.0},
        {"x": 1.0, "y": 0.0, "z": 1.0, "id": 2, "nugget": 0.0},
        {"x": 0.0, "y": 1.0, "z": 1.0, "id": 2, "nugget": 0.0},
        {"x": 1.0, "y": 1.0, "z": 1.0, "id": 2, "nugget": 0.0}
    ],
    "orientations": [
        {"x": 0.5, "y": 0.5, "z": 0.0, "G_x": 0.0, "G_y": 0.0, "G_z": 1.0, "id": 1, "nugget": 0.0, "polarity": 1},
        {"x": 0.5, "y": 0.5, "z": 1.0, "G_x": 0.0, "G_y": 0.0, "G_z": 1.0, "id": 2, "nugget": 0.0, "polarity": 1}
    ],
    "series": [
        {
            "name": "series1",
            "surfaces": ["layer1", "layer2"],
            "structural_relation": "ERODE",
            "colors": ["#ff0000", "#00ff00"]
        }
    ],
    "grid_settings": {
        "regular_grid_resolution": [20, 20, 40],
        "regular_grid_extent": [0.0, 1.0, 0.0, 1.0, -0.5, 1.5],
        "octree_levels": None
    },
    "interpolation_options": {
        "kernel_options": {
            "range": 1.7,
            "c_o": 10
        },
        "mesh_extraction": True,
        "number_octree_levels": 1
    },
    "fault_relations": None,
    "id_name_mapping": {
        "name_to_id": {
            "layer1": 1,
            "layer2": 2
        }
    }
}

# %%
# Save the model data to a JSON file
tutorial_dir = Path(__file__).parent
json_file = tutorial_dir / "horizontal_stratigraphic.json"
with open(json_file, "w") as f:
    json.dump(model_data, f, indent=4)

# %%
# Load the model from JSON
model = JsonIO.load_model_from_json(str(json_file))

# %%
# Compute the geological model
gp.compute_model(model)

# %%
# Plot the model
# --------------
#
# The first figure shows the input data on the section ``y``; the second shows
# the computed units with the data.
gpv.plot_2d(model, direction='y', show_results=False)

# %%
gpv.plot_2d(model, direction='y', show_data=True)

# sphinx_gallery_thumbnail_number = 2
