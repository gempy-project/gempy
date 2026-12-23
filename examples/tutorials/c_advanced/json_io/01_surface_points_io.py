"""
Surface Points in JSON
======================

Writing surface points to a JSON file and reading them back

This page shows the JSON layout used for surface points, writes a file and
reads the points back from it to compare coordinates and nuggets. It is the
smallest of the JSON pages; the later ones load complete models.

JSON is a plain-text description of a model's input data: surface points,
orientations, structural groups and fault relations, the regular grid and the
main interpolation options. Use it when another program or person
needs to write or read a model, or when you want to edit one by hand. To store
a configured model for later use in GemPy itself, use ``gp.save_model`` and
``gp.load_model`` (``.gempy`` files); see
:ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`.
"""

# %%
import json
import numpy as np
import gempy as gp
from gempy.modules.json_io import JsonIO

# %%
# Create sample surface points
# ----------------------------
#
# Five points on three surfaces, built as a ``SurfacePointsTable``.

# Create some sample surface points
x = np.array([0, 1, 2, 3, 4])
y = np.array([0, 1, 2, 3, 4])
z = np.array([0, 1, 2, 3, 4])
ids = np.array([0, 0, 1, 1, 2])  # Three different surfaces
nugget = np.array([0.00002, 0.00002, 0.00002, 0.00002, 0.00002])

# Create name to id mapping
name_id_map = {f"surface_{id}": id for id in np.unique(ids)}

# Create a SurfacePointsTable
surface_points = gp.data.SurfacePointsTable.from_arrays(
    x=x,
    y=y,
    z=z,
    names=[f"surface_{id}" for id in ids],
    nugget=nugget,
    name_id_map=name_id_map
)

# %%
# Write the JSON file
# -------------------
#
# The file has a ``surface_points`` list plus the other top-level keys a model
# file carries. Here ``orientations``, ``faults``, ``series`` and
# ``interpolation_options`` are empty, while ``metadata`` and ``grid_settings``
# are filled in. The key ``series`` lists the structural groups (an older
# name). Each surface point has an ``id``; GemPy uses it to pick a surface
# name (``surface_<id>``, or the name in ``id_name_mapping`` in a full file)
# and assigns its own internal ids.

# Create the JSON structure
json_data = {
    "metadata": {
        "name": "sample_model",
        "creation_date": "2024-03-19",
        "last_modification_date": "2024-03-19",
        "owner": "tutorial"
    },
    "surface_points": [
        {
            "x": float(x[i]),
            "y": float(y[i]),
            "z": float(z[i]),
            "id": int(ids[i]),
            "nugget": float(nugget[i])
        }
        for i in range(len(x))
    ],
    "orientations": [],
    "faults": [],
    "series": [],
    "grid_settings": {
        "regular_grid_resolution": [10, 10, 10],
        "regular_grid_extent": [0, 4, 0, 4, 0, 4],
        "octree_levels": None
    },
    "interpolation_options": {}
}

# Save the JSON file
with open("sample_surface_points.json", "w") as f:
    json.dump(json_data, f, indent=4)

# %%
# Read the surface points back
# ----------------------------
#
# The points are read from the file just written. ``JsonIO`` has no public function for loading only surface points, so this
# page calls the private ``JsonIO._load_surface_points``. To load a full file,
# use ``JsonIO.load_model_from_json`` as in the next pages.
with open("sample_surface_points.json") as f:
    data = json.load(f)
loaded_surface_points = JsonIO._load_surface_points(data["surface_points"])

# Verify the loaded data
print("\nOriginal surface points:")
print(surface_points)
print("\nLoaded surface points:")
print(loaded_surface_points)

# Verify the data matches
print("\nVerifying data matches:")
print(f"X coordinates match: {np.allclose(surface_points.xyz[:, 0], loaded_surface_points.xyz[:, 0])}")
print(f"Y coordinates match: {np.allclose(surface_points.xyz[:, 1], loaded_surface_points.xyz[:, 1])}")
print(f"Z coordinates match: {np.allclose(surface_points.xyz[:, 2], loaded_surface_points.xyz[:, 2])}")
def names_of(table):
    id_to_name = {v: k for k, v in table.name_id_map.items()}
    return [id_to_name[i] for i in table.ids]


print(f"Surface names match: {names_of(surface_points) == names_of(loaded_surface_points)}")
print(f"Nugget values match: {np.allclose(surface_points.nugget, loaded_surface_points.nugget)}")

# The ids differ because GemPy assigns its own internal ids; names are the
# stable link between the two tables.
print("\nName to ID mappings:")
print(f"Original: {surface_points.name_id_map}")
print(f"Loaded: {loaded_surface_points.name_id_map}")

