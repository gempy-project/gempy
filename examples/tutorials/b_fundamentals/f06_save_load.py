"""
Saving and Loading GemPy Models
===============================

Serializing a configured model to disk, and loading it back in a later session

gempy models can be saved to a ``.gempy`` file and loaded again in a later
Python session. This is useful when you want to preserve a configured model
without repeating the complete setup from the input data and modeling code, or
when you want to keep track of different model versions and geological
hypotheses.

This tutorial starts from `Model 1 - Horizontal Stratigraphy
<https://docs.gempy.org/examples/geometries/a01_horizontal_stratigraphic.html>`_
in the gempy `Examples <https://docs.gempy.org/examples/index.html>`_ section,
saves it, modifies the input data, saves the modified version, and then reloads
both model iterations for comparison.

.. note::
   Saving a model only preserves its *definition*, not its computed
   *solution* -- a loaded model has to be recomputed before its results are
   available again (see *Model definition vs. computed solution* further
   below). This matters most for models that are expensive to compute. gempy
   does not natively support saving computed solutions, but they can be saved
   with Python's built-in ``pickle`` module instead; an example is shown at
   the end of this tutorial. The section *Which file keeps what* compares
   ``.gempy`` files, JSON files, pickles and the result exports.
"""

# %%
from pathlib import Path
import numpy as np

import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import warnings

# The serialization note below says this in prose; skip the repeated warning output.
warnings.filterwarnings(
    "ignore", message="GemPy model serialization is still in development"
)
# sphinx_gallery_end_ignore

# %%
# Setting up the initial model
# ----------------------------
# We start by recreating the simple horizontal stratigraphy model from the
# example gallery (see `Model 1
# <https://docs.gempy.org/examples/geometries/a01_horizontal_stratigraphic.html>`_).
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.

# %%
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/jan_models/"

geo_model = gp.create_geomodel(
    project_name='horizontal',
    extent=[0, 1000, 0, 1000, 0, 1000],
    refinement=5,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "model1_orientations.csv",
        path_to_surface_points=path_to_data + "model1_surface_points.csv",
    )
);

gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={"Strat_Series": ('rock2', 'rock1')}
);

# %%
# We can now compute and plot the initial model. The layers are fully horizontal,
# which gives us a clear reference before editing the input data.

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction='y', show_data=True)

# %%
# Saving the initial model
# ------------------------
# ``save_model`` serializes the model to gempy's ``.gempy`` file format.
#
# If the supplied path has no file extension, ``.gempy`` is added
# automatically. Here we save the horizontal model before making any changes,
# so we can compare this iteration with a modified one later.

# %%
initial_model_path = gp.save_model(
    geo_model,
    path="horizontal_initial_model",
)

initial_model_path

# %%
# ``save_model`` returns the actual path that was written. In this case, the
# resulting file is ``horizontal_initial_model.gempy``.
#
# If no path is supplied at all, gempy uses the model name instead:
#
# .. code-block:: python
#
#     gp.save_model(geo_model)
#
# By default, gempy validates the serialization by reconstructing the model in
# memory before writing it to disk. This check can be disabled with
# ``validate_serialization=False`` if needed.

# %%
# .. note::
#    Model serialization is still in development, and compatibility across gempy
#    versions is not guaranteed. Internally, a ``.gempy`` file is a compressed
#    archive containing model metadata, serialization metadata, and binary
#    structural-input and grid data -- this internal structure, and gempy's
#    compatibility guarantees, may change in future versions.
#
#    Saved files include version metadata to help identify the gempy version
#    used to save the model. The current gempy version can also be checked
#    directly:

# %%
gp.__version__

# %%
# Modifying the input data
# ------------------------
# Now we make the model less horizontal by raising the surface points on the
# right side of the model and lowering them on the left side. This changes the
# model definition itself, not only the computed result.

# %%
surface_points = geo_model.surface_points_copy
slope = 0.20
tilted_z = surface_points.data['Z'] + slope * (surface_points.data['X'] - 500)

gp.modify_surface_points(
    geo_model,
    Z=tilted_z,
);

geo_model.surface_points_copy

# %%
# The initial orientations were horizontal. Because the edited contacts now dip
# along the x direction, we also update the orientation vectors before
# recomputing.

# %%
orientations = geo_model.orientations_copy

gp.modify_orientations(
    geo_model,
    G_x=np.full(len(orientations.data), -slope),
    G_y=np.zeros(len(orientations.data)),
    G_z=np.ones(len(orientations.data)),
);

geo_model.orientations_copy

# %%
# Recomputing and visualizing the modified model
# ----------------------------------------------
# The model now contains a tilted version of the initial stratigraphy.

# %%
gp.compute_model(geo_model)

# %%
gpv.plot_2d(geo_model, direction='y', show_data=True)

# %%
# Saving the modified model
# -------------------------
# Saving again gives us a second model file that represents a later iteration
# of the same modeling workflow.

# %%
tilted_model_path = gp.save_model(
    geo_model,
    path="horizontal_tilted_model",
)

tilted_model_path

# %%
# Loading both model iterations
# -----------------------------
# A saved model can be reconstructed with ``load_model``. When loading, the
# ``.gempy`` extension must be included explicitly.

# %%
loaded_initial_model = gp.load_model(initial_model_path)
loaded_tilted_model = gp.load_model(tilted_model_path)

# %%
# Model definition vs. computed solution
# --------------------------------------
# As mentioned in the note at the top of this tutorial, a ``.gempy`` file
# preserves the model definition and the data required to reconstruct it, but
# not the computed ``Solutions`` object -- loaded models need to be computed
# again before their results are used.

# %%
# Before recomputing, we can check what the loaded model holds. The table
# compares the model we saved last (``geo_model``, already computed) with the
# model loaded from that file (``loaded_tilted_model``):

# %%
import pandas as pd


def describe(model):
    return {
        "active grids": model.grid.active_grids.name.replace("|NONE", ""),
        "kernel range": model.interpolation_options.kernel_options.range,
        "surface points": len(model.surface_points_copy.data),
        "orientations": len(model.orientations_copy.data),
        "solutions is None": model.solutions is None,
    }


pd.DataFrame({
    "geo_model": describe(geo_model),
    "loaded_tilted_model": describe(loaded_tilted_model),
})

# %%
# Everything that defines the model is equal. Only ``solutions`` differs: the
# loaded model has none yet.

# %%
gp.compute_model(loaded_initial_model)
gp.compute_model(loaded_tilted_model)

# %%
# Comparing the loaded models
# ---------------------------
# After recomputing, both loaded models can be visualized and used like any
# other gempy model. The initial saved model (``loaded_initial_model``) is still
# horizontal, while the second saved model (``loaded_tilted_model``) contains
# the tilted input data:

# %%
gpv.plot_2d(loaded_initial_model, direction='y', show_data=True)
gpv.plot_2d(loaded_tilted_model, direction='y', show_data=True)

# %%
# We can also inspect both loaded iterations in 3D:

# %%
gpv.plot_3d(loaded_initial_model, show_lith=True, show_boundaries=True, ve=None)
gpv.plot_3d(loaded_tilted_model, show_lith=True, show_boundaries=True, ve=None)

# %%
# Which file keeps what
# ---------------------
# Besides ``.gempy`` files, a model can be written as JSON, as a pickle, or
# exported as meshes and grids. They keep different parts of a model:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 32 17 17 17 17
#
#    * - Kept
#      - ``.gempy``
#      - JSON
#      - pickle
#      - exports
#    * - Input data with nuggets
#      - yes
#      - yes
#      - yes
#      - no
#    * - Groups, relations and fault relations
#      - yes
#      - yes
#      - yes
#      - no
#    * - Colours
#      - yes
#      - yes
#      - yes
#      - no
#    * - Interpolation options
#      - yes
#      - range, ``c_o``, octree levels, mesh extraction and evaluation options
#      - yes
#      - no
#    * - Grid extent and resolution
#      - yes
#      - dense grid only
#      - yes
#      - as the exported array or mesh
#    * - Extra grids (topography, sections, custom with segment names, centered)
#      - yes
#      - no
#      - yes
#      - no
#    * - Computed solutions
#      - no
#      - no
#      - yes
#      - yes, as results only
#    * - Loads back into GemPy
#      - ``gp.load_model``
#      - ``JsonIO.load_model_from_json``
#      - ``pickle.load``, same environment only
#      - no
#
# **.gempy** (``gp.save_model`` / ``gp.load_model``) is the format to save
# models with. It keeps the whole definition, including topography, sections,
# custom grids and the centered grid, but not the solutions. As noted above,
# compatibility across GemPy versions is not guaranteed.
#
# **JSON** (``JsonIO.save_model_to_json`` / ``JsonIO.load_model_from_json``,
# imported from ``gempy.modules.json_io``) is a readable way to exchange input data. It
# writes surface points with their nuggets, orientations as gradient vectors (polarity
# is written as 1), groups, relation types, fault relations, colours, the kernel range
# and ``c_o``, the evaluation options, and the extent and resolution of the dense grid.
# It does not write topography, sections, custom grids or the centered grid, and it
# fills an empty ``owner`` metadata field with ``GemPy Modeller``. A model that only has
# an octree grid, such as the one on this page, cannot be written to JSON: saving raises
# an ``AttributeError`` because there is no dense grid to describe. Because of these
# gaps, after loading a JSON file compare ``element.number_of_points`` and
# ``element.number_of_orientations`` with the original, and keep ``.gempy`` as the file
# you save models to. For the format, see the scripts in
# ``examples/tutorials/c_advanced/json_io`` of the GemPy repository.
#
# **pickle** keeps everything in memory, solutions included, but only loads in
# the same Python, GemPy and dependency versions (see below).
#
# **Exports** (meshes as ``.vtp``, ``.obj`` or ``.stl``; grids as ``.vti`` or
# ``.csv``) hold results only. They cannot be loaded back as a model. The
# how-to :ref:`sphx_glr_tutorials_h4_how_to_outputs_e05_export_formats.py` shows each
# export, and :doc:`/guides/data_model` explains what a ``GeoModel`` contains.

# %%
# Saving computed results instead
# --------------------------------
# As noted at the top of this tutorial, ``save_model`` does not preserve a
# model's computed ``Solutions`` -- only its definition. If recomputing a model
# is expensive, the in-memory model can instead be pickled directly with
# Python's built-in ``pickle`` module, computed solutions included.
#
# .. note::
#    This is not gempy-specific functionality. ``pickle`` is a general-purpose
#    Python serialization tool, and pickled files are highly sensitive to the
#    exact Python, gempy, and dependency versions (and even the operating
#    system) used to create them. A file pickled here may fail to unpickle in a
#    different environment, so treat this as a short-term convenience rather
#    than a durable storage format.

# %%
import pickle

pickled_model_path = "horizontal_tilted_model_solution.p"

with open(pickled_model_path, "wb") as f:
    pickle.dump(geo_model, f)

# %%
# Loading the pickle file back restores the model exactly as it was, including
# its computed solutions -- no ``compute_model`` call needed:

# %%
with open(pickled_model_path, "rb") as f:
    unpickled_model = pickle.load(f)

unpickled_model.solutions

# %%
# Remove the example files created by this tutorial:

# %%
Path(initial_model_path).unlink(missing_ok=True)
Path(tilted_model_path).unlink(missing_ok=True)
Path(pickled_model_path).unlink(missing_ok=True)

# sphinx_gallery_thumbnail_number = -1
