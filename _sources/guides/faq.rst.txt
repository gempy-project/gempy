Frequently asked questions
==========================

Short answers to questions that come up often in the GemPy
`issues <https://github.com/gempy-project/gempy/issues>`_ and
`discussions <https://github.com/gempy-project/gempy/discussions>`_, with links to the
pages that go deeper. Terms such as *surface points*, *orientations* and *structural
group* are defined in the :doc:`glossary </guides/glossary>`.

Installation and hardware
-------------------------

Which Python version do I need?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GemPy declares support for Python 3.10, 3.11 and 3.12 (see ``setup.py``). Create a fresh
virtual environment for it. Many installation problems reported on GitHub come from
mixed environments, not from GemPy itself. See :doc:`/installation`.

What do I install: ``gempy``, ``gempy[base]`` or ``gempy-viewer``?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``pip install gempy`` installs the core with minimal dependencies and no plotting.
``pip install gempy[base]`` also installs ``gempy-viewer`` (imported as
``gempy_viewer``, the plotting package) and ``pandas``. ``gempy[opt]`` installs
everything in ``base`` plus ``gempy_plugins`` (property estimation, topology and volume
meshes) and ``gstools``. Neither extra installs ``pyvista``, which 3D plots need, so
install it yourself. See :ref:`optional_plugins`.

``import gempy_viewer`` fails, or a plot does not appear. What do I check?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

First confirm that ``gempy_viewer`` is installed in the same environment as the
interpreter or notebook kernel you run (``python -m pip list``). Then check that
``pyvista`` is installed if the plot is 3D. If it still fails, open a discussion (see
`Where do I ask for help?`_) and include the full traceback and the output of
``python -m pip list``.

Does GemPy use my GPU?
^^^^^^^^^^^^^^^^^^^^^^

Not by default. The default backend runs on the CPU. To use a GPU, install PyTorch with
CUDA support, then ask for it in the engine configuration:

.. code-block:: python

    import gempy as gp

    config = gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.PYTORCH,
        use_gpu=True,
    )
    gp.compute_model(geo_model, engine_config=config)

Check that PyTorch sees the device first: ``torch.cuda.is_available()`` must return
``True``. The default for ``use_gpu`` can also be set with the environment variable
``GEMPY_USE_GPU=True``, which is read once when ``gempy`` is imported, so set it before
the import. ``use_gpu=True`` with the NumPy backend is ignored unless ``pykeops`` is
enabled, so switch to the PyTorch backend as above. If no GPU is available, the call can raise a ``RuntimeError``, unless you set
``GEMPY_GPU_FALLBACK=True``, which makes GemPy print a message and compute on the CPU
instead. ``GemPyEngineConfig(dtype="float32")`` (also what the GemPy server uses) is
faster and lighter on memory but less accurate than the default float64 (see
:doc:`/numerical_robustness`).

PyTorch can be faster than NumPy, mainly for larger models and on a GPU, but it depends
on the model and the machine. Time a single ``gp.compute_model`` call with each backend on your model before
you commit to one. PyTorch is also what you need for gradients
(:ref:`sphx_glr_tutorials_c_advanced_e05_gradients_and_pytorch.py`).

Data, units and coordinates
---------------------------

What units does GemPy use?
^^^^^^^^^^^^^^^^^^^^^^^^^^

GemPy has no units. It works with the numbers you give it and does not convert or label units.
Use one consistent length unit (metres is the usual choice) for the extent, the surface
points and the grid. Orientations are the exception: they are angles or a gradient
vector, so they carry no length unit. Anything derived from the model, such as a
volume, is in the unit you put in. The exception is the gravity computation, which
assumes coordinates in metres and densities in g/cm3 and returns microGal, so
coordinates in km give a wrong result
(:ref:`sphx_glr_tutorials_c_advanced_b02_gravity.py`).

Which coordinate system should I use? Can I use UTM coordinates?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GemPy does not know about coordinate reference systems. X and Y are east and north in
whatever projected system your data uses, and Z is elevation. Projected coordinates
such as UTM work: GemPy keeps the transform (``geo_model.input_transform``) that
centres and rescales the input before it is interpolated, and it maps the results back.
Use a projected system in metres, not latitude and longitude in degrees. The grid and
the data must be in the same system.

Why is my model upside down, or why are my sections inverted in Z?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Z is elevation, and it increases upwards. Depth below the surface is a negative Z. Data
logged as positive depth (a borehole at 50 m depth) has to be negated, and the extent
has to match. An extent of ``[0, 780, -200, 200, -582, 0]`` models from 582 m below a
reference level up to that level. Borehole data with positive depth values and an extent
with negative ones is a common cause of empty or inverted models.

Why do I need orientations?
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Surface points say where a surface is. They do not say which way it dips, nor which
side is the younger unit. Orientations give the dip of the surface at a point as a
gradient vector, which is the information the interpolation needs for the dip and for
the order of the units. GemPy checks this before it computes: a group
with surface points but no orientations raises a ``ModelValidationError`` with the reason
``missing_orientations``. One orientation per group is the minimum. Add more where the
dip changes, for example on the limbs of a fold. The data model is explained in
:ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

Do surface points mark the top or the bottom of a unit?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The bottom: surface points mark the base of a unit. If you have the top of a unit, for
example for an intrusion, use an inverted orientation (see
:ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`).

Why does the model contain a unit I never defined?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GemPy adds a ``basement`` element below the last surface of the last group. It fills
the rock under your lowest surface. It does not appear in the list of elements you
pass in, but it does appear in the computed model, so a model with two surfaces has
three unit ids. To recolour it, set ``StructuralFrame.basement_color``.

How do the values in the lithology block map to my units?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ids count the elements of the structural frame from 1 in frame order (youngest
first), fault elements included. A fault's id never appears in the block, because a
fault has no volume. The last id is the basement. The ids in the result are a counter, not the
element ids you see on the elements (those come from the names).
See :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

How do I model a fault, an unconformity or an onlap?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each *structural group* has a relation to the groups below it: ``erode``, ``onlap`` or
``fault``, plus ``basement`` for the last one. The youngest group is first. Put a fault
in its own group, mark that group as a fault, and place it above the groups it offsets.
Older pages and API names call a group a "series" or a "stack"; ``map_stack_to_surfaces``
is the function that assigns units to groups. The three video tutorials build a layered
model, a fault and an onlap:
:ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_1.py`,
:ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_2_faults.py` and
:ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_3_onlap.py`.

My faults do not cut the units, or two input points disagree. What can I check?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Check the group order (the fault group must be above the groups it should cut), the
fault relations, and that the units are in the groups you think. Then check the input.
A field cannot have two dips at one place, so two orientations at the same location,
or close orientations that disagree, make the model fragile. Surface points that lie
very close to a fault surface can also flip cells in float32. These effects, and what
to do about them, are in :doc:`/numerical_robustness`.

How do I add topography?
^^^^^^^^^^^^^^^^^^^^^^^^

Set it on the grid with one of the ``gp.set_topography_from_*`` functions (random,
file, arrays or a ``subsurface`` structured grid). See the topography part of
:ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.

Speed and memory
----------------

My model is too slow. What do I change first?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Cost grows with the number of cells the engine evaluates, and with the number of input
points. In order of effect:

* Lower ``refinement`` in ``gp.create_geomodel`` while you build the model, and raise
  it for the final mesh. With a regular grid, lower ``resolution`` instead.
  Refinement and resolution are explained in
  :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` and
  :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`.
* If you only need the lithology volume, skip the meshes:
  ``geo_model.interpolation_options.evaluation_options.mesh_extraction = False``.
* Thin out input points that are redundant. Nearly coincident points add cost and can
  make the model fragile (see :doc:`/numerical_robustness`).
* Try the PyTorch backend, on a GPU if you have one (see above).

Time one compute call at a low refinement first, and scale up from there.

The computation runs out of memory. What can I do?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Memory also scales with the number of cells, so the same steps apply: lower the
refinement or the resolution, and turn off mesh extraction if you do not need surfaces.
On a GPU the device memory is the limit, so a large model may have to run on the CPU,
which can use system memory instead. How the octree grows level by level, and what each
level costs, is shown in :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`.

Can I run many models for uncertainty analysis?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, but each sample is a full model computation, so keep each one small. GemPy v3 no
longer supports PyMC. Probabilistic modelling lives in the separate ``gempy_probability``
package, and the PyTorch backend gives you gradients through a model
(:ref:`sphx_glr_tutorials_c_advanced_e05_gradients_and_pytorch.py`).

Saving and exporting
--------------------

How do I save and load a model?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``gp.save_model(geo_model, path="name")`` writes a ``.gempy`` file, and
``gp.load_model("name.gempy")`` reads it back. The file holds the model definition, not
the computed solution, so call ``gp.compute_model`` after loading. The format is still
in development and is not guaranteed to be compatible across GemPy versions. See
:ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`.

How do I export surfaces or volumes to other software?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GemPy has no single export function. After ``gp.compute_model``, the mesh of each
surface is on its structural element as ``element.vertices`` and ``element.edges``
(triangle indices), and the lithology block is a NumPy array in
``geo_model.solutions.raw_arrays.lith_block``. From there you write the format you need
with the library for it. The page :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py`
writes the surfaces to ``subsurface``'s ``.le`` format, to VTK through ``pyvista``, and
to OMF, and reads each file back. Mesh quality, watertight surfaces and tetrahedral meshes are in
:ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py` and
:ref:`sphx_glr_tutorials_d_meshing_c03_watertight_and_joint_meshes.py`. A model for MODFLOW 6 is built in
:ref:`sphx_glr_tutorials_c_advanced_i09_meshes_to_modflow.py`.

Can GemPy write a raster, such as a GeoTIFF?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Not directly. Evaluate the model on the grid you want, for example a topography or a
section grid, and write the array with a raster library such as ``rasterio``.

GemPy 2 and GemPy 3
-------------------

What changed between GemPy 2 and GemPy 3?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GemPy 3 is a rework of the API and the engine. The Theano and Aesara backend was
replaced by NumPy with optional PyTorch. The computation moved to the ``gempy_engine``
package, the plots to ``gempy_viewer``, and the optional workflows to ``gempy_plugins``.
Models are computed on an octree and meshed with dual contouring. Several function and
class names changed. See `What's New in GemPy v3
<https://github.com/gempy-project/gempy/blob/main/WhatsNewGemPy3.md>`_.

Can I still run my GemPy 2 code?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, with ``gempy_legacy``, the GemPy 2 code in its own package
(https://github.com/gempy-project/gempy_legacy). The core team does not add features
to it. New work should use GemPy 3, and the tutorials in this documentation are written
for it. Old scripts need changes: GemPy 2 created a model with ``create_model`` and
``init_data``, GemPy 3 uses ``gp.create_geomodel``.

Citing and help
---------------

How do I cite GemPy?
^^^^^^^^^^^^^^^^^^^^

The repository's `CITATION.cff
<https://github.com/gempy-project/gempy/blob/main/CITATION.cff>`_ asks for the 2019
paper by de la Varga, Schaaf and Wellmann, "GemPy 1.0: open-source stochastic geological
modeling and inversion", Geoscientific Model Development, https://doi.org/10.5194/gmd-12-1-2019.
Also state the GemPy version you used (``gp.__version__``) and, if you use them, the
``gempy_engine``, ``gempy_viewer`` and ``gempy_plugins`` versions. A Zenodo DOI for the
software itself is linked from the README of the repository.

Where do I ask for help?
^^^^^^^^^^^^^^^^^^^^^^^^

Use the `GitHub discussions <https://github.com/gempy-project/gempy/discussions>`_ for
questions about how to use GemPy. Use the `issue tracker
<https://github.com/gempy-project/gempy/issues>`_ for bugs and feature requests. Search
both first. A good report contains the GemPy version, the Python version and
operating system, the code that fails, the full error message, and, when you can share
it, a small version of your input data.
