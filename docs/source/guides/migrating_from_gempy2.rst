Migrating from GemPy 2
======================

This page is for people who have GemPy 2 scripts and want to move them to
GemPy 3. It lists the old calls with their new equivalents, explains the
conceptual changes behind them, and shows how to load an input dataset that was
written for GemPy 2.

GemPy 3 keeps the modelling idea of GemPy 2: surface points and orientations
are interpolated into one scalar field per structural group, and the units are
read from those fields. What changed is the workflow, the function names, the
numerical backend and the package layout. For the release announcement see
`WhatsNewGemPy3.md <https://github.com/gempy-project/gempy/blob/main/WhatsNewGemPy3.md>`_.

.. note::

   GemPy 2 is not supported and is not developed further. This guide does not
   cover running it; it shows how to port your scripts and data to GemPy 3.

Terminology: older GemPy versions and some API names call a *structural group*
a "series" or a "stack" (for example ``map_stack_to_surfaces``). This page uses
"group". A *surface* is a boundary between two units. A *unit* is the rock
between surfaces. See :doc:`/guides/glossary` for the other terms.


What changed
------------

* **No interpolator step.** GemPy 2 compiled a Theano (later Aesara) graph with
  ``set_interpolator``. GemPy 3 has no compile step and no Theano or Aesara.
  The computation is done by the separate package ``gempy_engine``, on NumPy or,
  optionally, PyTorch. Because of this, PyMC models built on GemPy 2 do not carry
  over; probabilistic modelling is moving to ``gempy_probability``.
* **Plotting is a separate package.** ``gempy_viewer`` provides ``plot_2d``,
  ``plot_3d`` and the other plots. Import it next to ``gempy``.
* **Octrees instead of one dense grid.** By default the model is computed on an
  octree: a coarse grid that is refined only near the surfaces.
  ``refinement`` sets the number of levels. Surfaces are extracted as meshes by
  dual contouring. A dense regular grid is still available by passing
  ``resolution`` instead of ``refinement``.
* **The model keeps a valid state.** Data are held in a ``StructuralFrame``
  made of groups, and each group holds ``StructuralElement`` objects (the
  surfaces with their data). In GemPy 2 several tables (surfaces, series,
  surface points, orientations) had to be kept consistent by the user.
* **Computing returns solutions.** ``gp.compute_model`` returns a ``Solutions``
  object and also stores it as ``geo_model.solutions``.


Old call to new call
--------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - GemPy 2
     - GemPy 3
   * - ``gp.create_model(name)`` followed by ``gp.init_data(geo_model, extent, resolution, path_i=..., path_o=...)``
     - ``gp.create_geomodel(project_name=..., extent=..., refinement=..., importer_helper=gp.data.ImporterHelper(path_to_surface_points=..., path_to_orientations=...))``
       (keyword arguments only). ``gp.create_data_legacy`` still accepts the old
       ``path_i`` / ``path_o`` names, with a deprecation warning.
   * - ``gp.map_series_to_surfaces`` or ``gp.map_stack_to_surfaces``
     - ``gp.map_stack_to_surfaces(geo_model, mapping_object)``. The first entry
       of the dictionary is the youngest group.
   * - ``geo_model.set_is_fault([...])``
     - ``gp.set_is_fault(geo_model, [...])``. It also sets the
       default fault relations in ``geo_model.structural_frame.fault_relations``
       (the fault offsets every non-fault group listed after it, that is, the older groups).
   * - ``geo_model.set_fault_relation(matrix)``
     - ``gp.set_fault_relation(geo_model, matrix)``
   * - ``geo_model.add_surface_points(X, Y, Z, surface)``
     - ``gp.add_surface_points(geo_model, x=..., y=..., z=..., elements_names=...)``
   * - ``geo_model.add_orientations(X, Y, Z, surface, pole_vector=...)``
     - ``gp.add_orientations(geo_model, x=..., y=..., z=..., elements_names=..., pole_vector=...)``
       (or ``orientation=`` with azimuth, dip and polarity)
   * - ``geo_model.modify_surface_points`` / ``modify_orientations``
     - ``gp.modify_surface_points`` / ``gp.modify_orientations``
   * - ``gp.set_interpolator(geo_model, ...)``
     - Gone. There is no compile step. Backend, precision and GPU use are
       chosen with ``gp.data.GemPyEngineConfig`` (see below).
   * - ``gp.compute_model(geo_model, compute_mesh=True)``
     - ``gp.compute_model(geo_model)``. Meshes come from
       ``geo_model.interpolation_options.evaluation_options.mesh_extraction``
       (``True`` by default with ``create_geomodel``), not from a flag.
   * - ``geo_model.solutions.lith_block``
     - ``geo_model.solutions.raw_arrays.lith_block``
   * - ``geo_model.solutions.vertices`` and ``edges``
     - ``geo_model.solutions.dc_meshes``, a list of meshes with ``vertices``
       and ``edges``
   * - ``gp.plot_2d(geo_model)`` / ``gp.plot_3d(geo_model)``
     - ``gempy_viewer.plot_2d(geo_model)`` / ``gempy_viewer.plot_3d(geo_model)``
   * - ``gp.save_model`` / ``gp.load_model``
     - Same names, new ``.gempy`` format (see
       :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`). GemPy 3
       reads only ``.gempy`` files, so projects saved with GemPy 2 do not load
       with ``gp.load_model``. Use the CSV route in "Loading GemPy 2 input
       files" below.
   * - ``import theano`` or ``import aesara``; ``theano_optimizer``, ``compile_theano``
     - Remove. No equivalent is needed.

The left column shows the usual GemPy 2.x spelling; it varied between 2.x
releases (for example ``map_series_to_surfaces`` became ``map_stack_to_surfaces``),
so check it against the version you used.


A GemPy 2 script, rewritten
---------------------------

A typical GemPy 2 script, shown here for comparison only. It is not run, because
GemPy 3 does not provide these functions:

.. code-block:: python

   # GemPy 2 (illustrative only; does not run in GemPy 3)
   import gempy as gp

   geo_model = gp.create_model("simple_fault")
   gp.init_data(geo_model, [0, 2000, 0, 2000, 0, 750], [50, 50, 50],
                path_o="orientations.csv", path_i="points.csv")
   gp.map_stack_to_surfaces(geo_model, {"Fault_Series": "Main_Fault",
                                        "Strat_Series": ("Sandstone_2", "Siltstone",
                                                         "Shale", "Sandstone_1")})
   geo_model.set_is_fault(["Fault_Series"])
   gp.set_interpolator(geo_model, compile_theano=True)
   sol = gp.compute_model(geo_model, compute_mesh=True)
   gp.plot_2d(geo_model, cell_number=25)

The same model in GemPy 3. The data are the example files from the
``gempy_data`` repository, which are in the GemPy 2 CSV format:

.. code-block:: python

   import gempy as gp
   import gempy_viewer as gpv

   base = "https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/data/input_data/getting_started/"

   geo_model = gp.create_geomodel(
       project_name="simple_fault",
       extent=[0, 2000, 0, 2000, 0, 750],
       refinement=4,
       importer_helper=gp.data.ImporterHelper(
           path_to_surface_points=base + "simple_fault_model_points.csv",
           path_to_orientations=base + "simple_fault_model_orientations.csv",
           hash_surface_points="4cdd54cd510cf345a583610585f2206a2936a05faaae05595b61febfc0191563",
           hash_orientations="7ba1de060fc8df668d411d0207a326bc94a6cdca9f5fe2ed511fd4db6b3f3526",
       ),
   )

   gp.map_stack_to_surfaces(
       geo_model,
       {"Fault_Series": "Main_Fault",
        "Strat_Series": ("Sandstone_2", "Siltstone", "Shale", "Sandstone_1")},
   )
   gp.set_is_fault(geo_model, ["Fault_Series"])

   solutions = gp.compute_model(geo_model)
   gpv.plot_2d(geo_model, cell_number="mid", show_data=True)

``hash_*`` are optional. When a path is a URL, the file is downloaded and checked
against the hash if one is given. A local path is read as it is.

``extent`` is ``[xmin, xmax, ymin, ymax, zmin, zmax]``, as in GemPy 2.

Groups and relations
^^^^^^^^^^^^^^^^^^^^

``map_stack_to_surfaces`` moves the elements that were read from the CSV into
named groups. The order of the dictionary is the order of the groups, youngest
first. As in GemPy 2, the points of the surface named X lie on the base of
unit X. A new group has the relation ``ERODE``; ``set_is_fault`` changes the
relation of the named groups to ``FAULT``. The relations are ``ERODE``,
``ONLAP``, ``FAULT`` and ``BASEMENT``, stored in
``gp.data.StackRelationType``:

.. code-block:: python

   for group in geo_model.structural_frame.structural_groups:
       print(group.name, group.structural_relation)

.. code-block:: text

   Fault_Series StackRelationType.FAULT
   Strat_Series StackRelationType.ERODE

In GemPy 2 you called ``add_surfaces`` and ``set_series`` on tables. In GemPy 3
the elements are created from the surface names in the data you load or add, so
``map_stack_to_surfaces`` is usually the only step needed to define the groups
and their order. An element that is not named in the mapping stays in the group
it was created in.

Reading the result
^^^^^^^^^^^^^^^^^^

.. code-block:: python

   lith_block = geo_model.solutions.raw_arrays.lith_block   # unit ids on the regular grid
   meshes = geo_model.solutions.dc_meshes                    # one mesh per surface
   print(lith_block.shape, len(meshes), meshes[0].vertices.shape)

Unit ids in the block are consecutive integers. They can start at 2, because
a fault surface takes id 1 and does not appear in the block. The basement, when present,
gets the highest one. The ids that ``StructuralElement``
objects carry internally (``geo_model.structural_frame.element_id_name_map``)
are different: they are derived from the names and are not small consecutive
numbers.


Engine settings
---------------

What ``set_interpolator`` options such as ``dtype`` and ``theano_optimizer`` used
to control is now an engine configuration passed to ``compute_model``:

.. code-block:: python

   from gempy_engine.config import AvailableBackends

   config = gp.data.GemPyEngineConfig(
       backend=AvailableBackends.numpy,   # or AvailableBackends.PYTORCH
       dtype="float64",
   )
   solutions = gp.compute_model(geo_model, engine_config=config)

The numerical settings that GemPy 2 kept in ``geo_model.additional_data``
are split up. Kernel range, ``c_o`` and mesh options are in
``geo_model.interpolation_options``. Nuggets are stored per point, in the
``nugget`` field of the surface points and orientations tables. Set them with
``gp.add_surface_points(..., nugget=...)`` and
``gp.add_orientations(..., nugget=...)`` or with the ``modify_*`` functions.


Loading GemPy 2 input files
---------------------------

GemPy 2 projects kept their data in two CSV files: surface points
(``X, Y, Z, formation``) and orientations (``X, Y, Z, azimuth, dip, polarity,
formation``, or ``G_x, G_y, G_z`` instead of the three angles). GemPy 3 reads these
files with ``ImporterHelper``, as in the example above, without changes.

* A few common spellings are recognised and renamed: ``X``/``x``,
  ``formation``/``Formation``/``surface``, ``G_x``/``gradient_x``,
  ``azimuth``/``Azimuth`` and the matching ones for the other columns. If your columns are called something else,
  pass the names to ``ImporterHelper`` (``coord_x_name``, ``surface_name``,
  ``gx_name`` and the others).
* When the file has ``azimuth``, ``dip`` and ``polarity``, the gradient is
  computed from them. Otherwise the gradient columns are used.
* Extra columns (``series``, ``id``, a saved index) are ignored. The group
  of each surface is not read from the file: set it with
  ``map_stack_to_surfaces``. A GemPy 2 file with a ``series`` column therefore
  needs that mapping written out.
* ``pandas_reader_kwargs`` is passed to ``pandas.read_csv``, for example
  ``{"sep": ";"}``. The default separator is a comma.
* The GemPy 2 ``smooth`` (nugget) column is ignored on import. Set per-point
  nuggets again after loading.
* When a path is a URL, ``create_geomodel``
  prints ``Surface points hash: ...`` lines. This is harmless.

To read the tables without creating a model, use ``gp.data.SurfacePointsTable``
and ``gp.data.OrientationsTable``, which the model uses internally.
``gempy.API.io_API.read_surface_points`` and ``read_orientations`` return these
two tables for a CSV path.

Moving a GemPy 2 project
^^^^^^^^^^^^^^^^^^^^^^^^

``gp.load_model`` reads only ``.gempy`` files, so it cannot open a project that
was saved with GemPy 2. GemPy 2's ``save_model`` writes a folder of CSV tables
named ``<name>_surface_points.csv``, ``<name>_orientations.csv``,
``<name>_surfaces.csv``, ``<name>_series.csv``, ``<name>_faults.csv`` and
``<name>_faults_relations.csv``, among others. With GemPy 2's ``save_model`` and
its default ``compress=True`` the folder is replaced by ``<name>.zip`` in the working
directory, so unzip it first.

The surface points and orientations tables load with ``ImporterHelper`` as they
are, as shown above. The saved tables also carry the GemPy 2 rescaled
coordinates (``X_c``, ``Y_c``, ``Z_c``), an index column and a ``smooth``
column, and ``ImporterHelper`` ignores all of them. The group mapping, the
fault flags and the relations are not carried over, so rebuild them:

* Read the surface-to-group mapping from ``<name>_surfaces.csv`` (columns
  ``surface`` and ``series``) or from the ``series`` column of the surface
  points table. Leave out the ``basement`` row: GemPy 3 adds the basement itself.
* Read the group order and each group's relation from ``<name>_series.csv``
  (``order_series`` and ``BottomRelation``).
* Read the fault flags from ``<name>_faults.csv`` (``isFault``) and the fault
  relations matrix from ``<name>_faults_relations.csv``.

Then redo them with ``map_stack_to_surfaces`` (groups in order, youngest
first), ``set_is_fault`` and ``set_fault_relation``. None of these three sets
an onlap relation: for a group whose ``BottomRelation`` is ``Onlap``, set
``group.structural_relation = gp.data.StackRelationType.ONLAP`` on the
corresponding structural group.


Things that are gone or different
---------------------------------

* Theano and Aesara options, and the functions that compile or cache them.
* PyMC integration. Use ``gempy_probability``.
* The ``Project`` class and its many tables. Use
  ``GeoModel`` and ``geo_model.structural_frame``.
* ``gp.plot_*`` inside ``gempy``. Use ``gempy_viewer``.
* Rescaling options: the ``rescaling_factor`` option and the ``*_r`` columns
  are gone. GemPy 3 applies an internal transform and results are in the
  units of your data.

To continue, see :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py` for a
first model in GemPy 3 and :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`
for a walk through the new API. To load your tables again from CSV files, see
:ref:`sphx_glr_tutorials_first_steps_g07_your_own_data.py`. Questions that come up
often are answered in the :doc:`/guides/faq`.
