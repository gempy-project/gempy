The GemPy data model
====================

A GemPy model is a tree of objects. The root is a ``GeoModel``. It holds the geology
(the structural frame), the grid to evaluate on, the interpolation options, a coordinate
transform for the input data, and, after computing, the solutions. This page walks
through that tree, says which object to use for which task, and shows where each result
ends up. Terms such as *surface*, *unit* and *group* are defined in :doc:`/guides/glossary`.

The map
-------

The figure shows what a ``GeoModel`` holds. The comment on the right of each
branch says what it is for: ``structural_frame``, ``grid`` and ``interpolation_options``
are what you set; ``input_transform`` and ``solutions`` are derived.

.. code-block:: text

   GeoModel
   |
   |-- structural_frame : StructuralFrame            what you describe
   |     `-- structural_groups : [StructuralGroup, ...]   first entry = youngest
   |           |-- name, structural_relation (erode, onlap, fault, basement)
   |           `-- elements : [StructuralElement, ...]
   |                 |-- name, id, color, is_active
   |                 |-- surface_points : SurfacePointsTable
   |                 `-- orientations   : OrientationsTable
   |
   |-- grid : Grid                                   where to evaluate
   |     `-- octree grid (default) or dense grid, plus optional
   |         topography, sections, custom and centered grids
   |
   |-- interpolation_options : InterpolationOptions  how to interpolate
   |     `-- kernel_options, evaluation_options, ...
   |
   |-- input_transform : Transform                   how data is rescaled
   |
   `-- solutions : Solutions                         what GemPy derives
         |-- raw_arrays  : RawArraysSolution  (lith_block, scalar_field_matrix, ...)
         |-- octrees_output : [OctreeLevel, ...]  (one per octree level)
         `-- dc_meshes   : [DualContouringMesh, ...]  (one per exported surface)

   structural_frame.structural_elements also lists a basement element, which GemPy
   adds at the end. It has no input data and no mesh.

``GeoModel`` is a Pydantic model. The engine (``gempy_engine``) works on its own
dataclasses; when you call ``gp.compute_model`` GemPy converts the tree above into them
and stores the answer back in ``geo_model.solutions``.

Older pages and API names call a structural group a *series* or a *stack*
(``map_stack_to_surfaces`` has a ``set_series`` keyword). They are the same thing.

A model to look at
------------------

The rest of the page uses one small model: three horizontal units, built from arrays so
that nothing has to be downloaded. A table of surface points and a table of orientations
go into a ``StructuralFrame``, and ``create_geomodel`` adds the grid and the options.

.. code-block:: python

   import numpy as np
   import gempy as gp

   points = gp.data.SurfacePointsTable.from_arrays(
       x=np.array([100.0, 500.0, 900.0, 200.0, 600.0, 800.0, 300.0, 500.0, 700.0]),
       y=np.array([200.0, 800.0, 500.0, 700.0, 300.0, 600.0, 400.0, 900.0, 100.0]),
       z=np.array([700.0] * 3 + [500.0] * 3 + [300.0] * 3),
       names=["top"] * 3 + ["middle"] * 3 + ["bottom"] * 3,
   )
   orientations = gp.data.OrientationsTable.from_arrays(
       x=np.array([500.0, 500.0]),
       y=np.array([500.0, 500.0]),
       z=np.array([600.0, 400.0]),
       G_x=np.zeros(2), G_y=np.zeros(2), G_z=np.ones(2),
       names=["top", "middle"],
       name_id_map=points.name_id_map,  # see "IDs and names" below
   )
   frame = gp.data.StructuralFrame.from_data_tables(points, orientations)
   geo_model = gp.create_geomodel(
       project_name="data_model_demo",
       extent=[0, 1000, 0, 1000, 0, 1000],
       refinement=4,
       structural_frame=frame,
   )
   # from_data_tables puts every element in one group, in name order.
   # Say which elements form which group, youngest first:
   gp.map_stack_to_surfaces(geo_model, {"Strat": ("top", "middle", "bottom")})

``extent`` is ``[x_min, x_max, y_min, y_max, z_min, z_max]``. ``refinement=4`` asks for
four octree levels (see the grid section below).

Frame, groups and elements
--------------------------

``StructuralFrame`` is the list of groups. A ``StructuralGroup`` is a set of elements that
share one scalar field and one relation to the groups above it. A ``StructuralElement`` is
one surface with its input data. Walk the tree to see what you have:

.. code-block:: python

   for group in geo_model.structural_frame.structural_groups:
       print(group.name, group.structural_relation, [e.name for e in group.elements])

   element = geo_model.structural_frame.get_element_by_name("middle")
   print(element.name, element.number_of_points, element.number_of_orientations)

The order of ``structural_groups`` matters: the first group is the youngest. ``structural_relation`` is a ``gp.data.StackRelationType``: ``ERODE``
(the default: the group cuts the older ones), ``ONLAP``, ``FAULT``, or ``BASEMENT``. Faults
are set with ``gp.set_is_fault`` and ``gp.set_fault_relation``.
GemPy also has a ``NULL_SPACE`` relation, which marks void rather than rock; it is
not covered here.

Inside a group the elements are ordered by their scalar-field value after each
computation, so the order in ``group.elements`` can change when you compute. Look
elements up by name (``get_element_by_name``), not by position.

The tables
----------

Each element owns two tables of its input data. They are plain NumPy structured arrays
with some helpers around them.

.. code-block:: python

   print(element.surface_points.data.dtype.names)  # ('X', 'Y', 'Z', 'id', 'nugget')
   print(element.surface_points.xyz)               # N x 3 array
   print(element.orientations.grads)               # M x 3 array of gradient vectors

An orientation is a gradient vector ``(G_x, G_y, G_z)`` that points up out of the
surface for a horizontal contact, not a dip and azimuth pair. ``OrientationsTable.from_arrays`` takes the gradient components. The ``nugget`` column
is the per-point noise term of the interpolator.

Use the tables only to *read* data. To change it, go through the API so that the model
stays consistent: ``gp.add_surface_points`` and ``gp.add_orientations`` take the model and an element name.
``gp.modify_surface_points`` and ``gp.modify_orientations`` select rows with ``slice``
(``modify_surface_points`` can also filter by ``elements_names``). Deleting single points
is not implemented; ``gp.remove_element_by_name`` removes a whole element.
``gp.add_orientations`` also accepts ``orientation=(azimuth, dip, polarity)`` and converts
it to a gradient.

IDs and names
-------------

Every element has a ``name`` (a string you choose) and an ``id`` (an integer). The tables
store the id, not the name, in their ``id`` column, and keep a ``name_id_map`` to go
between them.

.. code-block:: python

   print(geo_model.structural_frame.element_name_id_map)
   print(element.id, points.name_id_map["middle"])      # the same number

The id is derived from the name by ``from_arrays``: the index of the name in the sorted unique names of that table, times 10**8, plus a
hash of the name. Two things follow.

* The same surface can have different ids in two separate tables. The id includes the
  position of the name in that table, so ``"top"`` gets a different id in a table that holds
  only ``"top"``. ``StructuralFrame.from_data_tables`` therefore matches points and
  orientations by name, and warns about orientations that have no surface points. If you
  compare ids yourself, pass the ``name_id_map`` of the first table to the second, as in the
  example above. The
  ``gp.data.ImporterHelper`` path (``create_geomodel(importer_helper=...)``) shares the map for you.
* Do not store ids in your own files. They depend on the order of names in the table.
  Names are the stable handle; use ``get_element_by_name`` and
  ``frame.element_name_id_map`` to translate.

The ``lith_block`` in the solution uses a third numbering, covered under "Where the results
live". It is neither the name nor this id.

Grid
----

``geo_model.grid`` says where the model is evaluated. ``create_geomodel`` builds an
octree grid by default (the number of levels is ``refinement``) or a dense regular grid
if you pass ``resolution``. You can switch on more grids: topography, cross sections,
custom points, and a centered grid for geophysics. See :doc:`/meshing_and_field_queries` and
the grids tutorial :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.

.. code-block:: python

   print(geo_model.grid.extent, geo_model.grid.active_grids)

Interpolation options
---------------------

``geo_model.interpolation_options`` holds how GemPy interpolates and evaluates. The two
parts you meet first are ``kernel_options`` (for example the ``range`` of the kernel) and
``evaluation_options`` (for example the number of octree levels and whether meshes are
extracted). Change a value in place before you compute:

.. code-block:: python

   options = geo_model.interpolation_options
   print(options.kernel_options.range, options.evaluation_options.number_octree_levels)
   options.kernel_options.range = 2.0

Input transform
---------------

GemPy does not interpolate in model units. ``geo_model.input_transform`` is a ``Transform``
(``position``, ``rotation``, ``scale``) that centers and scales the input data
before it goes to the engine. It
is computed from the input data when the model is created. It does not stretch the axes
unless you ask for it with ``update_transform(gp.data.GlobalAnisotropy.CUBE)``.

.. code-block:: python

   print(geo_model.input_transform.position, geo_model.input_transform.scale)

Results are converted back for you: element meshes and ``regular_grid_coordinates`` are in
model units. The octree and the raw ``dc_meshes`` are in the transformed space; see below.
The transform is not refreshed when you add points outside the original data range. Call
``geo_model.update_transform()`` after such changes. Called without an argument it resets the anisotropy to ``NONE``, so pass ``gp.data.GlobalAnisotropy.CUBE`` again if the model used it.

Where the results live
----------------------

``gp.compute_model(geo_model, config)`` runs the engine and returns a ``Solutions``
object. The same object is stored in ``geo_model.solutions``. A ``config`` is optional;
this one forces the NumPy backend on the CPU.

.. code-block:: python

   config = gp.data.GemPyEngineConfig(
       backend=gp.data.AvailableBackends.numpy, dtype="float64", use_gpu=False
   )
   solutions = gp.compute_model(geo_model, config)
   print(solutions)   # Solutions(4 Octree Levels, 3 DualContouringMeshes)

Raw arrays: volumes
~~~~~~~~~~~~~~~~~~~

``solutions.raw_arrays`` has the arrays on the final grid: ``lith_block`` (a unit number
per cell), ``scalar_field_matrix`` (one scalar field per group, one row each), the fault
block, and the gradient. The octree is flattened to a regular grid of
``solutions.block_solution_resolution`` cells for these arrays.

.. code-block:: python

   raw = solutions.raw_arrays
   resolution = solutions.block_solution_resolution
   lith = raw.lith_block.reshape(resolution)
   print(resolution, np.unique(lith))     # [16 16 16] [1 2 3 4]
   print(lith[0, 0, :])                   # a column, from the bottom up
   print(raw.scalar_field_matrix.shape)   # (number of groups, number of cells)

The unit numbers run 1, 2, 3 in the order of ``structural_elements`` (youngest group
first), and the basement gets the next number. So number ``k`` is
``geo_model.structural_frame.structural_elements[k - 1]``; here 1 is ``top`` and 4 is the
basement. Null-space groups own no number. Use
``structural_elements_filtered`` if your model has any. The array is ordered with z
changing fastest, which is what ``reshape(resolution)`` assumes.

Meshes: surfaces
~~~~~~~~~~~~~~~~

Each exported surface is a ``DualContouringMesh``, in ``solutions.dc_meshes``. Those are in
the transformed space. For plotting and export, use the copy on the element, which is in
model units:

.. code-block:: python

   print(len(solutions.dc_meshes), solutions.dc_meshes[0].vertices.shape)
   for element in geo_model.structural_frame.structural_elements[:-1]:   # skip basement
       print(element.name, element.vertices.shape, element.vertices[:, 2].mean().round(1))

``element.vertices`` and ``element.edges`` (the triangles) are filled for every element
that has a mesh; the basement has none. ``element.scalar_field_at_interface`` is the value
of its group's scalar field on the surface.

Octrees: the evaluation levels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``solutions.octrees_output`` is a list with one ``OctreeLevel`` per level. Level 0 is the
coarse root. The first levels (up to
``evaluation_options.octree_min_level``, 2 by default) are refined everywhere. After that,
a level splits only the cells whose corners see a contact, plus some neighbours that keep
the mesh closed. The last
level holds the cells that become the block and the meshes. Each level has its ``grid``
(cell centres, in transformed coordinates) and the interpolation ``outputs`` per group.

.. code-block:: python

   print(len(solutions.octrees_output))
   print(solutions.octrees_output[-1].grid.octree_grid.values.shape)

:ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py` explains the refinement itself.

What compute_model changes
--------------------------

``gp.compute_model`` does more than return the solutions. Knowing what it touches
matters when you edit a model after computing it.

What it does, in order:

* It calls ``geo_model.validate()`` first, unless you pass ``skip_validation=True``.
* It sets the engine backend (NumPy or PyTorch, device and dtype) for the whole Python
  process, from the ``GemPyEngineConfig`` you pass or from the defaults of
  ``GemPyEngineConfig()`` if you pass none.
* It keeps the engine input as ``geo_model.taped_interpolation_input``.
* It replaces ``geo_model.solutions`` and returns the same object.
* On every element it sets ``scalar_field_at_interface``, clears ``vertices``, ``edges``
  and ``mesh``, and fills them again from the new meshes.
* It reorders the elements inside each group by scalar-field value, so ``group.elements``
  and the ``lith_block`` numbers can change order. Look elements up by name.
* It refreshes the context that ``gp.evaluate_fields`` and ``gp.prepare_field_evaluator``
  use (see :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`).

What it does not change: the input data, the grid, the interpolation options and
``input_transform``. After adding data outside the original range, call
``geo_model.update_transform()`` yourself. One related detail: reading
``geo_model.interpolation_options`` sets ``block_solutions_type`` from the grids that
are active at that moment.

The reverse also holds: editing the model does not refresh the results. After a
modification ``geo_model.solutions`` is still the old object.

.. code-block:: python

   old = geo_model.solutions
   gp.modify_surface_points(geo_model, slice=0, Z=750.0)
   print(geo_model.solutions is old)  # True: recompute before reading results or plotting
   solutions = gp.compute_model(geo_model, config)
   print(geo_model.solutions is old)  # False

:ref:`sphx_glr_tutorials_first_steps_n14_editing_a_model.py` shows the edit and
recompute loop, and :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py` shows how
to read what comes out.

``gp.compute_model_at`` has a side effect of its own. It replaces the custom grid with
your points and switches off every other grid, including the octree. The next
``gp.compute_model`` then gives an empty ``lith_block`` (shape ``(0,)``). Restore the
default with:

.. code-block:: python

   gp.set_active_grid(geo_model.grid, [gp.data.Grid.GridTypes.OCTREE], reset=True)

The grid types are explained in :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.
To query the field at many points without touching the grids, use the field queries
in :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`.

Which object for which task
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Task
     - Object or function
   * - Add or move data points
     - ``gp.add_surface_points``, ``gp.modify_surface_points``, ``gp.add_orientations``, ``gp.modify_orientations``
   * - Create groups and decide which units belong together
     - ``gp.map_stack_to_surfaces``, ``gp.add_structural_group``
   * - Make a group a fault or change what it offsets
     - ``gp.set_is_fault``, ``gp.set_fault_relation``
   * - Change the extent or resolution, or add topography or sections
     - ``geo_model.grid`` (``Grid.set_octree_grid_by_levels`` or assigning ``grid.dense_grid``), or rebuild with ``gp.create_geomodel``
   * - Change the kernel range or the number of octree levels
     - ``geo_model.interpolation_options``
   * - Refresh the scaling after the data changed
     - ``geo_model.update_transform()``
   * - Compute
     - ``gp.compute_model(geo_model, config)``
   * - Read a unit per cell
     - ``geo_model.solutions.raw_arrays.lith_block``
   * - Read a surface as a mesh
     - ``element.vertices`` and ``element.edges``
   * - Read the evaluation levels
     - ``geo_model.solutions.octrees_output``
   * - Plot
     - ``gempy_viewer`` (``gpv.plot_2d``, ``gpv.plot_3d``)

Next steps
----------

* :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py` saves the definition of a model.
  The solution is not saved, so recompute after loading.
* :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` covers the grid types in detail.
* :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py` explains the octree levels.
