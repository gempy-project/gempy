Cheat sheet
===========

The calls used most often, grouped by task. Each entry is a short snippet
with a one-line explanation. The snippets share one model, so they run in
order as a single script. Terms such as *surface*, *unit* and *structural
group* are defined in the :doc:`/guides/glossary`.

Older pages and API names call a structural group a "series" or a "stack"
(for example ``map_stack_to_surfaces`` and ``series_n``). They mean the same
thing.

Imports and a small model
-------------------------

The snippets build one small model: three units (``A``, ``B``, ``C``) and one
vertical fault ``F`` at ``x = 500``. The data are written inline, so you can
paste the snippets as they are. Later sections build on earlier ones.

.. code-block:: python

   import numpy as np
   import gempy as gp
   import gempy_viewer as gpv

Create a model
--------------

Surface points and orientations go into tables. ``from_data_tables`` makes
one structural element per surface name, all in one structural group. A
structural element is one surface with its surface points and orientations.
``create_geomodel`` adds the extent and the grid. ``refinement`` is the
number of octree levels, so higher values give a finer result and a longer
run.

.. code-block:: python

   x = np.array([100, 400, 800, 100, 400, 800, 100, 400, 800, 500, 500, 500, 500])
   y = np.array([500, 500, 500, 500, 500, 500, 500, 500, 500, 200, 800, 200, 800])
   z = np.array([300, 300, 200, 500, 500, 400, 700, 700, 600, 200, 200, 800, 800])
   names = ['A'] * 3 + ['B'] * 3 + ['C'] * 3 + ['F'] * 4
   surface_points = gp.data.SurfacePointsTable.from_arrays(x=x, y=y, z=z, names=names)

   orientations = gp.data.OrientationsTable.from_arrays(
       x=np.array([200, 200, 200, 500]), y=np.array([500, 500, 500, 500]),
       z=np.array([300, 500, 700, 500]),
       G_x=np.array([0, 0, 0, 1]), G_y=np.zeros(4), G_z=np.array([1, 1, 1, 0]),
       names=['A', 'B', 'C', 'F'])

   frame = gp.data.StructuralFrame.from_data_tables(surface_points, orientations)
   geo_model = gp.create_geomodel(project_name='cheat_sheet', extent=[0, 1000, 0, 1000, 0, 1000],
                                  refinement=4, structural_frame=frame)

Data from CSV files use ``importer_helper`` instead of ``structural_frame``:
``gp.create_geomodel(extent=..., importer_helper=gp.data.ImporterHelper(path_to_surface_points=..., path_to_orientations=...))``.
This line is shown for reference and is not part of the script.

Add, edit and remove data
-------------------------

Names must match existing elements. Edits change the model definition, so
compute again afterwards. ``delete_surface_points`` and ``delete_orientations``
exist in the API but are not implemented yet.

.. code-block:: python

   gp.add_surface_points(geo_model, x=[900], y=[500], z=[600], elements_names=['C'])
   gp.add_orientations(geo_model, x=[900], y=[500], z=[600], elements_names=['C'],
                       pole_vector=[np.array([0, 0, 1])])
   gp.modify_surface_points(geo_model, slice=0, Z=310)   # move the first surface point
   geo_model.surface_points_copy.df.head()   # inspect the current points as a DataFrame

Structural groups and relations
-------------------------------

A group holds units that share one interpolated field. The first group is
the youngest. The relation is one of ``ERODE``, ``ONLAP``, ``FAULT`` and
``BASEMENT``. ``map_stack_to_surfaces`` assigns elements to groups, and
creates the groups it does not find.

.. code-block:: python

   gp.map_stack_to_surfaces(geo_model, {"Fault": "F", "Strata": ("C", "B", "A")})
   strata = geo_model.structural_frame.get_group_by_name("Strata")
   strata.structural_relation = gp.data.StackRelationType.ERODE   # or ONLAP, BASEMENT
   geo_model.structural_frame.structural_groups   # the groups, youngest first

Faults
------

``set_is_fault`` turns groups into faults and, by default, lets each fault
offset all older groups that are not faults. ``set_fault_relation`` sets the matrix
by hand: rows are the cutting groups and columns the groups they offset.

.. code-block:: python

   gp.set_is_fault(geo_model, ["Fault"])
   gp.set_fault_relation(geo_model, np.array([[0, 1], [0, 0]]))
   geo_model.structural_frame.fault_relations

Grids and topography
--------------------

Set grids before ``compute_model``. Each of the calls below makes its grid
active, so the next computation fills it. ``set_active_grid`` adds grids to the
active set, and ``reset=True`` replaces the set.

.. code-block:: python

   gp.set_topography_from_random(geo_model.grid, fractal_dimension=1.2,
                                 d_z=np.array([700, 900]), topography_resolution=np.array([30, 30]))
   gp.set_section_grid(geo_model.grid, {'cut': ([0, 100], [1000, 900], [60, 40])})
   gp.set_custom_grid(geo_model.grid, np.array([[250., 500., 400.], [750., 500., 400.]]))
   geo_model.grid.active_grids   # which grids the next compute fills

Other options are ``set_topography_from_file``, ``set_topography_from_arrays``
and ``set_centered_grid``.

Compute
-------

.. code-block:: python

   solutions = gp.compute_model(geo_model)

Plot in 2D
----------

``gpv.plot_2d`` draws a section of the regular grid. ``direction`` is
``'x'``, ``'y'`` or ``'z'`` and ``cell_number`` picks the slice.

.. code-block:: python

   gpv.plot_2d(geo_model)                                          # middle slice along y
   gpv.plot_2d(geo_model, direction='x', cell_number=5, show_data=False)
   gpv.plot_2d(geo_model, show_topography=True, section_names=['cut'])  # section and topography

Plot in 3D
----------

.. code-block:: python

   gpv.plot_3d(geo_model, show_data=True, show_topography=True)    # opens a PyVista window
   gpv.plot_3d(geo_model, show_lith=False, image=True)             # off screen, drawn as a static Matplotlib image

Access the results
------------------

The lithology block holds one unit id per cell. In octree mode it is the
dense regular grid at the finest octree level, with ``2**refinement`` cells
per axis (16 x 16 x 16 here), so it can be reshaped to
``geo_model.grid.regular_grid.resolution``. Ids count from the youngest
element, and the basement has the largest id. A fault has an id too, but it
does not appear in the block, so here ``np.unique(lith_block)`` gives 2 to 5.
More on octrees: :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`.

After ``compute_model``, each surface's mesh is stored on its element, in
model coordinates.

.. code-block:: python

   lith_block = geo_model.solutions.raw_arrays.lith_block             # unit id per cell
   lith_3d = lith_block.reshape(geo_model.grid.regular_grid.resolution)  # as a 3D array
   scalar_fields = geo_model.solutions.raw_arrays.scalar_field_matrix  # one row per group
   B = geo_model.structural_frame.get_element_by_name('B')
   vertices = B.vertices                                               # mesh vertices of B
   triangles = B.edges                                                 # triangle indices of B
   topography_lith = geo_model.solutions.raw_arrays.geological_map     # unit ids on the topography
   section_lith = geo_model.solutions.raw_arrays.sections              # unit ids on the section grid
   custom_lith = geo_model.solutions.raw_arrays.custom                 # unit ids at the custom points
   lith_3d.shape, scalar_fields.shape, vertices.shape, triangles.shape

Save and load
-------------

A saved ``.gempy`` file holds the model definition, not its solution.
Compute again after loading. GemPy prints a serialization warning on both
calls. This is expected, and ``.gempy`` files may not load in other GemPy
versions.

.. code-block:: python

   gp.save_model(geo_model, path='cheat_sheet_model.gempy')
   loaded_model = gp.load_model('cheat_sheet_model.gempy')
   gp.compute_model(loaded_model)

Export
------

GemPy has no single export call. Take the arrays from the solution and write
them with the tool you need.

.. code-block:: python

   np.save('cheat_sheet_lith_block.npy', lith_block)                           # volume
   np.savetxt('cheat_sheet_surface_vertices.csv', vertices, delimiter=',', header='x,y,z')
   np.savetxt('cheat_sheet_surface_triangles.csv', triangles, fmt='%d', delimiter=',')
   geo_model.surface_points_copy.df.to_csv('cheat_sheet_surface_points.csv', index=False)

See also
--------

* :doc:`/guides/data_model` for the data classes.
* :doc:`/guides/geological_relations` for relations between groups.
* :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` for a full walk-through.
* :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py` for grids.
* :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py` for saving and loading.
