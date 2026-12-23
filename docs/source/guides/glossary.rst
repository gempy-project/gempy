Glossary
========

Short definitions of the terms used across the GemPy documentation. Each entry links to
the page that explains it in depth.

.. glossary::

   anisotropy
      Direction-dependent behaviour: a property reaches farther in one direction than in
      another, for example along the layering rather than across it. This is an optional,
      advanced feature. See
      :ref:`sphx_glr_tutorials_b_fundamentals_g07_micro_anisotropy.py` and
      :ref:`sphx_glr_tutorials_e_geological_space_b02_local_anisotropy_maps.py`.

   azimuth
      See :term:`orientation`.

   basement
      A group relation for the last (oldest) group of the frame, which fills the space the
      younger groups leave. See :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   cokriging
      Interpolation that uses two kinds of data at once, here the surface points and the
      orientations. See :doc:`/numerical_robustness`.

   custom grid
      See :term:`grid`.

   dip
      See :term:`orientation`.

   dual contouring
      The method GemPy uses to extract surface meshes (vertices and triangles) from the
      computed scalar field. See :ref:`sphx_glr_tutorials_d_meshing_b02_surface_meshes.py`.

   erode
      A group relation: the group cuts off the older groups below it where their
      boundaries would cross. See :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   extent
      The bounding box of the model, ``[xmin, xmax, ymin, ymax, zmin, zmax]``. The
      interpolation and the plots cover this volume. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   fault
      A surface that offsets the groups it cuts. A fault goes in its own group and
      must be younger than the groups it affects. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` and
      :ref:`sphx_glr_tutorials_c_advanced_f06_finite_faults.py` for faults of limited
      extent.

   fault relations
      A boolean matrix on the :term:`structural frame` that records which groups each
      fault offsets (``geo_model.structural_frame.fault_relations``). See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   GeoModel
      The object that holds a whole model: structural frame, grid, interpolation options
      and, after computing, the solutions. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py` and
      :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`.

   grid
      The finite set of 3D points at which GemPy evaluates the scalar field. A model can
      hold several grid types at once; ``geo_model.grid.active_grids`` lists those in
      use. See :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.

      Regular grid
         A fixed voxel grid over the extent, with the number of cells set by the
         :term:`resolution`.

      Octree grid
         A grid refined only where needed. See :term:`octree`.

      Custom grid
         Points you provide yourself, for example well locations.

      Section grid
         Points on one or more vertical cross-sections, for 2D section plots.

      Topography grid
         Points on the land surface, used to compute the geological map.

      Centered grid
         An irregular grid whose cells are concentrated around chosen points; it suits
         forward physics such as gravity, where a source's influence falls off with
         distance.

   group
      See :term:`structural group`.

   interpolation options
      The settings of the interpolation, held in ``geo_model.interpolation_options``:
      kernel options (such as the :term:`range`), evaluation options (such as the number
      of octree levels) and others. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   lithology block
      The array of unit IDs, one per grid cell, that results from computing a model on
      the regular or octree grid. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   nugget
      A small value added to the diagonal of the interpolation's covariance matrix. It
      expresses how uncertain each measurement is: a larger nugget lets the surface pass
      farther from that point or orientation. See :doc:`/numerical_robustness`.

   octree
      A tree that splits a cell into eight smaller cells, so that a grid can be fine
      near the surfaces and coarse elsewhere. See
      :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`.

   onlap
      A group relation: the group lies on top of the older groups below it and does not
      cut them, as sediment filling a paleo-relief. See
      :ref:`sphx_glr_tutorials_a_getting_started_video_tutorial_model_3_onlap.py`.

   orientation
      A measurement of the dip of a surface at a point. It constrains the gradient of
      the :term:`scalar field` there. It can be given as *dip* (the angle of steepest
      descent from horizontal), *azimuth* (the compass direction in which the surface
      dips) and *polarity* (``1`` or ``-1``, which sets which way the pole points), or
      directly as a *pole vector*, the normal to the surface. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   polarity
      See :term:`orientation`.

   pole vector
      See :term:`orientation`.

   range
      The length scale of the interpolation kernel
      (``interpolation_options.kernel_options.range``). It sets how far the influence of
      a data point reaches. See :doc:`/numerical_robustness`.

   refinement
      The number of octree levels (the ``refinement`` argument of
      :func:`gempy.create_geomodel`). Each added level can halve the cell size near
      surfaces. The argument is ignored when ``resolution`` is passed to
      :func:`gempy.create_geomodel`, which builds a regular (dense) grid instead. See
      :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`.

   resolution
      The number of cells of the regular grid along x, y and z, for example
      ``[20, 20, 20]``. See :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`.

   scalar field
      A function of position, computed for each group, whose value changes steadily
      across the layering. Surfaces are its isosurfaces and the units are the intervals between
      them. See :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   series
      Older name for a :term:`structural group`.

   solutions
      The results of computing a model, held in ``geo_model.solutions``: the lithology
      block, the scalar fields and the extracted meshes. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   stack
      Older name for a :term:`structural group`; it survives in API names such as
      ``map_stack_to_surfaces``.

   structural element
      One surface (or fault surface) with its surface points and orientations; it also names the
      unit that surface bounds. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   structural frame
      The ordered list of structural groups that makes up the geology of a model
      (``geo_model.structural_frame``). See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   structural group
      A set of structural elements that share one scalar field and one relation to the
      older groups (erode, onlap, fault or basement). Also called *group*; older pages
      and API names say *series* or *stack*. The first group in the frame is the
      youngest. See :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   surface
      A boundary between two units, for example the base of a sandstone. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   surface point
      A 3D point known to lie on a surface, such as a contact observed in a borehole or
      on a map. See :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.

   unit
      The rock between two surfaces, also called a layer or a formation. See
      :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`.
