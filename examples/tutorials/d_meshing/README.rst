Meshes from GemPy models
------------------------

How GemPy turns implicit scalar fields into meshes, step by step: the octree the model is
evaluated on, the surface meshes that
dual contouring extracts, how to make them watertight and share vertices where surfaces
meet, tetrahedral volume meshes for simulation, and what all of this means for the volumes
and tonnages of a resource estimate. Each page shows every step in 2D and 3D figures and
ends with the choices it made, what changes with real data, and a couple of exercises.

:doc:`/meshing_and_field_queries` is the reference for every option used here; these pages
demonstrate them. The volume meshes come from the ``volume_mesh`` plugin in
``gempy_plugins`` (alpha; remeshing needs ``mmgpy``). Each plugin page opens with a
**Requirements** box and ends with a **Built with** cell.

.. list-table::
   :header-rows: 1
   :widths: 6 30 64

   * - Page
     - Topic
     - What you learn
   * - 1
     - Octrees
     - Octree levels and refinement, where cells refine, active cells per level and what
       each level costs
   * - 2
     - Surface meshes
     - Dual contouring on the octree, refinement levels, triangulation methods, masking,
       triangle quality, and marching cubes for comparison
   * - 3
     - Watertight and joint meshes
     - Overlap modes, joint extraction, support and contact reports, and why closed
       shells matter for volumes
   * - 4
     - Tetrahedral volume meshes
     - Cutting a background grid by the fields, snapping, MMG remeshing, mesh quality,
       boundary kinds and export
   * - 5
     - Volumes and tonnage
     - Unit volumes from the volume mesh, the block model and closed surfaces; how they
       converge and how the difference reaches the tonnes of a resource
