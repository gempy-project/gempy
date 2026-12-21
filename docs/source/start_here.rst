.. _start_here:

Start here
==========

The GemPy documentation has four kinds of pages. The beginner track,
:ref:`First steps <sphx_glr_tutorials_first_steps>`, takes you from no GemPy at all to a model of your
own. The how-to guides are task recipes: a few first recipes, then sections on getting your data in,
modelling structures, testing a model and asking it questions, and getting maps and files out.
The references (Fundamentals, Guides) and the specialist series (meshing, geological space,
interpolation, resource estimation, advanced) are for looking things up and going deeper.
This page lists, for five kinds of reader, the 8 to 12 pages worth reading and in what order.
Every path starts with the same first hour.

One term to know before you start: GemPy calls a set of layers that share one scalar field a
*group*; older pages and API names say *series* or *stack*. The :doc:`/guides/glossary` defines
the other terms used here.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: :octicon:`mortar-board;1.2em` Student
      :link: start_here_student
      :link-type: ref

      Learn how structural models work, with pictures first.

   .. grid-item-card:: :octicon:`location;1.2em` Field geologist
      :link: start_here_field
      :link-type: ref

      From a field map, strike/dip readings and a DEM to a model and a map.

   .. grid-item-card:: :octicon:`database;1.2em` Mining and exploration
      :link: start_here_mining
      :link-type: ref

      From drillholes to volumes, uncertainty and files for mine planning.

   .. grid-item-card:: :octicon:`sync;1.2em` Hydrogeologist
      :link: start_here_hydro
      :link-type: ref

      From boreholes and topography to the geology of every cell of a flow model.

   .. grid-item-card:: :octicon:`code;1.2em` Developer
      :link: start_here_developer
      :link-type: ref

      The data model, grids, fields, gradients and how to extend the docs.

.. _start_here_first_hour:

The first hour
--------------

Everyone follows these pages, in this order.

* :doc:`/installation`: install GemPy and check that it runs.
* :ref:`sphx_glr_tutorials_first_steps_a00_how_gempy_works.py`: explain, without code, how
  scattered points become a continuous model.
* :ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`: build, compute and plot a
  two-layer model from a few points.
* :ref:`sphx_glr_tutorials_first_steps_b02_points_and_orientations.py`: tell the two kinds of
  input data apart and predict what editing them does.
* :ref:`sphx_glr_tutorials_first_steps_c03_stacking_layers.py`: order units in time and put
  them into groups.
* :ref:`sphx_glr_tutorials_first_steps_i09_looking_at_results.py`: draw a section, a geological
  map and a 3D view, and choose their options.

After the first hour, pick your path below.

.. _start_here_student:

Student path
------------

For learning how structural geology turns into a model. After the first hour:

* :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py`: choose between erode, onlap and
  basement for a pair of groups, one picture each.
* :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py`: add a fault and say what it offsets.
* :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py`: order several faults in time and
  say which groups each one cuts.
* :ref:`sphx_glr_tutorials_first_steps_l12_when_the_model_looks_wrong.py`: recognise a wrong
  model by its symptom and fix its usual cause.
* :ref:`sphx_glr_tutorials_first_steps_m13_interpolation_settings.py`: see what the few
  interpolation settings do.
* :ref:`Example models <sphx_glr_examples_geometries>`: look at folds, faults, pinch-outs and
  unconformities as finished models.
* :ref:`Video code-alongs <sphx_glr_tutorials_a_getting_started>`: follow three short models
  while watching them being built.
* :doc:`/guides/glossary`: look up a term when a page uses it.

.. wiring: :ref:`sphx_glr_tutorials_h2_how_to_structures_a01_folds.py`: model a fold and check its limbs.
.. wiring: :ref:`sphx_glr_tutorials_h2_how_to_structures_b02_units_that_stop.py`: model a unit that pinches out.
.. wiring: :ref:`sphx_glr_tutorials_h2_how_to_structures_f06_fault_throw.py`: see where fault throw comes from.

.. _start_here_field:

Field geologist path
--------------------

For a model made from a geological map and measurements. After the first hour:

* :ref:`sphx_glr_tutorials_first_steps_g07_your_own_data.py`: turn a spreadsheet with your
  own column names into a computed model.
* :ref:`sphx_glr_tutorials_h_how_to_b02_field_map.py`: turn contact traces and strike/dip
  readings from a map into a model of a fold.
* :ref:`sphx_glr_tutorials_first_steps_h08_coordinates_and_extent.py`: use UTM coordinates
  and choose the model extent.
* :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`: load a DEM and get a
  geological map on real terrain.
* :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py`: pick the relation between
  groups for an unconformity or an onlap.
* :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py` and
  :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py`: add one fault and then several.
* :ref:`sphx_glr_tutorials_h_how_to_a01_intrusions.py`: model a body known by its top, such as
  an intrusion.
* :ref:`sphx_glr_tutorials_first_steps_i09_looking_at_results.py`: plot sections, maps and 3D views.
* :ref:`sphx_glr_tutorials_first_steps_n14_editing_a_model.py`: move data and reorder groups
  after the first compute.
* :ref:`sphx_glr_tutorials_h_how_to_e05_export_formats.py`: write surfaces and blocks to files
  that GIS and CAD software open.

.. wiring: :ref:`sphx_glr_tutorials_h1_how_to_data_a01_gis_layers_to_gempy.py`: read a map, measurements and a DEM from GIS files.
.. wiring: :ref:`sphx_glr_tutorials_h1_how_to_data_c03_compass_readings.py`: convert compass notation, declination and overturned beds.
.. wiring: :ref:`sphx_glr_tutorials_h1_how_to_data_d04_check_data_before_computing.py`: check data on a stereonet before computing.
.. wiring: :ref:`sphx_glr_tutorials_h2_how_to_structures_a01_folds.py`: model a fold and close its hinge.
.. wiring: :ref:`sphx_glr_tutorials_h2_how_to_structures_c03_dykes_sills_veins.py`: model thin bodies.
.. wiring: :ref:`sphx_glr_tutorials_h3_how_to_questions_a01_model_vs_geological_map.py`: compare the model with the geological map.

.. _start_here_mining:

Mining and exploration path
---------------------------

For models built from drillholes and used for volumes. After the first hour:

* :ref:`sphx_glr_tutorials_first_steps_g07_your_own_data.py`: turn a spreadsheet into a model.
* :ref:`sphx_glr_tutorials_h_how_to_c03_boreholes_with_pandas.py`: turn a collar table and a
  lithology-interval table into surface points.
* :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py`: read logged drillholes through
  ``subsurface`` and write results to files.
* :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py` and
  :ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py`: add the faults that offset the deposit.
* :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py`: read the unit at a point, its
  thickness and its volume.
* :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py`: measure volumes and turn
  them into tonnes.
* :ref:`sphx_glr_tutorials_h_how_to_d04_monte_carlo_uncertainty.py`: perturb the input and map
  probability and entropy.
* :ref:`sphx_glr_tutorials_g_resource_estimation`: follow one synthetic copper deposit from
  drillholes to a reported estimate.
* :doc:`/resource_reporting`: see what the resource-reporting plug-in records and what it does
  not decide.
* :ref:`sphx_glr_tutorials_h_how_to_e05_export_formats.py`: write files that mine planning
  software opens.

.. wiring: :ref:`sphx_glr_tutorials_h1_how_to_data_g07_deviated_drillholes.py`: build contacts from collar, survey and lithology logs of deviated holes.
.. wiring: :ref:`sphx_glr_tutorials_h3_how_to_questions_b02_cross_validation_boreholes.py`: test how well the model predicts holes it has not seen.
.. wiring: :ref:`sphx_glr_tutorials_h3_how_to_questions_e05_plan_a_deviated_well.py`: predict the log and the depth to target along a planned path.
.. wiring: :ref:`sphx_glr_tutorials_h3_how_to_questions_f06_fault_crossing_probability.py`: estimate the chance that a planned hole crosses a fault.
.. wiring: :ref:`sphx_glr_tutorials_h4_how_to_outputs_b02_structure_contour_maps.py`: export structure-contour, depth and isopach maps as GeoTIFF.
.. wiring: :ref:`sphx_glr_tutorials_h4_how_to_outputs_d04_volumes_per_fault_block.py`: report volumes per unit and fault block.

.. _start_here_hydro:

Hydrogeologist path
-------------------

For a model that gives the geology to a groundwater model. After the first hour:

* :ref:`sphx_glr_tutorials_first_steps_g07_your_own_data.py`: turn a spreadsheet into a model.
* :ref:`sphx_glr_tutorials_h_how_to_c03_boreholes_with_pandas.py`: turn borehole tables into
  surface points.
* :ref:`sphx_glr_tutorials_first_steps_h08_coordinates_and_extent.py`: set coordinates and
  extent for a model in real-world coordinates.
* :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py`: model unconformities between
  aquifers and aquitards.
* :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`: cut the model by the land surface.
* :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py`: read the unit at a point, its thickness and its volume.
* :ref:`sphx_glr_tutorials_f_interpolation_a01_kriging.py`: fill each unit with a property
  such as hydraulic conductivity.
* :ref:`sphx_glr_tutorials_c_advanced_i09_meshes_to_modflow.py`: turn a faulted model into a
  MODFLOW 6 simulation and run it.
* :ref:`sphx_glr_tutorials_h_how_to_e05_export_formats.py`: write the block model for other simulators.

.. wiring: :ref:`sphx_glr_tutorials_h1_how_to_data_f06_formation_tops.py`: build a model from a well-tops table.
.. wiring: :ref:`sphx_glr_tutorials_h4_how_to_outputs_b02_structure_contour_maps.py`: export depth and isopach maps as GeoTIFF.

.. _start_here_developer:

Developer path
--------------

For people who script GemPy, extend it or write its documentation. After the first hour:

* :doc:`/guides/data_model`: find which object holds which part of a model.
* :doc:`/guides/cheat_sheet`: look up the most-used calls by task.
* :doc:`/guides/geological_relations`: check exactly what each group relation does.
* :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`: read the data classes and the
  modelling API in detail.
* :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`: choose between regular, octree and
  custom grids.
* :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py`: see how GemPy evaluates a model on an octree.
* :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`: evaluate fields at new points
  without a new solve.
* :ref:`sphx_glr_tutorials_c_advanced_e05_gradients_and_pytorch.py`: get derivatives of a
  result with respect to the input data.
* :doc:`/guides/performance`: measure and reduce compute time and memory.
* :doc:`/numerical_robustness`: recognise a numerically fragile model.
* :doc:`/meshing_and_field_queries`: look up the meshing options and field queries.
* :doc:`/guides/jupyter`: run the gallery as notebooks, and on a machine without a screen.
* :doc:`/api_reference`: look up any public function or class.
* :doc:`/guides/writing_docs`: add a page to the gallery or a guide.
* :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`: save and reload models, and see what
  each file format keeps (``.gempy``, JSON and the others).

.. wiring: * :ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`: the grids reference page.

When the model looks wrong
--------------------------

Start with
:ref:`sphx_glr_tutorials_first_steps_l12_when_the_model_looks_wrong.py`, which lists symptoms,
their usual causes and the fix, each reproduced on a tiny model. Then read the
:doc:`/guides/faq` for the questions that come up most often.

Coming from GemPy 2
-------------------

:doc:`/guides/migrating_from_gempy2` lists the old calls with their GemPy 3 equivalents, so
that you can port your scripts.
