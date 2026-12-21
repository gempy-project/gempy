.. _geological_relations:

Geological relations reference
==============================

This page is a reference for the *relation* of a structural group: how the group meets
the groups that are older than it. Use it to choose a relation and to check what
GemPy does with it. For the same ideas built up with pictures, read
:ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py` (erode, onlap and basement),
:ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py` (one fault) and
:ref:`sphx_glr_tutorials_first_steps_f06_several_faults.py` (several faults). Terms are
defined in the :doc:`/guides/glossary`.

A *structural group* (older pages and some API names say "series" or "stack", for
example ``map_stack_to_surfaces``) holds the units that share one interpolated scalar
field. Each group has a relation. The first group in the list is the youngest.

The relations
-------------

The members of ``gp.data.StackRelationType`` are ``ERODE``, ``ONLAP``, ``FAULT``,
``BASEMENT`` and ``NULL_SPACE``. ``NULL_SPACE`` is a legacy member, described
at the end of the table. A group made by ``map_stack_to_surfaces`` starts as ``ERODE``.

.. list-table::
   :header-rows: 1
   :widths: 10 20 26 22 22

   * - Relation
     - Geological meaning
     - How GemPy combines the fields
     - How to set it
     - Typical mistakes
   * - ``ERODE``
     - The group cuts the older groups: an erosion surface (unconformity) with the
       younger rock on top. The default.
     - The group owns every point above its lowest surface. Older groups only own
       what the younger groups do not own.
     - ``group.structural_relation = gp.data.StackRelationType.ERODE``
     - Expecting two surfaces of one group to erode each other. A relation acts
       between groups, not inside one. Put surfaces that must cut each other in
       separate groups.
   * - ``ONLAP``
     - The group fills against the older group: its layers stop at the top surface
       of the older group, which is not cut. Sediment against a tilted sea floor.
     - The group owns a point only where the next older group's field lies above
       that group's highest surface. The older group is not eroded. A run of
       consecutive ``ONLAP`` groups onlaps in sequence: each one against the next
       older group, and the younger ones also inherit the limits of the groups
       below them in the run.
     - ``group.structural_relation = gp.data.StackRelationType.ONLAP``
     - Setting it on the older group instead of the younger one: the relation
       belongs to the group that onlaps. Using it on the oldest group: that group
       is always basement (see below), so the relation has no effect.
   * - ``FAULT``
     - The group is a fault. Its surface displaces other groups and the fault
       itself holds no rock.
     - The fault's field is not a unit: it owns no points and does not interrupt an
       onlap run. It offsets the groups listed in the fault relations; groups
       not listed are not displaced by it.
     - ``gp.set_is_fault(model, ['Fault'])``, then ``gp.set_fault_relation`` for
       which groups it offsets. See `Fault relations`_.
     - A fault group that comes after (is older than) the groups it should offset.
       A group that has data on one side only of a fault that offsets it: GemPy drops
       that relation (``fault_one_sided`` warning) and the layers are not offset.
       A fault as the last group.
   * - ``BASEMENT``
     - The oldest rock: always present, below every surface.
     - The group owns every point not owned by a younger group.
     - You do not set it. GemPy treats the last group of the frame as ``BASEMENT``
       whatever relation it has stored.
     - Setting ``BASEMENT`` on any group but the last one: validation fails with
       ``basement_relation_on_non_last_group``. Expecting the relation on the
       last group to matter: it is replaced.
   * - ``NULL_SPACE``
     - Legacy. A region that is void in the output (id ``-1``).
     - A group built with it is converted to ``ERODE`` with ``group.null_space = True``.
     - Set ``group.null_space = True`` on an ``ERODE`` or ``ONLAP`` group, or on the last group.
     - Using the enum member in new code. Use the flag for regions that
       are not rock (air above a surface you model, a region you exclude). It does not
       end a unit; see :ref:`sphx_glr_tutorials_h2_how_to_structures_b02_units_that_stop.py`.

The *owns* wording above follows the engine's ownership rule: a group owns the points
where its condition holds and where no younger group's condition holds. The unit
inside the group is then chosen by the group's own field.

Order rules
-----------

* The first group is the youngest. A relation is read from the point of view of one
  group, against the groups that come after it in the list.
* ``ERODE`` and ``ONLAP`` are set on the younger group of a pair, the one that does
  the cutting or the filling.
* The last group is always the basement. Its ``structural_relation`` is replaced by
  ``BASEMENT`` when GemPy builds the input for the engine, so the group cannot be a
  fault, and an ``ONLAP`` there does nothing. Reading ``group.structural_relation``
  on that group still returns what you stored.
* A fault only offsets groups that come after it in the list. If a fault relation
  names a group at the same position as the fault or before it, GemPy raises
  ``fault_offsets_older_group``.
* Faults can sit anywhere above the last group. They do not break an onlap run, so a
  fault between two onlapping groups does not change the onlap.
* Faults offset each other only when you say so. The default does not offset other
  faults.

Setting a relation
------------------

The relation is an attribute of the group. The fragment below assumes a model whose
frame has two groups, ``Young`` and ``Old``, as built in
:ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py`:

.. code-block:: python

   young = model.structural_frame.get_group_by_name('Young')
   young.structural_relation = gp.data.StackRelationType.ONLAP
   gp.compute_model(model)

   model.structural_frame.groups_structural_relation
   # [<StackRelationType.ONLAP: 2>, <StackRelationType.BASEMENT: 4>]

``groups_structural_relation`` is the list that GemPy gives to the engine. Note the
last entry.

Fault relations
---------------

A group is turned into a fault with ``gp.set_is_fault``. It takes the model (or its
structural frame), the groups as names or objects, and ``faults_relation_type``, one of
``gp.data.FaultsRelationSpecialCase.OFFSET_FORMATIONS`` (the default: every following group that is
not a fault), ``OFFSET_ALL`` (every following group, faults included) and ``OFFSET_NONE``.
The fault relations of a frame are a square boolean matrix, in group order. Row ``i``,
column ``j`` is true when fault ``i`` offsets group ``j``, and only entries with ``j > i``
are valid (others are ignored or rejected).

.. code-block:: python

   gp.set_is_fault(model, ['Fault'])
   model.structural_frame.fault_relations
   # [[False  True  True]
   #  [False False False]
   #  [False False False]]

   gp.set_fault_relation(model, np.array([[0, 1, 0],
                                          [0, 0, 0],
                                          [0, 0, 0]], dtype=bool))

Here the model has three groups, ``Fault``, ``Strata`` and ``Base``. After the second
call the fault offsets ``Strata`` and not ``Base``.

The size of the offset is not a parameter. It comes from the data: the surface points
and orientations on the two sides of the fault. See
:ref:`sphx_glr_tutorials_h2_how_to_structures_g07_fault_throw.py`.

If all of a group's data lie on one side of a fault that offsets it, GemPy drops that
relation with a ``fault_one_sided`` warning, and the group's layers continue across the
fault. Give each offset group data on both sides. See :doc:`/numerical_robustness`.

Finite faults
-------------

A fault group cuts the whole model with the same offset everywhere. A finite fault ends
at a tip line, where its throw dies out. It is a property of a fault group, set on top of
the relations above, with ``gp.data.FiniteFault``. It is described, with an example and
its limits, in :ref:`sphx_glr_tutorials_c_advanced_f06_finite_faults.py`.

Worked examples
---------------

* :ref:`sphx_glr_tutorials_h2_how_to_structures_a01_folds.py`
* :ref:`sphx_glr_tutorials_h2_how_to_structures_b02_units_that_stop.py`
* :ref:`sphx_glr_tutorials_h2_how_to_structures_d04_dykes_sills_veins.py`
* :ref:`sphx_glr_tutorials_h2_how_to_structures_e05_salt_diapirs.py`
* :ref:`sphx_glr_tutorials_h2_how_to_structures_f06_unconformities.py`
* :ref:`sphx_glr_tutorials_h2_how_to_structures_g07_fault_throw.py`
* :ref:`sphx_glr_tutorials_h2_how_to_structures_h08_fault_networks.py`
* :ref:`sphx_glr_tutorials_h2_how_to_structures_i09_thrusts.py`
