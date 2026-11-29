Numerical robustness
====================

This page explains what makes a model numerically fragile, how to recognise it,
and what GemPy does about it.

GemPy interpolates each group (a *stack*: the surfaces that share one scalar
field) by universal co-kriging. It solves one linear system per group and
evaluates the resulting field on the grid. In float64, the default precision of
the GemPy engine, the problems below rarely show. In float32 they can. Float32
is the precision used for real-time computation on the GPU, for example by the
GemPy server or with ``GemPyEngineConfig(dtype="float32")``. There, some inputs
make a few per cent of the cells change unit.

The numbers on this page come from a study of 18 test models, six of them of
real size, computed in float32 and compared with a float64 reference. Some
terms used throughout:

* *Flipped cells* is the share of cells whose unit differs from that reference.
* *Model size* is the diagonal of the model extent.
* *c_o* is the kernel amplitude (``kernel_options.c_o``).

The numbers are measurements on those models, not guarantees for yours.

.. note::

   **Where the behaviour lives.** Part of what this page describes is done by
   the GemPy server's native backend, not by ``gp.compute_model`` on your
   machine. Part of it arrives with engine and server changes that are not
   released yet. Such statements are marked:

   * **[server]**: done by the GemPy server's native backend once its pending
     numerical changes are released. Warnings are returned in the
     ``"model warnings"`` entry of the final mesh header. A local
     ``gp.compute_model`` run does not produce these warnings.
   * **[engine]**: arrives with a pending GemPy Engine release, and then also
     applies to ``gp.compute_model``.

   Unmarked statements describe GemPy as it is.


The condition number is not the measure
---------------------------------------

The condition number of the kriging matrix
(``kernel_options.compute_condition_number = True``) is useful for one thing:
above about 1e12 the system is close to singular, even in float64. Below that
it says little:

* With the default nuggets it is about 1e6 to 1e8 for any model with 100 or
  more data, and it grows with the amount of data.
* It cannot see conflicting data. Only the positions of the data enter the
  matrix; the orientation values and the point elevations go to the right-hand
  side.
* None of the causes on this page shows in it.

Do not change the range or the nuggets to lower it.


Where float32 error comes from
------------------------------

Most of it comes from data that contradict each other at nearly the same place.
Such data get large kriging weights of opposite sign. Evaluating the field then
subtracts large, nearly equal numbers, and float32 keeps too few digits for
that.

The remedy is in the data, not in the interpolation settings:

* Scaling the matrix or changing ``c_o`` does not remove it.
* A larger orientation nugget lowers it only by making the model ignore the
  orientations, which changes the model.

The rest of this page goes through the inputs that cause it.


Orientations
------------

**Never put two orientations at the same location in one group.** One scalar
field has one gradient at a point. Two orientations at one place that agree add
nothing. Two that disagree produce large opposite weights. On one real model,
merging its exactly coincident orientations cut float32 flipped cells from
3.47% to 2.08% without changing the float64 model.

* **[server]** The server merges exactly coincident orientations of a group
  before the solve. The merged orientation takes the mean gradient and the
  nugget divided by the number of orientations merged, which gives the same
  float64 model. It warns with ``orientations_merged`` (how many were merged)
  and ``orientations_conflict`` (merged orientations whose gradients differ,
  with their rows and surfaces).
* A local ``gp.compute_model`` does not merge. Remove the duplicates yourself.
  This lists the rows of orientations that share a location with another row;
  check which group each one belongs to:

  .. code-block:: python

      import numpy as np

      data = geo_model.orientations_copy.data
      xyz = np.stack([data["X"], data["Y"], data["Z"]], axis=1)
      _, inverse, counts = np.unique(xyz, axis=0, return_inverse=True, return_counts=True)
      duplicated_rows = np.flatnonzero(counts[inverse] > 1)

**Check close orientations of different surfaces in one group that
disagree.** Two surfaces of one group with orientations a few metres apart and
dips more than 30 degrees apart are contradictory input. One scalar field
cannot have two dips at one place, so either one of them is wrong or the
surfaces belong in separate groups.

* On one real model, five such orientations in two clusters, 1 to 2.2 m apart,
  held 35% of the float32 cancellation.
* Averaging them cut flipped cells from 2.17% to 1.40% but changed 2.9% of the
  cells.
* GemPy therefore does not merge them automatically. Which dip is right is a
  geological decision.
* **[server]** The server warns with ``orientations_disagree``, naming the pair.

**The orientation nugget is an absolute number** (default 0.01) whose effect
scales with the range squared. The same 0.01 therefore means very different
things in different models: across four real models its relative weight
differed by a factor of 216. Use it to express how uncertain the measurements
are. Do not raise it to fix precision. On conflicting orientations a larger
nugget cut the float32 error 10 to 40 times, but only by ignoring the
orientations: 4 to 16% of the cells changed.

**One nugget value is stored per orientation, but not every path uses it.**

* With the engine's default ``kernel_options.nugget_implementation``
  (``LEGACY``), ``gp.compute_model`` uses the nugget of the first orientation
  of each group for all orientations of that group.
* The other implementations (``DIAGONAL_REF_REST``, ``FULL_POINT_COVARIANCE``)
  use each orientation's own value. They also treat the surface point nugget
  differently, so switching changes the model.
* **[server]** The server's native backend uses each orientation's own value.


Faults
------

**Keep surface points clear of fault surfaces.** In float32 a point very close
to a fault can end up on the wrong side of it.

* One flipped side changed 0.4 to 0.6% of the cells of a synthetic model.
* Side flips were seen up to 1.9e-5 of the model size on a real model, and up
  to 3.4e-5 on synthetic models.
* Which point flips changes with the range. A point that is fine today can flip
  after a change of settings.

Keep points more than about 1e-4 of the model size from any fault surface, for
example 3 m in a model 30 km across. If a point lies on the fault because it
was digitised there, move it to the side where it belongs.

* **[server]** The server warns with ``point_near_fault``, naming the point and
  the fault.

**A fault acts on a group through that group's data on both of its sides.**
Today, when all of a group's data lie on one side of a fault that offsets the
group, the layers end at the fault. That result rests on a fragile numerical
mechanism:

* It depends on ``c_o``: on one real model 38% of the cells changed when
  ``c_o`` was divided by 10.
* It fails in float32 for some values of ``c_o``.

**[engine] [server]** Such a fault relation is dropped for that group, and its
layers continue across the fault. The server warns with ``fault_one_sided``.
This changes models that relied on the old behaviour: on two of the test
models, about a third of the cells changed. GemPy has no explicit option yet to
end a group's layers at a fault when the group has data on one side only.
Check ``structural_frame.fault_relations``: a fault should offset the groups it
cuts.


Range
-----

**Keep the default range.** The range is a modelling parameter. A shorter
range makes the field follow the data more locally, and it changes the model,
often a lot: moving the range to the largest distance between data changed
19 to 42% of the cells of three real models. Shorten it only when the
geology calls for it.

A shorter range is not a precision fix. Below the largest data distance the
cubic kernel matrix becomes indefinite, and below about half of it float32
computation fails.

**[engine] [server]** The cubic kernel is computed without its constant term,
which cancels exactly, so the float64 model stays the same. The float32 gain
is largest when the range exceeds the largest data distance, as the default
does: float32 error then no longer grows with the range, and the long default
range is the most accurate one. On three real models flipped cells fell from
2.25% to 0.49%, from 0.64% to 0.035%, and from 0.24% to 0.10% (Perth). Below
the largest data distance there is no gain, possibly a small loss.

The gain assumes that coincident orientations are removed, which the server
does and a local run does not (see Orientations). On one real model with
coincident orientations, the change alone made float32 results 1.9 times
worse; with the merge it was better than before. On Hecho, with all changes
together, it was slightly worse (0.101% to 0.111% flipped cells, with a 14%
lower field error).


Kernels
-------

The kernel is set with ``kernel_options.kernel_function``:

.. code-block:: python

    from gempy_engine.core.data.kernel_classes.kernel_functions import AvailableKernelFunctions

    geo_model.interpolation_options.kernel_options.kernel_function = AvailableKernelFunctions.cubic

* **cubic**: the default for GemPy models and the recommended kernel. No other
  kernel tested beat the cubic (computed without its constant, see Range) in
  float32 at equal accuracy.
* **matern_5_2** and **exponential**: avoid them with many orientations. In the
  current engine their orientation term is wrong when orientations are dense,
  and the exponential's formula is wrong as well. Matérn 5/2 flipped 77% of the
  cells of the Hecho model in float32.

  **[engine] [server]** Both are fixed. Even fixed, they lost to the cubic in
  float32 on every real model tested; Matérn 5/2 had 10 to 100 times its
  float32 error.
* **[engine] [server]** Two new compact kernels, as options and not defaults:

  * ``cubic_cut``: the cubic cut off at the range. Its matrix is never
    indefinite, but it changes the model (1.5% of the cells of Hecho, 1.15% and
    20% on two other test models). Where no data lie within one range the field
    falls back to the drift. It is not a float32 fix.
  * ``wendland_c4``: a compact Wendland kernel. It was 30 to 40% more accurate
    on smooth, sparse synthetic data, but had 10 to 100 times the float32 error
    of the cubic.

The fine level of micro points has its own kernel (see below).


Model health
------------

**[server]** The server reports a *model health* value per model, the largest
over its groups. It is returned as ``"model health"`` in the mesh header, next
to the condition number. It estimates the share of the thinnest layer by which
float32 evaluation can move a surface:

* below 0.05: healthy;
* 0.05 to 0.5: watch;
* above 0.5: float32 unreliable, and the server warns with
  ``model_health_unreliable``.

Measured values:

* small models: below 0.002 (no flipped cells);
* Hecho: 0.007 (0.11% flipped cells);
* Perth: 0.04 (0.10%);
* an orientation-heavy real model with conflicting orientations: 6.8 (2 to 7%).

It is a bound, not a prediction.

If a model is unhealthy, look first for coincident or conflicting orientations
and for points near faults (see above). Some orientation-heavy models with
conflicting data keep 1.4 to 2.3% flipped cells after every fix. Float32
evaluation alone leaves most of that, so a float64 solve would not remove it
either. For a final model, compute in float64 (``dtype="float64"``), the
reference these numbers are measured against.


Micro points
------------

Micro points (``gp.data.MicroPointsTable``, options in
``interpolation_options.micro_options``) split a group's points into a coarse
level and a fine level. The fine level adds a local correction around each micro
point.

What they do:

* **They change the model.** They changed 0.4 to 3% of the cells of Hecho,
  about 8% and 30% of two other test models, and 30 to 70% of an
  orientation-heavy one. The change comes mostly from the thinner coarse level
  and hardly depends on the fine settings.
* **They are not a precision tool.** On models dominated by surface points,
  float32 errors fall because the coarse system is smaller. On models dominated
  by orientations they do not help, because orientations stay on the coarse
  level: on the one such model tested, every two-level setting gave more
  float32 errors than the single level, in 7 of 7 runs.

Settings that worked on the three models tested, with no tuning:

* **A smooth fine kernel**: ``micro_options.kernel_type = "matern_3_2"``.
  Matérn 5/2 (the current engine default) gave 50 to 93% flipped cells with
  hundreds of micro points; it is safe only for a few dozen. The exponential
  kernel is rough: it leaves kinks at the micro points.
* **A small nugget**: ``micro_options.nugget`` between 1e-6 and 1e-5 (the current
  engine default is 0). Above 1e-4 the
  fine level misses the data by up to 16% of the thinnest layer, with no
  float32 gain.
* **Round supports, or supports that are not too flat.** The support size and
  shape are set by each micro point's support transform. Keep the support at
  about 4 point spacings; 16 spacings failed, and 8 lost the gain on one model.
  With ``align_to_macro`` (on by default), flat supports are turned to the
  layering at each micro point. Where the layering bends by more than about 20
  degrees inside one support, the fine system becomes invalid. Use round
  supports there.
* **The share of fine points** sets the trade-off. 80% fine worked on all three
  models. 95% fine gave fewer float32 errors but more model change; 50% fine
  gave less of both.

Never put one location on two surfaces of a group that has micro points: it
makes the fine system singular.

* **[engine] [server]** The micro nugget is also put on the preserved coarse
  points, so coarse points that share a location no longer make the fine
  system singular.
* **[server]** The server refuses a model with one location on two surfaces
  and a fine micro point there (error ``micro_shared_location``).
* **[server]** It warns with ``micro_coarse_shared_location`` for coarse
  points that share a location.
* **[server]** It warns with ``micro_fit_singular`` when the fine fit is
  singular and its correction cannot be trusted.

The engine's micro defaults are being revised in a pending release. Check
``MicroAnisotropicOptions`` in your installed GemPy Engine before relying on
them.


Summary of server warnings
--------------------------

**[server]** All of these arrive with the pending server changes. All are
warnings except ``micro_shared_location``, which is an error.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Code
     - Meaning
   * - ``orientations_merged``
     - Exactly coincident orientations of a group were merged (mean gradient).
   * - ``orientations_conflict``
     - Merged orientations had different gradients; check the listed rows.
   * - ``orientations_disagree``
     - Close orientations of different surfaces of one group are more than 30
       degrees apart.
   * - ``point_near_fault``
     - A surface point lies very close to a fault surface and may land on the
       wrong side in float32.
   * - ``fault_one_sided``
     - A fault leaves all of a group's data on one side. The relation is
       dropped for that group, so the fault no longer ends its layers.
   * - ``model_health_unreliable``
     - The model health value is above 0.5: float32 results are unreliable.
   * - ``micro_shared_location``
     - Error: one location on two surfaces with a fine micro point.
   * - ``micro_coarse_shared_location``
     - Coarse points of the micro fit share a location.
   * - ``micro_fit_singular``
     - The fine-level fit is singular; its correction cannot be trusted.
