Resource reporting with GemPy
=============================

.. note::

   Alpha. ``gempy_plugins.resource_reporting`` is tested and documented, but its API,
   outputs and file formats may still change between ``gempy_plugins`` releases.

This guide explains how GemPy and ``gempy_plugins`` record evidence for a
Mineral Resource estimate. The evidence is organised for a disclosure oriented to
the PERC Reporting Standard 2021. It covers what the software produces and which
function produces it. It also lists what the software leaves to the Competent
Person (CP), and the conventions and limitations to keep in mind.

Purpose and disclaimer
----------------------

The package supports the paperwork around a resource estimate. It records the
inputs, parameters, diagnostics, tables and figures that a CP can cite.

**This is not a compliance tool.** The standard asks for disclosure and
judgement. It sets no numeric thresholds, and under clause 6.13 the choice of
category belongs to the CP. Three rules follow from this:

* **Classification is the CP's judgement.** ``assign_categories`` applies rules
  that the CP writes down, with a required written rationale. The result is a
  record of those rules, not a ruling on confidence.
* **No default thresholds.** Cut-offs, classification rules, extrapolation
  factors, nominal spacing, caps, composite length, density, economic parameters
  and rounding precision are all required arguments. Every value is recorded with
  its basis.
* **No text of the standard.** Items are referred to by namespaced IDs such as
  ``T1-4.2(ii)`` or ``C6.7``, with a short paraphrase in our own words. Read the
  standard itself for the wording of each item.

The CP and the reporting entity decide what is disclosed and whether it is
adequate. The software does not.

Requirements
------------

Install the extras that match the steps you use:

.. code-block:: bash

   pip install "gempy_plugins[resource-reporting]"            # gempy, gstools, scipy, torch, pandas
   pip install "gempy_plugins[resource-reporting-viz]"        # gempy_viewer, matplotlib, pyvista
   pip install "gempy_plugins[resource-reporting-ensembles]"  # gempy_probability (optional)

``import gempy_plugins.resource_reporting`` needs only the core dependencies
(gempy, numpy, scipy and torch, which ``gempy_plugins`` loads on import). Optional
libraries are imported only when a function needs them, and a missing one raises
an ``ImportError`` that names the package.

Maturity legend:

* **beta**: part of ``gempy_plugins.property_estimation``. Usable, with a smaller test
  base than GemPy itself; the API may still change between releases.
* **alpha**: part of ``gempy_plugins.resource_reporting``. Tested and documented, but
  the API, outputs and file formats may still change between releases (the
  ``gempy_plugins`` package as a whole is marked Development Status 3, Alpha).
* **stable**: GemPy itself.

.. list-table:: Dependencies by workflow step
   :header-rows: 1
   :widths: 26 24 30 20

   * - Workflow step
     - Required
     - Optional
     - Maturity
   * - Geological model (``gp.compute_model``)
     - gempy
     - gempy_viewer (plots)
     - stable (GemPy core)
   * - Drillholes, desurvey, compositing, capping, declustering
     - numpy
     - pandas (``DrillholeSamples.from_tables`` also accepts plain mappings)
     - beta
   * - Kriging and simulation, GSTools path (``kriging.run_kriging``, ``simulation``)
     - gstools
     - none
     - beta
   * - In-house conditional Gaussian engine (``ConditionalGaussianField``)
     - torch
     - none
     - beta
   * - Normal-score transform, realizations, block model, tonnage, validation
     - numpy, scipy (normal-score transform)
     - none
     - beta
   * - Variables and derived quantities (``multivariate``)
     - numpy
     - gstools (``run_kriging_set``)
     - beta
   * - Confidence indicators, panels, spacing, extrapolation
     - numpy, scipy
     - gstools (an ``isometrize`` lag metric)
     - alpha
   * - Geological ensembles (``run_perturbed_ensemble``)
     - gempy
     - gempy_probability (only ``cross_check_with_gempy_probability``)
     - alpha
   * - Classification (``assign_categories``)
     - numpy, scipy
     - none
     - alpha
   * - Extraction test: cut-off, quality specs, shapes, contiguity, constraining shell
     - numpy, scipy
     - pyvista (``mask_from_mesh``; it falls back to numpy without pyvista)
     - alpha
   * - Statement, rounding, wording checks, Table 1 index, run record
     - numpy
     - none
     - alpha
   * - Figures (``plot_*``, ``figure_evidence``, ``to_pyvista_grid``)
     - matplotlib
     - pyvista (``to_pyvista_grid``)
     - alpha
   * - Tonnage cross-check against a tetrahedral mesh (``volume_mesh``)
     - mmgpy (``gempy_plugins[volume-mesh]``)
     - none
     - alpha

Notes:

* ``gempy_probability`` pins an older gempy release and may fail to import next to
  the current one. ``DomainEnsemble`` and ``from_gempy_probability`` work on plain
  arrays without it.
* Test tooling (``pytest``, ``approvaltests``) is in the ``dev`` extra.

Workflow overview
-----------------

A typical run goes from drillholes to a rounded statement. Every step returns an
object with ``to_evidence()``. Add it to a ``RunRecord`` as you go.

#. **Geological model.** Build and compute the model with GemPy. Describe the
   interpretation in a CP note under ``T1-4.1(i)``, because no function produces
   that evidence.
#. **Samples.** Read collar, survey and assay tables with
   ``DrillholeSamples.from_tables`` (minimum-curvature desurvey). Composite with
   ``compositing.composite`` (composites break at domain contacts), cap with
   ``capping.cap``, and compute declustering weights with
   ``declustering.cell_declustering_weights``. Assign domains with
   ``ConditioningData.assign_domains`` (``method='exact'`` evaluates the domain at
   the sample location).
#. **Block model and density.** ``BlockModel.from_geo_model(geo_model,
   supersample=...)`` gives cell volumes and per-domain volume fractions. Set density
   with ``set_density(..., basis='dry' | 'wet')``. Neither the density nor the basis
   has a default.
#. **Estimation and simulation.** Use the GSTools path (``kriging.run_kriging``) or
   the in-house engine (``ConditionalGaussianField``: weights, block moments, kriging
   efficiency and slope of regression). For intervals, fit a
   ``NormalScoreTransform``, simulate, and wrap the draws as
   ``PropertyRealizations``. Simulate normal scores on the known-mean path (mean 0,
   ``unknown_mean_variance=None``): an unknown mean inflates the latent variance
   and piles values into the tails of the back-transform. Never back-transform the
   normal-score posterior mean as the estimate; estimate the grade directly (the
   unknown-mean engine gives the slope of regression). Several variables go in a
   ``multivariate.PropertyFieldSet``. Ratios and moduli are derived from additive
   components, never estimated directly.
#. **Checks.** Run ``validation.swath``, ``validation.global_mean_check`` against
   the declustered mean, and ``validation.cross_validate(by='hole')``.
#. **Confidence evidence.** ``compute_indicators`` collects per-cell indicators
   (kriging variance, slope of regression, kriging efficiency, sample and hole
   counts, distances, local spacing, panel simulation CV, domain probability and
   entropy). ``panel_intervals`` gives panel intervals from realizations.
   ``run_perturbed_ensemble`` gives a ``DomainEnsemble`` of alternative geological
   models. ``nominal_spacing`` and ``local_spacing`` measure drill spacing.
#. **Categories.** Write ``ClassificationCriteria`` (rules, rationale, convention
   label, smoothing and fallback, all required) and call ``assign_categories``.
   Overrides need a written reason.
#. **Extraction test.** Use ``apply_cutoff``, ``apply_quality_specs`` (one or more
   products), shape masks (``below_topography``, ``licence_mask``,
   ``depletion_mask``, ``mask_from_surface``, ``mask_from_mesh``,
   ``mask_from_polygons``), ``min_contiguous_volume`` and
   ``rpeee.compute_pit_shell`` (a constraining shell, not a pit design). Join the
   steps with ``combine``.
#. **Clause 6.7.** ``assess_extrapolation`` on the Inferred cells that pass the
   extraction test, with ``plot_extrapolation`` for the figure.
#. **Statement.** ``build_statement`` gives unrounded rows by category, domain,
   source and product. ``ResourceStatement.diff`` compares with a previous estimate,
   and ``standards.perc_2021.format_statement`` rounds for presentation.
#. **Record.** ``RunRecord.software_versions()``, then ``to_json`` and
   ``to_markdown``. ``standards.perc_2021.evidence_index`` lists the evidence by
   Table 1 item.

The sketch below shows the reporting half of the workflow. It assumes a computed
``geo_model``, a grade field already estimated on the block model, and samples as
``ConditioningData`` with ``hole_id``. Every threshold and parameter in it was chosen
for a synthetic example and carries that label; ``grade_factor`` is a unit
conversion. None is a recommendation.

.. code-block:: python

    import numpy as np

    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins import resource_reporting as rr
    from gempy_plugins.resource_reporting.run_record import RunRecord
    from gempy_plugins.resource_reporting.standards.perc_2021 import evidence_index, format_statement

    record = RunRecord('Synthetic copper deposit, December 2026 estimate')
    record.software_versions()                                    # T1-4.2(iv)
    record.add('T1-4.1(i)', 'note', {'interpretation': 'two dipping horizons from logged contacts'},
               summary='CP description of the geological model.')

    bm = BlockModel.from_geo_model(geo_model, supersample=2)      # CP-defined for this synthetic example
    bm.set_density({key: 2.7 for key in bm.volume_fraction},      # t/m3: CP-defined for this synthetic example
                   basis='dry')
    bm.add_field('cu', cu_estimate, unit='%')                     # from run_kriging or the in-house engine

    _, hole_xyz = rr.hole_reference_points(samples, point='top')
    spacing = rr.nominal_spacing(hole_xyz, method='nearest_neighbour_median', plane='xy')
    record.extend(spacing)                                        # T1-3.1(vi)

    indicators = rr.compute_indicators(
        bm, samples,
        nth_hole=2,                                               # CP-defined for this synthetic example
        spacing=rr.LocalSpacingOptions(n_holes=2,                 # CP-defined for this synthetic example
                                       plane='xy', point='top'))
    record.extend(indicators)                                     # T1-4.4(i)

    criteria = rr.ClassificationCriteria(
        rules={rr.Category.INDICATED: [rr.Rule('dist_nth_hole', '<=', 30.0)],  # m: CP-defined for this synthetic example
               rr.Category.INFERRED: [rr.Rule('dist_nearest', '<=', 60.0)]},   # m: CP-defined for this synthetic example
        rationale='Distances chosen by the CP from the variogram ranges of this synthetic deposit.',
        convention_label=None, smoothing=None, fallback=rr.Category.UNCLASSIFIED)
    classification = rr.assign_categories(indicators, criteria, block_model=bm)
    record.extend(classification)                                 # T1-4.4(i)

    params = rr.rpeee.EconomicParameters(                         # all values CP-defined for this synthetic example
        price=9000.0, recovery=0.85, mining_cost=2.5, processing_cost=12.0, selling_cost=500.0,
        revenue_factor=1.0, slope_deg=45.0, basis='USD real 2026; price per t Cu; costs per t rock')
    value = rr.rpeee.block_value(bm, 'cu', params, density=None, grade_factor=0.01)  # % grade priced per t Cu
    shell = rr.rpeee.compute_pit_shell(bm, value, slopes=params.slope_deg)
    cutoff = rr.apply_cutoff(bm, rr.CutoffRule('cu', '>=', 0.3, unit='%',      # CP-defined for this synthetic example
                                               basis='CP-defined for this synthetic example'))
    extraction = rr.combine(cutoff, shell)                        # the shell alone also holds waste
    record.extend(extraction)                                     # T1-4.3

    inferred = (classification.category == rr.Category.INFERRED.code) & extraction.mask
    extrapolation = rr.assess_extrapolation(bm, samples.xyz, inferred, basis='distance',
                                            nominal_spacing=spacing,
                                            factor=1.0)           # CP-defined for this synthetic example
    record.extend(extrapolation)                                  # C6.7, T1-4.2(ii)

    statement = rr.build_statement(bm, classification, extraction, {'cu': '%'}, by=('category',),
                                   reference_point='in situ', density_basis='dry')
    record.extend(statement)                                      # T1-4.5(v), T1-4.5(vi), T1-4.5(vii)
    table = format_statement(statement, sf=2)                     # CP-defined for this synthetic example
    record.extend(table)                                          # C6.19, C6.22, C6.15, C6.16
    print(table.to_markdown())

    record.to_json('run_record.json')
    record.to_markdown('run_record.md')
    index = evidence_index(record)                                # Table 1 ID -> evidence items

The sketch has no ``below_topography`` step because the synthetic model has no
topography. It also leaves out validation and the minimum-contiguous-volume step;
the tutorial series shows both (pages 6 and 11). ``below_topography`` needs a block model built from a model with
topography; otherwise use ``mask_from_surface(..., keep='below', ...)``.

The :ref:`resource_tutorial_series` goes through the whole workflow on synthetic
data, one step per page.

`RESULTS.md <https://github.com/gempy-project/gempy_plugins/blob/main/gempy_plugins/resource_reporting/evaluation/RESULTS.md>`_
in the ``gempy_plugins`` repository reports how the workflow performs against synthetic
truths, generated from an actual run (see `Limitations and caveats`_ for its main
findings). Read it before relying on any interval or indicator.
All three paths are relative to ``gempy_plugins/resource_reporting/``.

.. _resource_tutorial_series:

The tutorial series
-------------------

The gallery section
:ref:`sphx_glr_tutorials_g_resource_estimation` takes one synthetic, faulted copper
deposit from drillhole tables to a Mineral Resource statement and a report. Each page
teaches one step, shows a figure after each part of it, and ends with the choices it
made, what changes with real data, and a couple of exercises.

**How the pages fit together.** Gallery pages cannot share variables, so each page
first rebuilds the steps before it with one call,
``copper_project(upto=...)`` from ``gempy_plugins.resource_reporting.examples.tutorial_project``,
then performs its own step in full. The module's ``CHOICES`` lists, once, every
modelling choice and threshold the series uses; each page prints the ones it uses.

The pages follow the order a reader learns in, not the order of the stages. Page 2
builds the block model before page 3 explains compositing, so it borrows page 3's
composites (its density needs them). Page 14 is standalone: it builds its own
industrial-minerals project and estimates with GSTools kriging instead.

.. list-table::
   :header-rows: 1
   :widths: 6 24 22 48

   * - Page
     - Step
     - Starts from ``upto=``
     - Performs in the open; evidence (item IDs)
   * - 1
     - Drillhole data
     - ``'tables'``
     - desurveying (the ``samples`` stage); --
   * - 2
     - Domains and block model
     - ``'composites'``
     - the block model; ``T1-4.1(i)``, ``T1-3.7(i)``, ``T1-3.7(iv)``
   * - 3
     - Compositing, capping, declustering
     - ``'samples'``
     - the ``composites`` stage and declustering; ``T1-4.2(ii)``
   * - 4
     - Spatial continuity
     - ``'block_model'``
     - geological coordinates and variograms; ``T1-4.2(ii)``
   * - 5
     - Estimation
     - ``'block_model'``
     - the ``estimate`` stage; ``T1-4.2(ii)``, ``T1-4.2(iv)``
   * - 6
     - Validation
     - ``'estimate'``
     - swath plots and cross-validation; ``T1-4.2(v)``
   * - 7
     - Simulation and uncertainty
     - ``'estimate'``
     - the ``realizations`` stage; ``T1-4.2(ii)``, ``T1-4.4(i)``
   * - 8
     - Geological uncertainty
     - ``'block_model'``
     - the ``ensemble`` stage; ``T1-4.1(v)``
   * - 9
     - Confidence indicators
     - ``'ensemble'``
     - the ``indicators`` stage; ``T1-3.1(vi)``, ``T1-4.4(i)``
   * - 10
     - Classification
     - ``'indicators'``
     - the ``classification`` stage; ``T1-4.4(i)``
   * - 11
     - Economic extraction
     - ``'classification'``
     - the ``extraction`` stage; ``T1-4.3``, ``T1-4.3(i)``
   * - 12
     - Extrapolation
     - ``'extraction'``
     - the clause 6.7 assessment; ``C6.7``, ``T1-4.2(ii)``
   * - 13
     - Statement and run record
     - ``'extraction'``
     - rounding, wording and the evidence index; ``T1-4.5(v)`` to ``(vii)``,
       ``C6.15`` to ``C6.22``, ``T1-4.2(iv)``
   * - 14
     - Industrial minerals
     - --
     - everything, for two products; ``T1-4.2(iii)``, ``T1-4.3``
   * - 15
     - The resource model in 3D
     - ``'extraction'``
     - 3D views; --
   * - 16
     - Anisotropy and the estimate
     - ``'estimate'``
     - Euclidean, single-ratio and local-map estimates against the synthetic truth; --
   * - 17
     - The resource report
     - nothing
     - every step, then the report (Markdown, HTML and PDF); all of the above

**Scope.** Sampling QA/QC, the CP's sign-off and anything beyond Mineral Resources
(technical studies, ESG) are out of scope for the whole series.

**A synthetic deposit.** Because the truth is known, some pages compare their results
with it. Each such comparison says so, because no real study can make it. The truth
comes from the same family of Gaussian-field simulators as the estimator, so agreement
with it is partly circular. To limit that, the series gives the estimator a different
basis seed and size, and adds noise to the assays. The GemPy fault is the plane
x = 50 m, but the fault blocks of the block model meet at the cell face x = 52 m;
page 2 explains why, and every figure draws that fault-block boundary.

**Glossary.**

* *Composite*: samples regularised to a common length.
* *Cell* and *block*: a cell is one 4 m block-model cell; "block" is kept for a fault
  block (the west and east blocks).
* *Domain*: a volume estimated separately; here, a fault block of the mineralised unit.
* *Declustering*: weights that correct for clustered drilling.
* *Practical range*: the distance at which the variogram reaches 95 % of its sill.
* *Normal scores*: data transformed to a standard normal distribution for simulation.
* *Kriging variance*, *kriging efficiency*, *slope of regression*: measures of
  estimation quality under the assumed model.
* *Realization*: one equally likely simulated grade field.
* *Panel*: a group of cells; the support at which uncertainty is reported.
* *RPEEE*: reasonable prospects for eventual economic extraction, tested here by a
  cut-off and a constraining shell.

Table 1 items and clauses
-------------------------

The table lists every item in ``standards.perc_2021.TABLE1_ITEMS``. The
paraphrases are short descriptions written for this package, not text of the
standard. *Status* means:

* **evidence**: the named functions or reports record evidence under this ID.
  The CP still decides whether it is enough and writes the disclosure.
* **CP to complete**: in scope, but no function records evidence. Add a CP note
  with ``RunRecord.add``.
* **out of scope**: the package does not address the item (see
  `Out of scope`_).

``T1-`` IDs are Table 1 items (an ID without a roman suffix stands for a whole
section) and ``C`` IDs are clauses. The prefixes keep Table 1 section 6 apart from
clauses 6.1 to 6.4.

.. list-table:: Table 1 items and clauses, with the GemPy functions that record evidence
   :header-rows: 1
   :widths: 13 30 42 15

   * - ID
     - Paraphrase (our wording)
     - Evidence from
     - Status
   * - ``T1-3.1(vi)``
     - Drill spacing adequacy for continuity and categories
     - ``spacing.SpacingResult`` from ``nominal_spacing``; ``local_spacing``
     - evidence
   * - ``T1-3.6``
     - QA/QC checks on sampling and assays
     - none
     - out of scope
   * - ``T1-3.7(i)``
     - How density was measured and sampled
     - ``tonnage.TonnageGrade``; ``BlockModel.set_density`` (the measurement
       programme itself is for the CP to describe)
     - evidence, CP to complete
   * - ``T1-3.7(iv)``
     - Density basis: moisture, voids, dry or wet
     - ``tonnage.TonnageGrade``; ``BlockModel.set_density(basis=...)``
     - evidence
   * - ``T1-4.1(i)``
     - Geological model build and its assumptions
     - ``gempy.compute_model`` builds the model; no report emits this ID
     - CP to complete
   * - ``T1-4.1(v)``
     - Other geological interpretations and their impact
     - ``geological_uncertainty.DomainEnsemble`` (``run_perturbed_ensemble``,
       ``from_gempy_probability``)
     - evidence
   * - ``T1-4.2(ii)``
     - Estimation choices: capping, compositing, domains, extrapolation
     - ``capping.CappingReport``, ``compositing.CompositingReport``,
       ``tonnage.TonnageGrade``, ``extrapolation.ExtrapolationReport``
     - evidence
   * - ``T1-4.2(iii)``
     - Assumed relations between estimated variables
     - ``multivariate.PropertyFieldSet``, ``DerivedAggregate``,
       ``CorrelationReport``
     - evidence
   * - ``T1-4.2(iv)``
     - Software used, versions and run parameters
     - ``RunRecord.software_versions``
     - evidence
   * - ``T1-4.2(v)``
     - Model checked against samples and production
     - ``validation.GlobalMeanCheck``, ``CrossValidationResult``,
       ``SwathResult`` (reconciliation with production is for the CP)
     - evidence, CP to complete
   * - ``T1-4.3``
     - Basis for eventual economic extraction prospects
     - ``contracts.RPEEEResult`` from every extraction step (cut-off, quality
       specs, shapes, contiguity, constraining shell, ``combine``) and
       ``BreakevenCutoff``
     - evidence
   * - ``T1-4.3(i)``
     - Geological inputs to the extraction test
     - ``tonnage.GradeTonnageCurve``
     - evidence
   * - ``T1-4.4(i)``
     - Grounds for assigning confidence categories
     - ``ConfidenceIndicators``, ``PanelIntervals``,
       ``contracts.ClassificationResult``
     - evidence
   * - ``T1-4.5(v)``
     - Statement split by mining source
     - ``ResourceStatement`` (``build_statement(source_masks=...)``)
     - evidence
   * - ``T1-4.5(vi)``
     - Change versus the previous estimate
     - ``ResourceStatement.diff``; without it the statement records that none was
       compared. Reasons for the change are for the CP
     - evidence, CP to complete
   * - ``T1-4.5(vii)``
     - Point at which tonnes are reported
     - ``ResourceStatement`` (required ``reference_point``)
     - evidence
   * - ``T1-4.5(ix)``
     - Metal equivalent formula basis
     - none
     - out of scope
   * - ``T1-5.5``
     - Environmental, social and governance matters
     - none
     - out of scope
   * - ``T1-6.1``
     - Reserve estimate derived from the resource model
     - none
     - out of scope
   * - ``T1-9.1``
     - Competent Person details and sign-off
     - none
     - out of scope
   * - ``C6.7``
     - Inferred extrapolation: distance, share, basis, diagram
     - ``extrapolation.ExtrapolationReport`` (``assess_extrapolation``);
       figure from ``plot_extrapolation`` and ``figure_evidence``
     - evidence
   * - ``C6.19``
     - Words to avoid when stating resources
     - ``wording.check_terms``; ``format_statement`` checks the free text
       given to it, including the CP's notes
     - evidence
   * - ``C6.22``
     - Rounding and qualifying the reported estimates
     - ``rounding`` (``round_sig``, ``qualify_inferred``, ``sum_note``);
       ``format_statement``
     - evidence
   * - ``C6.15``
     - Combined categories shown beside individual figures
     - ``profile.format_statement`` (refuses a combined total without its
       categories)
     - evidence
   * - ``C6.16``
     - Contained content stated with tonnes and grades
     - ``profile.format_statement`` (refuses contained content without tonnes
       and grades)
     - evidence

Notes on the table:

* ``T1-4.3`` evidence is recorded at section level. The extraction steps do not
  yet split their evidence into the roman items of section 4.3. The step records
  (cut-off, quality limits, strip ratio, slopes, prices, costs, recovery, licence)
  are all in the payload.
* ``plotting.figure_evidence`` records a figure under the first ID of the report
  it shows. It adds no new IDs.
* Synthetic evaluation results are recorded under ``X-evaluation-metrics``, which
  has no counterpart in the standard. Extend a ``RunRecord`` with the
  ``MetricsReport`` only, not also with each metric result, or the evidence is
  duplicated.
* ``evidence_index(record)`` returns every ID above with the evidence recorded
  for it, so missing items are easy to spot. Matching is on the exact ID.
* Appendix 4 items (industrial minerals) are not in ``TABLE1_ITEMS`` yet. IDs such
  as ``T1-A4.1(iv)`` are valid; record CP notes under them with ``RunRecord.add``
  and list them with ``RunRecord.by_item``, as the industrial-minerals tutorial (page 14) does.
  ``evidence_index`` does not show them.

Out of scope
------------

The package does not produce evidence for, and does not help with:

* **The CP certificate**: the CP's details, experience, independence and
  sign-off (``T1-9.1``).
* **Sampling QA/QC** (``T1-3.6``): standards, blanks, duplicates, assay
  laboratory checks and the data verification behind the drillhole tables.
* **ESG, permitting and pricing studies** (``T1-5.5``). The extraction test
  takes prices, costs and recoveries as CP inputs. It does not justify them.
* **Mineral Reserves and technical studies** (``T1-6.1``): mine design,
  scheduling, modifying factors and feasibility work. The constraining shell is a
  screening shape for the extraction test, not a pit design.
* **Metal equivalents** (``T1-4.5(ix)``): no equivalent-grade formula or
  reporting.

Other gaps: there is no stope optimisation, and block-wise quality tests ignore
blending (see `Limitations and caveats`_).

Conventions
-----------

Units and cell order
  Lengths and coordinates are in m, volumes in m3, density in t/m3 and mass in t.
  Every grade carries a unit string such as ``'%'``, ``'g/t'`` or ``'ppm'``
  (``BlockModel.add_field(..., unit=...)``). Per-cell arrays are flat
  ``(n_cells,)`` in the order of ``geo_model.grid.regular_grid.values``: C order
  over ``(nx, ny, nz)``, with x slowest and z fastest. Category arrays store
  ``Category.code``: Measured 1, Indicated 2, Inferred 3. Code 0 holds
  unclassified material, cells without data and cells above topography, and is
  never reported as a category.

Contained content
  ``build_statement`` converts grade times tonnes as follows. ``'%'`` gives t
  (factor 0.01). ``'g/t'`` and ``'ppm'`` give g, ``'kg/t'`` gives kg, and
  ``'ppb'`` gives mg (ppm and ppb are read as mass ratios). Any other unit needs
  ``contained_units=``. Contained content is computed from unrounded tonnes and
  grades.

Drillhole surveys
  Azimuth is in degrees clockwise from +y (grid north). Dip is in degrees from
  horizontal and negative downward, so -90 is vertical down. Datasets that record
  dip positive downward must flip the sign before ``from_tables``. Desurvey uses
  minimum curvature, and the collar and survey tables are kept in
  ``metadata``. Shell slope sectors use the same azimuth convention.

Cut-off
  A cell is above a cut-off when ``grade >= cut-off``, so pass ``op='>='`` to
  ``CutoffRule``. ``PropertyRealizations.probability_above`` is strict by
  default, so pass ``inclusive=True`` when the threshold is a cut-off.
  ``rpeee.probability_passing`` picks the strictness from the rule's operator.

Density basis and reference point
  ``set_density`` requires ``basis='dry'`` or ``'wet'``, and so does
  ``build_statement`` (``density_basis``). A density passed directly to
  ``tonnage_grade`` needs a basis too when the block model has none. A basis that
  contradicts the block model raises an error. A density given per domain is applied per domain in mixed
  contact cells. Missing density gives NaN tonnes and is never treated as zero.
  ``build_statement`` also requires ``reference_point`` (for example
  ``'in situ'`` or ``'plant feed'``).

Domains and cell membership
  A domain is a ``(lith_id, fault_block_id)`` pair. Shape masks test the cell
  centre. Above a surface means ``z > surface``, and below means
  ``z <= surface``. Quality bounds and the cut-off are inclusive, and cells with
  a NaN grade fail.

Rounding
  Statements are unrounded. Only ``standards.perc_2021`` rounds, at presentation
  time. ``round_sig`` rounds to significant figures with ``decimal`` ROUND_HALF_UP,
  not numpy's round-half-even. For example, 10,863,000 t at 8.23 % becomes 11 Mt at
  8.2 % with 2 significant figures. ``format_statement`` requires ``sf`` and accepts
  a separate ``inferred_sf``. Inferred figures, and totals that include them, are
  qualified with "approximately" unless the CP passes another ``qualifier``. A
  total that includes Inferred is shown only beside the individual categories.
  Rounded rows may not add up to the rounded total, and a note says so.

Randomness
  Every stochastic function takes an explicit ``seed`` and records it. Units
  simulated separately get their own seeds from
  ``realizations.spawn_unit_seeds``.

Limitations and caveats
-----------------------

Estimation and uncertainty
  * The in-house engine approximates the covariance with a finite set of features.
    The size of the set (``n_features``) is recorded. Results approach exact
    kriging as the set grows but are not identical to it.
  * When the observations of a component approach ``n_frequencies`` and the noise
    is small, the data pin down much of that finite basis and conditional variances
    become too small. Each component's conditioning diagnostics record
    ``observations_per_frequency`` and ``effective_observations_per_frequency``
    (the effective count shrinks as noise grows), and a ``FiniteBasisWarning`` (a
    ``UserWarning``) is issued when the effective ratio exceeds
    ``basis_warning_ratio`` (default 0.2; ``None`` switches it off). That value is a
    numerical-health rule of thumb, not a resource threshold: milder under-coverage
    occurs below it. Increase ``n_frequencies`` when it fires.
  * Simulate normal scores on the known-mean path (mean 0,
    ``unknown_mean_variance=None``). The library does not check this. A component
    without observations under an unknown mean returns the prior mean with the
    variance inflated by ``unknown_mean_variance``.
  * Variogram uncertainty is not propagated. Panel intervals and realizations use
    one fixed variogram and fixed domains, so they reflect only the spread of the
    realizations and are likely too narrow. See ``RESULTS.md`` for the
    coverage measured on synthetic data.
  * Each variable is estimated independently (no co-kriging). A derived variable
    (a ratio or a modulus) has NaN variance by design. Independent per-variable
    realizations misstate the uncertainty of derived quantities where the variables
    are correlated.
  * Under simple kriging (known mean) the slope of regression is always 1 and
    carries no information, so it is stored as NaN. Check ``estimation_method``.
    Classification rules never treat NaN as a pass.
  * Kriged estimates are smoothed. A grade-tonnage curve from the estimate
    overstates tonnes above high cut-offs compared with selective units. Curves
    from realizations are at point (cell-centre) support with no change of support,
    which also overstates selectivity. The curve records which source it used.
  * Normal-score tails are clamped to the data range by default. Pass explicit
    ``tails=`` where values beyond the data are needed.

Geometry and tonnage
  * On a regular grid, ``supersample=1`` gives stair-step 0/1 domain indicators.
    Thin units and contacts therefore carry a volume error that shrinks with
    supersampling or a finer grid. With ``supersample > 1`` a cell centre lying on a
    surface keeps its ``lith_block`` unit; the count is in
    ``metadata['centres_on_surface_from_lith_block']``. Cross-check volumes against a tetrahedral mesh
    (``volume_mesh``) where it matters;
    :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py` does this for the
    tutorial deposit.
  * Geological ensembles perturb the inputs the CP chooses
    (``surface_point_jitter`` or a custom function). They cover only that
    uncertainty, not alternative structural concepts.

Indicators and classification
  * ``local_spacing`` (mean distance to the nearest ``n_holes`` holes) is about
    0.7 to 0.75 of a square drill spacing for ``n_holes=4``. It is not on the same
    scale as ``nominal_spacing``.
  * ``n_holes`` is NaN on the in-house engine path, which knows no hole ids. Use a
    ``run_kriging`` estimate or ``dist_nth_hole`` for rules on hole counts.
  * On the in-house engine path ``n_samples`` counts every observation of the
    cell's geological component, not a neighbourhood. It is constant over a domain
    of one component and carries no local information there.
  * When several inputs supply the same indicator, the engine wins for the whole
    key. If the engine covers only part of the estimate's cells, a
    ``UserWarning`` reports the cells dropped. Give consistent inputs (one engine
    per unit, or one pre-scattered mapping) to avoid it.
  * The majority filter changes a cell when a strict majority of its voting
    neighbours agree. A cell with a single voting neighbour can therefore flip on
    that one neighbour.
  * Smoothing and the fallback category can give a cell a category whose rules it
    failed. Both are recorded in the transitions of the classification record.
  * Panel block keys (``block_variance``, ``x_panel_*``) weight active nodes
    equally, while ``sim_cv_panel`` and ``panel_intervals`` weight by tonnes. They
    differ slightly in supersampled contact cells or with variable density.

Extraction test and statement
  * The constraining shell includes waste inside the shell. Always ``combine`` it
    with a cut-off step, or the statement reports classified waste. Build the block
    model with the waste domains included, so that shell cells without material
    cost nothing to mine.
  * After ``combine``, each step's record sits under ``record['parts'][i]['record']``
    (for example the shell's strip ratio and economic parameters).
  * Quality specifications are tested block by block and ignore blending. A cell
    that meets several products takes the one with the lowest ``priority`` value.
  * For the clause 6.7 disclosure and figure, pass the Inferred cells that pass the
    extraction test to both ``assess_extrapolation`` and ``plot_extrapolation``.
  * A variable marked non-additive (a ratio or a modulus) is refused by
    ``build_statement``. Report it per row with ``multivariate.aggregate_derived``,
    which recomputes it from aggregated components.

Evaluation
  * The synthetic truths come from the same simulator family as the estimator, so
    coverage results are optimistic. Different basis seeds and assay noise reduce
    this; see ``RESULTS.md``.
  * Intervals reflect the realizations only: fixed variogram, fixed domains and
    the chosen transform.
  * Panel intervals under-cover at their nominal levels in that study. In the run
    recorded when this guide was written, 90 % intervals of the headline arm (true
    domain, true variogram) covered about 0.79 to 0.86 of the panels depending on
    the drilling design; see ``RESULTS.md`` for the current run. Two
    causes dominate. With sparse drilling the normal-score transform is estimated
    from few samples (the oracle-transform arm gains most there). With dense
    drilling the observations approach ``n_frequencies`` and the finite basis
    takes over (the denser-basis and matched-basis arms gain most there). A
    control with the truth's own basis and law comes within about 0.01 of nominal
    at the 90 % level, so the gap is in these two inputs, not in the interval
    computation.
  * The geological ensemble only tilts orientations with the contacts fixed. Its
    domain probabilities are under-dispersed, and panel content intervals stay
    mostly below nominal coverage even with it.

Citing software versions
------------------------

``RunRecord.software_versions()`` records the installed versions of gempy,
gempy_engine, gempy_plugins, gempy_viewer, gempy_probability, numpy, scipy, torch
and gstools, plus the Python version and platform. It records them under
``T1-4.2(iv)`` with kind ``software``. Pass ``packages=[...]`` to record a different
list. A package that is not installed is recorded with version ``None``. Versions
are read from package metadata, so nothing is imported.

Installed metadata can lag the code in use with editable (development) installs.
For every listed package whose module is already imported, the item therefore also
records the module's ``__version__`` and source folder in ``payload['imported']``
(nothing new is imported), and ``payload['version_mismatch']`` names the packages
whose imported version differs from the metadata (ignoring local ``+...`` labels);
the item summary repeats them. Cite the imported version when they differ.
``gempy_plugins.__version__`` is the plugin's installed version; in an editable
checkout it is frozen at install time, so reinstall (``pip install -e .``) to refresh it.

Each record also carries ``metadata['created_utc']`` (ISO 8601) and
``metadata['run_id']``, a random identifier set when the record is created.
Figure captions quote the run id, so a figure can be matched to its record.
``RunRecord.from_json`` restores both. Because the run id is random, leave it out
when comparing two records or approving test output.

To cite the software in a report, quote the versions from the record and the run
id. For example:

.. code-block:: python

    item = record.by_item('T1-4.2(iv)')[-1]
    versions = item.payload['packages']
    print(f"Estimated with gempy {versions['gempy']}, gempy_engine {versions['gempy_engine']} and "
          f"gempy_plugins {versions['gempy_plugins']} (resource_reporting, alpha); "
          f"run {record.metadata['run_id']} of {record.metadata['created_utc']}.")

Keep ``run_record.json`` with the report files. ``to_markdown`` gives a readable
version grouped by item ID.
