Resource estimation and reporting
---------------------------------

A step-by-step series from drillhole tables to a Mineral Resource statement, on one
synthetic, faulted copper deposit, plus a standalone page on industrial minerals, a page
that draws the copper model in 3D, one on anisotropy and the estimate, and a last
page that runs the whole workflow and writes the report. Each page teaches one step and shows a
figure after each part of it. It ends with the choices it made, what changes with real
data, and a couple of exercises.

The evidence these pages record is organised for a disclosure oriented to the PERC
Reporting Standard 2021. These tools are **not a compliance tool**: classification and
every threshold remain the Competent Person's (CP) decision, and nothing here is a
recommended value. Read :doc:`/resource_reporting` for the scope, the dependencies and
the map from Table 1 items to functions.

**How the pages fit together.** Gallery pages cannot share variables, so each page
first rebuilds the steps before it with one call,
``copper_project(upto=...)`` from ``gempy_plugins.resource_reporting.examples.tutorial_project``.
It then performs its own step in full. The module's ``CHOICES`` lists, once, every
modelling choice and threshold the series uses; each page prints the ones it uses.

The pages follow the order a reader learns in, not the order of the stages. Page 2
builds the block model before page 3 explains compositing, so it borrows page 3's
composites (its density needs them). Page 14 is standalone: it builds its own
industrial-minerals project and estimates with GSTools kriging instead.

.. list-table:: Where each page starts
   :header-rows: 1
   :widths: 10 40 50

   * - Page
     - Starts from ``copper_project(upto=...)``
     - Performs in the open
   * - 1
     - ``'tables'``
     - the ``samples`` stage (desurveying)
   * - 2
     - ``'composites'``
     - the block model of the ``block_model`` stage
   * - 3
     - ``'samples'``
     - the ``composites`` stage and the declustering of ``block_model``
   * - 4
     - ``'block_model'``
     - the geological coordinates of the ``estimate`` stage
   * - 5
     - ``'block_model'``
     - the ``estimate`` stage
   * - 6
     - ``'estimate'``
     - validation (no stage)
   * - 7
     - ``'estimate'``
     - the ``realizations`` stage
   * - 8
     - ``'block_model'``
     - the ``ensemble`` stage
   * - 9
     - ``'ensemble'``
     - the ``indicators`` stage
   * - 10
     - ``'indicators'``
     - the ``classification`` stage
   * - 11
     - ``'classification'``
     - the ``extraction`` stage
   * - 12
     - ``'extraction'``
     - the clause 6.7 assessment (no stage)
   * - 13
     - ``'extraction'``
     - the statement and the run record (no stage)
   * - 14
     - --
     - everything, for an industrial mineral
   * - 15
     - ``'extraction'``
     - 3D views (no new stage)
   * - 16
     - ``'estimate'``
     - the estimate again with a Euclidean metric and a local anisotropy map
   * - 17
     - nothing (runs the whole workflow)
     - every step, then the report

.. list-table:: The series
   :header-rows: 1
   :widths: 8 30 42 20

   * - Page
     - Step
     - What you learn
     - Evidence (item IDs)
   * - 1
     - Drillhole data
     - Collar, survey and assay tables; desurveying; what the CP receives
     - --
   * - 2
     - Domains and block model
     - Domains from the GemPy model, volume fractions, density with a basis
     - ``T1-4.1(i)``, ``T1-3.7(i)``, ``T1-3.7(iv)``
   * - 3
     - Compositing, capping, declustering
     - Sample support and statistics per domain
     - ``T1-4.2(ii)``
   * - 4
     - Spatial continuity
     - Variograms on geological coordinates, and what is assumed
     - ``T1-4.2(ii)``
   * - 5
     - Estimation
     - Kriging weights, kriging variance, efficiency, slope of regression
     - ``T1-4.2(ii)``, ``T1-4.2(iv)``
   * - 6
     - Validation
     - Swath plots, global means, cross-validation
     - ``T1-4.2(v)``
   * - 7
     - Simulation and uncertainty
     - Normal scores, realizations, panel intervals, support
     - ``T1-4.2(ii)``, ``T1-4.4(i)``
   * - 8
     - Geological uncertainty
     - Alternative interpretations, domain probability
     - ``T1-4.1(v)``
   * - 9
     - Confidence indicators
     - Drill spacing and indicators of estimation quality
     - ``T1-3.1(vi)``, ``T1-4.4(i)``
   * - 10
     - Classification
     - The CP's criteria, smoothing and overrides
     - ``T1-4.4(i)``
   * - 11
     - Economic extraction
     - Cut-off, constraining shell, contiguity
     - ``T1-4.3``, ``T1-4.3(i)``
   * - 12
     - Extrapolation
     - The clause 6.7 disclosure of Inferred material
     - ``C6.7``, ``T1-4.2(ii)``
   * - 13
     - Statement and run record
     - Rounding, wording, change since the last statement, the evidence index
     - ``T1-4.5(v)`` to ``(vii)``, ``C6.15`` to ``C6.22``, ``T1-4.2(iv)``
   * - 14
     - Industrial minerals
     - Products from quality specifications on several variables (standalone; GSTools kriging)
     - ``T1-4.2(iii)``, ``T1-4.3``
   * - 15
     - The resource model in 3D
     - Drillholes, surfaces, domains, estimate, categories, shell and extrapolated cells in PyVista
     - --
   * - 16
     - Anisotropy and the estimate
     - Euclidean, single-ratio and local-map estimates compared with the synthetic truth,
       down to the tonnes above cut-off
     - --
   * - 17
     - The resource report
     - The whole workflow in one script, ending in a report (Markdown, HTML and PDF) built
       from the statement, the evidence index and the figures
     - all of the above

**Scope.** Sampling QA/QC, the CP's sign-off and anything beyond Mineral Resources
(Reserves, technical studies, ESG) are out of scope for the whole series.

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

The pages use ``gempy_plugins.resource_reporting`` (alpha), maintained in the
``gempy_plugins`` repository. Each opens with a **Requirements** box and ends with a
**Built with** cell; see :ref:`optional_plugins` for the plugin extras.
