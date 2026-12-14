"""
Metallic Resource Worked Example: Drillholes to Statement
=========================================================

A complete, offline pass through the ``resource_reporting`` tools on a synthetic,
faulted copper deposit: drillhole tables, compositing, capping, a block model,
estimation and simulation on geological coordinates, validation, confidence
indicators, classification, the economic-extraction test, the clause 6.7
extrapolation figure, a rounded statement and a run record indexed by Table 1 item.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
             (both extras: the example imports matplotlib for its figures)
   :Beyond core GemPy: ``gempy_plugins`` (drillholes, compositing, block model, estimation
                       on geological coordinates and the resource-reporting helpers),
                       ``torch`` (the in-house spectral Gaussian-field engine),
                       ``scipy`` (neighbour searches, connected components and the
                       maximum-flow solver of the constraining shell),
                       ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy
"""

# %%
# What this example is, and what it is not
# ----------------------------------------
# The package records **evidence** that a Competent Person (CP) can use when preparing
# a disclosure oriented to the PERC Reporting Standard 2021. It is **not a compliance
# tool**: it never decides that a disclosure meets the standard, ships no default
# threshold and reproduces none of the standard's text. Table 1 items are referred to
# by namespaced IDs such as ``T1-4.2(ii)`` (Table 1, section 4.2, item ii) and clauses
# by IDs such as ``C6.7``; each ID carries a short paraphrase written for this package.
#
# Every number that acts as a threshold below is chosen explicitly in the next cell
# and labelled either *CP-defined for this synthetic example* or *an industry
# convention, used for illustration only*. None of them is a recommendation. The
# deposit is synthetic, so at the end we can also compare the statement with the
# truth, which no real study can do.
#
# The steps, and the evidence each one produces:
#
# ==========================================  =========================================
# Step                                        Evidence (item IDs)
# ==========================================  =========================================
# Structural model                            ``T1-4.1(i)`` (CP note)
# Compositing and capping                     ``T1-4.2(ii)``
# Block model and density                     ``T1-3.7(i)``, ``T1-3.7(iv)``
# Estimation and simulation                   ``T1-4.2(ii)``, ``T1-4.2(iv)``
# Validation against samples                  ``T1-4.2(v)``
# Alternative geological interpretations      ``T1-4.1(v)``
# Drill spacing, indicators, panels           ``T1-3.1(vi)``, ``T1-4.4(i)``
# Classification                              ``T1-4.4(i)``
# Economic-extraction test                    ``T1-4.3``, ``T1-4.3(i)``
# Extrapolation of Inferred material          ``C6.7``, ``T1-4.2(ii)``
# Statement, rounding, change                 ``T1-4.5(v)``, ``T1-4.5(vi)``, ``T1-4.5(vii)``,
#                                             ``C6.15``, ``C6.16``, ``C6.19``, ``C6.22``
# Software and run parameters                 ``T1-4.2(iv)``
# ==========================================  =========================================

# %%
import sys
import tempfile
from pathlib import Path

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import numpy as np
from scipy.spatial import cKDTree

from gempy_plugins.property_estimation.block_model import BlockModel, scatter_active_nodes
from gempy_plugins.property_estimation.capping import cap, capping_diagnostics
from gempy_plugins.property_estimation.compositing import composite
from gempy_plugins.property_estimation.declustering import (
    cell_declustering_weights, declustered_mean, declustering_curve)
from gempy_plugins.property_estimation.drillholes import DrillholeSamples
from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.property_estimation.geological_coordinates import (
    AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
from gempy_plugins.property_estimation.realizations import PropertyRealizations, spawn_unit_seeds
from gempy_plugins.property_estimation.tonnage import grade_tonnage_curve, tonnage_grade
from gempy_plugins.property_estimation.transforms import NormalScoreTransform
from gempy_plugins.property_estimation.validation import cross_validate, global_mean_check, swath
from gempy_plugins.resource_reporting import (
    Category, ClassificationCriteria, CutoffRule, LocalSpacingOptions, MajorityFilter, MinContiguousVolume,
    PanelScheme, Rule, Smoothing, apply_cutoff, assess_extrapolation, assign_categories, build_statement, combine,
    compute_indicators, figure_evidence, hole_reference_points, max_distance_by_category, min_contiguous_volume,
    nominal_spacing, panel_intervals, plot_categories_section, plot_extrapolation, plot_grade_tonnage,
    plot_panel_intervals, plot_rpeee, plot_swath, rpeee, run_perturbed_ensemble, surface_point_jitter)
from gempy_plugins.resource_reporting.evaluation import drill_clustered, drill_regular, make_synthetic_truth
from gempy_plugins.resource_reporting.panels import panel_means
from gempy_plugins.resource_reporting.run_record import RunRecord
from gempy_plugins.resource_reporting.standards.perc_2021 import (
    TABLE1_ITEMS, evidence_index, format_statement)

OUT = Path(tempfile.mkdtemp(prefix='metallic_resource_'))   # figures and the run record go here
record = RunRecord('Synthetic metallic resource worked example')   # figure captions quote its run id
print(f"Output folder: {OUT}; run id {record.metadata['run_id']}")

# %%
# The CP's choices
# ----------------
# Every threshold and modelling choice used below, in one place. Changing any of them
# changes the result; the run record keeps each one next to the step that used it.

# %%
# Data handling
COMPOSITE_LENGTH_M = 5.0          # CP-defined for this synthetic example
COMPOSITE_MIN_FRACTION = 0.5      # CP-defined for this synthetic example (residuals shorter than half are merged)
CAP_CANDIDATES_PCT = (1.9, 2.1, 2.3)   # CP-defined for this synthetic example (caps compared, not applied)
CAP_PCT = 2.1                     # CP-defined for this synthetic example
DECLUSTER_CELL_M = (20.0, 20.0, 10.0)  # CP-defined for this synthetic example (about the regular hole spacing)
DECLUSTER_CURVE_M = (5.0, 10.0, 20.0, 40.0)   # CP-defined for this synthetic example (cell sizes compared)

# Estimation (variogram-like choices; in a real study fitted to the composites)
ANISOTROPY_RATIO = 2.0            # CP-defined for this synthetic example (along-bedding / across-bedding range)
LENGTH_SCALE_M = 9.0              # CP-defined for this synthetic example (across-bedding Gaussian length scale)
NUGGET_FRACTION = 0.3             # CP-defined for this synthetic example (noise variance / sill, added on top of the sill)
UNKNOWN_MEAN_FACTOR = 10.0        # CP-defined for this synthetic example (prior variance of the local mean / sill)
N_FREQUENCIES = 1024              # CP-defined for this synthetic example (finite-feature basis size)
N_REALIZATIONS = 64               # CP-defined for this synthetic example
EMBEDDING = dict(stencil_radius=2, landmarks=32, dimensions=3)   # CP-defined for this synthetic example
BASIS_SEED, MASTER_SEED, GEOLOGY_SEED = 101, 2026, 7             # seeds (recorded; not thresholds)

# Geological uncertainty
CONTACT_SIGMA_Z_M = 2.0           # CP-defined for this synthetic example (vertical uncertainty of contacts)
N_GEOLOGICAL_REALIZATIONS = 12    # CP-defined for this synthetic example

# Indicators, panels and classification
NTH_HOLE = 3                      # CP-defined for this synthetic example
SPACING_N_HOLES = 4               # CP-defined for this synthetic example
PANEL_REBLOCK = (3, 3, 3)         # CP-defined for this synthetic example (12 m panels, a few thousand t)
PANEL_LEVEL = 0.9                 # an industry convention, used for illustration only (90 % intervals)
MEASURED_KE, MEASURED_DIST_M, MEASURED_PDOMAIN = 0.8, 15.0, 0.9      # CP-defined for this synthetic example
INDICATED_KE, INDICATED_DIST_M, INDICATED_PDOMAIN = 0.5, 30.0, 0.75  # CP-defined for this synthetic example
INFERRED_DIST_M = 40.0            # CP-defined for this synthetic example
SMOOTHING_PASSES = 1              # CP-defined for this synthetic example
SMOOTHING_CONNECTIVITY = 6        # CP-defined for this synthetic example (face neighbours)
MIN_PATCH_M3 = 1000.0             # CP-defined for this synthetic example (about sixteen 4 m cells)

# Economic-extraction test (illustrative numbers, not market data)
CUTOFF_PCT = 0.4                  # CP-defined for this synthetic example (near the marginal cut-off implied below)
PREVIOUS_CUTOFF_PCT = 0.5         # CP-defined for this synthetic example (the "previous" statement)
ECONOMICS = dict(price=7000.0, recovery=0.85, mining_cost=6.0, processing_cost=20.0, selling_cost=600.0,
                 revenue_factor=1.0, slope_deg=40.0)   # CP-defined for this synthetic example
MIN_CONTIGUOUS_M3 = 1000.0        # CP-defined for this synthetic example
CONTIGUITY_CONNECTIVITY = 'face'  # CP-defined for this synthetic example
GT_CUTOFFS_PCT = np.round(np.arange(0., 2.01, 0.1), 2)   # CP-defined for this synthetic example (curve points)

# Clause 6.7 and presentation
EXTRAPOLATION_FACTOR = 1.0        # CP-defined for this synthetic example (x nominal spacing)
STATEMENT_SF, INFERRED_SF = 3, 2  # an industry convention, used for illustration only
SWATH_WIDTH_M = 12.0              # CP-defined for this synthetic example
SECTION, SECTION_WINDOW_M = ('y', 20.), 6.   # figure section and the sample window drawn on it

# %%
# A synthetic deposit with a known truth
# --------------------------------------
# ``make_synthetic_truth`` builds the offline faulted model (two layers cut by a
# vertical fault at x = 50 m), then a lognormal Cu grade and a correlated dry density.
# Each fault block of the mineralised ``lower`` unit gets an independent draw, so
# continuity stops at the fault. These parameters define the synthetic world, not
# CP choices; the CP never sees them.
#
# The truth comes from the same finite-feature simulator family as the estimator used
# below, so agreement with it is partly circular. We therefore give the estimator a
# different basis seed and basis size, and add assay noise when drilling.

# %%
RESOLUTION = (25, 10, 25)          # 4 m cells over 100 x 40 x 100 m
truth = make_synthetic_truth(             # parameters of the synthetic world, unknown to the CP
    'faulted', RESOLUTION, seed=5, range_m=45., log_mean=-0.2, log_std=0.7, density_mean=2.75, density_std=0.07,
    density_correlation=0.5, mineralised_unit='lower', grade_unit='%', density_basis='dry', grade_name='cu',
    anisotropy=(1., 0.5), model_kwargs=dict(compute_gradients=True))   # gradients: see the CP's model below
print(f"Truth: {truth.covariance['model']} covariance of the normal scores, practical range "
      f"{truth.covariance['practical_range']} m, {truth.covariance['n_frequencies']} spectral features")

# %%
# Virtual drilling
# ----------------
# Two campaigns, as a project would have them: a regular 20 m pattern and a later
# cluster of six infill holes. All holes dip 70 degrees to the east (azimuth 90), so
# holes collared west of the fault cross it at depth (counted below from the logged
# fault blocks). Assays carry 15 % multiplicative noise. Only the tables
# leave this cell, as a CP would receive them: the estimate, the classification and the
# statement use the tables, the structural model and the CP's choices. The truth
# reappears only in comparisons marked as possible because the deposit is synthetic.

# %%
# the drilling programme of the synthetic project (data acquisition, not thresholds)
regular = drill_regular(truth, 20., sample_length=2.5, seed=11, azimuth=90., dip=-70., jitter=2., assay_noise=0.15)
infill = drill_clustered(truth, 6, n_clusters=1, cluster_radius=12., sample_length=2.5, seed=12, azimuth=90.,
                         dip=-70., assay_noise=0.15)


def merge_campaigns(campaigns):
    """Concatenate collar/survey/assay tables of several campaigns, prefixing hole ids."""
    merged = {}
    for prefix, campaign in campaigns:
        for name in ('collar', 'survey', 'assay'):
            table = {key: np.asarray(values) for key, values in campaign.tables[name].items()}
            table['hole_id'] = np.char.add(prefix, table['hole_id'].astype(str))
            merged.setdefault(name, []).append(table)
    return {name: {key: np.concatenate([t[key] for t in tables]) for key in tables[0]}
            for name, tables in merged.items()}


tables = merge_campaigns([('A-', regular), ('B-', infill)])
lithology = {key: np.concatenate([np.asarray(c.tables['lithology'][key]) for c in (regular, infill)])
             for key in ('lith', 'fault_block')}
lithology['hole_id'] = np.concatenate([np.char.add(prefix, np.asarray(c.tables['lithology']['hole_id']).astype(str))
                                       for prefix, c in (('A-', regular), ('B-', infill))])
crossing = [str(h) for h in np.unique(lithology['hole_id'])
            if len(np.unique(lithology['fault_block'][lithology['hole_id'] == h])) > 1]
print(f"{len(crossing)} of {len(np.unique(lithology['hole_id']))} holes cross the fault: {crossing}")
print({name: len(table['hole_id']) for name, table in tables.items()}, 'rows; assay columns:', list(tables['assay']))

# %%
# Drillhole samples from the tables
# ---------------------------------
# ``DrillholeSamples.from_tables`` desurveys the holes by minimum curvature
# (azimuth clockwise from +y, dip negative downwards) and keeps the logged unit of
# each interval as its domain.

# %%
samples = DrillholeSamples.from_tables(tables['collar'], tables['survey'], tables['assay'], domain_column='lith')
print(f"{len(samples)} intervals in {len(samples.holes)} holes; desurvey: {samples.metadata['desurvey']['method']}")

# %%
# The CP's structural model
# -------------------------
# The domains come from a GemPy model. For brevity the CP's model here is the GemPy
# model that generated the truth (``truth.geo_model``), computed with scalar-field
# gradients so that geological coordinates can be built on it. A real study would
# interpolate it from logged contacts (``campaign.contacts``) and mapping, and that model would
# differ from the truth. GemPy records how the model was built, but the assumptions
# behind it are a CP note (``T1-4.1(i)`` has no automatic producer).

# %%
geo_model = truth.geo_model
units = list(geo_model.structural_frame.elements_names)
LOWER = units.index('lower') + 1                      # lith id of the mineralised unit
block_model = BlockModel.from_geo_model(geo_model)    # every domain, waste included
fault_blocks = sorted(int(f) for f in np.unique(block_model.fault[block_model.lith == LOWER]))
WEST, EAST = 'lower unit, west block', 'lower unit, east block'
assert fault_blocks == [0, 1], fault_blocks     # one fault, two blocks: west (0) and east (1) of x = 50 m
DOMAINS = {WEST: (LOWER, 0), EAST: (LOWER, 1)}
LOWER_GROUP = tuple(DOMAINS.values())
print('Units:', units, '| mineralised domains:', DOMAINS)
print('Block-model domains (lith, fault) -> cells:',
      {key: int(fraction.sum()) for key, fraction in block_model.volume_fraction.items()})

# %%
# Compositing at domain contacts
# ------------------------------
# Composites break at every change of logged unit, so no composite mixes mineralised
# material and waste. The logged domain is the unit only, so in a hole that crosses the fault inside
# the ``lower`` unit a composite can straddle the fault; it later takes the domain of the
# cell that holds its midpoint. The length and the residual rule are the CP's choices
# (``T1-4.2(ii)``).

# %%
composites, compositing_report = composite(samples, COMPOSITE_LENGTH_M, min_fraction=COMPOSITE_MIN_FRACTION,
                                           break_on_domain=True, weight_by='length')
print(compositing_report.to_evidence()[0].summary)

# %%
# Capping: diagnostics first, then an explicit cap
# ------------------------------------------------
# ``capping_diagnostics`` describes the upper tail and the effect of the candidate
# caps; it applies none. The CP then picks one, and ``cap`` records its effect
# (``T1-4.2(ii)``). The cap is assessed on the pooled ``lower``-unit composites of
# both fault blocks, a CP choice; the west block is the richer one, and in this run
# the cap acts there only.

# %%
logged = composites.logged_domain.astype(int)
cu_lower = np.where(logged == LOWER, composites.variables['cu'], np.nan)
diagnostics = capping_diagnostics(cu_lower, candidates=CAP_CANDIDATES_PCT)
print('Percentiles of the composites (%):', {k: round(v, 3) for k, v in diagnostics.metadata['percentiles'].items()})
for candidate, effect in diagnostics.candidates.items():
    print(f"  cap {candidate:g} %: {effect['n_capped']} composites capped, "
          f"{100 * effect['metal_removed_fraction']:.2f} % of the metal removed")
cu_capped, capping_report = cap(cu_lower, CAP_PCT)
composites.variables['cu_cap'] = cu_capped
print(capping_report.to_evidence()[0].summary)

# %%
# Density with a recorded basis
# -----------------------------
# The block model keeps every domain, waste included: the constraining shell later
# has to pay for the waste it removes. Density is the mean measured dry density of the
# composites in each logged unit, set per domain with its basis (``T1-3.7(i)``,
# ``T1-3.7(iv)``). There is no default density and no default basis.

# %%
density_by_unit = {lith: float(np.nanmean(composites.variables['density'][logged == lith]))
                   for lith in np.unique(block_model.lith)}
block_model.set_density({key: density_by_unit[key[0]] for key in block_model.volume_fraction}, basis='dry')
print('Dry density by unit (t/m3):', {units[lith - 1]: round(rho, 3) for lith, rho in density_by_unit.items()})

# %%
# Domains of the samples and declustering
# ---------------------------------------
# Samples are assigned to the domain of the cell that holds them. Declustering
# weights are computed per domain, because the infill cluster would otherwise dominate
# the mean of the east block. The declustering curve shows how the mean depends on the
# cell size, which is the CP's choice.

# %%
data = composites.to_conditioning_data('cu_cap')
raw = geo_model.solutions.raw_arrays
data.assign_domains(geo_model, raw.lith_block, raw.fault_block)
by_domain = {}
for label, key in DOMAINS.items():
    subset = data.for_domain(key)
    subset.weights = cell_declustering_weights(subset.xyz, DECLUSTER_CELL_M)
    by_domain[label] = subset
    sizes, means = declustering_curve(subset.xyz, subset.values, DECLUSTER_CURVE_M)
    print(f"{label}: {len(subset)} composites in {len(np.unique(subset.hole_id))} holes, naive mean "
          f"{subset.values.mean():.3f} %, declustered {declustered_mean(subset.values, subset.weights):.3f} %; "
          f"curve {dict(zip(sizes.tolist(), np.round(means, 3).tolist()))}")
outside = len(data) - sum(len(subset) for subset in by_domain.values())
print(f"Capped composites outside both mineralised domains (nearest cell in another unit): {outside}")

# %%
# Estimation and simulation on geological coordinates
# ---------------------------------------------------
# The in-house engine works on *geological coordinates*: an embedding of each fault
# block of the ``lower`` unit in which distances follow the bedding (continuity
# ``ANISOTROPY_RATIO`` times longer along bedding than across it) and stop at the
# fault and the unit contacts. For each domain:
#
# * **Realizations** for uncertainty: the composites are normal-score transformed
#   (with the declustering weights) and simulated on the *known-mean* path (mean 0,
#   ``unknown_mean_variance=None``). An unknown mean would push the latent variance
#   above 1 and pile values up in the tails of the back-transform. Each domain draws
#   from its own seed (``spawn_unit_seeds``).
# * **Estimate** for the statement: the capped grades are conditioned directly with an
#   unknown local mean (``unknown_mean_variance`` set), which approximates ordinary
#   kriging and makes the slope of regression informative. The posterior moments give
#   the estimate and its kriging variance. The normal-score posterior mean is never
#   back-transformed as an estimate.
#
# Samples are attached to the active node of the cell that holds them, and the
# nugget-like noise lets several composites share a cell.

# %%
cell_tree = cKDTree(block_model.cell_centers)
seeds = spawn_unit_seeds(MASTER_SEED, len(DOMAINS))
engines, ok_engines, realization_parts = {}, {}, []
posterior = {name: np.full(block_model.n_cells, np.nan) for name in ('mean', 'variance')}
for (label, key), seed in zip(DOMAINS.items(), seeds):
    subset = by_domain[label]
    metric = GeologicalMetricField.from_gempy(geo_model, 'lower', fault_block=key[1],
                                              anisotropy_ratio=ANISOTROPY_RATIO)
    graph = AnisotropicGraph.from_metric(metric, stencil_radius=EMBEDDING['stencil_radius'])
    embedding = GeologicalEmbedding.from_graph(graph, landmarks=EMBEDDING['landmarks'],
                                               dimensions=EMBEDDING['dimensions'])
    cells = cell_tree.query(subset.xyz)[1]
    position = np.minimum(np.searchsorted(embedding.node_indices, cells), len(embedding.node_indices) - 1)
    attached = embedding.node_indices[position] == cells
    if not attached.all():   # a composite whose cell lies outside the unit's embedding (not the case here)
        raise ValueError(f"{label}: {int((~attached).sum())} composites fall outside the embedded unit")
    nodes, values, weights = position, subset.values, subset.weights
    print(f"{label}: {len(embedding.node_indices)} active nodes hold the {len(subset)} composites")

    transform = NormalScoreTransform.fit(values, weights)
    unit_sill = GaussianFieldSimulator(embedding, GaussianCovariance(LENGTH_SCALE_M, 1.0), dtype='float64',
                                       n_frequencies=N_FREQUENCIES, basis_seed=BASIS_SEED)
    latent = unit_sill.condition(nodes, transform.forward(values), mean=0., noise_variance=NUGGET_FRACTION)
    draws = latent.simulate(realizations=N_REALIZATIONS, seed=seed)
    realization_parts.append(PropertyRealizations.from_conditional_gaussian(
        draws, n_cells=block_model.n_cells, transform=transform, name='cu'))

    mean = declustered_mean(values, weights)
    sill = float(np.cov(values, aweights=weights))
    grade_sim = GaussianFieldSimulator(embedding, GaussianCovariance(LENGTH_SCALE_M, sill), dtype='float64',
                                       n_frequencies=N_FREQUENCIES, basis_seed=BASIS_SEED)
    ok = grade_sim.condition(nodes, values, mean=mean, noise_variance=NUGGET_FRACTION * sill,
                             unknown_mean_variance=UNKNOWN_MEAN_FACTOR * sill)
    moments = ok.moments()
    for name, array in (('mean', moments.mean), ('variance', moments.variance)):
        cells_values = scatter_active_nodes(array.numpy(), embedding.node_indices, block_model.n_cells)
        posterior[name] = np.where(np.isfinite(posterior[name]), posterior[name], cells_values)
    engines[label] = dict(simulator=grade_sim, embedding=embedding, nodes=nodes, mean=mean, sill=sill)
    ok_engines[label] = ok
    print(f"   estimator: {ok.estimation_method}, declustered mean {mean:.3f} %, sill {sill:.3f} %^2")

realizations = PropertyRealizations.combine(realization_parts, name='cu')
block_model.add_field('cu', posterior['mean'], unit='%')
block_model.add_field('cu_kriging_variance', posterior['variance'], unit='%^2')
print(f"Realizations: {realizations.values.shape} (point support at cell centres), seeds {seeds}")

# %%
# Validation against the samples
# ------------------------------
# Three checks of the model against the data (``T1-4.2(v)``); no tolerance is applied,
# judging them is the CP's job:
#
# * a **swath plot** along x, which crosses the fault, with declustered sample means
#   (each domain's weights scaled to its volume);
# * the **global mean** of the estimate against the declustered mean, per domain;
# * **hole-out cross-validation**: every composite of a hole is left out together and
#   re-estimated from the other holes with the same engine settings.

# %%
volumes = {label: block_model.cell_volume * block_model.volume_fraction[key].sum() for label, key in DOMAINS.items()}
swath_samples = data.for_domain(LOWER_GROUP)
swath_weights = np.zeros(len(swath_samples))
for label, key in DOMAINS.items():
    inside = (swath_samples.fault_id == key[1])
    swath_weights[inside] = by_domain[label].weights * volumes[label] / sum(volumes.values())
lower_cells = block_model.domain_volume_fraction(LOWER_GROUP) > 0
swath_result = swath(block_model, swath_samples, 'cu', axis=0, width=SWATH_WIDTH_M, mask=lower_cells,
                     sample_weights=swath_weights)
fig_swath, _ = plot_swath(swath_result, unit='%', record=record, caption='Swath along x of the Cu estimate and of the '
                          'declustered capped composites; the fault is at x = 50 m.')

validation_reports = [swath_result]
for label, key in DOMAINS.items():
    subset, engine = by_domain[label], engines[label]
    check = global_mean_check(block_model, 'cu', declustered_mean(subset.values, subset.weights),
                              mask=block_model.volume_fraction[key] > 0)
    print(f"{label}: estimate mean {check.estimate_mean:.3f} %, declustered {check.declustered_mean:.3f} % "
          f"({100 * check.relative_difference:+.1f} %)")

    def engine_estimator(training, query_xyz, engine=engine):
        """Re-condition the domain's engine on the training holes; point estimate and error variance."""
        embedding = engine['embedding']
        train_nodes = np.searchsorted(embedding.node_indices, cell_tree.query(training.xyz)[1])
        query_nodes = np.searchsorted(embedding.node_indices, cell_tree.query(query_xyz)[1])
        field = engine['simulator'].condition(train_nodes, training.values, mean=engine['mean'],
                                              noise_variance=NUGGET_FRACTION * engine['sill'],
                                              unknown_mean_variance=UNKNOWN_MEAN_FACTOR * engine['sill'])
        values = engine['mean'] + field.weights(query_nodes) @ (training.values - engine['mean'])
        variance = field.diagnostics_for(query_nodes)['kriging_variance'] + NUGGET_FRACTION * engine['sill']
        return values, variance

    engine_estimator.__name__ = 'engine_unknown_mean_point'
    result = cross_validate(subset, engine_estimator, by='hole')
    stats = result.statistics()
    print(f"   hole-out cross-validation: mean error {stats['mean_error']:+.3f} %, correlation "
          f"{stats['correlation']:.2f}, slope {stats['regression_slope']:.2f}, "
          f"mean squared standardised error {stats['mean_squared_standardized_error']:.2f}")
    validation_reports += [check, result]

# %%
# The checks are read together, and per domain. In this run the estimate means sit
# within a few per cent of the declustered means and the cross-validation errors are
# centred on zero. The mean squared standardised error is about 1 in the east block but
# about half that in the west block, where the stated kriging variance is roughly twice
# the observed error: the uncertainty there is overstated. The east block, whose
# grades vary little compared with the assay noise, cross-validates less well than the
# west block: neighbouring holes predict it only weakly. That is evidence the CP may
# weigh against high confidence there, whatever the distance-based indicators say.

# %%
# Alternative geological interpretations
# --------------------------------------
# A small perturbed ensemble: the surface points of both horizons are jittered
# vertically (``CONTACT_SIGMA_Z_M``) and the model is recomputed
# ``N_GEOLOGICAL_REALIZATIONS`` times. The per-cell probability of the modelled domain
# and the entropy become indicators (``T1-4.1(v)``). Sample domains are re-derived in
# each realization (``sample_domains='reassign'``); the share of realizations in which
# each composite stays in the ``lower`` unit shows how robust the domaining is. With
# 12 realizations ``domain_probability`` moves in steps of 1/12, so the rules below
# that use 0.9 and 0.75 mean 11 and 9 of 12 realizations.

# %%
ensemble = run_perturbed_ensemble(geo_model, surface_point_jitter((0., 0., CONTACT_SIGMA_Z_M),
                                                                   elements=['upper', 'lower']),
                                  N_GEOLOGICAL_REALIZATIONS, seed=GEOLOGY_SEED,
                                  sample_domains='reassign')
sample_cells = cell_tree.query(swath_samples.xyz)[1]
stays_lower = (ensemble.lith_at(sample_cells) == LOWER).mean(axis=0)
print(f"Composites in the lower unit in every realization: {np.mean(stays_lower == 1):.0%}; "
      f"lowest share {stays_lower.min():.2f}")

# %%
# Drill spacing, confidence indicators and panels
# -----------------------------------------------
# Indicators are computed per domain, each with its own samples, engine and
# realizations, so no distance or weight crosses the fault, then merged. They include
# the point kriging variance, the kriging efficiency, the slope of regression (finite
# here because the estimator has an unknown mean), the distance to the nearest sample
# and to the ``NTH_HOLE``-th nearest hole, the local drill spacing, the simulated
# coefficient of variation of panel grades and the domain stability
# (``T1-4.4(i)``, ``T1-3.1(vi)``). ``n_holes`` stays NaN on the engine path, which knows
# no hole ids, so the hole-based rule uses ``dist_nth_hole`` instead. Kriging variance
# depends only on the data geometry and the variogram, so it is never used alone. The
# panel keys on block support (``block_variance``, ``x_panel_*``) weight the active nodes
# of a panel equally, while ``sim_cv_panel`` and the panel intervals weight cells by
# tonnes; the two differ slightly where density varies.

# %%
indicator_reports, merged = [], {}
for label, key in DOMAINS.items():
    report = compute_indicators(block_model, by_domain[label], engine=ok_engines[label], realizations=realizations,
                                domain_ensemble=ensemble, panel=PanelScheme(reblock=PANEL_REBLOCK), domain=key,
                                nth_hole=NTH_HOLE, spacing=LocalSpacingOptions(n_holes=SPACING_N_HOLES, plane='xy',
                                                                               point='top'))
    indicator_reports.append(report)
    for name, values in report.items():
        merged[name] = values if name not in merged else np.where(np.isfinite(merged[name]), merged[name], values)
print('Indicators (median over the lower unit):')
for name in ('kriging_efficiency', 'slope_of_regression', 'dist_nearest', 'dist_nth_hole', 'local_spacing',
             'sim_cv_panel', 'domain_probability'):
    print(f"  {name:<22} {np.nanmedian(merged[name]):.3g}")

regular_holes = np.char.startswith(swath_samples.hole_id.astype(str), 'A-')
_, regular_tops = hole_reference_points(swath_samples, point='top', mask=regular_holes)
spacing_result = nominal_spacing(regular_tops, method='nearest_neighbour_median', plane='xy')
print(f"Nominal spacing of the regular campaign at the top of the lower unit: "
      f"{spacing_result.nominal_spacing:.1f} m")

# %%
# Panel intervals carry the uncertainty of the realizations on a support larger than
# a cell: here 90 % intervals of the tonnage-weighted grade of 12 m panels. Because the
# deposit is synthetic, the true panel grades can be overlaid. These intervals carry
# only the uncertainty in the realizations: the variogram, the domains and the
# geological model are fixed, the grades were capped and the normal-score tails stop at
# the data range, so the richest panels are out of reach. Expect
# fewer panels than the nominal 90 % to contain their true grade.

# %%
intervals = panel_intervals(realizations, block_model, PanelScheme(reblock=PANEL_REBLOCK), PANEL_LEVEL,
                            domain=LOWER_GROUP)
true_panel_grade = panel_means(truth.grade[None, :], intervals.panels)[0][0]
print(f"{intervals.n_panels} panels, median relative half-width {np.nanmedian(intervals.rel_halfwidth):.2f}, "
      f"true grade inside the interval for {np.mean(intervals.contains(true_panel_grade)):.0%} of panels")
fig_panels, _ = plot_panel_intervals(intervals, truth=true_panel_grade, variable='cu', unit='%', record=record,
                                     caption='Simulated 90 % intervals of 12 m panel grades; markers are the '
                                             'synthetic truth.')

# %%
# Classification with CP-defined criteria
# ---------------------------------------
# The rules, the rationale and the smoothing are the CP's; ``assign_categories``
# applies them and records every count (``T1-4.4(i)``). Rules are tested from Measured
# to Inferred and the first match wins; a NaN indicator never satisfies a rule. Two
# behaviours to keep in mind when reading the result:
#
# * the majority filter changes a cell when more than half of its voting neighbours in
#   the same domain agree, so a cell with a single voting neighbour follows it (one of
#   one is more than half);
# * smoothing and the fallback can give a cell a category whose rules it failed; both
#   appear in the recorded transitions.
#
# The rules see indicators, not the cross-validation above. Here the CP decides that the
# weak cross-validation of the east block does not support Measured there and
# downgrades those cells to Indicated with an explicit **override**. Overrides are
# applied last, each with its written reason and recorded cell count.

# %%
criteria = ClassificationCriteria(
    rules={
        Category.MEASURED: [Rule('kriging_efficiency', '>=', MEASURED_KE), Rule('dist_nth_hole', '<=', MEASURED_DIST_M),
                            Rule('domain_probability', '>=', MEASURED_PDOMAIN)],
        Category.INDICATED: [Rule('kriging_efficiency', '>=', INDICATED_KE),
                             Rule('dist_nth_hole', '<=', INDICATED_DIST_M),
                             Rule('domain_probability', '>=', INDICATED_PDOMAIN)],
        Category.INFERRED: [Rule('dist_nearest', '<=', INFERRED_DIST_M)],
    },
    rationale=('Synthetic example. Measured needs three holes within about one pattern spacing of the infill, a '
               'high kriging efficiency and a stable domain; Indicated the same at the regular 20 m pattern; '
               'Inferred any material within two pattern spacings of a sample. Panel intervals were reviewed '
               'alongside and support the split.'),
    convention_label=None,     # the CP's own criteria, recorded as 'CP-defined'
    smoothing=Smoothing((MajorityFilter(connectivity=SMOOTHING_CONNECTIVITY, passes=SMOOTHING_PASSES,
                                        include_unclassified=False),
                         MinContiguousVolume(min_volume_m3=MIN_PATCH_M3, connectivity=SMOOTHING_CONNECTIVITY,
                                             categories=(Category.MEASURED, Category.INDICATED),
                                             action='downgrade'))),
    fallback=Category.UNCLASSIFIED)
proposal = assign_categories(merged, criteria, block_model=block_model)
east_measured = (proposal.category == Category.MEASURED.code) & (block_model.volume_fraction[DOMAINS[EAST]] > 0)
override = (east_measured, Category.INDICATED, 'CP judgement for this synthetic example: hole-out cross-validation '
            'of the east block is weak, so its grades are not known well enough for Measured')
classification = assign_categories(merged, criteria, block_model=block_model, overrides=[override])
print('Label:', classification.convention_label)
for stage, counts in classification.record['counts'].items():
    print(f"  {stage:<16} {counts}")
for step in classification.record['smoothing_steps']:
    print(f"  {step['method']}: transitions {step.get('transitions')}")
for applied in classification.record['overrides']:
    print(f"  override to {applied['category']}: {applied['cells']} cells, changes {applied['transitions']}")
fig_categories, _ = plot_categories_section(classification, block_model, section=SECTION, samples=swath_samples,
                                            sample_window=SECTION_WINDOW_M,
                                            record=record,
                                            caption='Proposed categories after smoothing and the CP override.')

# %%
# The economic-extraction test
# ----------------------------
# Only material that passes the economic-extraction test is reported (``T1-4.3``).
# Two steps, combined:
#
# * a **cut-off**: a cell passes when ``cu >= CUTOFF_PCT`` (the package convention is
#   inclusive, ``grade >= cut-off``);
# * a **constraining shell** from a maximum-closure optimisation of block values with
#   CP-defined economics. It is a screening shell, not a pit design, and it contains
#   waste. A statement from the shell alone would report classified waste, so the shell
#   is always combined with the cut-off.
#
# A minimum contiguous volume then drops isolated groups of cells; here the kept cells
# form one connected body and nothing is dropped, but the record shows the check was
# made. After ``combine`` each step's record (for example the shell's strip ratio) sits
# under ``record['parts']``. In this run the shell removes much of the low-grade east
# block material that passes the cut-off: it cannot pay for the waste above it.

# %%
economics = rpeee.EconomicParameters(**ECONOMICS, basis='synthetic USD; price per t Cu; costs per t rock; '
                                                       'CP-defined for this synthetic example')
values = rpeee.block_value(block_model, 'cu', economics, density=None, grade_factor=0.01)   # % -> t Cu per t
shell = rpeee.compute_pit_shell(block_model, values, slopes=economics.slope_deg)
cutoff = apply_cutoff(block_model, CutoffRule('cu', '>=', CUTOFF_PCT, basis='in situ Cu %, CP-defined for this '
                                              'synthetic example', unit='%'))
test = combine(cutoff, shell)
test = combine(test, min_contiguous_volume(test, block_model, volume_m3=MIN_CONTIGUOUS_M3,
                                                    connectivity=CONTIGUITY_CONNECTIVITY))
print(f"Cells passing the cut-off {int(cutoff.mask.sum())}, inside the shell {int(shell.mask.sum())}, both "
      f"{int((cutoff.mask & shell.mask).sum())}, after the contiguity step {int(test.mask.sum())}")
shell_record = next(part['record'] for part in test.record['parts'] if 'shell' in part['steps'])
print(f"Shell strip ratio {shell_record['tonnes']['strip_ratio']:.2f}; implied marginal cut-off "
      f"{values.record['implied_marginal_cutoff_grade']:.3f} % (from the economics; the cut-off above is a "
      f"separate choice)")
fig_rpeee, _ = plot_rpeee(test, block_model, section=SECTION, record=record,
                          caption='Economic-extraction test: cut-off, constraining shell and minimum '
                                  'contiguous volume.')

# %%
# Grade-tonnage curves inform the choice of cut-off (``T1-4.3(i)``). The curve from the
# estimate is smoothed; the curve from the realizations is at point (cell-centre)
# support and overstates selectivity relative to mining-block units.

# %%
gt_estimate = grade_tonnage_curve(block_model, lower_cells, 'cu', GT_CUTOFFS_PCT, domain=LOWER_GROUP)
gt_simulated = grade_tonnage_curve(block_model, lower_cells, 'cu', GT_CUTOFFS_PCT, realizations=realizations,
                                   domain=LOWER_GROUP)
fig_gt, _ = plot_grade_tonnage([gt_estimate, gt_simulated], labels=['estimate', 'realizations'], record=record,
                               caption='Grade-tonnage curves of the lower unit.')

# %%
# Extrapolation of Inferred material (clause 6.7)
# -----------------------------------------------
# The assessment uses the cells that would be reported as Inferred: Inferred **after**
# the economic-extraction test. A cell counts as extrapolated when its nearest sample
# is further than ``EXTRAPOLATION_FACTOR`` times the nominal spacing of the regular
# campaign. Distances are Euclidean from each cell centre to the nearest capped
# composite of the ``lower`` unit, from either fault block (unlike the per-domain
# indicators); a variogram metric or per-domain samples are other recorded bases. The
# figure is the diagram that accompanies the share and the distance.

# %%
inferred_reported = (classification.category == Category.INFERRED.code) & test.mask
extrapolation = assess_extrapolation(block_model, swath_samples.xyz, inferred_reported, basis='distance',
                                     nominal_spacing=spacing_result, factor=EXTRAPOLATION_FACTOR,
                                     domain=LOWER_GROUP)
print(extrapolation.to_evidence()[0].summary)
print(f"Largest nearest-sample distance: {extrapolation.metadata['max_distance_extrapolated_m']:.1f} m over the "
      f"extrapolated cells, {extrapolation.max_distance:.1f} m over all reported Inferred cells")
print('Largest nearest-sample distance by category (m):',
      {c.value: round(d, 1) for c, d in max_distance_by_category(block_model, swath_samples.xyz,
                                                                 classification.category).items()})
fig_extrapolation, _ = plot_extrapolation(extrapolation, block_model, swath_samples, section=SECTION,
                                          mask=inferred_reported, sample_window=SECTION_WINDOW_M, record=record,
                                          caption='Inferred cells after the economic-extraction test.')

# %%
# The statement
# -------------
# ``build_statement`` reports, unrounded, the classified cells inside the extraction
# test, split by category, domain and mining source, with the reference point and the
# density basis (``T1-4.5(v)``, ``T1-4.5(vii)``). Everything reported here lies inside
# the constraining shell, so the whole statement is open-pit material. Contained copper
# is computed from the unrounded tonnes and grades.

# %%
statement = build_statement(block_model, classification, test, {'cu': '%'}, reference_point='in situ',
                            density_basis='dry', by=('category', 'domain', 'source'), domains=DOMAINS,
                            source_masks={'open_pit': shell.mask})
for row in statement.rows:
    print(f"  {row.category.value:<10} {row.domain:<24} {row.source:<9} {row.tonnes:>10,.0f} t  "
          f"{row.grades['cu']:.3f} % Cu  {row.contained['cu']:>8,.0f} t Cu")
reported = (classification.category > 0) & test.mask
reported_tg = tonnage_grade(block_model, reported, 'cu', domain=LOWER_GROUP)
print(f"Cross-check with tonnage_grade: {reported_tg.tonnes:,.0f} t at {reported_tg.grade['cu']:.3f} % Cu")

# %%
# For presentation, ``format_statement`` rounds the figures (fewer significant figures
# for Inferred, which is also qualified), adds totals only beside the individual
# categories and checks the wording (``C6.15``, ``C6.16``, ``C6.19``, ``C6.22``).

# %%
formatted = format_statement(statement, sf=STATEMENT_SF, inferred_sf=INFERRED_SF)
print(formatted.to_markdown())

# %%
# The change since the previous statement (``T1-4.5(vi)``). Here the "previous"
# statement is the same model reported at the earlier cut-off of
# ``PREVIOUS_CUTOFF_PCT``; in practice it is the last published statement. It is
# combined with the same shell but leaves out the minimum-contiguous-volume step,
# which removes no cell in this run, so the two statements compare like with like.

# %%
previous_test = combine(apply_cutoff(block_model, CutoffRule('cu', '>=', PREVIOUS_CUTOFF_PCT, basis='previous '
                                                             'in situ Cu %, CP-defined for this synthetic example',
                                                             unit='%')), shell)
previous = build_statement(block_model, classification, previous_test, {'cu': '%'}, reference_point='in situ',
                           density_basis='dry', by=('category', 'domain', 'source'), domains=DOMAINS,
                           source_masks={'open_pit': shell.mask})
change = statement.diff(previous, previous_label=f'previous statement at {PREVIOUS_CUTOFF_PCT:g} % Cu')
for row in change.categories + [change.total]:
    name = 'total' if row.category is None else row.category.value
    print(f"  {name:<10} {row.tonnes_previous:>12,.0f} t -> {row.tonnes_current:>12,.0f} t "
          f"({row.tonnes_change:+,.0f} t)")

# %%
# A check only a synthetic deposit allows
# ---------------------------------------
# The same reported cells evaluated with the true grade and density. This is one truth
# seed: with other seeds of the same synthetic family the reported grade came out up to
# about 10 % below the truth, as the cap clips genuinely high grades (compare the panel
# figure). One comparison illustrates; it does not evaluate the workflow, which is the
# job of the ``evaluation`` package.

# %%
true_tonnes = block_model.cell_volume * block_model.domain_volume_fraction(LOWER_GROUP) * truth.density
true_cu = np.nansum((true_tonnes * truth.grade)[reported]) / np.sum(true_tonnes[reported])
print(f"Reported cells: estimate {reported_tg.grade['cu']:.3f} % Cu, truth {true_cu:.3f} % Cu; tonnes "
      f"{reported_tg.tonnes:,.0f} t (estimated density) vs {true_tonnes[reported].sum():,.0f} t (true density)")

# %%
# The run record and the Table 1 evidence index
# ---------------------------------------------
# Every step above returns a report with ``to_evidence()``; the run record collects
# them with the figures, the CP's notes and the software versions, and serialises to
# JSON and Markdown. ``evidence_index`` lists, for each indexed Table 1 item, what was
# recorded. Items marked "CP to complete" have no evidence from this run; items marked
# "out of scope" are never produced by the package (QA/QC, sign-off, ESG, Reserves).

# %%
record.add('T1-4.1(i)', 'note', dict(model='make_geological_model("faulted")', resolution=list(RESOLUTION),
                                     units=units, domains={k: list(v) for k, v in DOMAINS.items()}),
           summary='Structural model: two layers and a vertical fault, interpolated by GemPy; the model of '
                   'the synthetic truth (a real study builds it from logged contacts).')
record.add('T1-3.7(i)', 'note', dict(method='mean measured dry density of composites per logged unit',
                                     density_t_m3={units[k - 1]: v for k, v in density_by_unit.items()}),
           summary='Density: mean measured dry density per logged unit, applied per domain.')
record.add('T1-4.2(ii)', 'method', dict(engine='GaussianFieldSimulator on geological coordinates',
                                        anisotropy_ratio=ANISOTROPY_RATIO, length_scale_m=LENGTH_SCALE_M,
                                        nugget_fraction=NUGGET_FRACTION, unknown_mean_factor=UNKNOWN_MEAN_FACTOR,
                                        transform='normal score, declustering-weighted, per domain',
                                        declustering_cell_m=DECLUSTER_CELL_M,
                                        declustering_curve_cells_m=DECLUSTER_CURVE_M),
           summary='Estimation: unknown-mean conditioning of capped grades; realizations by normal-score '
                   'simulation on the known-mean path, per fault block.')
record.add('T1-4.2(iv)', 'parameter', dict(n_frequencies=N_FREQUENCIES, basis_seed=BASIS_SEED, unit_seeds=seeds,
                                           master_seed=MASTER_SEED, n_realizations=N_REALIZATIONS, embedding=EMBEDDING,
                                           geological_seed=GEOLOGY_SEED,
                                           n_geological_realizations=N_GEOLOGICAL_REALIZATIONS),
           summary='Run parameters of the engine and the ensembles (seeds and basis sizes).')
for report in [compositing_report, capping_report, *validation_reports, ensemble, spacing_result,
               *indicator_reports, intervals, classification, test, gt_simulated, extrapolation, reported_tg, statement,
               formatted]:
    record.extend(report)
for fig, name in [(fig_swath, 'swath'), (fig_panels, 'panels'), (fig_categories, 'categories'),
                  (fig_rpeee, 'rpeee'), (fig_gt, 'grade_tonnage'), (fig_extrapolation, 'extrapolation')]:
    record.extend([figure_evidence(fig, str(OUT / f'{name}.png'), dpi=110)])
record.software_versions(['gempy', 'gempy_engine', 'gempy_plugins', 'numpy', 'scipy', 'torch', 'matplotlib'])
record.to_json(str(OUT / 'run_record.json'))
record.to_markdown(str(OUT / 'run_record.md'))

index = evidence_index(record)
print(f"{'item':<12} {'paraphrase':<66} status")
for item_id, item in TABLE1_ITEMS.items():
    if not item.in_scope:
        status = 'out of scope (CP)'
    elif index[item_id]:
        status = f"{len(index[item_id])} item(s) recorded"
    else:
        status = 'CP to complete'
    print(f"{item_id:<12} {item.paraphrase:<66} {status}")
print(f"\n{len(record.items)} evidence items written to {OUT / 'run_record.json'}")

# %%
# ``T1-4.2(iii)`` stays "CP to complete" here: a single variable is estimated, so there
# is no relation between variables to record (the industrial-mineral example covers
# it). Everything in the index is evidence for the CP, who still writes the
# disclosure and signs it.

# %%
# Built with
# ----------
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment. Each
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran. The same versions are in the run
# record as the software evidence (``T1-4.2(iv)``), which flags any difference.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for package in ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "matplotlib"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")

(software,) = record.by_item('T1-4.2(iv)')[-1:]
print(f"\nRun record {record.metadata['run_id']}: {software.summary}")
for package, installed in software.payload['packages'].items():
    module = software.payload['imported'][package]
    print(f"  {package:<15} installed metadata {installed or 'not installed':<40} "
          f"imported {module['version'] if module else 'not imported'}")
print(f"Python {software.payload['python']} on {software.payload['platform']}")
print('T1-4.2(iv) evidence:', [item.summary for item in index['T1-4.2(iv)']])
