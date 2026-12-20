"""
Industrial minerals: two cement raw-material products from one deposit
======================================================================

A worked example from drillholes to a resource statement by product for a synthetic
limestone and marl deposit. The material is described by quality (several oxides and
the moduli derived from them) rather than by a single grade.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
             (both extras: the example imports matplotlib for its figures)
   :Beyond core GemPy: ``gempy_plugins`` (resource-reporting helpers, drillholes,
                       compositing, block model and multivariate estimation),
                       ``torch`` (loaded when ``gempy_plugins`` is imported),
                       ``gstools`` (variogram models and kriging),
                       ``scipy`` (neighbour search and connected components),
                       ``matplotlib`` (sections of categories and of the extraction test)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

The resource-reporting helpers are **not a compliance tool**. They record evidence a
Competent Person (CP) can use when preparing a disclosure oriented to the PERC
Reporting Standard 2021. Every product, limit, threshold and category in this example
is a choice made for a synthetic deposit, labelled where it is set; none of them is a
recommendation.
"""

# %%
# Why industrial minerals need their own example
# ----------------------------------------------
# The PERC standard's Appendix 4 covers industrial minerals, cement raw materials and
# construction materials. In our own words, the points that shape this example are:
#
# * such materials are sold to a **product specification** that a buyer must accept,
#   so what counts is **quality**, measured by several chemical or physical
#   parameters, rather than one grade;
# * one deposit can yield **several products**; where that matters, each product is
#   quantified on its own;
# * the **basis** of the figures must be clear: material as mined (in situ quality) or
#   the processed, sellable product, with an explicit note on the basis whenever the
#   figures refer to the processed product;
# * Table 1 wants the qualities and the basis they are stated on, the buyers'
#   specifications, and where along the chain the tonnes and qualities are measured.
#
# The workflow below follows a synthetic cement raw-material deposit: an upper **marl**
# unit (clay-rich limestone, the natural "cement rock") above a cleaner **limestone**
# unit, with basement as waste. Five oxides are assayed: CaO, MgO, SiO2, Al2O3 and
# Fe2O3. From drillholes we composite, estimate each oxide, derive the cement moduli,
# apply two product specifications, a permitted-area mask and a minimum contiguous
# volume, classify, and write a statement by product with a run record.
#
# **Thresholds.** Every number below is set explicitly in the code and labelled either
# *CP-defined for this synthetic example* or *an industry convention, used for
# illustration only*. The package ships no default threshold.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or 'ipykernel' in sys.modules):
    matplotlib.use('Agg')                  # non-interactive runs (scripts, tests, docs builds)
import matplotlib.pyplot as plt
import numpy as np
import gstools as gs

from gempy_plugins.property_estimation import multivariate as mv
from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.compositing import composite
from gempy_plugins.property_estimation.domains import compute_domains
from gempy_plugins.property_estimation.drillholes import DrillholeSamples
from gempy_plugins.property_estimation.kriging import KrigingDomainConfig
from gempy_plugins.property_estimation.neighborhood import Neighborhood
from gempy_plugins import resource_reporting as rr
from gempy_plugins.resource_reporting import rpeee
from gempy_plugins.resource_reporting.evaluation.drilling import drill_regular
from gempy_plugins.resource_reporting.evaluation.synthetic_truth import make_quality_truth
from gempy_plugins.resource_reporting.run_record import RunRecord
from gempy_plugins.resource_reporting.standards.perc_2021 import evidence_index, format_statement
from gempy_plugins.resource_reporting.statement import ResourceStatement

SEED = 2021                                # every random step is keyed by this seed
OXIDES = ['CaO', 'MgO', 'SiO2', 'Al2O3', 'Fe2O3']

# %%
# A synthetic deposit with known quality
# --------------------------------------
# ``make_quality_truth`` builds an offline GemPy model (``make_geological_model``, a
# gently dipping layer cake on a 100 m x 40 m x 100 m extent) and fills both
# mineralised units with five correlated oxide fields. Each unit has its own mean
# quality; the correlations follow the usual pattern of a limestone diluted by clay
# (CaO falls as SiO2, Al2O3 and Fe2O3 rise). These values are parameters of the
# synthetic world, unknown to the CP and not CP judgements: they make a plausible
# deposit, not a model of a real one.

# %%
truth_geometry = 'dipping'
truth_resolution = (25, 10, 25)            # 4 m cells
marl, limestone = (1, 0), (2, 0)           # (lith id, fault block): 'upper' unit = marl, 'lower' = limestone


def per_unit(marl_value, limestone_value):
    return {marl: marl_value, limestone: limestone_value}


quality_variables = {                      # parameters of the synthetic world, unknown to the CP
    'CaO': dict(distribution='normal', mean=per_unit(43.0, 51.0), std=2.0, unit='%'),
    'MgO': dict(distribution='lognormal', mean=per_unit(np.log(1.6), np.log(1.5)), std=0.40, unit='%'),
    'SiO2': dict(distribution='lognormal', mean=per_unit(np.log(12.5), np.log(4.0)), std=0.30, unit='%'),
    'Al2O3': dict(distribution='lognormal', mean=per_unit(np.log(3.4), np.log(1.0)), std=0.30, unit='%'),
    'Fe2O3': dict(distribution='lognormal', mean=per_unit(np.log(1.7), np.log(0.5)), std=0.25, unit='%'),
}
quality_correlation = [                    # synthetic world, unknown to the CP (order of OXIDES)
    [1.0, -0.4, -0.7, -0.6, -0.4],
    [-0.4, 1.0, 0.1, 0.1, 0.1],
    [-0.7, 0.1, 1.0, 0.6, 0.4],
    [-0.6, 0.1, 0.6, 1.0, 0.5],
    [-0.4, 0.1, 0.4, 0.5, 1.0],
]
truth = make_quality_truth(              # range, anisotropy and density: synthetic world, unknown to the CP
    truth_geometry, truth_resolution, seed=SEED, range_m=40., anisotropy=(1.0, 0.4),
    variables=quality_variables, correlation=quality_correlation,
    density_mean=2.6, density_std=0.04, density_correlation={'CaO': 0.3}, density_basis='dry',
    mineralised_unit=['upper', 'lower'])
geo_model = truth.geo_model
print(f"model units: {geo_model.structural_frame.elements_names}; mineralised domains: {truth.mineralised_domain}")

# %%
# Drillholes and compositing
# --------------------------
# The campaign is drilled into the synthetic truth: vertical holes on a 10 m grid,
# sampled every 2 m; the 3 % assay noise is a parameter of the synthetic world.
# To get a realistic mix of drill densities we keep the full 10 m pattern in the west
# and only every other hole along both axes (20 m) in the east. The holes come back as
# collar, survey and assay tables, which we read as a geologist would, with the logged
# lithology as the domain column.

# %%
campaign = drill_regular(truth, 10., sample_length=2., seed=SEED, azimuth=0., dip=-90., jitter=1.0,
                         assay_noise=0.03)          # drilling campaign and synthetic-world noise; not thresholds
collar = campaign.tables['collar']
column, row = np.floor(collar['x'] / 10.).astype(int), np.floor(collar['y'] / 10.).astype(int)
kept_holes = collar['hole_id'][(column < 5) | ((column % 2 == 1) & (row % 2 == 0))]


def keep_rows(table):
    keep = np.isin(table['hole_id'], kept_holes)
    return {name: np.asarray(values)[keep] for name, values in table.items()}


assay = keep_rows(campaign.tables['assay'])
assay.pop('density')                       # density is set per domain below, not estimated
samples = DrillholeSamples.from_tables(keep_rows(collar), keep_rows(campaign.tables['survey']), assay,
                                       domain_column='lith')
print(f"{len(kept_holes)} holes, {len(samples)} assay intervals")

# %%
# Composites of 4 m that break at logged contacts, so no composite mixes marl and
# limestone. The composite length and the residual rule are *CP-defined for this
# synthetic example*.

# %%
composite_length = 4.0                     # m, CP-defined for this synthetic example
residual_fraction = 0.5                    # CP-defined for this synthetic example
composites, compositing_report = composite(samples, composite_length, min_fraction=residual_fraction,
                                           break_on_domain=True)
print(compositing_report.to_evidence()[0].summary)

# %%
# Relations between the oxides in the composites. They are recorded because the
# estimation below does **not** use them.

# %%
sample_correlation = mv.correlation_report(composites, OXIDES, weights='length')
for pair in sample_correlation.pairs():
    if pair['a'] == 'CaO':
        print(f"composites: corr(CaO, {pair['b']:<5}) = {pair['pearson']:+.2f}")

# %%
# Estimating each oxide independently
# -----------------------------------
# Each oxide is kriged on its own with ordinary kriging, one variogram per oxide and
# per unit (contacts are hard boundaries). There is **no co-kriging and no joint
# simulation**: cross-correlation between oxides is not modelled, so relations
# between the estimates come only from the shared sample locations and the geology.
# ``run_kriging_set`` records this in the field set's metadata.
#
# The variogram (spherical, sill from the composite variance of each unit, ranges
# 40/40/16 m, nugget 5 % of the sill) and the neighbourhood (16 closest composites, at
# most 4 per hole) are *CP-defined for this synthetic example*; in a real study the
# variograms are fitted per oxide and per unit.

# %%
lith_array, fault_array, _ = compute_domains(geo_model)
variogram_ranges = [40., 40., 16.]         # m, CP-defined for this synthetic example
nugget_share = 0.05                        # CP-defined for this synthetic example
neighbourhood = Neighborhood(mode='n_closest', n=16, max_per_hole=4)   # CP-defined for this synthetic example

data, domain_configs = {}, {}
for oxide in OXIDES:
    conditioning = composites.to_conditioning_data(oxide)
    conditioning.assign_domains(geo_model, lith_array, fault_array)
    data[oxide] = conditioning
    domain_configs[oxide] = {}
    for unit in (marl, limestone):
        sill = float(np.var(conditioning.for_domain(unit).values))
        model = gs.Spherical(dim=3, var=(1 - nugget_share) * sill, nugget=nugget_share * sill,
                             len_scale=variogram_ranges)
        domain_configs[oxide][unit] = KrigingDomainConfig(model=model, krige_class=gs.krige.Ordinary,
                                                          neighborhood=neighbourhood)

field_set = mv.run_kriging_set(geo_model, data, domain_configs, units={oxide: '%' for oxide in OXIDES})
print(field_set)
print("cross-correlation:", field_set.metadata['estimation']['cross_correlation'])

estimate_correlation = mv.correlation_report(composites, OXIDES, weights='length', field_set=field_set)
pair = estimate_correlation.pair('CaO', 'SiO2')
print(f"corr(CaO, SiO2): composites {pair['pearson']:+.2f}, estimated cells {pair['estimate_pearson']:+.2f}")

# %%
# Derived moduli: per block, and from aggregated components
# ----------------------------------------------------------
# Cement raw materials are judged on moduli computed from the oxides, such as the
# lime saturation factor (LSF) and the silica modulus (SM). These are ratios, so they
# are **not additive**: the LSF of a stockpile is not the tonnage-weighted mean of the
# LSF of its blocks. The formulae are an industry convention, used for illustration
# only (``multivariate.lime_saturation_factor`` and ``silica_modulus``).
#
# ``derive`` computes the moduli per block from the estimated oxides and marks them
# ``additive=False``. Their variance is NaN by design: without cross-covariances no
# estimation variance of a function of several oxides can be given. For the same
# reason, independent per-oxide simulations would misstate the uncertainty of the
# moduli wherever the oxides are correlated, as they are here.

# %%
field_set.derive('LSF', mv.lime_saturation_factor, ['CaO', 'SiO2', 'Al2O3', 'Fe2O3'], additive=False, unit='%',
                 description='100 CaO / (2.8 SiO2 + 1.18 Al2O3 + 0.65 Fe2O3)')
field_set.derive('SM', mv.silica_modulus, ['SiO2', 'Al2O3', 'Fe2O3'], additive=False, unit='-',
                 description='SiO2 / (Al2O3 + Fe2O3)')
print("LSF variance is NaN everywhere:", bool(np.isnan(field_set['LSF'].variance).all()))

# %%
# The block model takes every modelled cell, including the basement waste, with a dry
# density per unit (*CP-defined for this synthetic example*, standing in for core
# measurements). ``to_block_model`` stores the oxides and the moduli and lists the
# moduli as non-additive, which the statement reads.

# %%
block_model = BlockModel.from_geo_model(geo_model, supersample=1)
basement = (3, 0)
dry_density = {marl: 2.45, limestone: 2.65, basement: 2.70}   # t/m3, CP-defined for this synthetic example
block_model.set_density(dry_density, basis='dry')
field_set.to_block_model(block_model)
print("non-additive fields:", sorted(k for k, d in block_model.metadata['derived_variables'].items()
                                     if not d['additive']))

# %%
# Two products and their specifications
# -------------------------------------
# Two products are tested block by block (*CP-defined for this synthetic example*;
# real limits come from customer specifications and the plant):
#
# 1. **high-calcium limestone** (priority 1), sold as a high-lime component:
#    CaO at least 50 %, MgO at most 2.5 %, SiO2 at most 5 %;
# 2. **raw-mix feed** (priority 2), a kiln raw-mix component: CaO at least 42 %, MgO
#    at most 3 %, LSF at least 90 and SM at least 2.
#
# A block that meets both goes to the product with priority 1, so limestone that
# misses the high-calcium limits can still be raw-mix feed. The raw-mix limits bound
# LSF from below only, so high-lime limestone also qualifies here; a real raw-mix
# specification bounds LSF on both sides, reached by blending. Using a modulus in a
# block-wise limit is fine; only aggregating it needs care. The raw-mix feed comes
# from both units with very different moduli, which is one reason to keep the unit in
# the statement rows.
#
# **Basis.** Both specifications are compared with the estimated in situ quality, so
# both use the ``'as-mined'`` basis and the statement reports in situ tonnes and
# qualities. No processing is modelled; a saleable-basis statement would need
# beneficiated quality fields and yields, and a clarifying statement.
#
# The test is **block-wise**: each block is compared with the limits on its own, so
# blending blocks or stockpiles to meet a specification is ignored.

# %%
products = [
    rpeee.QualitySpec('high-calcium limestone', limits={'CaO': (50.0, None), 'MgO': (None, 2.5),
                                                        'SiO2': (None, 5.0)},
                      priority=1, basis='as-mined'),        # CP-defined for this synthetic example
    rpeee.QualitySpec('raw-mix feed', limits={'CaO': (42.0, None), 'MgO': (None, 3.0), 'LSF': (90.0, None),
                                              'SM': (2.0, None)},
                      priority=2, basis='as-mined'),        # CP-defined for this synthetic example
]
quality = rpeee.apply_quality_specs(block_model, products)
print("blocks meeting each specification:", quality.record['cells_meeting_limits'])
print("blocks assigned (by priority):     ", quality.record['assigned_cells'])

# %%
# Permitted area and minimum contiguous volume
# --------------------------------------------
# The permitted extraction area (Appendix 4 asks for the permitting status) is a plan
# polygon that leaves out the easternmost 10 m (*CP-defined for this synthetic
# example*). Then, per product, connected groups of blocks smaller than 2000 m3 are
# dropped (*CP-defined for this synthetic example*). The contiguity step is run per
# product, because blocks of different products are not one mineable body. It is a
# continuity diagnostic on grid cells, not a mining shape.

# %%
permitted = rpeee.licence_mask(block_model, [[0., 0.], [90., 0.], [90., 40.], [0., 40.]], name='permitted area',
                               basis='synthetic permitted extraction area (CP-defined for this synthetic example)')
in_permit = rpeee.combine(quality, permitted)

min_volume_m3 = 2000.                      # CP-defined for this synthetic example
contiguity_parts = {}
for index, spec in enumerate(products):
    contiguity_parts[spec.product] = rpeee.min_contiguous_volume(in_permit.product_id == index, block_model,
                                                                 volume_m3=min_volume_m3, connectivity='face')
contiguous = np.logical_or.reduce([part.mask for part in contiguity_parts.values()])
contiguity = rpeee.from_mask(contiguous, step='contiguity',
                             basis='minimum contiguous volume, applied to each product separately',
                             parameters={name: part.record for name, part in contiguity_parts.items()})
extraction = rpeee.combine(quality, permitted, contiguity)
for name, part in contiguity_parts.items():
    print(f"{name}: {part.record['n_components']} groups, removed {part.record['removed_volume_m3']:.0f} m3, "
          f"kept {part.record['kept_volume_m3']:.0f} m3")
print("retained per step:", extraction.record['step_retained_cells'])

# %%
# Classification (CP-defined)
# ---------------------------
# All oxides were assayed on the same intervals, so the drilling geometry is the same
# for every oxide; the classification therefore uses geometric indicators that serve
# all five estimates at once: the distance to the nearest composite and to the third
# nearest hole. The rules and their values are *CP-defined for this synthetic
# example*. A one-pass majority filter tidies isolated blocks; note that it flips a
# block even on a single voting neighbour in the same unit (one of one is more than
# half). Smoothing can therefore assign a category whose rules a block failed; both
# are recorded in the transitions. The distances are computed over marl and
# limestone together, so they ignore the contact that estimation treats as a hard
# boundary; with the same holes sampling both units this is a geometric choice.
#
# This example leaves out validation (swaths, cross-validation) and the clause 6.7
# extrapolation figure for the Inferred material; the metallic example
# (:ref:`sphx_glr_tutorials_d_resource_estimation_a01_metallic_resource.py`) shows both.

# %%
nth_hole = 3                               # CP-defined for this synthetic example
indicators = rr.compute_indicators(block_model, data['CaO'], domain=(marl, limestone), nth_hole=nth_hole)
for key in ('dist_nearest', 'dist_nth_hole'):
    values = indicators[key][np.isfinite(indicators[key])]
    print(f"{key}: {np.percentile(values, 10):.1f} / {np.median(values):.1f} / {np.percentile(values, 90):.1f} m "
          f"(P10 / P50 / P90)")

criteria = rr.ClassificationCriteria(
    rules={rr.Category.MEASURED: [rr.Rule('dist_nth_hole', '<=', 12.0), rr.Rule('dist_nearest', '<=', 7.0)],
           rr.Category.INDICATED: [rr.Rule('dist_nth_hole', '<=', 20.0)],
           rr.Category.INFERRED: [rr.Rule('dist_nearest', '<=', 25.0)]},   # m, CP-defined for this synthetic example
    rationale=('Synthetic example: drill density measured by the distance to the third nearest hole, with the '
               'nearest composite as a check; values chosen by the CP for this synthetic deposit only.'),
    convention_label=None,
    smoothing=rr.Smoothing((rr.MajorityFilter(connectivity=6, passes=1,          # CP-defined for this
                                              include_unclassified=False),)),   # synthetic example
    fallback=rr.Category.UNCLASSIFIED)
classification = rr.assign_categories(indicators, criteria, block_model=block_model)
print("label:", classification.convention_label)
print("blocks per category:", classification.record['counts']['after_overrides'])

# %%
record = RunRecord(title='Synthetic cement raw-material deposit: two products')   # figure captions quote its run id
section = ('y', 20.)
fig, _ = rr.plot_categories_section(classification, block_model, section=section, samples=data['CaO'],
                                    sample_window=5., record=record)
fig, _ = rr.plot_rpeee(extraction, block_model, section=section, record=record)
if matplotlib.get_backend().lower() != 'agg':
    plt.show()

# %%
# Statement by product
# --------------------
# The statement reports classified blocks that pass every extraction step, split by
# category, unit and product, with tonnage-weighted oxide qualities (unrounded). The
# reference point is stated with the figures: in situ, as-mined quality.
#
# First, a demonstration: asking for the LSF in the statement is **refused**. A
# tonnage-weighted mean of block LSF values is not the LSF of the material.

# %%
reference_point = 'in situ, as-mined quality (no processing)'
statement_kwargs = dict(reference_point=reference_point, density_basis='dry', by=('category', 'domain'),
                        domains={'marl': marl, 'limestone': limestone})

lsf_refused = False
try:
    rr.build_statement(block_model, classification, extraction, {'CaO': '%', 'LSF': '%'}, **statement_kwargs)
except ValueError as error:
    lsf_refused = True
    print("refused as expected:", error)

statement = rr.build_statement(block_model, classification, extraction, {oxide: '%' for oxide in OXIDES},
                               **statement_kwargs)
for statement_row in statement.rows:
    print(f"{statement_row.category.label:<9} {statement_row.domain:<9} {statement_row.product:<22} "
          f"{statement_row.tonnes:>10.0f} t  CaO {statement_row.grades['CaO']:.2f} %")
print("excluded tonnes:", {k: round(v) if isinstance(v, float) else v
                           for k, v in statement.metadata['excluded_tonnes'].items()})

# %%
# The moduli are reported per row from the **aggregated oxides** with
# ``aggregate_derived``. The comparison column shows the tonnage-weighted mean of the
# block values: for a ratio it differs, which is why it is never the reported value.
# The aggregated oxides match the statement row, which checks the row selection.

# %%
product_names = extraction.record['products']
derived_rows = []
for statement_row in statement.rows:
    unit_key = marl if statement_row.domain == 'marl' else limestone
    selection = (extraction.mask & (classification.category == statement_row.category.code)
                 & (extraction.product_id == product_names.index(statement_row.product))
                 & (block_model.domain_volume_fraction(unit_key) > 0))
    aggregate = mv.aggregate_derived(field_set, block_model, selection, ['LSF', 'SM'], domain=unit_key)
    assert np.isclose(aggregate.tonnes, statement_row.tonnes)
    assert all(np.isclose(aggregate.components[o], statement_row.grades[o]) for o in ('CaO', 'SiO2'))
    derived_rows.append((statement_row, aggregate))
    print(f"{statement_row.category.label:<9} {statement_row.domain:<9} {statement_row.product:<22} "
          f"LSF {aggregate.values['LSF']:7.2f} (mean of blocks {aggregate.mean_of_cell_values['LSF']:7.2f})  "
          f"SM {aggregate.values['SM']:.3f} (mean of blocks {aggregate.mean_of_cell_values['SM']:.3f})")

# %%
# Formatted tables, one per product
# ---------------------------------
# Each product is presented in its own table, so tonnes of different products are
# never added together. Rounding to three significant figures, and to two for
# Inferred, is *an industry convention, used for illustration only*; the CP chooses
# it. ``value_label='quality'`` heads the oxide columns as qualities rather than
# grades; the figures are the same tonnage-weighted means. The note carries the
# clarifying statement on the basis.

# %%
basis_note = ('Tonnes and qualities are in situ and as mined (dry basis); no processing or saleable-product '
              'yield is applied. Product limits were tested block by block, without blending.')
formatted = {}
for product in product_names:
    rows = [r for r in statement.rows if r.product == product]
    if not rows:
        continue
    table = format_statement(ResourceStatement.from_rows(rows, metadata=statement.metadata), sf=3, inferred_sf=2,
                             columns=('tonnes', 'grades'), value_label='quality', notes=[basis_note])
    formatted[product] = table
    print(f"\n{product}\n")
    print(table.to_markdown())
    print("wording flags:", [flag['term'] for flag in table.term_flags] or 'none')

# %%
# Run record
# ----------
# Everything above goes into the ``RunRecord`` created for the figures: compositing, the assumed relations between
# oxides, the derived aggregates, the extraction steps, the classification grounds and
# the statement. Appendix 4 points have no producer in the package, so the CP adds them
# as notes (paraphrased, never quoted). These Appendix 4 IDs are not in the package's
# Table 1 index, so they are listed with ``by_item``.

# %%
record.extend(compositing_report)
record.extend(field_set)
record.extend(estimate_correlation)
for _, aggregate in derived_rows:
    record.extend(aggregate)
record.extend(extraction)
record.extend(indicators)
record.extend(classification)
record.extend(statement)
for table in formatted.values():
    record.extend(table)
record.add('T1-4.1(i)', 'note', dict(model=truth_geometry, resolution=list(truth_resolution)),
           summary='Geological model: the synthetic GemPy model the truth was built on (not re-interpreted).')
unit_names = {marl: 'marl', limestone: 'limestone', basement: 'basement'}
record.add('T1-3.7(iv)', 'note', dict(density_t_m3={unit_names[k]: v for k, v in dry_density.items()}, basis='dry'),
           summary='Dry density per unit, CP-defined for this synthetic example.')
appendix4_notes = {
    'T1-A4.1(iv)': ('Product qualities are five oxides plus LSF and SM, on an in situ, as-mined, dry basis.',
                    dict(qualities=OXIDES + ['LSF', 'SM'], basis='as-mined', moisture='dry')),
    'T1-A4.1(vi)': ('Product limits are synthetic stand-ins for customer specifications.',
                    dict(specs=[spec.to_record() for spec in products])),
    'T1-A4.1(viii)': ('Tonnes and qualities are reported in situ, before any processing.',
                      dict(reference_point=reference_point)),
}
for item_id, (summary, payload) in appendix4_notes.items():
    record.add(item_id, 'note', payload, summary=summary)

print(f"{len(record.items)} evidence items so far; Appendix 4 notes:")
for item_id in appendix4_notes:
    print(f"  {item_id:<13} {record.by_item(item_id)[0].summary}")

# %%
# Built with
# ----------
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment. Each
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran. The same versions go into the
# run record as evidence for the Table 1 software item (``T1-4.2(iv)``), which flags
# any difference, followed by the run record's index of evidence per Table 1 item.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

packages = ("gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch", "gstools", "matplotlib")
for package in packages:
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = ("not imported" if module is None else
                f"{getattr(module, '__version__', '?')} ({Path(source).parent if source else 'no file'})")
    print(f"{package:<15} installed metadata {installed:<40} imported {imported}")

software = record.software_versions(packages=list(packages))
print(f"\nrun record, {software.item_id} ({software.summary})")
for package, installed in software.payload['packages'].items():
    module = software.payload['imported'][package]
    print(f"  {package:<15} installed metadata {installed or 'not installed':<40} "
          f"imported {module['version'] if module else 'not imported'}")

print("\nrun record, evidence per Table 1 item:")
for item_id, items in evidence_index(record).items():
    if items:
        print(f"  {item_id:<12} {len(items)} item(s)")
