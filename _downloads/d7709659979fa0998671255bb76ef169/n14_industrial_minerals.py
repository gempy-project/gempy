"""
14. Industrial minerals: two products from quality specifications
=================================================================

Industrial minerals are sold to a product specification, so the material is judged on
several quality variables rather than one grade. This page estimates five oxides of a
synthetic limestone and marl deposit and derives the cement moduli. It then tests two
products cell by cell and writes a statement per product. Appendix 4 of the PERC
Reporting Standard 2021 covers industrial minerals.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 6 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (drillholes, compositing, block model,
   multivariate estimation and the resource-reporting helpers), ``gstools`` (variogram
   models and kriging), ``torch`` (loaded when ``gempy_plugins`` is imported), ``scipy``
   (neighbour searches and connected components), ``matplotlib`` (figures)

.. admonition:: So far
   :class: tip

   This page stands alone: it does not use ``copper_project``. It builds its own deposit
   and estimates with ordinary kriging through GSTools (``run_kriging_set``), not the
   geological-coordinate engine of the copper series. The concepts come from
   :ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`
   (compositing), :ref:`sphx_glr_tutorials_g_resource_estimation_j10_classification.py`
   (classification), :ref:`sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py`
   (extraction test) and :ref:`sphx_glr_tutorials_g_resource_estimation_m13_statement_and_run_record.py`
   (statement and run record).
"""

# %%
# A standalone page, and what the helpers do
# ------------------------------------------
# This page builds its own deposit and kriges it with GSTools; it does not use the
# copper project. The helpers record evidence for a Competent Person (CP) preparing a
# disclosure oriented to the PERC Reporting Standard 2021 and are **not a compliance
# tool**.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gstools as gs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# %%
# The plugin imports come next.

# %%
from gempy_plugins import resource_reporting as rr
from gempy_plugins.property_estimation import multivariate as mv
from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.compositing import composite
from gempy_plugins.property_estimation.domains import compute_domains
from gempy_plugins.property_estimation.drillholes import DrillholeSamples
from gempy_plugins.property_estimation.kriging import KrigingDomainConfig
from gempy_plugins.property_estimation.neighborhood import Neighborhood
from gempy_plugins.resource_reporting import rpeee
from gempy_plugins.resource_reporting.evaluation.drilling import drill_regular
from gempy_plugins.resource_reporting.evaluation.synthetic_truth import (
    make_quality_truth,
)

# %%
# The series figure section and sample window are shared with the other pages; nothing
# else is.

# %%
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    SAMPLE_WINDOW_M, SECTION,
)
from gempy_plugins.resource_reporting.plotting import SERIES_COLORS, section_slice
from gempy_plugins.resource_reporting.standards.perc_2021 import format_statement
from gempy_plugins.resource_reporting.statement import ResourceStatement

SEED = 2021  # every random step is keyed by this seed
OXIDES = ['CaO', 'MgO', 'SiO2', 'Al2O3', 'Fe2O3']
# sphinx_gallery_start_ignore
UNIT_NAMES = ('marl', 'limestone', 'basement')


def label_cells(ax, matrix, labels):
    """Write each value of a correlation matrix in its cell and name the rows."""
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f'{value:+.2f}', ha='center', va='center', fontsize=7,
                color='white' if abs(value) > .6 else 'black')
    ax.set_xticks(range(len(labels)), labels, rotation=45)
    ax.set_yticks(range(len(labels)), labels)
# sphinx_gallery_end_ignore

# %%
# A synthetic deposit and its drillholes
# --------------------------------------
# ``make_quality_truth`` builds a dipping layer cake: a **marl** unit (clay-rich
# limestone) above a cleaner **limestone**, with basement as waste. Five correlated
# oxide fields fill both units. These are parameters of the synthetic world, unknown to
# the CP. Vertical holes are drilled on a 10 m grid in the west and a 20 m grid in the
# east.

# %%
marl, limestone, basement = (1, 0), (2, 0), (3, 0)     # (lith id, fault block)
quality_variables = {      # parameters of the synthetic world, unknown to the CP
    'CaO': dict(distribution='normal', mean={marl: 43.0, limestone: 51.0}, std=2.0,
                unit='%'),
    'MgO': dict(distribution='lognormal',
                mean={marl: np.log(1.6), limestone: np.log(1.5)}, std=0.40, unit='%'),
    'SiO2': dict(distribution='lognormal',
                 mean={marl: np.log(12.5), limestone: np.log(4.0)}, std=0.30, unit='%'),
    'Al2O3': dict(distribution='lognormal',
                  mean={marl: np.log(3.4), limestone: np.log(1.0)}, std=0.30, unit='%'),
    'Fe2O3': dict(distribution='lognormal',
                  mean={marl: np.log(1.7), limestone: np.log(0.5)}, std=0.25, unit='%'),
}

# %%
# The oxides are correlated, in the order of ``OXIDES``. The truth is built from these
# parameters.

# %%
correlation = [[1.0, -0.4, -0.7, -0.6, -0.4],      # synthetic world (order of OXIDES)
               [-0.4, 1.0, 0.1, 0.1, 0.1],
               [-0.7, 0.1, 1.0, 0.6, 0.4],
               [-0.6, 0.1, 0.6, 1.0, 0.5],
               [-0.4, 0.1, 0.4, 0.5, 1.0]]
truth = make_quality_truth('dipping', (25, 10, 25), seed=SEED, range_m=40.,
                           anisotropy=(1.0, 0.4), variables=quality_variables,
                           correlation=correlation, density_mean=2.6, density_std=0.04,
                           density_correlation={'CaO': 0.3}, density_basis='dry',
                           mineralised_unit=['upper', 'lower'])
geo_model = truth.geo_model
# GemPy element colours: marl, limestone, basement
unit_colours = list(geo_model.structural_frame.elements_colors)

# %%
# The drilling campaign adds a little assay noise to the synthetic world. Holes are then
# kept on a 10 m grid in the west and a 20 m grid in the east, and composited to 4 m.

# %%

# drilling campaign and synthetic-world noise; not thresholds
campaign = drill_regular(truth, 10., sample_length=2., seed=SEED, azimuth=0., dip=-90.,
                         jitter=1.0, assay_noise=0.03)
collar = campaign.tables['collar']
column = np.floor(collar['x'] / 10.).astype(int)
row = np.floor(collar['y'] / 10.).astype(int)
kept = collar['hole_id'][(column < 5) | ((column % 2 == 1) & (row % 2 == 0))]
tables = [{k: np.asarray(v)[np.isin(t['hole_id'], kept)] for k, v in t.items()}
          for t in (collar, campaign.tables['survey'], campaign.tables['assay'])]
tables[2].pop('density')      # density is set per unit below, not estimated
samples = DrillholeSamples.from_tables(*tables, domain_column='lith')
# 4 m composites, CP-defined for this synthetic example
composites, compositing_report = composite(samples, 4.0, min_fraction=0.5,
                                           break_on_domain=True)
print(f"{len(kept)} holes; {compositing_report.to_evidence()[0].summary}")

# %%
# Estimating each oxide
# ---------------------
# Each oxide is kriged on its own, per unit, with contacts as hard boundaries. There is
# **no co-kriging**: the cross-correlation between oxides is not modelled. The spherical
# variogram and the neighbourhood are assumed here; a real study fits them per oxide
# and per unit. The estimates go to a block model of 4 m cells; as in the copper pages,
# "cell" means one cell of the block model.

# %%
lith_array, fault_array, _ = compute_domains(geo_model)
# variogram ranges (m) and nugget share: CP-defined for this synthetic example
ranges_m, nugget_share = [40., 40., 16.], 0.05
# neighbourhood: CP-defined for this synthetic example
neighbourhood = Neighborhood(mode='n_closest', n=16, max_per_hole=4)

# %%
# One kriging configuration per oxide and unit, with the sill taken from the variance
# of the composites of that unit.

# %%
data, configs = {}, {}
for oxide in OXIDES:
    data[oxide] = composites.to_conditioning_data(oxide)
    data[oxide].assign_domains(geo_model, lith_array, fault_array)
    configs[oxide] = {}
    for unit in (marl, limestone):
        sill = float(np.var(data[oxide].for_domain(unit).values))
        model = gs.Spherical(dim=3, var=(1 - nugget_share) * sill,
                             nugget=nugget_share * sill, len_scale=ranges_m)
        configs[oxide][unit] = KrigingDomainConfig(
            model=model, krige_class=gs.krige.Ordinary, neighborhood=neighbourhood)

# %%
# Kriging runs for all oxides together, and the block model gets a dry density per unit.

# %%
units = {oxide: '%' for oxide in OXIDES}
field_set = mv.run_kriging_set(geo_model, data, configs, units=units)
block_model = BlockModel.from_geo_model(geo_model, supersample=1)
# t/m3, CP-defined for this synthetic example
dry_density = {marl: 2.45, limestone: 2.65, basement: 2.70}
block_model.set_density(dry_density, basis='dry')

# %%
# Each oxide map below shows the estimate on one section with the composites near it,
# coloured on the same scale. CaO is high in the limestone; SiO2, Al2O3 and Fe2O3 are
# high in the marl. The contact is sharp because each unit is estimated on its own.

# %%
field_set.to_block_model(block_model)
xyz = data['CaO'].xyz
_, s = section_slice(block_model, block_model.lith.astype(float), SECTION)
# composites near the layer centre
near = np.abs(xyz[:, 1] - s.coordinate) <= SAMPLE_WINDOW_M

# %%
# Five oxide maps, and the units of the GemPy model in the last panel:

# %%
fig, axes = plt.subplots(2, 3, sharex=True, sharey=True)
for ax, oxide in zip(axes.flat, OXIDES):
    array, s = section_slice(block_model, block_model.fields[oxide], SECTION)
    lo, hi = np.nanpercentile(array, [2, 98])
    image = ax.imshow(array, origin='lower', extent=s.extent, cmap='viridis',
                      vmin=lo, vmax=hi)
    ax.scatter(xyz[near, 0], xyz[near, 2], c=data[oxide].values[near], cmap='viridis',
               vmin=lo, vmax=hi, s=12, edgecolors='k', linewidths=.4)
    fig.colorbar(image, ax=ax, label=f'{oxide} (%)', shrink=.85)
    ax.set_title(f'{oxide} estimate')
lith, _ = section_slice(block_model, block_model.lith.astype(float), SECTION)
axes[1, 2].imshow(lith, origin='lower', extent=s.extent,
                  cmap=ListedColormap(unit_colours), vmin=.5, vmax=3.5)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 6.4)  # six section panels, each with its colour bar
axes[1, 2].legend(handles=[Patch(color=c, label=n)
                           for c, n in zip(unit_colours, UNIT_NAMES)],
                  loc='lower right', fontsize=8, frameon=True, framealpha=1.)
axes[1, 2].set_title('Units of the GemPy model')
fig.supxlabel('x (m)')
fig.supylabel('z (m)')
# sphinx_gallery_end_ignore
_ = fig.suptitle(f"Estimated oxides, {s.label}; "
                 f"dots are composites within {SAMPLE_WINDOW_M:g} m")

# %%
# How the oxides relate
# ---------------------
# The composites show a limestone diluted by clay: CaO falls as SiO2 rises. Much of this
# comes from the contrast between the units. The estimates inherit it from the shared
# holes and the geology, not from a modelled relation. Kriging smooths each oxide, so
# their correlations come out a little stronger. ``correlation_report`` records both as
# evidence for ``T1-4.2(iii)``.

# %%
report = mv.correlation_report(composites, OXIDES, weights='length',
                               field_set=field_set)
pair = report.pair('CaO', 'SiO2')
pd.DataFrame({'corr(CaO, SiO2)': [pair['pearson'], pair['estimate_pearson']]},
             index=['composites', 'estimated cells']).round(2)

# %%
# The composites by unit, and the correlation matrices of the composites and of the
# estimated cells:

# %%
fig, axes = plt.subplots(1, 3)
logged = composites.logged_domain.astype(int)
for unit, name, colour in ((marl, 'marl', unit_colours[0]),
                           (limestone, 'limestone', unit_colours[1])):
    pick = logged == unit[0]
    axes[0].scatter(composites.variables['SiO2'][pick],
                    composites.variables['CaO'][pick], s=8, c=colour, label=name)
axes[0].set(xlabel='SiO2 (%)', ylabel='CaO (%)', title='Composites by unit')
axes[0].legend()
matrices = {'Composites': report.pearson, 'Estimated cells': report.estimate_pearson}
for ax, (title, matrix) in zip(axes[1:], matrices.items()):
    image = ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_title(f'Pearson correlation: {title}')
_ = fig.colorbar(image, ax=axes[1:], label='Pearson correlation (-)', shrink=.85)
# sphinx_gallery_start_ignore
fig.set_size_inches(12, 3.8)  # a scatter plot and two square matrices in a row
for ax, matrix in zip(axes[1:], matrices.values()):
    label_cells(ax, matrix, OXIDES)
# sphinx_gallery_end_ignore

# %%
# Derived ratios: the cement moduli
# ---------------------------------
# The lime saturation factor (LSF) and silica modulus (SM) are ratios of oxides (an
# industry convention, used for illustration only). Ratios are **not additive**: the LSF
# of a stockpile is not the tonnage-weighted mean of cell LSF values. ``derive`` marks
# them so, and their variance is NaN: without cross-covariances it cannot be given.

# %%
field_set.derive('LSF', mv.lime_saturation_factor, ['CaO', 'SiO2', 'Al2O3', 'Fe2O3'],
                 additive=False, unit='%',
                 description='100 CaO / (2.8 SiO2 + 1.18 Al2O3 + 0.65 Fe2O3)')
field_set.derive('SM', mv.silica_modulus, ['SiO2', 'Al2O3', 'Fe2O3'],
                 additive=False, unit='-', description='SiO2 / (Al2O3 + Fe2O3)')
field_set.to_block_model(block_model)

# %%
# Both moduli on the section:

# %%
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, name, unit in ((axes[0], 'LSF', '%'), (axes[1], 'SM', '-')):
    array, s = section_slice(block_model, block_model.fields[name], SECTION)
    image = ax.imshow(array, origin='lower', extent=s.extent, cmap='magma')
    fig.colorbar(image, ax=ax, label=f'{name} ({unit})')
    ax.set(title=f'{name} per cell, {s.label}', xlabel='x (m)')
_ = axes[0].set_ylabel('z (m)')
# sphinx_gallery_start_ignore
fig.set_size_inches(10, 3.8)  # two wide sections side by side
# sphinx_gallery_end_ignore

# %%
# Two products, limit by limit
# ----------------------------
# Two products are tested on every cell (limits CP-defined for this synthetic example):
# **high-calcium limestone** (priority 1) and **raw-mix feed** (priority 2). Both use
# the ``'as-mined'`` basis: in situ quality, no processing. The test is cell by cell,
# so blending is ignored. First, each limit on its own.

# %%

# Limits and priorities: CP-defined for this synthetic example
products = [
    rpeee.QualitySpec('high-calcium limestone',
                      limits={'CaO': (50.0, None), 'MgO': (None, 2.5),
                              'SiO2': (None, 5.0)},
                      priority=1, basis='as-mined'),
    rpeee.QualitySpec('raw-mix feed',
                      limits={'CaO': (42.0, None), 'MgO': (None, 3.0),
                              'LSF': (90.0, None), 'SM': (2.0, None)},
                      priority=2, basis='as-mined'),
]
quality = rpeee.apply_quality_specs(block_model, products)
material = np.isfinite(block_model.fields['CaO'])    # cells of marl or limestone

# %%
# Each limit is a pass-or-fail map. A missing value (NaN) fails, as in
# ``QualitySpec.passes``.

# %%
tests = {}
for spec in products:
    tests[spec.product] = []
    for variable, (lower, upper) in spec.limits.items():
        values = block_model.fields[variable]
        with np.errstate(invalid='ignore'):        # one-sided limits here
            ok = values >= lower if lower is not None else values <= upper
        sign, limit = ('>=', lower) if lower is not None else ('<=', upper)
        tests[spec.product].append((f'{variable} {sign} {limit:g}', ok))

# %%
# A cell passes a product when it passes every limit. The count below is checked against
# the plugin's own record.

# %%
for spec in products:
    every = np.logical_and.reduce([ok for _, ok in tests[spec.product]])
    assert every.sum() == quality.record['cells_meeting_limits'][spec.product]
    padding = [None] * (4 - len(tests[spec.product]))
    tests[spec.product] += padding + [('all limits pass', every)]
pd.DataFrame({'meeting the specification': quality.record['cells_meeting_limits'],
              'assigned by priority': quality.record['assigned_cells']})

# %%
# Each limit, and all limits together, on the section; one row per product:

# %%
pass_fail = ListedColormap(['#dddddd', SERIES_COLORS[2]])
fig, axes = plt.subplots(2, 5, sharex=True, sharey=True)
for ax_row, spec in zip(axes, products):
    for ax, test in zip(ax_row, tests[spec.product]):
        if test is None:
            ax.set_axis_off()
            continue
        passed = np.where(material, test[1], np.nan)
        array, s = section_slice(block_model, passed, SECTION)
        ax.imshow(array, origin='lower', extent=s.extent, cmap=pass_fail,
                  vmin=0, vmax=1)
        ax.set_title(test[0])
    ax_row[0].set_ylabel(f'{spec.product}\nz (m)')
# sphinx_gallery_start_ignore
fig.set_size_inches(13, 5.4)  # one row of limits per product
for ax in axes[1]:
    ax.set_xlabel('x (m)')
# sphinx_gallery_end_ignore
fig.suptitle(f'Cells passing each limit (green) or failing (grey), {s.label}')

# %%
# Product per cell, then the extraction test
# ------------------------------------------
# A cell meeting both specifications goes to priority 1. Two more steps follow, both
# CP-defined for this synthetic example. A permitted area leaves out the easternmost
# 10 m, and a minimum contiguous volume of 2000 m3 applies to each product.

# %%
permitted = rpeee.licence_mask(
    block_model, [[0., 0.], [90., 0.], [90., 40.], [0., 40.]], name='permitted area',
    basis='synthetic permitted area (CP-defined for this synthetic example)')
in_permit = rpeee.combine(quality, permitted)
parts = {spec.product: rpeee.min_contiguous_volume(
             in_permit.product_id == k, block_model, volume_m3=2000.,
             connectivity='face')         # CP-defined for this synthetic example
         for k, spec in enumerate(products)}

# %%
# The parts of both products are merged into one contiguity step, and the extraction
# combines the three steps. The table counts the cells kept after each step.

# %%
contiguity = rpeee.from_mask(
    np.logical_or.reduce([part.mask for part in parts.values()]), step='contiguity',
    basis='minimum contiguous volume, applied to each product separately',
    parameters={name: part.record for name, part in parts.items()})
extraction = rpeee.combine(quality, permitted, contiguity)
pd.Series(extraction.record['step_retained_cells'], name='cells retained').to_frame()

# %%
# The product of every cell, before and after the permit and contiguity steps:

# %%
colours = ListedColormap(['#dddddd', SERIES_COLORS[1], SERIES_COLORS[2]])
fig, axes = plt.subplots(1, 2, sharey=True)
results = {'Quality test only': quality, 'After permit and contiguity': extraction}
for ax, (title, result) in zip(axes, results.items()):
    product = np.where(result.mask, result.product_id, -1) + 1.
    array, s = section_slice(block_model, np.where(material, product, np.nan), SECTION)
    ax.imshow(array, origin='lower', extent=s.extent, cmap=colours, vmin=-.5, vmax=2.5)
    ax.set(title=title, xlabel='x (m)')
axes[0].axvline(90., color='k', ls='--', lw=1)
# sphinx_gallery_start_ignore
fig.set_size_inches(10.5, 3.8)  # two sections and a legend on the right
axes[0].set_ylabel('z (m)')
labels = ['no product'] + [spec.product for spec in products]
axes[1].legend(handles=[Patch(color=c, label=l) for c, l in zip(colours.colors, labels)]
               + [Line2D([], [], color='k', ls='--', label='permit boundary')],
               loc='upper left', bbox_to_anchor=(1.01, 1.))
# sphinx_gallery_end_ignore
_ = fig.suptitle(f'Product per cell, {s.label}')

# %%
# Classification
# --------------
# All oxides were assayed on the same intervals, so geometric indicators serve every
# estimate. We use the distances to the nearest composite and to the third nearest
# hole. The field set also holds a kriging variance for each oxide. We choose not to
# use it here: five variances could give five conflicting rules. The rules are
# CP-defined for this synthetic example. The classification page explains them
# (:ref:`sphx_glr_tutorials_g_resource_estimation_j10_classification.py`).

# %%
indicators = rr.compute_indicators(block_model, data['CaO'], domain=(marl, limestone),
                                   nth_hole=3)   # CP-defined for this synthetic example
rules = {    # m, CP-defined for this synthetic example
    rr.Category.MEASURED: [rr.Rule('dist_nth_hole', '<=', 12.0),
                           rr.Rule('dist_nearest', '<=', 7.0)],
    rr.Category.INDICATED: [rr.Rule('dist_nth_hole', '<=', 20.0)],
    rr.Category.INFERRED: [rr.Rule('dist_nearest', '<=', 25.0)],
}

# %%
# The criteria add a rationale and one smoothing pass. The categories are then
# assigned and drawn on the section:

# %%
criteria = rr.ClassificationCriteria(
    rules=rules,
    rationale=('Synthetic example: drill density by the distance to the third nearest '
               'hole and the nearest composite.'),
    convention_label=None, fallback=rr.Category.UNCLASSIFIED,
    # one majority-filter pass over face neighbours: CP-defined for this example
    smoothing=rr.Smoothing((rr.MajorityFilter(connectivity=6, passes=1,
                                              include_unclassified=False),)))
classification = rr.assign_categories(indicators, criteria, block_model=block_model)
fig, _ = rr.plot_categories_section(classification, block_model, section=SECTION,
                                    samples=data['CaO'], sample_window=SAMPLE_WINDOW_M)

# %%
# Statement per product
# ---------------------
# The statement reports classified cells that pass every step, split by category,
# unit and product, with tonnage-weighted oxide qualities. Asking for LSF is
# **refused**: a weighted mean of cell ratios is not the ratio of the material.

# %%
how = dict(reference_point='in situ, as-mined quality (no processing)',
           density_basis='dry', by=('category', 'domain'),
           domains={'marl': marl, 'limestone': limestone})
try:
    rr.build_statement(block_model, classification, extraction,
                       {'CaO': '%', 'LSF': '%'}, **how)
except ValueError as error:
    print('refused as expected:', error)
statement = rr.build_statement(block_model, classification, extraction, units, **how)
names = extraction.record['products']

# %%
# One row per category, unit and product, with the LSF of the row and the mean LSF of
# its cells:

# %%
rows = []
for r in statement.rows:
    unit = marl if r.domain == 'marl' else limestone
    cells = (extraction.mask & (classification.category == r.category.code)
             & (extraction.product_id == names.index(r.product)))
    in_unit = cells & (block_model.domain_volume_fraction(unit) > 0)
    moduli = mv.aggregate_derived(field_set, block_model, in_unit,
                                  ['LSF', 'SM'], domain=unit)
    assert np.isclose(moduli.tonnes, r.tonnes)    # the same cells as the statement row
    rows.append({'category': r.category.label, 'unit': r.domain, 'product': r.product,
                 'tonnes': r.tonnes, 'CaO (%)': r.grades['CaO'],
                 'LSF': moduli.values['LSF'],
                 'LSF, mean of cells': moduli.mean_of_cell_values['LSF']})
pd.DataFrame(rows).round({'tonnes': 0, 'CaO (%)': 1, 'LSF': 1,
                          'LSF, mean of cells': 1})

# %%
# The moduli above are recomputed from the aggregated oxides (``aggregate_derived``).
# The mean of the cell values differs, which is why it is never reported. Each product
# gets its own rounded table, so tonnes of different products are never added together.

# %%
note = ('Tonnes and qualities are in situ and as mined (dry basis); no processing or '
       'saleable-product yield is applied. Product limits were tested cell by cell, '
       'without blending.')
statements = {}
for product in names:
    product_rows = [r for r in statement.rows if r.product == product]
    if product_rows:
        # 3 and 2 significant figures: an industry convention, used for
        # illustration only
        table = format_statement(
            ResourceStatement.from_rows(product_rows, metadata=statement.metadata),
            sf=3, inferred_sf=2, columns=('tonnes', 'grades'), value_label='quality',
            notes=[note])
        statements[product] = pd.DataFrame(table.rows, columns=table.columns)
pd.concat(statements, names=['Product', None])

# %%
# The note that travels with each product table:

# %%
pd.DataFrame({'notes of the statement': table.notes})

# %%
# Choices made here
# -----------------
# * Composites of 4 m breaking at contacts.
# * Spherical variograms (40/40/16 m, 5 % nugget) and 16-composite neighbourhoods per
#   oxide and unit, all assumed.
# * Independent kriging of each oxide; moduli derived per cell and re-aggregated per
#   row.
# * No declustering: the sill is the unweighted variance of the composites, although the
#   10 m west and 20 m east drilling clusters them. Ordinary kriging is robust to this;
#   :ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`
#   shows declustering weights.
# * Geometric indicators only for classification.
# * Two products with CP-defined limits and priorities, on the as-mined basis.
# * A permitted area, a 2000 m3 minimum contiguous volume and distance-based categories.
# * Rounding to 3 figures, 2 for Inferred (an industry convention, used for
#   illustration only).

# %%
# With real data
# --------------
# * Limits come from customer specifications and the plant, often with two-sided bounds.
# * Variograms are fitted per oxide and unit; co-kriging may keep the oxide relations.
# * A saleable-basis statement needs beneficiated quality fields, yields and a note.
# * Permitting status and the products' markets are evidence the CP supplies.

# %%
# Exercises
# ---------
# * Raise the high-calcium CaO limit to 52 % and watch cells move to raw-mix feed.
# * Swap the priorities of the two products and compare the statement tonnes.

# %%
# Built with
# ----------
# The package versions this page was generated with. Plugin APIs can change
# independently of core GemPy, so compare these against your own environment. Each
# row shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def built_with(package):
    """The installed metadata version, and the version and folder of the module."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, '__file__', None)
    imported = getattr(module, '__version__', '?') if module else 'not imported'
    return {'installed metadata': installed, 'imported': imported,
            'imported from': str(Path(source).parent) if source else 'no file'}


# %%
# One row per package:

# %%
packages = ["gempy", "gempy_engine", "gempy_plugins", "numpy", "scipy", "torch",
            "gstools", "matplotlib"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 5
