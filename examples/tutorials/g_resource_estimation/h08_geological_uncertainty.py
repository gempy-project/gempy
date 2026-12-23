"""
8. Geological uncertainty
=========================

Every domain so far comes from one GemPy model. Another geologist, or the same one
with more drilling, could place the contacts a little differently. This page perturbs
the model's input contacts, recomputes it a dozen times and measures how stable the
domain of each cell is. The result is evidence on alternative interpretations
(``T1-4.1(v)``) and an indicator for classification.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the perturbed ensemble, the block model
   and the section helper), ``scipy`` (the cell that holds each composite),
   ``matplotlib`` (figures)

.. admonition:: So far
   :class: tip

   ``copper_project(upto='block_model')`` rebuilds the drillhole tables and samples
   (:ref:`sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py`), the domains
   and the block model
   (:ref:`sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py`)
   and the composites
   (:ref:`sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py`).
   The grade steps of pages 4 to 7 are not needed: the ensemble changes only the
   geology.
"""

# %%
# The project so far, and the choices this page uses
# --------------------------------------------------
# The CP's GemPy model has a fault and three units. The mineralised ``lower`` unit,
# split by the fault, gives the two domains.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from gempy_plugins.resource_reporting import (
    run_perturbed_ensemble, surface_point_jitter,
)
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SECTION, copper_project,
)
from gempy_plugins.resource_reporting.plotting import section_slice

# %%
# ``copper_project`` rebuilds the project up to the block model. The table shows the
# choices this page reads.

# %%
project = copper_project(upto='block_model')
block_model, lower = project.block_model, project.lower
pd.Series({
    'contact_sigma_z_m': CHOICES['contact_sigma_z_m'],
    'n_geological_realizations': CHOICES['n_geological_realizations'],
    'geology_seed': CHOICES['geology_seed'],
    'domain_probability, measured': CHOICES['measured']['domain_probability'],
    'domain_probability, indicated': CHOICES['indicated']['domain_probability'],
}, dtype=object).to_frame('value')

# %%
# GemPy's unit colours are the same on every page. They colour the sections below.

# %%
elements = [
    element for element in project.geo_model.structural_frame.structural_elements
    if element.name != 'fault'
]
color = {element.name: element.color for element in elements}
# sphinx_gallery_start_ignore
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

lith_ids = [project.units.index(element.name) + 1 for element in elements]
lith_cmap = ListedColormap([element.color for element in elements])
lith_norm = BoundaryNorm(np.arange(min(lith_ids) - .5, max(lith_ids) + 1), lith_cmap.N)
legend_handles = [
    *[Patch(color=element.color, label=element.name) for element in elements],
    Line2D([], [], color='k', linewidth=1, linestyle='--',
           label='fault-block boundary'),
]


def draw_boundary(ax, fault, s, halo=False):
    """Fault-block boundary of the block model (x = 52 m, see page 2), dashed."""
    lines = ax.contour(
        section_slice(block_model, fault, SECTION)[0], levels=[.5], colors='k',
        linewidths=1, linestyles='--', extent=s.extent,
    )
    if halo:  # a white edge keeps the line visible on dark colours
        lines.set_path_effects([withStroke(linewidth=2.5, foreground='w')])


def draw_lith(ax, lith, fault, title):
    """One lithology section with the fault-block boundary."""
    array, s = section_slice(block_model, lith, SECTION)
    ax.imshow(array, origin='lower', extent=s.extent, cmap=lith_cmap, norm=lith_norm)
    draw_boundary(ax, fault, s)
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)')
    return s
# sphinx_gallery_end_ignore

# %%
# What is perturbed
# -----------------
# The input contacts of the model are surface points: five on each horizon, repeated at
# two y positions. Each realization adds independent Gaussian noise of standard
# deviation ``contact_sigma_z_m`` to the elevation of every point of the ``upper`` and
# ``lower`` horizons. The fault is not moved. The bars below show plus or minus two
# standard deviations. The fault points sit at x = 50 m, the fault-block boundary of the
# cells at x = 52 m (page 2 explains why).

# %%
table = project.geo_model.surface_points_copy
points = table.data
two_sigma = 2 * CHOICES['contact_sigma_z_m']
fig, ax = plt.subplots()
s = draw_lith(ax, block_model.lith, block_model.fault, '')
ax.set_title(f"CP's model, {s.label}, and all input contacts")
for name, bar, note in (('upper', two_sigma, '+/- 2 sigma'),
                        ('lower', two_sigma, '+/- 2 sigma'),
                        ('fault', 0., 'not perturbed')):
    rows = points['id'] == table.name_id_map[name]
    ax.errorbar(
        points['X'][rows], points['Z'][rows], yerr=bar, fmt='o',
        color=color.get(name, 'k'), ecolor='k', markeredgecolor='k', capsize=3,
        label=f"{name} points ({note})",
    )
# sphinx_gallery_start_ignore
_ = ax.legend(
    handles=[*ax.get_legend_handles_labels()[0], *legend_handles],
    loc='upper left', bbox_to_anchor=(1.02, 1),
)
# sphinx_gallery_end_ignore

# %%
# The perturbed ensemble
# ----------------------
# ``run_perturbed_ensemble`` copies the model, applies the jitter with its own random
# generator per realization and recomputes it. ``sample_domains='reassign'`` records
# that each composite takes its domain from each realization in turn, so a composite
# near a contact can leave the unit.

# %%
jitter = surface_point_jitter(
    (0., 0., CHOICES['contact_sigma_z_m']), elements=['upper', 'lower'],
)
ensemble = run_perturbed_ensemble(
    project.geo_model, jitter, CHOICES['n_geological_realizations'],
    seed=CHOICES['geology_seed'], sample_domains='reassign',
)
n = ensemble.n_realizations
print(f"{n} realizations of {ensemble.n_cells} cells")

# %%
# The ensemble reports its evidence items, with the ID that cites each one.

# %%
pd.DataFrame(
    [(item.item_id, item.summary) for item in ensemble.to_evidence()],
    columns=['item', 'summary'],
)

# %%
# Four realizations beside the CP's model. The contacts move by a cell or two; the
# dashed line is the fault-block boundary, which stays put. The last panel counts, per
# cell, the realizations whose unit differs from the CP's model.

# %%
fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, layout='constrained')
draw_lith(axes[0, 0], block_model.lith, block_model.fault, "CP's model")
for ax, r in zip(axes.flat[1:5], range(4)):
    draw_lith(ax, ensemble.lith[r], ensemble.fault[r], f"realization {r}")
changed = (ensemble.lith != np.asarray(block_model.lith)[None, :]).sum(axis=0)
array, s = section_slice(
    block_model, np.where(changed > 0, changed.astype(float), np.nan), SECTION,
)  # blank where no realization differs
image = axes[1, 2].imshow(
    array, origin='lower', extent=s.extent, cmap='magma_r', vmin=0, vmax=n,
)
draw_boundary(axes[1, 2], block_model.fault, s)
axes[1, 2].set(title="cells that differ from the CP's", xlabel='x (m)')
fig.colorbar(image, ax=axes[1, 2], label=f"realizations that differ (of {n})")
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 6.5)  # six panels need a wider figure than the house size
fig.legend(handles=legend_handles, loc='outside lower center',
           ncols=len(legend_handles))
_ = fig.suptitle(f"Lithology, {s.label}")
# sphinx_gallery_end_ignore

# %%
# Domain probability and entropy
# ------------------------------
# The probability of the ``lower`` unit in a cell is the share of realizations in which
# the cell is ``lower``. With 12 realizations it moves in steps of 1/12. Entropy
# summarises the disagreement between all units in one number, in nats: 0 where every
# realization agrees and ln 2 (about 0.69) for an even split between two units.

# %%
probability = ensemble.probability(project.lower_group)
entropy = ensemble.entropy()
fig, (ax_p, ax_e) = plt.subplots(1, 2)
array, s = section_slice(block_model, probability, SECTION)
steps = BoundaryNorm(np.arange(-.5, n + 1) / n, 256)
image = ax_p.imshow(array, origin='lower', extent=s.extent, cmap='viridis', norm=steps)
fig.colorbar(
    image, ax=ax_p, label='probability of lower (-)',
    ticks=np.arange(0, n + 1, 3) / n, format='%.2f',
)
image = ax_e.imshow(
    section_slice(block_model, entropy, SECTION)[0], origin='lower', extent=s.extent,
    cmap='magma_r', vmin=0, vmax=np.log(2),
)
fig.colorbar(image, ax=ax_e, label='entropy of the unit (nats)')
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.5)  # two sections with colour bars need a wider figure
for ax, title in ((ax_p, 'Probability of lower'), (ax_e, 'Entropy of the unit')):
    draw_boundary(ax, block_model.fault, s, halo=ax is ax_p)
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)')
ax_e.legend(handles=legend_handles[-1:], loc='lower left')
# sphinx_gallery_end_ignore

# %%
# The histogram counts, among the cells that are ``lower`` in at least one realization,
# how many realizations agree.

# %%
touched = probability > 0
counts = np.bincount(np.rint(probability[touched] * n).astype(int), minlength=n + 1)
fig, ax = plt.subplots()
ax.bar(np.arange(n + 1), counts, color=color['lower'], edgecolor='k', linewidth=.3)
ax.set(
    xlabel=f"realizations in which the cell is lower (of {n})",
    ylabel='number of cells', title='Cells ever in the lower unit',
    xticks=np.arange(0, n + 1, 2),
)
print(f"{touched.sum()} cells are lower in at least one realization, "
      f"{counts[n]} in all {n}")

# %%
# The probability levels of the CP's rules translate into a number of realizations.

# %%
levels = {category: CHOICES[category]['domain_probability']
          for category in ('measured', 'indicated')}
pd.DataFrame({
    'domain_probability (at least)': levels,
    f'realizations needed (of {n})': {
        category: int(np.ceil(level * n)) for category, level in levels.items()},
}).rename_axis("CP's rule")

# %%
# How much does the unit's volume change?
# ---------------------------------------
# The volume of each domain in each realization counts whole cells by their centre.
# The CP's model is counted the same way, so the comparison is like for like. Here most
# realizations hold less ``lower`` than the CP's model; with 12 draws that is a hint of
# an asymmetry, not a proof. A likely cause: on a curved (anticline) contact, vertical
# jitter is not volume-neutral once the contact is resolved in 4 m cells. The tonnage of
# the statement still uses the CP's model; this spread is evidence the CP weighs, not a
# correction.

# %%
cell_volume = ensemble.metadata['cell_volume']
groups = [*project.domains.values(), project.lower_group]
volumes = ensemble.domain_volumes(cell_volume, groups=groups)
cp_volume = np.sum(np.asarray(block_model.lith) == lower) * cell_volume

# %%
# The histogram of the ``lower`` unit's volume, with the CP's model as a line.

# %%
fig, ax = plt.subplots()
ax.hist(
    volumes[project.lower_group] / 1e3, bins=8, color=color['lower'],
    edgecolor='k', linewidth=.3, label='realizations',
)
ax.axvline(cp_volume / 1e3, color='k', lw=1.5, label="CP's model")
ax.set(
    xlabel='volume of the lower unit, both blocks (thousand m3)',
    ylabel='number of realizations',
    title=f"Lower-unit volume over {n} geological realizations",
    yticks=range(0, 5),
)
_ = ax.legend()

# %%
# The range of each domain's volume over the realizations.

# %%
pd.DataFrame(
    {
        'min (thousand m3)': (volumes[key] / 1e3).min(),
        'max (thousand m3)': (volumes[key] / 1e3).max(),
        'mean (thousand m3)': (volumes[key] / 1e3).mean(),
    }
    for key in project.domains.values()
).set_axis(list(project.domains)).round(1)

# %%
# Do the composites stay in the unit?
# -----------------------------------
# Each composite is placed in the cell that holds it. The share of realizations in which
# that cell is still ``lower`` shows how robust the domaining of the composites is. The
# perturbation is not tied to the logged contacts here, so a realization can also
# disagree with the drill logs; the table below counts such composites.

# %%
cell_tree = cKDTree(block_model.cell_centers)
samples = project.lower_samples
cells = cell_tree.query(samples.xyz)[1]
stays = (ensemble.lith_at(cells) == lower).mean(axis=0)
print(f"Composites in the lower unit in every realization: {np.mean(stays == 1):.0%}; "
      f"lowest share {stays.min():.2f}")

# %%
# The second check compares, for every composite, the unit of its cell with the unit
# logged in the hole:

# %%
all_cells = cell_tree.query(project.composites.xyz_mid)[1]
logged = project.composites.logged_domain
mismatch = ensemble.logged_mismatch(all_cells, logged)
pd.Series({
    'composites': len(logged),
    'fewest per realization': mismatch.min(),
    'most per realization': mismatch.max(),
    "in the CP's model (at cell size)": np.sum(
        np.asarray(block_model.lith)[all_cells] != logged
    ),
}).to_frame('composites whose cell unit differs from the log')

# %%
# Left, how many realizations keep each composite in ``lower``. Right, where the least
# stable composites sit.

# %%
fig, (ax_b, ax_m) = plt.subplots(1, 2)
shares, share_counts = np.unique(np.rint(stays * n).astype(int), return_counts=True)
ax_b.bar(shares, share_counts, color=color['lower'], edgecolor='k', linewidth=.3)
# sphinx_gallery_start_ignore
fig.set_size_inches(11, 4.2)  # a histogram beside a section with a colour bar
ax_b.set(
    xlabel=f"realizations in which the composite is in lower (of {n})",
    ylabel='number of composites', title='Composites that stay in the unit',
    xticks=np.arange(0, n + 1, 2), xlim=(-.5, n + .5),
)
# sphinx_gallery_end_ignore
order = np.argsort(-stays)  # draw the least stable composites on top
image = ax_m.scatter(
    samples.x[order], samples.z[order], c=stays[order], cmap='viridis',
    vmin=0, vmax=1, s=18, edgecolors='k', linewidths=.3,
)
fig.colorbar(image, ax=ax_m, label='share of realizations in lower (-)')
# sphinx_gallery_start_ignore
ax_m.axvline(
    FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8,
    label='fault-block boundary',
)
ax_m.set(
    xlabel='x (m)', ylabel='z (m)', xlim=(0, 100), ylim=(0, 100),
    title='Composites of the lower unit (all y, projected)',
)
_ = ax_m.legend(loc='lower right')
# sphinx_gallery_end_ignore

# %%
# What this ensemble does not capture
# -----------------------------------
# The CP's model here is the truth model, so every realization is centred on the true
# contacts. Only the elevation of two horizons varies; the fault, the number of units
# and the style of the folding are fixed. Geological uncertainty is therefore
# understated. The domain probability feeds the indicators of
# :ref:`sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py` and the
# rules of :ref:`sphx_glr_tutorials_g_resource_estimation_j10_classification.py`.

# %%
# Choices made here
# -----------------
# * Vertical jitter of 2 m (one standard deviation) on the ``upper`` and ``lower``
#   points.
# * The fault and the logged contacts are not tied down.
# * 12 realizations from ``geology_seed``: probabilities in steps of 1/12.
# * Composites take their domain from each realization (``sample_domains='reassign'``).

# %%
# With real data
# --------------
# * The jitter size would come from contact picking and survey accuracy, per horizon.
# * Logged contacts would be held fixed (``fixed_surface_points``) and the mismatch
#   with the logs reported.
# * Alternative interpretations (another fault position, a missed unit) would need
#   their own models, not only jitter.
# * More realizations would give finer probabilities, at the cost of run time.

# %%
# Exercises
# ---------
# * Double ``contact_sigma_z_m`` to 4 m: how many cells stay below 11 of 12?
# * Set ``elements=['lower']`` in the jitter: which contact now carries the entropy?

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
            "pandas", "matplotlib"]
pd.DataFrame({package: built_with(package) for package in packages}).T

# sphinx_gallery_thumbnail_number = 3
