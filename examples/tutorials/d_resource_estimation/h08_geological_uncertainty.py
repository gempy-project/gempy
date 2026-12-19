"""
8. Geological uncertainty
=========================

Every domain so far comes from one GemPy model. Another geologist, or the same one
with more drilling, could place the contacts a little differently. This page perturbs
the model's input contacts, recomputes it a dozen times and measures how stable the
domain of each cell is. The result is evidence on alternative interpretations
(``T1-4.1(v)``) and an indicator for classification.

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"``
   :Beyond core GemPy: ``gempy_plugins`` (the perturbed ensemble, the block model and
                       the section helper), ``scipy`` (the cell that holds each
                       composite), ``matplotlib`` (figures)
   :Maturity: alpha
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy

.. admonition:: So far
   :class: tip

   ``copper_project(upto='block_model')`` rebuilds the drillhole tables and samples
   (:ref:`sphx_glr_tutorials_d_resource_estimation_a01_drillhole_data.py`), the domains
   and the block model (:ref:`sphx_glr_tutorials_d_resource_estimation_b02_domains_and_block_model.py`)
   and the composites
   (:ref:`sphx_glr_tutorials_d_resource_estimation_c03_compositing_capping_declustering.py`).
   The grade steps of pages 4 to 7 are not needed: the ensemble changes only the geology.
"""

# %%
# The project so far, and the choices this page uses
# --------------------------------------------------
# The CP's GemPy model has a fault and three units. The mineralised ``lower`` unit,
# split by the fault, gives the two domains.

# %%
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')   # no window when run as a script or by sphinx-gallery

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

from gempy_plugins.resource_reporting import run_perturbed_ensemble, surface_point_jitter
from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, FAULT_BLOCK_BOUNDARY_X_M, SECTION, copper_project)
from gempy_plugins.resource_reporting.plotting import section_slice

project = copper_project(upto='block_model')
bm, c, lower = project.block_model, CHOICES, project.lower
for name in ('contact_sigma_z_m', 'n_geological_realizations', 'geology_seed'):
    print(f"{name:<26} {c[name]}")
print(f"{'domain_probability':<26} measured {c['measured']['domain_probability']}, "
      f"indicated {c['indicated']['domain_probability']}")
elements = [e for e in project.geo_model.structural_frame.structural_elements if e.name != 'fault']
color = {e.name: e.color for e in elements}   # GemPy's unit colours, the same on every page
lith_ids = [project.units.index(e.name) + 1 for e in elements]
lith_cmap = ListedColormap([e.color for e in elements])
lith_norm = BoundaryNorm(np.arange(min(lith_ids) - .5, max(lith_ids) + 1), lith_cmap.N)
legend_handles = [*[Patch(color=e.color, label=e.name) for e in elements],
                  Line2D([], [], color='k', linewidth=1, linestyle='--', label='fault-block boundary')]


def draw_boundary(ax, fault, s, halo=False):
    """The fault-block boundary of the block model, x = 52 m (see page 2), as a contour of the fault blocks."""
    lines = ax.contour(section_slice(bm, fault, SECTION)[0], levels=[.5], colors='k', linewidths=1, linestyles='--',
                       extent=s.extent)
    if halo:   # a white edge keeps the line visible on dark colours
        lines.set_path_effects([withStroke(linewidth=2.5, foreground='w')])


def draw_lith(ax, lith, fault, title):
    """One lithology section with the fault-block boundary."""
    array, s = section_slice(bm, lith, SECTION)
    ax.imshow(array, origin='lower', extent=s.extent, cmap=lith_cmap, norm=lith_norm)
    draw_boundary(ax, fault, s)
    ax.set(title=title, xlabel='x (m)', ylabel='z (m)')
    return s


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
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
s = draw_lith(ax, bm.lith, bm.fault, '')
ax.set_title(f"CP's model, {s.label}, and all input contacts")
two_sigma = 2 * c['contact_sigma_z_m']
for name, bar, note in (('upper', two_sigma, '+/- 2 sigma'), ('lower', two_sigma, '+/- 2 sigma'),
                        ('fault', 0., 'not perturbed')):
    rows = points['id'] == table.name_id_map[name]
    ax.errorbar(points['X'][rows], points['Z'][rows], yerr=bar, fmt='o', color=color.get(name, 'k'), ecolor='k',
                markeredgecolor='k', capsize=3, label=f"{name} points ({note})")
_ = ax.legend(handles=[*ax.get_legend_handles_labels()[0], *legend_handles], fontsize=8, loc='upper left',
              bbox_to_anchor=(1.02, 1))

# %%
# The perturbed ensemble
# ----------------------
# ``run_perturbed_ensemble`` copies the model, applies the jitter with its own random
# generator per realization and recomputes it. ``sample_domains='reassign'`` records that
# each composite takes its domain from each realization in turn, so a composite near a
# contact can leave the unit.

# %%
ensemble = run_perturbed_ensemble(project.geo_model,
                                  surface_point_jitter((0., 0., c['contact_sigma_z_m']), elements=['upper', 'lower']),
                                  c['n_geological_realizations'], seed=c['geology_seed'], sample_domains='reassign')
print(f"{ensemble.n_realizations} realizations of {ensemble.n_cells} cells")
for item in ensemble.to_evidence():
    print(f"{item.item_id}: {item.summary}")

# %%
# Four realizations beside the CP's model. The contacts move by a cell or two; the dashed
# line is the fault-block boundary, which stays put. The last panel counts, per cell,
# the realizations whose unit differs from the CP's model.

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, layout='constrained')
draw_lith(axes[0, 0], bm.lith, bm.fault, "CP's model")
for ax, r in zip(axes.flat[1:5], range(4)):
    draw_lith(ax, ensemble.lith[r], ensemble.fault[r], f"realization {r}")
changed = (ensemble.lith != np.asarray(bm.lith)[None, :]).sum(axis=0).astype(float)
array, s = section_slice(bm, np.where(changed > 0, changed, np.nan), SECTION)   # blank where none differs
image = axes[1, 2].imshow(array, origin='lower', extent=s.extent, cmap='magma_r', vmin=0,
                          vmax=ensemble.n_realizations)
draw_boundary(axes[1, 2], bm.fault, s)
axes[1, 2].set(title="cells whose unit differs from the CP's", xlabel='x (m)')
fig.colorbar(image, ax=axes[1, 2], label=f"number of realizations (of {ensemble.n_realizations})")
fig.legend(handles=legend_handles, loc='outside lower center', ncols=len(legend_handles), fontsize=9)
_ = fig.suptitle(f"Lithology, {s.label}")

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
n = ensemble.n_realizations
fig, (ax_p, ax_e, ax_h) = plt.subplots(1, 3, figsize=(14, 4.2), layout='constrained')
array, s = section_slice(bm, probability, SECTION)
steps = BoundaryNorm(np.arange(-.5, n + 1) / n, 256)
image = ax_p.imshow(array, origin='lower', extent=s.extent, cmap='viridis', norm=steps)
fig.colorbar(image, ax=ax_p, label='probability of lower (-)', ticks=np.arange(0, n + 1, 3) / n, format='%.2f')
image = ax_e.imshow(section_slice(bm, entropy, SECTION)[0], origin='lower', extent=s.extent, cmap='magma_r',
                    vmin=0, vmax=np.log(2))
fig.colorbar(image, ax=ax_e, label='entropy of the unit (nats)')
for ax, title in ((ax_p, 'Probability of the lower unit'), (ax_e, 'Entropy of the unit')):
    draw_boundary(ax, bm.fault, s, halo=ax is ax_p)
    ax.set(title=f"{title}, {s.label}", xlabel='x (m)', ylabel='z (m)')
ax_e.legend(handles=legend_handles[-1:], fontsize=8, loc='lower left')
touched = probability > 0
counts = np.bincount(np.rint(probability[touched] * n).astype(int), minlength=n + 1)
ax_h.bar(np.arange(n + 1), counts, color=color['lower'], edgecolor='k', linewidth=.3)
ax_h.set(xlabel=f"realizations in which the cell is lower (of {n})", ylabel='number of cells',
         title='Cells ever in the lower unit', xticks=np.arange(0, n + 1, 2))
print(f"{touched.sum()} cells are lower in at least one realization, {counts[n]} in all {n}")
for category in ('measured', 'indicated'):
    level = c[category]['domain_probability']
    print(f"probability >= {level} (used by the CP's {category} rule) means at least "
          f"{int(np.ceil(level * n))} of {n} realizations")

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
cp_volume = np.sum(np.asarray(bm.lith) == lower) * cell_volume
fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
ax.hist(volumes[project.lower_group] / 1e3, bins=8, color=color['lower'], edgecolor='k', linewidth=.3,
        label='realizations')
ax.axvline(cp_volume / 1e3, color='k', lw=1.5, label="CP's model")
ax.set(xlabel='volume of the lower unit, both blocks (thousand m3)', ylabel='number of realizations',
       title=f"Lower-unit volume over {n} geological realizations", yticks=range(0, 5))
ax.legend(fontsize=8, frameon=False)
for label, key in project.domains.items():
    v = volumes[key] / 1e3
    print(f"{label}: {v.min():.1f} to {v.max():.1f} thousand m3 (mean {v.mean():.1f})")

# %%
# Do the composites stay in the unit?
# -----------------------------------
# Each composite is placed in the cell that holds it. The share of realizations in which
# that cell is still ``lower`` shows how robust the domaining of the composites is. The
# perturbation is not tied to the logged contacts here, so a realization can also
# disagree with the drill logs; the second print counts such composites.

# %%
cell_tree = cKDTree(bm.cell_centers)
samples = project.lower_samples
stays = (ensemble.lith_at(cell_tree.query(samples.xyz)[1]) == lower).mean(axis=0)
print(f"Composites in the lower unit in every realization: {np.mean(stays == 1):.0%}; lowest share {stays.min():.2f}")
all_cells, logged = cell_tree.query(project.composites.xyz_mid)[1], project.composites.logged_domain
mismatch = ensemble.logged_mismatch(all_cells, logged)
print(f"Composites whose cell unit differs from the log: {mismatch.min()} to {mismatch.max()} of {len(logged)} "
      f"per realization ({np.sum(np.asarray(bm.lith)[all_cells] != logged)} in the CP's model, at cell size)")
fig, (ax_b, ax_m) = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
shares, counts = np.unique(np.rint(stays * n).astype(int), return_counts=True)
ax_b.bar(shares, counts, color=color['lower'], edgecolor='k', linewidth=.3)
ax_b.set(xlabel=f"realizations in which the composite is in lower (of {n})", ylabel='number of composites',
         title='Composites that stay in the unit', xticks=np.arange(0, n + 1, 2), xlim=(-.5, n + .5))
order = np.argsort(-stays)   # draw the least stable composites on top
image = ax_m.scatter(samples.x[order], samples.z[order], c=stays[order], cmap='viridis', vmin=0, vmax=1, s=18,
                     edgecolors='k', linewidths=.3)
fig.colorbar(image, ax=ax_m, label='share of realizations in lower (-)')
ax_m.axvline(FAULT_BLOCK_BOUNDARY_X_M, color='k', linestyle='--', linewidth=.8, label='fault-block boundary')
ax_m.set(xlabel='x (m)', ylabel='z (m)', title='Composites of the lower unit (all y, projected)', xlim=(0, 100),
         ylim=(0, 100))
_ = ax_m.legend(fontsize=8, loc='lower left')

# %%
# What this ensemble does not capture
# -----------------------------------
# The CP's model here is the truth model, so every realization is centred on the true
# contacts. Only the elevation of two horizons varies; the fault, the number of units
# and the style of the folding are fixed. Geological uncertainty is therefore
# understated. The domain probability feeds the indicators of
# :ref:`sphx_glr_tutorials_d_resource_estimation_i09_confidence_indicators.py` and the
# rules of :ref:`sphx_glr_tutorials_d_resource_estimation_j10_classification.py`.

# %%
# Choices made here
# -----------------
# * Vertical jitter of 2 m (one standard deviation) on the ``upper`` and ``lower`` points.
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
# line shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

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
