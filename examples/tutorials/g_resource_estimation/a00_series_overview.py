"""
0. The series at a glance
=========================

What the 17 resource-estimation pages cover, on one synthetic copper deposit, and which to read first

The pages in this section take one synthetic, faulted copper deposit from drillhole
tables to a Mineral Resource statement and a report. This page shows the deposit and
its drilling in one figure, groups the 17 pages by workflow stage and suggests
shorter routes for different roles. It estimates nothing itself.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 5 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

    pip install "gempy_plugins[resource-reporting,resource-reporting-viz]"

   **Beyond core GemPy:** ``gempy_plugins`` (the synthetic project and its tables),
   ``pandas`` and ``matplotlib`` (tables and figures).

.. admonition:: Before this section
   :class: tip

   The series assumes you can build and plot a GemPy model with a fault
   (:ref:`sphx_glr_tutorials_first_steps_a01_first_model.py`,
   :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py`), read numbers out of
   it (:ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py`) and handle drillhole
   tables with pandas
   (:ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py`).
"""

# %%
# The deposit and its drilling
# ----------------------------
# Every page except 14 loads the same project with ``copper_project``. Its
# ``upto`` argument says how far down the workflow to run; ``'tables'`` stops after
# the GemPy model is computed and the holes are drilled, which is what a project hands
# over to the Competent Person (CP). At this stage ``project.geo_model`` is the truth
# model that generated the data, not a model the CP received. The deposit and its truth
# are synthetic.

# %%

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    matplotlib.use('Agg')  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy_viewer as gpv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from gempy_plugins.resource_reporting.examples.tutorial_project import (
    CHOICES, SECTION, copper_project,
)

project = copper_project(upto='tables')
geo_model = project.geo_model
tables = project.tables

# %%
# The GemPy model has four elements, listed youngest first. The extent is in m.

# %%
extent = np.asarray(geo_model.grid.regular_grid.extent)
size = extent[1::2] - extent[::2]
print(f"elements: {project.units}",
      f"extent (x, y, z): {' x '.join(f'{s:g}' for s in size)} m", sep="\n")

# %%
# The project holds four tables, kept as dictionaries of arrays. Rows and columns:

# %%
pd.DataFrame(
    {'rows': [len(next(iter(t.values()))) for t in tables.values()],
     'columns': [', '.join(t) for t in tables.values()]},
    index=list(tables),
)

# %%
# The choices that define the synthetic world
# -------------------------------------------
# ``CHOICES`` collects every number the series chooses. These entries define the
# synthetic deposit and the drilling. They belong to the example; none is a
# recommendation.

# %%
world = ['resolution', 'regular_spacing_m', 'infill_holes', 'hole_azimuth',
         'hole_dip', 'sample_length_m']
pd.DataFrame({'value': [str(CHOICES[k]) for k in world]}, index=world)

# %%
# The deposit in section
# ----------------------
# The section is the one that the later pages draw: the plane ``y = 22 m``
# (``SECTION``), taken at the cell layer that contains it. The drillholes within 10 m
# of the section are projected onto it. Every hole has the same azimuth (90, towards
# +x) and dip (-70) and a ``max_depth`` in the collar table, so each is a straight
# line. The copper is in the ``lower`` unit; the fault is the vertical plane x = 50 m.
# In this model the fault has no vertical offset, so the layering is continuous across
# it. It still matters: it splits the copper-bearing ``lower`` unit into a west and an
# east domain, and grade continuity stops at it (page 2 explains this, and why the
# block model's fault-block boundary sits at x = 52 m).

# %%
extent_y = geo_model.grid.regular_grid.extent[2:4]
cell_y = (extent_y[1] - extent_y[0]) / CHOICES['resolution'][1]
collar = tables['collar']
survey = tables['survey']
constant = all(np.unique(survey[k]).size == 1 for k in ('azimuth', 'dip'))
if not constant:
    raise ValueError("the survey is not constant: draw the assay midpoints instead")
dip = np.radians(abs(CHOICES['hole_dip']))
near = np.abs(collar['y'] - SECTION[1]) <= 10.

# sphinx_gallery_start_ignore
def label_section(ax):
    """Mark the fault and the units; the legend uses the model's own colours."""
    ax.axvline(50., color='k', ls=':', lw=1)
    ax.text(51., extent[5] - 1., 'fault, x = 50 m', rotation=90, va='top', ha='left',
            bbox=dict(fc='w', ec='none', alpha=0.8, pad=1))
    labels = {'upper': 'upper', 'lower': 'lower (copper)', 'basement': 'basement'}
    colors = {e.name: e.color for e in geo_model.structural_frame.structural_elements}
    handles = [Patch(fc=colors[u], label=lab) for u, lab in labels.items()]
    handles.append(plt.Line2D([], [], color='k',
                              label=f'{near.sum()} drillholes within 10 m of the section'))
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1.))


# sphinx_gallery_end_ignore

# %%
# Each hole is drawn from its collar along the constant dip, to its ``max_depth``. The
# figure also marks the fault as a dotted line and names the units in the legend.

# %%
plot = gpv.plot_2d(geo_model, direction='y', cell_number=int(SECTION[1] // cell_y),
                   show_boundaries=False, show_data=False, show=False)
ax = plot.axes[0]
for x0, z0, depth in zip(collar['x'][near], collar['z'][near],
                         collar['max_depth'][near]):
    ax.plot([x0, x0 + depth * np.cos(dip)], [z0, z0 - depth * np.sin(dip)],
            color='k', lw=1.5)
    ax.plot(x0, z0, 'k^', ms=5, clip_on=False)
label_section(ax)
ax.set(xlabel='x (m)', ylabel='z (m)',
       title=f"Synthetic copper deposit, section y = {SECTION[1]:g} m")

# %%
# The 17 pages by stage
# ---------------------
# Page numbers are the numbers in the page titles; link texts are shortened. Pages 1 to
# 13 follow the workflow in order; 14 to 17 are additions (14 is standalone, 15 is a 3D
# view of the finished project, 16 returns to the estimate and 17 reruns everything).
# The table groups the pages by what the step is for.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 18 10 42 30
#
#    * - Stage
#      - Pages
#      - Linked pages
#      - What they do
#    * - Data
#      - 1, 3
#      - | :ref:`1. Drillhole data <sphx_glr_tutorials_g_resource_estimation_a01_drillhole_data.py>`
#        | :ref:`3. Compositing, capping and declustering <sphx_glr_tutorials_g_resource_estimation_c03_compositing_capping_declustering.py>`
#      - The four tables, desurveying, composites of equal length, capped grades and declustering weights.
#    * - Geology and domains
#      - 2, 8
#      - | :ref:`2. Domains and the block model <sphx_glr_tutorials_g_resource_estimation_b02_domains_and_block_model.py>`
#        | :ref:`8. Geological uncertainty <sphx_glr_tutorials_g_resource_estimation_h08_geological_uncertainty.py>`
#      - Domains from the GemPy model and its fault, the block model, and contacts perturbed to see how much the domains move.
#    * - Estimation
#      - 4, 5, 6, 16
#      - | :ref:`4. Spatial continuity <sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py>`
#        | :ref:`5. Estimation <sphx_glr_tutorials_g_resource_estimation_e05_estimation.py>`
#        | :ref:`6. Validation <sphx_glr_tutorials_g_resource_estimation_f06_validation.py>`
#        | :ref:`16. Anisotropy and the estimate <sphx_glr_tutorials_g_resource_estimation_p16_anisotropy_and_the_estimate.py>`
#      - Variogram on geological coordinates, the grade estimate per cell, checks against the composites and the effect of the distance geometry.
#    * - Uncertainty
#      - 7, 9
#      - | :ref:`7. Simulation and uncertainty <sphx_glr_tutorials_g_resource_estimation_g07_simulation.py>`
#        | :ref:`9. Confidence indicators <sphx_glr_tutorials_g_resource_estimation_i09_confidence_indicators.py>`
#      - Conditional simulation of grade fields, and per-cell confidence indicators and drill spacing.
#    * - Classification and extraction
#      - 10, 11, 12
#      - | :ref:`10. Classification <sphx_glr_tutorials_g_resource_estimation_j10_classification.py>`
#        | :ref:`11. Economic extraction <sphx_glr_tutorials_g_resource_estimation_k11_economic_extraction.py>`
#        | :ref:`12. Extrapolation of Inferred material <sphx_glr_tutorials_g_resource_estimation_l12_extrapolation.py>`
#      - Measured, Indicated and Inferred as written rules, the cut-off and constraining shell, and how far Inferred material lies from the drilling.
#    * - Reporting
#      - 13, 15, 17
#      - | :ref:`13. The statement and the run record <sphx_glr_tutorials_g_resource_estimation_m13_statement_and_run_record.py>`
#        | :ref:`15. The resource model in 3D <sphx_glr_tutorials_g_resource_estimation_o15_3d_resource_model.py>`
#        | :ref:`17. The resource report <sphx_glr_tutorials_g_resource_estimation_q17_resource_report.py>`
#      - The resource statement and run record, a 3D view of the whole project and the whole workflow ending in a report.
#    * - Standalone
#      - 14
#      - | :ref:`14. Industrial minerals <sphx_glr_tutorials_g_resource_estimation_n14_industrial_minerals.py>`
#      - Two products from quality specifications; it does not use the copper deposit and can be read alone.
#
# The evidence that each page records, and the ``upto=`` argument that
# ``copper_project`` takes for each stage, are in the reference
# :ref:`resource_tutorial_series`. This page does not repeat that table.

# %%
# Routes through the series
# -------------------------
# * **You own the GemPy model** (geologist): pages 1, 2, 8 and 15. They show what
#   the resource work reads from the model and what changes when the contacts move.
# * **Resource geologist** (resource work from tables to a statement): pages 1 to 13,
#   then 16.
# * **Reviewer or manager**: page 17 for the report, then page 13 for the statement
#   and the run record behind it.
# * **Industrial minerals**: page 14 alone.

# %%
# Where core GemPy fits
# ---------------------
# The series uses GemPy for the geology and ``gempy_plugins`` for everything after it.
# Core GemPy pages that cover the neighbouring ground:
#
# * :ref:`sphx_glr_how_to_data_g07_boreholes_with_pandas.py` turns vertical
#   boreholes and interval tables into model input.
# * For deviated holes and desurveying, see
#   :ref:`sphx_glr_how_to_data_i09_deviated_drillholes.py`.
# * :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py` reads numbers out of a
#   computed model.
# * :ref:`sphx_glr_tutorials_d_meshing_e05_volumes_and_tonnage.py` computes volumes and
#   tonnage from a model.
# * :ref:`sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py` perturbs model
#   input and repeats the computation.

# %%
# A note on scope
# ---------------
# The deposit, its drilling and its truth are synthetic. The pages record evidence for a
# disclosure oriented to the PERC Reporting Standard 2021; they are **not a compliance
# tool**: classification and every threshold remain the Competent Person's decision.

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


def built_with(package, distribution):
    """The installed metadata version, and the version and folder of the module."""
    try:
        installed = version(distribution)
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
packages = {"gempy": "gempy", "gempy_engine": "gempy_engine",
            "gempy_plugins": "gempy_plugins", "subsurface": "subsurface-terra",
            "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib",
            "pyvista": "pyvista"}
pd.DataFrame({name: built_with(name, dist) for name, dist in packages.items()}).T


# sphinx_gallery_thumbnail_number = 1
