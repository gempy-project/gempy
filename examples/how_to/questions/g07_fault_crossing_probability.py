"""
Will the Well Cross the Fault?
==============================

Fault-position uncertainty along a planned borehole

A vertical well is planned in the hanging wall of a normal fault to reach a target unit.
The fault was mapped from a handful of picks, and each pick carries a lateral error. The
question for the drilling programme is practical: will the well leave the hanging wall
and run into the fault before it reaches total depth (TD), and if so, how likely is
that? This page answers it with Monte Carlo sampling (see
:ref:`sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py` for the method on a
layer-cake model). The fault picks are perturbed, one model is computed per
perturbation, and the depth at which the well crosses the fault is recorded in each
model. The result is a histogram of crossing depths, a probability of crossing above TD
and above the target, and a risk curve against the well's distance from the fault.

The model is the one-fault model from the ``gempy_data`` repository, also used in
:ref:`sphx_glr_examples_geometries_e05_fault.py`. The error model, the well and the
target depth are assumptions made for this page; they are not part of the data.
"""

# %%
import copy
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

import gempy as gp
import gempy_viewer as gpv
from matplotlib.ticker import MaxNLocator

# %%
# The reference model
# -------------------
# The input files are downloaded from ``gempy_data`` and checked against their SHA-256
# hashes. The fault is the youngest group, so it is the first one in the mapping; the
# group below it holds the two stratigraphic units ``rock2`` (upper) and ``rock1``. The
# grid has three cells along y, which is enough for a section through the middle of
# the model.
#
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group.

# %%
data_url = ("https://raw.githubusercontent.com/cgre-aachen/gempy_data/"
            "master/data/input_data/jan_models/")

geo_model = gp.create_geomodel(
    project_name="fault",
    extent=[0, 1000, 0, 1000, 0, 1000],
    resolution=[50, 3, 50],
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=data_url + "model5_orientations.csv",
        path_to_surface_points=data_url + "model5_surface_points.csv",
        hash_surface_points=(
            "8fe9250462c3e65080818a84d29925378664f6be46301dcdb42ed4047aa3fe6f"),
        hash_orientations=(
            "58d1d28be0c52dfdcedf36c9adc3b231e67d6923554159d6484dba589b0bfc5e"),
    ),
)

# %%
# The fault goes into a group of its own and is declared a fault. The page computes
# about 100 models. The field evaluator used below runs on the backend of the
# configuration, so the same configuration (numpy, float64) is passed to every
# computation.

# %%
gp.map_stack_to_surfaces(geo_model,
                         {"Fault_Series": "fault", "Strat_Series": ("rock2", "rock1")})
gp.set_is_fault(geo_model, ["Fault_Series"])
engine_config = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy,
                                          dtype="float64")

t0 = time.perf_counter()
gp.compute_model(geo_model, engine_config=engine_config)
print(f"One model: {time.perf_counter() - t0:.2f} s")

# %%
gpv.plot_2d(geo_model, direction="y", show_data=True)

# %%
# The fault strikes along y and dips about 60 degrees to the east. It is normal: the
# east side (the hanging wall) has dropped by 400 m. The ``rock2`` surface lies at 800 m
# elevation in the footwall and at 400 m in the hanging wall; the ``rock1`` surface lies
# at 600 m and 200 m.

# %%
# The fault field and its sign
# ----------------------------
# To find where a well meets the fault we need the fault's scalar field along the well.
# :func:`gempy.prepare_field_evaluator` returns an evaluator for a computed model, and
# its ``fault_values`` method gives the value of each fault's field at arbitrary
# points. The field changes sign across the fault, but which sign belongs to which side
# is not documented, so we test it at two points whose side we know from the picture:
# one far east (hanging wall) and one far west (footwall).

# %%
evaluator = gp.prepare_field_evaluator(geo_model)
test_points = np.array([[900.0, 500.0, 900.0],   # east of the fault: hanging wall
                        [100.0, 500.0, 900.0]])  # west of the fault: footwall
fault_values = evaluator.fault_values(test_points)[0]
print(f"fault value, hanging-wall test point: {fault_values[0].round(3)}",
      f"fault value, footwall test point:     {fault_values[1].round(3)}", sep="\n")

# %%
# The hanging wall has a positive fault value. The same holds for the dense
# ``fault_block`` array of the solution, which holds 1 on the hanging-wall side and 0
# on the footwall side; the cell checks below confirm it.

# %%
fault_block = geo_model.solutions.raw_arrays.fault_block.reshape(
    geo_model.grid.regular_grid.resolution)
print("fault_block, east cell:", fault_block[45, 1, 45], "| west cell:",
      fault_block[2, 1, 45])

# %%
# The planned well
# ----------------
# Well W is vertical at x = 600 m, y = 500 m. It starts at the top of the model
# (z = 1000 m) and is planned to TD at z = 350 m. The target is ``rock1`` in the hanging
# wall, whose top is the ``rock2`` surface at z = 400 m. The helper below samples a
# vertical well every 2 m. The samples continue below TD to z = 0, so that a crossing
# below TD is still found and can be reported as 'not above TD'.

# %%
TD = 350.0
TARGET_TOP = 400.0
z_samples = np.arange(1000.0, -1.0, -2.0)


def well_points(x, y=500.0):
    return np.column_stack([np.full_like(z_samples, x), np.full_like(z_samples, y),
                            z_samples])


# %%
# Along a well, the crossing is where the fault field changes sign between two
# samples. Linear interpolation between them refines the depth.

# %%
def crossing_depths(fault_field):
    """Elevation at which each well leaves the hanging wall, nan if it never does.

    ``fault_field`` has one row per well and one column per sample in ``z_samples``.
    """
    out = np.full(len(fault_field), np.nan)
    for i, f in enumerate(fault_field):
        j = np.flatnonzero((f[:-1] > 0) != (f[1:] > 0))
        if len(j):
            j = j[0]
            frac = f[j] / (f[j] - f[j + 1])
            out[i] = z_samples[j] + frac * (z_samples[j + 1] - z_samples[j])
    return out


# %%
# First the reference model, without any perturbation:

# %%
ref_field = evaluator.fault_values(well_points(600.0))[0]
ref_crossing = crossing_depths(ref_field[None, :])[0]
print(f"Reference crossing of well W: z = {ref_crossing:.0f} m, "
      f"{TD - ref_crossing:.0f} m below TD")

# %%
# In the reference model well W runs through the hanging wall down to its target and
# TD, and would reach the fault only below TD. The pick uncertainty could move the
# fault enough to change this.

# %%
# The error model
# ---------------
# The fault is defined by six surface points. Their errors are an assumption, and the
# answer is only as good as this assumption. We take two components, both applied to
# the X coordinate only:
#
# * a common lateral shift for all six picks, drawn from N(0, 30 m), representing a
#   systematic positioning error such as seismic migration, depth conversion or a
#   mislocated trace;
# * an independent error per pick, drawn from N(0, 10 m).
#
# Y and Z of the picks, the orientations and the layer picks are not perturbed. As in
# the Monte Carlo how-to, each realisation is a deep copy of the reference model, new X
# values are written with :func:`gempy.modify_surface_points`, and the copy is
# recomputed. ``elements_names`` must be a list: a bare string would be iterated
# character by character.

# %%
points = geo_model.surface_points_copy
fault_id = points.name_id_map["fault"]
x_ref = points.data["X"][points.data["id"] == fault_id].copy()
print("Fault picks, X:", x_ref)

# %%
wells_x = np.arange(500.0, 741.0, 20.0)      # candidate wells; W is x = 600
all_wells = np.concatenate([well_points(x) for x in wells_x])
w_index = int(np.flatnonzero(wells_x == 600.0)[0])
resolution = tuple(geo_model.grid.regular_grid.resolution)


# %%
# One realisation draws the common shift and the independent errors, applies them to
# the X of the six picks and computes the copy.

# %%
def perturbed_model(rng, sigma_common, sigma_indep):
    """A computed copy of the reference model with perturbed fault picks."""
    shift = rng.normal(0, sigma_common) if sigma_common > 0 else 0.0
    noise = rng.normal(0, sigma_indep, size=x_ref.shape)
    model_i = copy.deepcopy(geo_model)
    # The page needs only the fault field and fault_block, not meshes.
    model_i.interpolation_options.mesh_extraction = False
    gp.modify_surface_points(model_i, elements_names=["fault"],
                             X=x_ref + shift + noise)
    gp.compute_model(model_i, engine_config=engine_config)
    return model_i


# %%
# For every realisation we keep the crossing depth of each candidate well and the
# vertical slice through the middle of ``fault_block``.

# %%
def run_monte_carlo(n, sigma_common, sigma_indep, seed, keep_section=True):
    """Return crossing depths (n, len(wells_x)) and hanging-wall slices (n, nx, nz)."""
    rng = np.random.default_rng(seed)
    crossings = np.empty((n, len(wells_x)))
    sections = []
    for k in range(n):
        model_i = perturbed_model(rng, sigma_common, sigma_indep)
        field = gp.prepare_field_evaluator(model_i).fault_values(all_wells)[0]
        crossings[k] = crossing_depths(field.reshape(len(wells_x), -1))
        if keep_section:
            fb = model_i.solutions.raw_arrays.fault_block.reshape(resolution)
            sections.append(fb[:, resolution[1] // 2, :].copy())
    return crossings, np.array(sections)


# %%
t0 = time.perf_counter()
crossings, sections = run_monte_carlo(100, sigma_common=30.0, sigma_indep=10.0, seed=1)
print(f"100 realisations: {time.perf_counter() - t0:.0f} s")

# %%
# The time printed above is the measured CPU time of the 100 realisations; each one
# takes a fraction of a second because mesh extraction is switched off. The random generator
# has a fixed seed, so the page is reproducible. A realisation in which the well never
# leaves the hanging wall would give ``nan``; the count below shows there is none for
# well W.

# %%
cross_w = crossings[:, w_index]
print("Realisations without a crossing for W:", int(np.isnan(cross_w).sum()))

# %%
# Where the fault is, as a probability
# ------------------------------------
# The mean of the 0/1 hanging-wall slices is, for each cell, the fraction of
# realisations in which the cell lies in the hanging wall. The next cell also takes the
# same slice of the reference model and the cell size.

# %%
p_hw = sections.mean(axis=0)
extent = geo_model.grid.extent
ref_section = fault_block[:, resolution[1] // 2, :]
dx = (extent[1] - extent[0]) / resolution[0]
dz = (extent[5] - extent[4]) / resolution[2]

# %%
# The figure draws the probability with the fault trace of the reference model, the
# planned well, TD and the target top.

# %%
fig, ax = plt.subplots()
im = ax.imshow(p_hw.T, origin="lower",
               extent=[extent[0], extent[1], extent[4], extent[5]],
               aspect="equal", vmin=0, vmax=1)
ax.contour(extent[0] + dx / 2 + dx * np.arange(resolution[0]),
           extent[4] + dz / 2 + dz * np.arange(resolution[2]),
           ref_section.T, levels=[0.5], colors="k", linewidths=1.2)
ax.plot([600, 600], [1000, TD], "w-", lw=2.5)
ax.plot([600, 600], [1000, TD], "r--", lw=1.5, label="Well W (to TD)")
outline = [pe.withStroke(linewidth=3, foreground="w")]
ax.axhline(TD, color="r", lw=1.2, path_effects=outline, label="TD")
ax.axhline(TARGET_TOP, color="m", lw=1.2, ls=":", path_effects=outline,
           label="Target top")
# sphinx_gallery_start_ignore
ax.set(xlabel="x (m)", ylabel="z (m)",
       title="Probability of being in the hanging wall (black: reference fault)")
ax.legend(loc="lower left")
# sphinx_gallery_end_ignore
fig.colorbar(im, label="P(hanging wall)")
plt.show()

# %%
# The band between the 0 and 1 colours is the zone where the fault may be. The row of
# cells at TD gives its width, and the distance of well W from the reference trace.

# %%
td_row = int(np.argmin(np.abs(extent[4] + dz / 2 + dz * np.arange(resolution[2]) - TD)))
x_cells = extent[0] + dx / 2 + dx * np.arange(resolution[0])
band = x_cells[(p_hw[:, td_row] > 0.05) & (p_hw[:, td_row] < 0.95)]
ref_trace = x_cells[np.flatnonzero(ref_section[:, td_row] > 0.5)[0]]
print(f"At TD, 0.05 < P(hanging wall) < 0.95 for "
      f"x = {band.min():.0f} to {band.max():.0f} m "
      f"({band.max() - band.min():.0f} m wide); "
      f"reference fault trace at x = {ref_trace:.0f} m")

# %%
# The band is the range where the hanging-wall probability is between 5 % and 95 %. It
# is measured on cells 20 m wide, so its edges are only known to about one cell. Well W
# lies inside the band near TD, so the question is a fair one.

# %%
# The crossing depth of well W
# ----------------------------
# From the 100 crossing depths we take the P10, P50 and P90 and the probability that the
# crossing is above TD, that is, at an elevation greater than TD, and above the top of
# the target. The standard error of each probability is that of a binomial proportion,
# sqrt(p(1 - p) / n); it measures the sampling noise of the estimate, not the error of
# the assumptions.

# %%
n = len(cross_w)


def prob(values, threshold):
    p = np.mean(values > threshold)
    return p, np.sqrt(p * (1 - p) / len(values))


p_td, se_td = prob(cross_w, TD)
p_tg, se_tg = prob(cross_w, TARGET_TOP)
summary = pd.DataFrame(
    {"value": [np.percentile(cross_w, q) for q in (10, 50, 90)] + [
        p_td, se_td, p_tg, se_tg]},
    index=["P10 crossing z (m)", "P50 crossing z (m)", "P90 crossing z (m)",
           "P(cross above TD)", "SE of P(above TD)",
           "P(cross above target top)", "SE of P(above target)"],
)
summary.round(3)

# %%
# P10 is the elevation that 10 % of the realisations fall below; 90 % of the crossings
# are higher. P90 is the reverse. This is the percentile convention of ``np.percentile``,
# not the exceedance convention of reserves estimation, where P90 is the low case.
# A crossing at an elevation higher than TD (350 m) means the well leaves the hanging
# wall before TD.

# %%
fig, ax = plt.subplots()
ax.hist(cross_w, bins=20)
ax.axvline(ref_crossing, color="k", label="Reference model")
ax.axvline(TD, color="r", label="TD")
ax.axvline(TARGET_TOP, color="m", ls=":", label="Target top")
ax.set_xlabel("Elevation where W crosses the fault (m)")
ax.set_ylabel("Realisations")
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_title(f"P(cross above TD) = {p_td:.2f} +/- {se_td:.2f}")
ax.legend()
plt.show()

# %%
# Risk against distance from the fault
# ------------------------------------
# The same 100 models also answer the planning question: how far east must the well be
# to keep the risk acceptably low? Each candidate well was evaluated in every
# realisation, so the risk curve costs no extra models. A 10 % threshold is an example,
# set by the project, not by GemPy.

# %%
risk = np.array([prob(crossings[:, i], TD) for i in range(len(wells_x))])
threshold = 0.10
ok = np.flatnonzero(risk[:, 0] <= threshold)
x_ok = wells_x[ok[0]] if len(ok) else None
distance = ""
if x_ok is not None:
    distance = (f"\nThat is {x_ok - ref_trace:.0f} m east of the reference fault "
                f"trace at TD")
print(f"First candidate well with risk <= 10 %: {x_ok}{distance}")

# %%
# The curve of this probability against well position, with its standard errors, shows
# how fast the risk falls off and how close the candidates are to the threshold.

# %%
fig, ax = plt.subplots()
ax.errorbar(wells_x, risk[:, 0], yerr=risk[:, 1], fmt="o-", capsize=3)
ax.axhline(threshold, color="r", ls="--", label="10 % threshold")
ax.axvline(600, color="k", ls=":", label="Well W")
ax.set_xlabel("Well x (m)")
ax.set_ylabel("P(cross above TD)")
ax.set_title("Risk curve (bars: 1 standard error)")
ax.legend()
plt.show()

# %%
# The curve falls from near 1 for wells at x = 500 to 540 m to near 0 for wells east of
# about x = 660 m. The first well that stays at or below the threshold is the one
# printed above. Its estimate lies within about one standard error of the 10 % threshold,
# so 100 realisations cannot decide between it and the next candidate. A margin, or more
# realisations, is needed before choosing between them.

# %%
# How many realisations
# ---------------------
# The probability from the first 50 realisations is compared with the one from all 100.

# %%
p50, se50 = prob(cross_w[:50], TD)
pd.DataFrame(
    {"P(cross above TD)": [p50, p_td], "standard error": [se50, se_td]},
    index=["first 50", "all 100"],
).round(3)

# %%
# The two estimates agree within about one standard error, and they share 50
# realisations, so this is a weak check; 100 realisations are enough for this page and a
# report would use more. The result also depends on how the errors are
# shared among the picks, not only on how large they are. Independent errors of 30 m on
# picks that are only 50 m apart horizontally and 100 m apart vertically can tilt and bend
# the fault below the picks, which can change the spread of the crossing depth.
# Choose the error model from how the picks were made, and report which one was used.

# %%
# Limits
# ------
# * The fault is treated as one infinite, nearly planar surface.
#   The docstring of ``gp.prepare_field_evaluator`` limits it to independent infinite
#   faults without micro corrections; a fault that cuts another fault is rejected.
# * Only the X coordinate of the six fault picks is uncertain. The layer picks and the
#   fault orientation measurement are fixed; the fault dip changes only through the pick
#   errors.
# * The probabilities are as good as the standard deviations assumed. Replace the 30 m
#   and 10 m with values from your own mapping accuracy.
# * The crossing is that of a straight vertical well; for a deviated path see
#   :ref:`sphx_glr_how_to_questions_e05_plan_a_deviated_well.py`.
#
# Related pages: :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py` describes the
# field evaluator and :doc:`/guides/glossary` defines the terms used here.
#
# For how a fault is built in the first place, see
# :ref:`sphx_glr_tutorials_first_steps_e05_adding_a_fault.py`.

# sphinx_gallery_thumbnail_number = 2
