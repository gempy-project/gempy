"""
Uncertainty by Monte Carlo
==========================

Perturb the input points, compute many models and map probability and entropy

Input data are never exact. A contact picked from a borehole log or a seismic line
carries a measurement error, and the model built from it inherits that error. One
way to see its effect on the result is Monte Carlo sampling: perturb the input points
by random amounts, compute a model for each perturbation, and count how often each unit
shows up at each location. This page does that with core GemPy only, for a small
layer-cake model, and ends with a probability map per unit and an information entropy
map.
"""

# %%
import copy
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import gempy as gp
import gempy_viewer as gpv

# %%
# The reference model
# -------------------
# The model is a section through three gently dipping surfaces. Each *surface* is a
# boundary; the *unit* (layer) is the rock between two surfaces, and the units are
# stacked in one structural group (older pages and API names call a group a "series" or a
# "stack"). In GemPy a surface marks the bottom of its unit, so the element called
# ``clay`` is the top unit, above the surface defined by its points. The units are
# named ``clay``, ``sandstone`` and ``limestone``, with the basement below. The data are defined inline: a few
# surface points per surface and one orientation for the group. The grid is a small
# dense grid (``resolution``) so that each model computes quickly.

# %%
geo_model = gp.create_geomodel(
    project_name="monte_carlo",
    extent=[0, 800, -200, 200, -600, 0],
    resolution=(40, 4, 40),
    structural_frame=gp.data.StructuralFrame.initialize_default_structure(),
)

# Give the units descriptive names (the default element is called "surface1")
geo_model.structural_frame.structural_elements[0].name = "clay"

_ = gp.add_surface_points(
    geo_model=geo_model,
    x=[100, 400, 700], y=[0, 0, 0], z=[-130, -150, -180],
    elements_names="clay",
)

# %%
# One horizontal orientation (a pole pointing up) serves the whole group.

# %%
_ = gp.add_orientations(
    geo_model=geo_model,
    x=[400], y=[0], z=[-300],
    elements_names=["clay"],
    pole_vector=[[0, 0, 1]],
)

# %%
# The two deeper surfaces are added as new elements, each with three points.

# %%
for name, z in [("sandstone", [-300, -330, -370]), ("limestone", [-460, -480, -500])]:
    element = gp.data.StructuralElement(
        name=name,
        color=next(geo_model.structural_frame.color_generator),
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=np.array([100, 400, 700]),
            y=np.array([0, 0, 0]),
            z=np.array(z),
            names=name,
        ),
        orientations=gp.data.OrientationsTable.initialize_empty(),
    )
    geo_model.structural_frame.structural_groups[0].append_element(element)

# The model was created without points, so its input transform (the centring and
# scaling GemPy applies before interpolating) is still the default. Recompute it from
# the points just added; NONE keeps the same scale on all axes.
geo_model.update_transform(gp.data.GlobalAnisotropy.NONE)

# %%
gp.compute_model(geo_model)
gpv.plot_2d(geo_model, direction="y", show_data=True)

# %%
# Perturbing the surface points
# -----------------------------
# Suppose the depth of every contact is known to within a standard deviation of 20 m,
# and the errors of different points are independent. Each realisation then starts from
# a copy of the reference model, so the reference stays untouched. The new depths are
# set with :func:`gempy.modify_surface_points`, the public function to change fields of
# existing points. Only ``Z`` is perturbed here; ``X`` and ``Y`` stay as they are.
#
# Two things are worth knowing about the call. Without ``elements_names`` or ``slice`` it
# acts on all surface points of the model, and an array argument must have one value per
# targeted point. The order is the order of the model's surface-points table, so the
# perturbation is built from the table's own ``Z`` values.

# %%
z_reference = geo_model.surface_points_copy.xyz[:, 2]
z_reference

# %%
# Now the loop. The random generator has a fixed seed so that the page is reproducible.
# The ``lith_block`` of each computed model is a flat array with one unit id per grid
# cell; we keep all of them. Every realisation keeps the reference model's input
# transform, because ``deepcopy`` copies it and ``modify_surface_points`` does not
# recompute it, so all realisations share one scaling.

# %%
n_realisations = 40
sigma_z = 20.0
rng = np.random.default_rng(seed=42)

lith_blocks = []
t0 = time.perf_counter()
for _ in range(n_realisations):
    model_i = copy.deepcopy(geo_model)
    gp.modify_surface_points(
        model_i,
        Z=z_reference + rng.normal(0.0, sigma_z, size=z_reference.shape),
    )
    gp.compute_model(model_i)
    lith_blocks.append(model_i.solutions.raw_arrays.lith_block.copy())
print(f"{n_realisations} models in {time.perf_counter() - t0:.1f} s")

# %%
# Stacked into one array, the results have one row per realisation and one column per
# cell.

# %%
lith_blocks = np.array(lith_blocks)
lith_blocks.shape

# %%
# A few realisations
# ------------------
# Each realisation is a valid model that honours its own perturbed data. Showing the
# middle section of the first four makes the spread visible: the boundaries move up and
# down, and by different amounts at different places along the section.

# %%
resolution = geo_model.grid.regular_grid.resolution
extent = geo_model.grid.regular_grid.extent  # xmin, xmax, ymin, ymax, zmin, zmax
mid_y = resolution[1] // 2


def section(block):
    """Take the middle y slice of a flat block, as an (z, x) image."""
    return block.reshape(resolution)[:, mid_y, :].T


elements = geo_model.structural_frame.structural_elements
cmap = ListedColormap([e.color for e in elements])

# %%
# The panels share one colour per unit, taken from the model.

# %%
fig, axes = plt.subplots(2, 2, sharex=True, sharey=True)
for i, (ax, block) in enumerate(zip(axes.ravel(), lith_blocks[:4]), start=1):
    ax.imshow(section(block), origin="lower",
              extent=[extent[0], extent[1], extent[4], extent[5]],
              cmap=cmap, vmin=0.5, vmax=len(elements) + 0.5, aspect="equal",
              interpolation="nearest")
    ax.set_title(f"realisation {i}")
fig.legend(handles=[Patch(color=e.color, label=e.name) for e in elements],
           loc="center left", bbox_to_anchor=(1.0, 0.5))
for ax in axes[1]:
    ax.set_xlabel("X (m)")
for ax in axes[:, 0]:
    ax.set_ylabel("Z (m)")
plt.show()

# %%
# Probability per unit
# --------------------
# The probability of a unit at a cell is the fraction of realisations in which that
# cell belongs to the unit. Units are identified by integer ids in ``lith_block``. The
# ids are 1-based and follow the order of ``structural_elements`` (true for models
# without null-space groups), so id 1 is the top unit and the basement has the last id.

# %%
unit_ids = np.unique(lith_blocks)
unit_names = [e.name for e in geo_model.structural_frame.structural_elements]
probability = np.array([(lith_blocks == uid).mean(axis=0) for uid in unit_ids])
unit_ids, unit_names

# %%
# The panel titles below use the unit names.

# %%
fig, axes = plt.subplots(2, 2, sharex=True, sharey=True)
img = None
for ax, p, uid in zip(axes.ravel(), probability, unit_ids):
    img = ax.imshow(section(p), origin="lower",
                    extent=[extent[0], extent[1], extent[4], extent[5]],
                    vmin=0, vmax=1, cmap="magma", aspect="equal",
                    interpolation="nearest")
    ax.set_title(unit_names[uid - 1])
for ax in axes[1]:
    ax.set_xlabel("X (m)")
for ax in axes[:, 0]:
    ax.set_ylabel("Z (m)")
fig.colorbar(img, ax=axes, label="probability")
plt.show()

# %%
# Cells with a probability of 0 or 1 are cells where no realisation, or every
# realisation, put the unit. The transition zones around each surface are where the
# data leave the model undecided. Their width is set by the assumed 20 m error, and
# they widen beyond ``x`` = 100 and ``x`` = 700, where the surfaces are extrapolated
# from the outermost data columns.

# %%
# Information entropy
# -------------------
# One map for all units is more convenient to read. The information entropy of a cell
# is
#
# .. math::
#
#    H = -\sum_i p_i \log_2 p_i,
#
# summed over the units, where :math:`p_i` is the probability of unit :math:`i`
# (terms with :math:`p_i = 0` count as zero). It is 0 where one unit has probability 1
# and grows as the probability is shared among more units. With two equally likely
# units it is 1 bit. With four units the maximum would be log2(4) = 2 bits; the colour
# bar below stays near 1 bit because at most two units compete at any cell here.

# %%
p = np.clip(probability, 1e-12, 1.0)
entropy = -(probability * np.log2(p)).sum(axis=0)

fig, ax = plt.subplots()
im = ax.imshow(section(entropy), origin="lower",
               extent=[extent[0], extent[1], extent[4], extent[5]],
               cmap="magma", aspect="equal", interpolation="nearest")
ax.set_xlabel("X (m)")
ax.set_ylabel("Z (m)")
fig.colorbar(im, label="information entropy (bit)")
plt.show()

# %%
# How many realisations are enough?
# ---------------------------------
# With 40 realisations a probability is a multiple of 1/40, so the maps are coarse and
# change when the seed changes. The mean of the entropy over the section tells how
# stable the picture is: recompute it with the first half and the full set and compare.
# For a real study, increase ``n_realisations`` until such summaries stop changing.

# %%
def mean_entropy(blocks):
    ids = np.unique(blocks)
    pr = np.clip(np.array([(blocks == uid).mean(axis=0) for uid in ids]), 1e-12, 1.0)
    return float((-(pr * np.log2(pr)).sum(axis=0)).mean())


mean_entropy(lith_blocks[: n_realisations // 2]), mean_entropy(lith_blocks)

# %%
# Limits and next steps
# ---------------------
# This page samples the input from an assumed distribution and does not use any other
# information to reject realisations: a perturbed model is kept even if it contradicts
# other data such as a borehole log or a gravity survey. Conditioning on such data is
# Bayesian inference, which the `gempy_probability
# <https://github.com/gempy-project/gempy_probability>`_ package provides. You put Pyro
# priors on any model input through a function that writes the sampled values into the
# interpolation input, add a likelihood for the observations, and sample the posterior
# with NUTS, a gradient-based sampler (this needs the PyTorch backend).
#
# Two pages use these ideas on wells:
# :ref:`sphx_glr_how_to_questions_g07_fault_crossing_probability.py` and
# :ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`.

# sphinx_gallery_thumbnail_number = 4
