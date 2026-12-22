"""
Testing an Interpretation Against a Gravity Profile
===================================================

How to forward-model two interpretations along a measured profile and decide which one the data accept

A gravity profile measured across a structure can test an interpretation: compute what
each interpretation would measure at the stations and compare. This page uses two
candidate tops of a basement ridge (interpretation A and interpretation B), a profile of
21 stations, and the steps that make the comparison fair: removing the unknown datum of
the measurement, checking that the kernel is fine enough, and telling a wrong geometry
from a wrong density. Terms such as *surface points* and *orientations* are defined in the
:doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 80 s on a CPU, faster on a GPU`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer pandas matplotlib

   **Beyond core GemPy:** ``pandas`` (reading the data files), ``gempy_viewer`` (2D
   sections), ``matplotlib`` (figures)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_c_advanced_b02_gravity.py` explains the forward gravity
   computation and its limits, and
   :ref:`sphx_glr_tutorials_c_advanced_a01_centered_grids.py` the centered grid that holds
   the kernel.
"""

# %%
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import gempy as gp
import gempy_viewer as gpv

# %%
# What the page does with files
# -----------------------------
# The page reads three files the way you would read your own: ``observed_gravity.csv``
# (one row per station) and ``basement_picks_A.csv`` and ``basement_picks_B.csv`` (the
# x, y, z of the basement top that each interpretation picked on its sections). A hidden
# cell writes them into a temporary folder created with ``tempfile.mkdtemp``; nothing is
# written into the documentation source tree.
#
# .. warning::
#
#    **All data on this page are synthetic.** The "observed" values were produced by the
#    same forward model that this page uses to test the interpretations (an *inverse
#    crime*), plus random noise of 0.2 mGal. This makes the test cleaner than any real
#    one. Real profiles carry terrain corrections, regional trends and 3D effects that are
#    not in this model. Interpretation B matching the data here shows that the workflow
#    can tell the two apart, not that B is correct.

# %%
# The two helpers
# ---------------
# ``build_model`` makes a model from a table of surface points of the basement top. The
# sediments lie above that surface, so their element is the only one with data; GemPy
# fills the rock below with the basement. One horizontal orientation (pole pointing up)
# at the highest pick fixes the polarity. The ``GlobalAnisotropy.NONE`` transform keeps
# the interpolation from stretching the vertical axis: it applies the same scale factor to
# x, y and z, so a ridge that is 25 km long and 800 m high is not stretched vertically.

# %%
EXTENT = [0, 30000, 0, 12000, -6000, 0]


def add_picks(geo_model, picks_df):
    """Add the picks as surface points, and one horizontal orientation at the top."""
    gp.add_surface_points(
        geo_model,
        x=picks_df["x"].to_numpy(), y=picks_df["y"].to_numpy(),
        z=picks_df["z"].to_numpy(),
        elements_names=["sediments"] * len(picks_df),
    )
    top = picks_df.loc[picks_df["z"].idxmax()]
    gp.add_orientations(
        geo_model,
        x=[top["x"]], y=[top["y"]], z=[top["z"]],
        elements_names=["sediments"], pole_vector=[[0, 0, 1]],
    )


# %%
# With the data step separate, ``build_model`` only sets up an empty model, fills it and
# chooses the transform.

# %%
def build_model(picks_df):
    geo_model = gp.create_geomodel(
        project_name="gravity_profile",
        extent=EXTENT,
        resolution=[60, 12, 30],
        structural_frame=gp.data.StructuralFrame.initialize_default_structure(),
    )
    geo_model.structural_frame.structural_elements[0].name = "sediments"
    add_picks(geo_model, picks_df)
    geo_model.update_transform(gp.data.GlobalAnisotropy.NONE)
    return geo_model


# %%
# ``forward`` computes the gravity at the stations. ``gp.set_centered_grid`` places a
# kernel of voxels around every station, ``gp.calculate_gravity_gradient`` turns the voxel
# geometry into the vertical-gravity kernel ``tz``, and ``GeophysicsInput`` pairs it with
# the densities. Densities are matched to elements **by position**, in the order of
# ``structural_frame.elements_names``, and GemPy does not check that the lengths agree.
# ``forward`` also returns the voxel ids and two numbers about the kernel, which later
# sections use.
#
# This page runs three full forward computations for 21 stations, with 52 000 voxels per
# station, plus one finer-kernel computation on 6 stations; this is the slow part. The
# code uses a GPU when PyTorch finds one and the CPU otherwise. With the PyTorch backend
# the results are torch tensors, so ``to_numpy`` converts them back, and the kernel
# ``tz`` is sent to the GPU before it meets the densities. On a CPU the page takes about
# 80 s, and it is faster on a GPU.

# %%
try:
    import torch  # optional: only used to find a GPU
    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.PYTORCH if use_gpu
    else gp.data.AvailableBackends.numpy,
    use_gpu=use_gpu, dtype="float64")
print("Engine:", "PyTorch on the GPU" if use_gpu else "NumPy on the CPU")
RADIUS = np.array([4000., 4000., 4000.])


def to_numpy(a):
    """Torch tensors (PYTORCH backend) and numpy arrays both end up as numpy."""
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)

# %%
# The first helper places the kernel and computes ``tz``. It also measures how far the
# voxels reach from the stations.

# %%
def centered_kernel(geo_model, stations_xyz, kernel_resolution):
    """Set the centered grid and return ``tz``, its sideways reach and the gap below."""
    gp.set_centered_grid(geo_model.grid, centers=stations_xyz,
                         resolution=np.array(kernel_resolution), radius=RADIUS)
    kernel = geo_model.grid.centered_grid
    tz = gp.calculate_gravity_gradient(kernel)
    # outer edge of the kernel in x, and top edge of the highest voxel below the
    # station; the z voxel sizes are negative (the kernel points down), so the top
    # edge is center - left edge
    reach = (kernel.kernel_grid_centers[:, 0] + kernel.right_voxel_edges[:, 0]).max()
    gap = -np.max(kernel.kernel_grid_centers[:, 2] - kernel.left_voxel_edges[:, 2])
    return tz, reach, gap


# %%
# The second one attaches the densities, computes the model and collects the results.

# %%
def forward(geo_model, stations_xyz, kernel_resolution=(40, 40, 30),
            densities=(0.0, 0.35)):
    tz, reach, gap = centered_kernel(geo_model, stations_xyz, kernel_resolution)
    tz_engine = tz
    if use_gpu:  # the densities live on the GPU, so the kernel must too
        tz_engine = torch.as_tensor(tz, dtype=torch.float64, device="cuda")
    geo_model.geophysics_input = gp.data.GeophysicsInput(
        tz=tz_engine, densities=np.array(densities))
    geo_model.interpolation_options.mesh_extraction = False
    sol = gp.compute_model(geo_model, engine_config=engine_config)
    ids = to_numpy(sol.octrees_output[0].outputs[-1].ids_geophysics_grid).astype(int)
    return {"gravity": to_numpy(sol.gravity), "tz": tz, "reach": reach, "gap": gap,
            "ids": ids.reshape(len(stations_xyz), -1)}


# %%

# sphinx_gallery_start_ignore
# Hidden cell: builds the synthetic "truth", forward-models it, adds noise and writes the files.
def ridge(x, crest, amplitude):
    return -1500. + amplitude * np.exp(-((x - crest) / 2500.) ** 2)


def make_picks(crest, amplitude, rng=None, noise=0.0):
    xs = np.arange(1000., 29001., 2000.)
    ys = np.array([1000., 6000., 11000.])
    xx, yy = np.meshgrid(xs, ys)
    xx, yy = xx.ravel(), yy.ravel()
    zz = ridge(xx, crest, amplitude)
    if rng is not None:
        zz = zz + rng.normal(0, noise, zz.shape)
    return pd.DataFrame({"x": xx, "y": yy, "z": zz, "horizon": "basement top"})


rng = np.random.default_rng(7)
data_dir = Path(tempfile.mkdtemp(prefix="gempy_gravity_"))
station_x = np.arange(6000., 24001., 900.)
stations_true = np.column_stack([station_x, np.full_like(station_x, 6000.),
                                 np.zeros_like(station_x)])

truth_picks = make_picks(14000., 800.)
clean = -forward(build_model(truth_picks), stations_true)["gravity"]
noisy = clean + rng.normal(0, 0.2, clean.shape)
observed = noisy - noisy.mean() - 12.0  # arbitrary datum of the survey
pd.DataFrame({
    "station": [f"S{i:02d}" for i in range(len(station_x))],
    "x": station_x, "y": 6000., "z": 0., "bouguer_mGal": observed,
}).to_csv(data_dir / "observed_gravity.csv", index=False)
make_picks(15500., 500., rng, 10.).to_csv(data_dir / "basement_picks_A.csv",
                                          index=False)
make_picks(14100., 780., rng, 10.).to_csv(data_dir / "basement_picks_B.csv",
                                          index=False)
# sphinx_gallery_end_ignore

# %%
# The data
# --------
# The three files are read with pandas. The station table has the position of each
# station and the Bouguer anomaly in mGal. The picks have one row per pick.

# %%
obs = pd.read_csv(data_dir / "observed_gravity.csv")
picks_A = pd.read_csv(data_dir / "basement_picks_A.csv")
picks_B = pd.read_csv(data_dir / "basement_picks_B.csv")
obs.head()

# %%
picks_A.head()

# %%
stations = obs[["x", "y", "z"]].to_numpy()
sigma = 0.2  # mGal, the stated measurement error
print(f"{len(obs)} stations, x = {stations[:, 0].min():.0f} "
      f"to {stations[:, 0].max():.0f} m, "
      f"observed range {obs['bouguer_mGal'].min():.1f} "
      f"to {obs['bouguer_mGal'].max():.1f} mGal")

# %%
# Forward-model both interpretations
# ----------------------------------
# Interpretation A is built first. The next figure is a y-section through its middle with
# the picks (at y = 6000 m) and the stations on top. The sediments are given a density
# *contrast* of 0 and the basement a contrast of +0.35 g/cm\ :sup:`3` (2.40 and 2.75
# g/cm\ :sup:`3` as absolute densities). The table lists the densities in the order of the
# elements.

# %%
model_A = build_model(picks_A)
out_A = forward(model_A, stations)
model_A.structural_frame.elements_names

# %%
densities = np.array([0.0, 0.35])
pd.DataFrame({"element": model_A.structural_frame.elements_names,
              "density contrast (g/cm3)": densities})

# %%
gpv.plot_2d(model_A, direction="y", cell_number="mid", show_data=False, show=False)
sec = picks_A[picks_A["y"] == 6000.]
plt.scatter(sec["x"], sec["z"], c="k", s=25, zorder=5, label="picks of A (y = 6000 m)")
plt.scatter(stations[:, 0], stations[:, 2], marker="v", c="tab:red", s=18, zorder=5,
            label="stations")
plt.ylim(top=400)
plt.legend(loc="lower left", framealpha=1)
plt.show()

# %%
# Sign, units and the datum
# -------------------------
# Three conventions decide whether the comparison is meaningful.
#
# * ``sol.gravity`` is in mGal and **negative** for a mass below the station, because GemPy's
#   z axis points up. The attraction a gravimeter would show is ``-sol.gravity``.
# * Only density *differences* matter. Absolute densities (2.40 and 2.75) and contrasts
#   (0 and 0.35) differ by a constant at all stations; a check further down shows it.
# * A gravity survey has an **arbitrary datum**: the observed values are relative to a base
#   station, so a constant is unknown. The computed level is arbitrary as well, because it
#   depends on the reference density and on the truncated kernel. Before comparing, remove
#   the difference: ``offset = mean(observed - computed)``.

# %%
# Kernel check before comparing
# -----------------------------
# The computed values are only useful if the forward-model error is smaller than the data
# error. The test is to compute the same model with a finer kernel and compare after
# removing the mean of each. The page's kernel has 40 x 40 x 30 voxels per station; the
# finer one has 60 x 60 x 40, which is expensive, so it is run on every fourth station
# (6 stations). Each station has its own kernel, so a subset gives the same values as the
# full profile at those stations. (The coarse 10 x 10 x 15 kernel of
# :ref:`sphx_glr_tutorials_c_advanced_b02_gravity.py` changes the values by about 1 mGal in
# this geometry, which is five times the noise.)

# %%
subset = slice(None, None, 4)
out_fine = forward(model_A, stations[subset], kernel_resolution=(60, 60, 40))
g_coarse = -out_A["gravity"][subset]
g_fine = -out_fine["gravity"]
kernel_error = np.abs((g_coarse - g_coarse.mean()) - (g_fine - g_fine.mean())).max()
print(f"largest kernel difference: {kernel_error:.2f} mGal (data error {sigma} mGal)")
assert kernel_error < sigma

# %%
# The difference is below the data error on these stations, so the (40, 40, 30) kernel is
# acceptable here.
# If it were not, raise the kernel resolution until the difference drops below the
# error. This number depends on the geometry and the station spacing, so repeat the check
# for your model.

# %%
# Edge and gap checks
# -------------------
# Two checks on where the kernel reaches. The kernel extends a little beyond ``radius``
# sideways, and GemPy does not clip it at the model edge: voxels outside the extent take
# the unit from an extrapolation. The reach depends on the kernel resolution, so it is
# computed from the kernel rather than assumed. Every station should sit at least that far
# inside the extent in x and y.

# %%
extent = np.array(EXTENT).reshape(3, 2)
margin = out_A["reach"]
inside_x = (stations[:, 0] - extent[0, 0]).min(), (extent[0, 1] - stations[:, 0]).min()
inside_y = (stations[:, 1] - extent[1, 0]).min(), (extent[1, 1] - stations[:, 1]).min()
print(f"kernel reach {margin:.0f} m ({margin / RADIUS[0]:.2f} x radius); "
      f"smallest distance to the edge: "
      f"x {min(inside_x):.0f} m, y {min(inside_y):.0f} m")
assert min(inside_x + inside_y) >= margin

# %%
# The second check is the gap below each station. The kernel does not start at the
# station but a little below it. The top of the highest voxel is computed from the kernel
# itself (``forward`` computes it, with the z voxel sizes negative because the kernel
# points down):

# %%
gap = out_A["gap"]
print(f"the kernel starts {gap:.0f} m below each station "
      f"({gap / RADIUS[2]:.3f} x radius)")

# %%
# Rock in this layer is not counted. Here it does no harm, because the sediments have
# zero contrast: the missing layer would not have contributed anyway. With a contrast in the
# top layer it would matter; see "Limits of the method" in
# :ref:`sphx_glr_tutorials_c_advanced_b02_gravity.py`.

# %%
# Compare observed and computed
# -----------------------------
# Interpretation B is forward-modelled the same way. For each interpretation the
# datum is removed, then three numbers are printed: the RMS of the residual, the RMS
# divided by the measurement error, and the largest absolute residual. A residual consistent
# with the noise has an RMS/sigma near 1.

# %%
model_B = build_model(picks_B)
out_B = forward(model_B, stations)

# %%
# The offset and the statistics are computed the same way for both, so ``computed``
# holds the profiles already shifted to the datum of the survey.

# %%
observed_g = obs["bouguer_mGal"].to_numpy()
computed = {"A": -out_A["gravity"], "B": -out_B["gravity"]}
residuals, rows = {}, []
for name, calc in computed.items():
    offset = (observed_g - calc).mean()
    computed[name] = calc + offset
    residuals[name] = observed_g - computed[name]
    r = residuals[name]
    rms = np.sqrt(np.mean(r ** 2))
    rows.append({"interpretation": name, "datum offset (mGal)": offset,
                 "RMS (mGal)": rms, "RMS / sigma": rms / sigma,
                 "max abs residual (mGal)": np.abs(r).max()})
results = pd.DataFrame(rows).set_index("interpretation")
assert results.loc["B", "RMS / sigma"] < 1.5 < results.loc["A", "RMS / sigma"]
results.round(2)

# %%
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, height_ratios=[2, 1])
ax1.errorbar(stations[:, 0], observed_g, yerr=sigma, fmt="o", ms=3, color="k",
             label=f"observed (+/- {sigma} mGal)")
ax1.plot(stations[:, 0], computed["A"], label="computed A")
ax1.plot(stations[:, 0], computed["B"], label="computed B")
ax1.set_ylabel("Bouguer anomaly (mGal)")
ax1.legend()

ax2.axhspan(-2 * sigma, 2 * sigma, color="0.85", label="+/- 2 sigma")
ax2.plot(stations[:, 0], residuals["A"], label="observed - A")
ax2.plot(stations[:, 0], residuals["B"], label="observed - B")
ax2.set_xlabel("x (m)")
ax2.set_ylabel("residual (mGal)")
ax2.legend()
plt.show()

# %%
# Interpretation A leaves a residual of about 3.3 mGal at its largest, roughly 17 sigma,
# with a clear shape. B stays inside the band for most stations. A decision rule can be as
# plain as "accept an interpretation whose RMS/sigma is below about 1.5 and whose residual
# has no shape". Because the data
# here came from the same forward model, B being accepted is the expected outcome; with
# real data, residuals have extra sources that the model cannot reproduce.

# %%
# What the residual shape says
# ----------------------------
# The two basement tops against the station line:

# %%
plt.figure()
for name, picks, style in (("A", picks_A, "-o"), ("B", picks_B, "-s")):
    line = picks[picks["y"] == 6000.].sort_values("x")
    plt.plot(line["x"], line["z"], style, ms=4, label=f"basement top, {name}")
plt.plot(stations[:, 0], stations[:, 2], "v", c="tab:red", ms=3, label="stations")
plt.xlabel("x (m)")
plt.ylabel("z (m)")
plt.legend()
plt.show()

# %%
# The picks are 2000 m apart, so the lines are coarse, but A's crest is lower than B's
# and its ridge leans east. After the datum is removed every residual has zero mean, so
# the shape is what carries the information. An error in density or amplitude alone
# gives a symmetric residual: one lobe centred on the crest, with flanks of the opposite
# sign. A depth error does the same and also changes the width of the anomaly, so the
# residual is not a scaled copy of the signal. A lateral offset gives a residual that
# changes sign across the structure. A's residual mixes these, because its crest is both
# shifted and too low: in the second figure it is -0.6 to -0.7 mGal west of x = 9 500 m,
# rises to about 3.3 mGal (at x = 13 200 m) between 9 600 and 15 000 m, and is -1.0 to
# -1.8 mGal east of x = 16 500 m.
#
# Geometry error or density error?
# --------------------------------
# One way to separate them is to let the density float. The attraction is linear in the
# densities, so the response of each unit alone can be written as a matrix ``S``, with one
# column per unit and one row per station: the sum of the kernel ``tz`` over the voxels
# of that unit. The ids of the voxels are in the solution:

# %%
tz = out_A["tz"].reshape(1, -1)
ids = out_A["ids"]
S = np.stack([(tz * (ids == unit)).sum(axis=1) for unit in (1, 2)], axis=1)
assert np.allclose(S @ densities, out_A["gravity"])
print("S @ densities reproduces sol.gravity: True")

# %%
# Because ``S`` reproduces the gravity, it also gives the absolute-versus-contrast check
# from the section on conventions without another forward computation: absolute densities
# (2.40 and 2.75) and contrasts (0 and 0.35) differ by a constant at all stations.
diff = (-(S @ [2.40, 2.75])) - (-(S @ [0.0, 0.35]))
print(f"absolute minus contrast: mean {diff.mean():.1f} mGal, "
      f"spread (max - min) {diff.max() - diff.min():.2e} mGal")

# %%
# Now fit, by least squares, a datum offset and a free density contrast of the basement for
# interpretation A: ``observed = offset + contrast * (-S[:, 1])``.

# %%
design = np.column_stack([np.ones(len(stations)), -S[:, 1]])
(best_offset, best_contrast), *_ = np.linalg.lstsq(design, observed_g, rcond=None)
fit_residual = observed_g - design @ np.array([best_offset, best_contrast])
print(f"best basement contrast for A: {best_contrast:.2f} g/cm3 (started at 0.35)",
      f"RMS after the density fit: {np.sqrt(np.mean(fit_residual ** 2)):.2f} mGal "
      f"(noise {sigma} mGal)", sep="\n")

# %%
# The best contrast moves, but the residual stays several times the noise. A density change
# alone cannot rescue A: its **geometry** is wrong. If a plausible density had removed the
# residual, the data would not discriminate between a geometry and a density change, and
# you would need an independent density measurement.

# %%
# Limits
# ------
# * The model has no topography: stations are on a flat top at z = 0.
# * Only the vertical component of gravity is computed.
# * Each unit has one constant density. Gradients inside a unit, and unknown regional trends,
#   are not represented.
# * The geology is invariant in y here (2.5D by construction). Real structures are 3D and
#   their ends contribute.
# * The observations are synthetic and share the forward model with the test.
# * PyTorch autograd gives gradients with respect to the densities only, because the voxel
#   ids pass through a rounding step; a sensitivity to the geometry needs finite differences
#   (recompute with a moved pick). The matrix ``S`` above is built on this page, not
#   provided by GemPy. See
#   :ref:`sphx_glr_tutorials_c_advanced_e05_gradients_and_pytorch.py` for what gradients are
#   available. For a model whose geometry varies at random, see
#   :ref:`sphx_glr_how_to_questions_f06_monte_carlo_uncertainty.py`.

# sphinx_gallery_thumbnail_number = 2
