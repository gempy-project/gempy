"""
Horizons from Other Software
============================

Reading, cleaning and thinning dense surfaces before they go into GemPy

Seismic interpretation and surface-modelling packages (Petrel, Leapfrog, GOCAD/SKUA
and similar) export horizons as tens of thousands of points or as triangulated meshes.
GemPy needs far fewer points than that. This page reads one horizon from a GOCAD
TSurf file and one from a plain XYZ text file, checks the depth sign, removes picking
busts, shows what a dense input costs, thins the points, derives orientations from
the surfaces and models them. It then checks the thinned model against the known
(synthetic) surface. Terms such as *surface points* and *orientations* are defined in the
:doc:`/guides/glossary`.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable` :bdg-secondary-line:`runs in about 50 s`

   **Beyond core GemPy:** ``subsurface`` (GOCAD reader), ``scipy`` (nearest-neighbour
   search), ``pandas``, ``matplotlib``, ``pyvista`` and ``gempy_viewer``.
"""

# %%

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import gempy as gp
import gempy_viewer as gpv

# %%
# The input files
# ---------------
# The two files are **synthetic**, written by the next (hidden) cell into a temporary
# folder so that nothing is written into the documentation source. The area is made up
# (UTM metres). Both horizons are a gentle dome with noise of 3 m, a hole where nothing
# was picked, and 20 picking busts of 60 to 100 m.
#
# * ``top_reservoir.ts`` is a GOCAD TSurf: a triangulated surface with about 17,800
#   vertices, with ``z`` written as positive depth.
# * ``base_reservoir.xyz`` is a plain text file with about 49,000 ``x y z`` rows, with
#   negative elevation as ``z``.
#
# Both layouts vary between packages and between versions of the same package, so
# read the header of your own files before trusting a reader.

# %%

# sphinx_gallery_start_ignore
OUT = Path(tempfile.mkdtemp(prefix="gempy_horizons_")).resolve()
EXTENT = [455000, 462500, 6780000, 6786000, -2600, -1700]
rng = np.random.default_rng(1)


def top_truth(x, y):
    return -2000 + 250 * np.exp(-((x - 458750) ** 2 / (2 * 2000 ** 2)
                                  + (y - 6783000) ** 2 / (2 * 1500 ** 2)))


def base_truth(x, y):
    return top_truth(x, y) - 120 - 30 * (x - 455000) / 7500


def make_horizon(f, step):
    xs = np.arange(EXTENT[0], EXTENT[1] + 1, step)
    ys = np.arange(EXTENT[2], EXTENT[3] + 1, step)
    xx, yy = np.meshgrid(xs, ys)
    z = f(xx, yy) + rng.normal(0, 3, xx.shape)
    return xs, ys, xx, yy, z


def holes_and_busts(x, y, z):
    keep = ((x - 460500) ** 2 + (y - 6784500) ** 2) > 600 ** 2
    z = z.copy()
    idx = rng.choice(np.flatnonzero(keep), 20, replace=False)
    z[idx] += rng.choice([-1, 1], 20) * rng.uniform(60, 100, 20)
    return keep, z


# Top: TSurf on a 50 m grid, positive depth
xs, ys, xx, yy, zz = make_horizon(top_truth, 50)
ny, nx = xx.shape
vid = np.arange(nx * ny).reshape(ny, nx)
keep, z_noisy = holes_and_busts(xx.ravel(), yy.ravel(), zz.ravel())
lines = ["GOCAD TSurf 1", "HEADER {", "name:top_reservoir", "}",
         "GOCAD_ORIGINAL_COORDINATE_SYSTEM", 'NAME "Default"',
         'AXIS_NAME "X" "Y" "Z"', 'AXIS_UNIT "m" "m" "m"', "ZPOSITIVE Depth",
         "END_ORIGINAL_COORDINATE_SYSTEM", "TFACE"]
new_id = -np.ones(nx * ny, dtype=int)
new_id[keep] = np.arange(keep.sum())
for k in np.flatnonzero(keep):
    lines.append(
        f"VRTX {new_id[k]} {xx.ravel()[k]:.2f} {yy.ravel()[k]:.2f} {-z_noisy[k]:.2f}")
for i in range(ny - 1):
    for j in range(nx - 1):
        a, b, c, d = vid[i, j], vid[i, j + 1], vid[i + 1, j], vid[i + 1, j + 1]
        for tri in ((a, b, c), (b, d, c)):
            if all(new_id[t] >= 0 for t in tri):
                lines.append("TRGL " + " ".join(str(new_id[t]) for t in tri))
lines.append("END")
(OUT / "top_reservoir.ts").write_text("\n".join(lines) + "\n")

# Base: XYZ text on a 30 m grid, negative elevation
xs, ys, xx, yy, zz = make_horizon(base_truth, 30)
keep, z_noisy = holes_and_busts(xx.ravel(), yy.ravel(), zz.ravel())
rows = [f"{x:.2f} {y:.2f} {z:.2f}" for x, y, z in
        zip(xx.ravel()[keep], yy.ravel()[keep], z_noisy[keep])]
(OUT / "base_reservoir.xyz").write_text(
    "# Base reservoir, interpreted picks (synthetic)\n# x y z\n" + "\n".join(rows)
    + "\n")
# sphinx_gallery_end_ignore

print(f"Files are in a temporary folder: {OUT.name}",
      *[f"  {p.name}: {p.stat().st_size / 1e6:.1f} MB" for p in sorted(OUT.iterdir())],
      sep="\n")

# %%
# Read the TSurf
# --------------
# A TSurf header says which way ``z`` points. Look at the first lines before reading
# the mesh. ``ZPOSITIVE Depth`` means that ``z`` is depth, positive downwards.
# GemPy uses elevation, positive upwards.

# %%
ts_path = OUT / "top_reservoir.ts"
with open(ts_path) as f:
    head = [next(f).strip() for _ in range(14)]
# Older exports often have no ZPOSITIVE line; the default is then elevation.
zpositive = next((line for line in head if line.startswith("ZPOSITIVE")),
                 "ZPOSITIVE Elevation").split()[1]
print("\n".join(head), f"\nz is positive: {zpositive}", sep="\n")

# %%
# ``subsurface`` reads the vertices and triangles. It parses the header but does **not**
# apply ``ZPOSITIVE``, so a depth-positive file comes back with depths as ``z``. The
# next cell flips the sign itself. Horizons in two-way time must be converted to depth
# first; that is not done here.

# %%

from subsurface.api import MX_stream_to_unstruc

with open(ts_path) as f:
    unstruct = MX_stream_to_unstruc(f)[0]
vertices = np.asarray(unstruct.vertex, dtype=float).copy()
triangles = np.asarray(unstruct.cells)
if zpositive.lower() == "depth":
    vertices[:, 2] *= -1
top_dense = pd.DataFrame(vertices, columns=["X", "Y", "Z"])
print(f"{len(vertices)} vertices, {len(triangles)} triangles",
      top_dense["Z"].describe()[["min", "max"]].round(1).to_dict(), sep="\n")

# %%
# Read the XYZ file
# -----------------
# A text export has no header that says anything about the sign of ``z``. Here the
# values are already negative elevations. Check the range against what you know about
# the structure.

# %%
base_dense = pd.read_csv(OUT / "base_reservoir.xyz", sep=r"\s+", comment="#",
                         names=["X", "Y", "Z"])
print(f"{len(base_dense)} points",
      base_dense["Z"].describe()[["min", "max"]].round(1).to_dict(), sep="\n")

# %%
# A quality-control map
# ---------------------
# Plot both horizons coloured by ``z``. The empty circle (about 600 m radius) in the north-east is where the
# interpreter picked nothing. GemPy fills such a hole from the surrounding points and
# the orientations, so it is not a problem as long as you know that the surface there
# is an extrapolation.

# %%
fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
for ax, (name, df) in zip(axes, [("Top", top_dense), ("Base", base_dense)]):
    sc = ax.scatter(df["X"], df["Y"], c=df["Z"], s=1.5)
    ax.set_title(f"{name}: {len(df)} points")
    ax.set_xlabel("X (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, label="z (m)", location="bottom")
axes[0].set_ylabel("Y (m)")
plt.show()

# %%
# Remove picking busts
# --------------------
# A bust is a single point that is far off the surface around it. The test: compare each
# point with the median ``z`` of its neighbours within 100 m, and flag the points that
# differ by more than 20 m. The thresholds depend on the data. Noise of a few metres
# is left alone, and the busts of 60 to 100 m are far above the threshold.

# %%


def remove_busts(df, radius=100.0, threshold=20.0):
    xy = df[["X", "Y"]].to_numpy()
    tree = cKDTree(xy)
    neighbours = tree.query_ball_point(xy, r=radius)
    z = df["Z"].to_numpy()
    median = np.array([np.median(z[n]) for n in neighbours])
    bust = np.abs(z - median) > threshold
    return df[~bust].reset_index(drop=True), int(bust.sum())


top_dense, n_top = remove_busts(top_dense)
base_dense, n_base = remove_busts(base_dense)
print(f"busts removed: Top {n_top}, Base {n_base}",
      f"points left: Top {len(top_dense)}, Base {len(base_dense)}", sep="\n")

# %%
# Why not use all the points
# --------------------------
# GemPy's interpolator builds a covariance matrix with one row and column for every
# input point, so it holds ``n ** 2`` numbers and the work to solve it grows faster
# still. For the roughly 49,000 points of the base horizon that is 2.4e9 entries, about 19 GB in
# float64. Near-duplicate points, which a dense export is full of, also make the matrix
# harder to solve accurately (see :doc:`/numerical_robustness`).

# %%
n = len(base_dense)
print(f"n = {n}: n**2 = {n ** 2:.1e} entries, {n ** 2 * 8 / 1e9:.0f} GB in float64")

# %%
# To see the growth, the next cells model one horizon from a thin and a thicker random
# subset (100 and 400 points) at octree refinement 2 and times the computation. Larger
# cases are not run on this page. The helper ``one_horizon`` is reused below.

# %%
def horizon_element(x, y, z):
    """One element from the points, with a single flat orientation above it."""
    return gp.data.StructuralElement(
        name="H", color="#2a9d8f",
        surface_points=gp.data.SurfacePointsTable.from_arrays(x=x, y=y, z=z, names="H"),
        orientations=gp.data.OrientationsTable.from_arrays(
            x=np.array([458750.]), y=np.array([6783000.]), z=np.array([-1750.]),
            G_x=np.array([0.]), G_y=np.array([0.]), G_z=np.array([1.]), names=["H"]))


# %%
# Each call builds a new model around that element. The clock covers
# ``compute_model`` only, not the setup.

# %%
engine_config = gp.data.GemPyEngineConfig(
    backend=gp.data.AvailableBackends.numpy, dtype="float64")


def one_horizon(x, y, z):
    frame = gp.data.StructuralFrame(
        structural_groups=[gp.data.StructuralGroup(
            name="G", elements=[horizon_element(x, y, z)],
            structural_relation=gp.data.StackRelationType.ERODE)],
        color_gen=gp.data.ColorsGenerator())
    model = gp.create_geomodel(project_name="timing", extent=EXTENT, refinement=2,
                               structural_frame=frame)
    t0 = time.perf_counter()
    gp.compute_model(model, engine_config=engine_config)
    return time.perf_counter() - t0


# %%
# The same random generator draws both subsets, the small one first.

# %%
sub_rng = np.random.default_rng(0)
times = {}
for n_pts in (100, 400):
    pick = sub_rng.choice(len(base_dense), n_pts, replace=False)
    sub = base_dense.iloc[pick]
    dt = one_horizon(sub["X"].to_numpy(), sub["Y"].to_numpy(), sub["Z"].to_numpy())
    times[n_pts] = dt
print(f"ratio: {times[400] / times[100]:.1f}x for 4x the points")
pd.Series(times, name="time (s)").rename_axis("points").round(1)

# %%
# Four times the points cost about three to six times the time, depending on load. That is faster than linear, but
# well below the 16 times that ``n ** 2`` would give, because at these sizes evaluating
# the scalar field on the grid dominates. The matrix memory grows with ``n ** 2`` and a
# direct solve with about ``n ** 3``, so that part takes over at thousands to tens of
# thousands of points. The numbers depend on the machine and its load.

# %%
# Thin the points
# ---------------
# Thinning keeps one point per square bin. Taking the real point nearest the bin
# centre, and not the mean of the bin, keeps the input honest: every point GemPy sees
# is a point somebody interpreted.

# %%


def thin(df, d, xmin=EXTENT[0], ymin=EXTENT[2]):
    nx = int(np.ceil((EXTENT[1] - xmin) / d))
    ny = int(np.ceil((EXTENT[3] - ymin) / d))
    # points on the far edge belong to the last bin
    ix = np.minimum(np.floor((df["X"] - xmin) / d).astype(int), nx - 1)
    iy = np.minimum(np.floor((df["Y"] - ymin) / d).astype(int), ny - 1)
    cx = xmin + (ix + 0.5) * d
    cy = ymin + (iy + 0.5) * d
    dist = (df["X"] - cx) ** 2 + (df["Y"] - cy) ** 2
    tmp = df.assign(ix=ix, iy=iy, dist=dist)
    first = tmp.groupby(["ix", "iy"])["dist"].idxmin()
    return df.loc[first].reset_index(drop=True)


thinned = {d: {"Top": thin(top_dense, d), "Base": thin(base_dense, d)}
           for d in (500, 250)}
pd.DataFrame([{"bin (m)": d, "Top points": len(h["Top"]), "Base points": len(h["Base"])}
              for d, h in thinned.items()]).set_index("bin (m)")

# %%
fig, ax = plt.subplots()
ax.scatter(top_dense["X"], top_dense["Y"], s=0.3, color="0.75", label="dense Top")
ax.scatter(thinned[500]["Top"]["X"], thinned[500]["Top"]["Y"], s=14, label="500 m bins")
ax.scatter(thinned[250]["Top"]["X"], thinned[250]["Top"]["Y"], s=3, label="250 m bins")
ax.set_aspect("equal")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.ticklabel_format(useOffset=False, style="plain")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), markerscale=6)
plt.show()

# %%
# Orientations from the surface
# -----------------------------
# Points alone do not give the dip. A mesh or a dense point set does: GemPy can fit a
# plane through the dense points near a chosen location and turn it into one
# orientation. Here six locations are chosen and, for each, the dense Top points
# within 400 m are used. The function returns one orientations table with six planes.

# %%
centres = [(456500, 6781500), (458750, 6783000), (461000, 6784500),
           (456500, 6784500), (461000, 6781500), (458750, 6785000)]
xyz_top = top_dense[["X", "Y", "Z"]].to_numpy()
subset = [np.flatnonzero(
    (top_dense["X"] - cx) ** 2 + (top_dense["Y"] - cy) ** 2 < 400 ** 2)
          for cx, cy in centres]
orientations = gp.create_orientations_from_surface_points_coords(
    xyz_top, subset=subset, element_name="Top_Reservoir")
orientations.df[["X", "Y", "Z", "G_x", "G_y", "G_z"]].round(3)

# %%
# Model the thinned horizons
# --------------------------
# One group holds both elements. The first element is the youngest, so the order is
# ``Top_Reservoir`` then ``Base_Reservoir``. The dense top mesh gave the orientations.
# Only the 500 m model is computed.

# %%


def picked_element(pts, name, color, element_orientations):
    """A structural element from the thinned points of one horizon."""
    return gp.data.StructuralElement(
        name=name, color=color,
        surface_points=gp.data.SurfacePointsTable.from_arrays(
            x=pts["X"].to_numpy(), y=pts["Y"].to_numpy(), z=pts["Z"].to_numpy(),
            names=name),
        orientations=element_orientations)


# %%
# The base gets an empty orientations table: the six planes of the top serve the
# whole group, which shares one scalar field.

# %%
def build_model(h):
    elements = [
        picked_element(h["Top"], "Top_Reservoir", "#2a9d8f", orientations),
        picked_element(h["Base"], "Base_Reservoir", "#e76f51",
                       gp.data.OrientationsTable.initialize_empty())]
    frame = gp.data.StructuralFrame(
        structural_groups=[gp.data.StructuralGroup(
            name="Reservoir", elements=elements,
            structural_relation=gp.data.StackRelationType.ERODE)],
        color_gen=gp.data.ColorsGenerator())
    return gp.create_geomodel(project_name="horizons", extent=EXTENT, refinement=2,
                              structural_frame=frame)


# %%
# The 500 m model is built and timed here.

# %%
geo_model = build_model(thinned[500])
t0 = time.perf_counter()
gp.compute_model(geo_model, engine_config=engine_config)
print(f"compute_model: {time.perf_counter() - t0:.1f} s")

# %%
# On the machine used to write this page (CPU, float64, refinement 2), bins of 500 m
# took 15 to 25 s, depending on load (the value printed above is from the machine that built this page). Bins of 250 m (708 points per horizon) took 60 to 80 s and
# changed the RMS misfit against the truth from 2.2 m to 1.9 m, so the extra points buy
# little here. They are not run on this page.

# %%
# Check the misfit
# ----------------
# The synthetic truth is known without noise, so the vertices of the modelled top can be
# compared with it. With real data you do not have a truth; compare with the dense
# points you left out instead. The mesh at refinement 2 is coarse (about 1,000
# vertices), so bumps smaller than the vertex spacing are not sampled.

# %%
v = geo_model.structural_frame.get_element_by_name("Top_Reservoir").vertices
misfit = v[:, 2] - top_truth(v[:, 0], v[:, 1])
print(f"vertices: {len(v)}",
      f"RMS misfit: {np.sqrt(np.mean(misfit ** 2)):.1f} m, "
      f"max: {np.abs(misfit).max():.1f} m", sep="\n")

# %%
fig, ax = plt.subplots(layout="constrained")
sc = ax.scatter(v[:, 0], v[:, 1], c=misfit, s=8, cmap="RdBu_r", vmin=-10, vmax=10)
ax.plot(thinned[500]["Top"]["X"], thinned[500]["Top"]["Y"], "k.", ms=5,
        label="thinned Top points")
ax.set_aspect("equal")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.ticklabel_format(useOffset=False, style="plain")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15))
fig.colorbar(sc, label="modelled minus true Top (m)")
plt.show()

# %%
# The model in 3D
# ---------------

# %%
# The two surfaces are about 120 to 150 m apart over 7.5 km, so at true scale the
# dome looks flat. The spheres are the thinned surface points and the arrows are the
# six orientations. Because of a known issue in the viewer, the colours of the point
# spheres are shifted by one element: the Top_Reservoir points are drawn in the colour
# of the base surface and the Base_Reservoir points in the basement colour.
gpv.plot_3d(geo_model, show_lith=False, show_surfaces=True, show_data=True,
            kwargs_plot_data={"arrow_size": 40}, image=False)

# %%
# What to take from the numbers
# -----------------------------
# * Thin to a spacing that is a fraction of the wavelength of the structure, not to a
#   fixed number of points. Here the dome is about 4 km across and bins of 500 m
#   reproduce it to a couple of metres.
# * Keep more points where curvature is high and fewer on flat ground. Uniform bins, as
#   used here, are the simplest choice, not the best.
# * Quantify the choice: model at two spacings and compare each with the dense points you
#   did not use (here the known synthetic surface stood in for them, and the 250 m
#   result is quoted above). When the misfit stops improving, the extra points are cost without value.
#
# Leapfrog and Petrel point exports are text files that ``pandas`` reads as shown.
# Other mesh formats (OBJ, DXF, OMF) can be read with the readers in
# ``subsurface.api`` (``OBJ_stream_to_trisurf``, ``DXF_stream_to_unstruc``,
# ``OMF_stream_to_unstruc``), which are not shown here. IRAP and ZMAP grids have no
# reader in GemPy or ``subsurface``. See also :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py`
# and the :doc:`/guides/performance` guide. To compare the model with the dense points without
# computing it again, use :ref:`sphx_glr_tutorials_c_advanced_g07_field_queries.py`; for the kernel range
# and the nugget, see :ref:`sphx_glr_tutorials_first_steps_m13_interpolation_settings.py`;
# to write the surfaces back to a file, see
# :ref:`sphx_glr_how_to_outputs_e05_export_formats.py`.

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with. The statement that ``subsurface``
# does not apply ``ZPOSITIVE`` holds for the version listed here.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "gempy_viewer", "subsurface-terra", "scipy",
            "pandas", "pyvista")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 1
