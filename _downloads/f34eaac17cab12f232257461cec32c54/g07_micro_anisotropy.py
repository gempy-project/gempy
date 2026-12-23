"""
Micro-Anisotropic Surfaces
==========================

A drillhole can log a contact tens of meters away from the modeled surface. GemPy's
*micro-anisotropic correction* bends the surfaces to such local contacts. Each contact
has a support: how far, and in which directions, it should reach. This page builds
supports, sweeps the options, states the current limits and compares unit volumes with
and without it.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 25 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy pyvista matplotlib pandas

   **Beyond core GemPy:** nothing for the correction; ``pyvista`` (3D views),
   ``matplotlib`` (figures), ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   New to micro points? Start with
   :ref:`sphx_glr_tutorials_b_fundamentals_g06_micro_points_step_by_step.py`. This page
   covers all options and limits. You should also know
   how GemPy computes surfaces (:ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`),
   the regular grid (:ref:`sphx_glr_tutorials_b_fundamentals_c03_grids.py`) and, just
   before this last Fundamentals page,
   :ref:`sphx_glr_tutorials_b_fundamentals_f06_save_load.py`. Later,
   :ref:`sphx_glr_tutorials_e_geological_space_a01_geological_metric.py` uses the
   layering differently: as a distance for estimating properties, not to move surfaces.
"""

# %%
# A small layered model
# ---------------------
# Two flat surfaces split the box into ``cover``, ``host`` and ``basement``. Six
# contacts and one orientation per surface keep the coarse (macro) model flat: every
# bend here is the correction.

# %%
import time
import warnings

# sphinx_gallery_start_ignore
import sys

import matplotlib

if not (hasattr(sys, "ps1") or sys.flags.interactive):
    matplotlib.use("Agg")  # no window when run as a script or by sphinx-gallery
# sphinx_gallery_end_ignore
import gempy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# %%
# The choices of this synthetic example: the box, the cells, the contacts and the
# colors.

# %%
EXTENT = [0.0, 1000.0, 0.0, 600.0, 0.0, 500.0]
RESOLUTION = (50, 30, 50)  # cells of 20 m x 20 m x 10 m
BASES = {"cover": 350.0, "host": 200.0}  # z of the base of each unit (m)
COLORS = {"cover": "#e8c547", "host": "#5b8c4a", "basement": "#3b6ea5"}
ENGINE = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy)
MACRO_XY = np.array([(x, y) for y in (110.0, 490.0) for x in (110.0, 510.0, 890.0)])
# sphinx_gallery_start_ignore
pd.set_option("display.max_colwidth", None)  # tables show their full text
UNIT_CMAP = ListedColormap(list(COLORS.values()))
UNIT_PATCHES = [Patch(color=c, alpha=0.7, label=n) for n, c in COLORS.items()]


def frame_3d(plotter, title, camera=(-700.0, -1300.0, 1100.0)):
    """Box outline, title, bounds and camera shared by the 3D scenes."""
    plotter.add_mesh(pv.Box(EXTENT).outline(), color="k")
    plotter.add_text(title, position="upper_left", font_size=10)
    plotter.show_bounds(
        xtitle="x (m)",
        ytitle="y (m)",
        ztitle="z (m)",
        font_size=10,
        location="outer",
        fmt="%.0f",
        n_xlabels=3,
        n_ylabels=2,
        n_zlabels=3,
    )
    plotter.camera_position = [camera, (500.0, 300.0, 200.0), (0.0, 0.0, 1.0)]
    plotter.camera.zoom(0.95)


# sphinx_gallery_end_ignore

# %%
# ``element`` builds one surface: its contacts and a single orientation.

# %%
def element(name, xyz, at, normal, color):
    """One surface: contacts ``xyz`` (n x 3), one orientation ``normal`` at ``at``."""
    points = gp.data.SurfacePointsTable.from_arrays(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], names=name
    )
    (x, y, z), (gx, gy, gz) = np.array([at, normal], float)[:, :, None]
    dip = gp.data.OrientationsTable.from_arrays(
        x=x, y=y, z=z, G_x=gx, G_y=gy, G_z=gz, names=name
    )
    return gp.data.StructuralElement(
        name=name, color=color, surface_points=points, orientations=dip
    )


# %%
# Only the limits section asks for a vertical fault at x = 600 m, which
# ``fault_group`` builds.

# %%
def fault_group():
    """A vertical fault at x = 600 m."""
    xyz = np.array([[600.0, y, z] for z in (100.0, 400.0) for y in (100.0, 500.0)])
    fault_element = element("fault", xyz, (600.0, 310.0, 250.0), (1, 0, 0), "#333333")
    return gp.data.StructuralGroup(
        name="fault",
        elements=[fault_element],
        structural_relation=gp.data.StackRelationType.FAULT,
    )


# %%
# ``groups`` stacks the two flat layers, with the fault group in front when asked.

# %%
def groups(fault=False):
    """The layer stack, and the fault group first if ``fault``."""
    elements = []
    for name, z in BASES.items():
        xyz = np.c_[MACRO_XY, np.full(6, z)]
        elements.append(element(name, xyz, (510.0, 310.0, z), (0, 0, 1), COLORS[name]))
    layers = gp.data.StructuralGroup(
        name="layers",
        elements=elements,
        structural_relation=gp.data.StackRelationType.ERODE,
    )
    return [fault_group(), layers] if fault else [layers]


# %%
# ``layered_model`` wraps the groups in a frame and a model, and colors the basement.

# %%
def layered_model(fault=False):
    """The flat three-unit model, with the vertical fault if ``fault``."""
    frame = gp.data.StructuralFrame(
        structural_groups=groups(fault), color_gen=gp.data.ColorsGenerator()
    )
    if fault:
        frame.fault_relations = np.array([[0, 1], [0, 0]])
    model = gp.create_geomodel(
        project_name="layers",
        extent=EXTENT,
        resolution=list(RESOLUTION),
        structural_frame=frame,
    )
    model.structural_frame.structural_elements[-1].color = COLORS["basement"]
    return model


# %%
# The macro model is computed with 5 octree levels, so that it has meshes for the 3D
# views.

# %%
start = time.perf_counter()
base = layered_model()
levels = base.interpolation_options.evaluation_options
levels.number_octree_levels = levels.number_octree_levels_surface = 5
gp.compute_model(base, engine_config=ENGINE)
print(f"macro model: {time.perf_counter() - start:.2f} s")

# %%
# The settings behind the model, and the defaults of ``micro_options``:

# %%
pd.Series(
    {"EXTENT (m)": EXTENT, "RESOLUTION": RESOLUTION, "BASES (m)": BASES}, name="value"
).to_frame()

# %%
pd.Series(base.interpolation_options.micro_options.model_dump(), name="default")

# %%
# Local contacts and their supports
# ---------------------------------
# A micro contact is one 4 x 4 matrix ``T``. Its last column is the contact (the
# center). Its first three columns are the support's local axes, each scaled by a
# length in meters. The last row is ``0 0 0 1``. ``T`` maps the unit sphere onto the
# support ellipsoid, drawn in 3D below with its three scaled axes in black. Contact A
# logs the base of ``host`` 40 m deep, along a channel trending 30 degrees from x.
# Contact B logs the base of ``cover`` 35 m high, round in plan.

# %%
def support(center, lengths, azimuth=0.0, tilt=0.0):
    """4 x 4 support: rotate about z by ``azimuth``, about y by ``tilt`` (degrees)."""
    az, ti = np.radians([azimuth, tilt])
    ca, sa, ct, st = np.cos(az), np.sin(az), np.cos(ti), np.sin(ti)
    rot_z = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    rot_y = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rot_z @ rot_y @ np.diag(lengths), center
    return matrix


# %%
# Contact A sits on ``host``, contact B on ``cover``.

# %%
def micro_supports(lz_a=60.0, lz_b=60.0, tilt_b=0.0):
    """Supports of contact A (on host) and B (on cover), by unit name."""
    return {
        "host": support((350.0, 310.0, 160.0), (250.0, 80.0, lz_a), azimuth=30.0),
        "cover": support((730.0, 310.0, 385.0), (120.0, 120.0, lz_b), tilt=tilt_b),
    }


SUPPORTS = micro_supports()

# %%
# ``T`` of contact A. The columns are the x axis, the y axis, the z axis and the
# center.

# %%
pd.DataFrame(
    SUPPORTS["host"], columns=["x axis", "y axis", "z axis", "center"]
).round(1)

# %%
# The axis lengths are the column norms of the 3 x 3 block, in meters.

# %%
axis_lengths = np.linalg.norm(SUPPORTS["host"][:3, :3], axis=0)
axes_names = ["x axis", "y axis", "z axis"]
pd.Series(axis_lengths, index=axes_names, name="length (m)").round(1)

# %%
# ``surfaces`` returns GemPy's dual-contouring meshes, back in model coordinates.

# %%
def surfaces(model):
    """GemPy's dual-contouring meshes, back in model coordinates."""
    elements = model.structural_frame.structural_elements
    return {
        unit.name: pv.PolyData.from_regular_faces(
            model.input_transform.apply_inverse(mesh.vertices), mesh.edges
        )
        for unit, mesh in zip(elements, model.solutions.dc_meshes)
    }


# %%
# ``add_support`` draws the support ellipsoid of one unit with its three scaled axes.

# %%
def add_support(plotter, name):
    """Draw the support ellipsoid of ``name`` with its three scaled axes in black."""
    T = SUPPORTS[name]
    sphere = pv.Sphere(radius=1.0, theta_resolution=40, phi_resolution=20)
    ellipsoid = sphere.transform(T, inplace=False)
    plotter.add_mesh(ellipsoid, color=COLORS[name], opacity=0.45, smooth_shading=True)
    for k in range(3):
        axis = pv.Line(T[:3, 3], T[:3, 3] + T[:3, k])
        plotter.add_mesh(axis, color="k", line_width=3)


# %%
plotter = pv.Plotter()
for name, mesh in surfaces(base).items():
    plotter.add_mesh(mesh, color=COLORS[name], opacity=0.35)
    add_support(plotter, name)
    contacts = np.c_[MACRO_XY, np.full(6, BASES[name])]
    plotter.add_points(
        contacts, color="k", point_size=10, render_points_as_spheres=True
    )
frame_3d(
    plotter,
    "Supports (unit sphere mapped by T) over the flat macro surfaces\n"
    "yellow: base of cover, support B; green: base of host, support A;\n"
    "black: macro contacts",
)
plotter.show()

# %%
# Switching the correction on
# ---------------------------
# ``micro_options.enabled`` turns it on. The engine fits a small kernel model to the
# misfit at the micro contacts and adds it to the macro field. ``align_to_macro`` is
# off here; a later section explains it. The helper rebuilds the model on every run.
# The section through both contacts compares the two models. In plan, the shift of
# each surface follows its support: an elongated trough at A, a round dome at B. In 3D
# the corrected surfaces carry the same shift.

# %%
def with_supports(model, supports):
    """Give each unit that has a support one micro contact."""
    id_map = model.structural_frame.element_name_id_map
    for unit in model.structural_frame.structural_elements:
        if unit.name in supports:  # one micro contact per surface here
            unit.micro_points = gp.data.MicroPointsTable.from_transforms(
                supports[unit.name][None], names=unit.name, name_id_map=id_map
            )


# %%
# ``run`` builds a model, switches the correction on, sets any options and computes. It
# returns the model and the seconds the computation took.

# %%
def run(meshes=False, fault=False, supports=None, overlap=None, **options):
    """Build, correct and compute a model; return it and the seconds it took."""
    model = layered_model(fault)
    with_supports(model, SUPPORTS if supports is None else supports)
    evaluation = model.interpolation_options.evaluation_options
    evaluation.number_octree_levels = 5 if meshes else 1  # level 1: no meshes
    if meshes:
        evaluation.number_octree_levels_surface = 5
    evaluation.mesh_extraction, evaluation.mesh_extraction_overlap = meshes, overlap
    micro = model.interpolation_options.micro_options
    for key, value in (dict(enabled=True, align_to_macro=False) | options).items():
        setattr(micro, key, value)
    start = time.perf_counter()
    gp.compute_model(model, engine_config=ENGINE)
    return model, time.perf_counter() - start


# %%
# The cell centers give the section through both contacts. The 3D views are cut at the
# same section.

# %%
centers = base.grid.dense_grid.values.reshape(*RESOLUTION, 3)
xc, yc, zc = centers[:, 0, 0, 0], centers[0, :, 0, 1], centers[0, 0, :, 2]
J = int(np.argmin(abs(yc - 310.0)))  # the section through both contacts
cut = dict(normal="-y", origin=(0.0, yc[J], 0.0))

# %%
# ``field_minus_surface`` shifts the scalar field so that a surface sits at zero.
# ``surface_z`` reads the height of that surface from it, one value per (x, y) column.

# %%
def field_minus_surface(model, name):
    """Scalar field minus its value at the surface ``name``: zero on the surface."""
    field = np.asarray(model.solutions.raw_arrays.scalar_field_matrix)[-1]
    values = np.ravel(model.solutions.scalar_field_at_surface_points)
    return field.reshape(RESOLUTION) - values[list(BASES).index(name)]


def surface_z(model, name):
    """z (m) of a surface per (x, y) column: its lowest crossing in the field."""
    d = field_minus_surface(model, name)
    crossing = np.sign(d[..., :-1]) != np.sign(d[..., 1:])
    k = np.argmax(crossing, axis=2)[..., None]
    d0 = np.take_along_axis(d, k, 2)[..., 0]
    d1 = np.take_along_axis(d, k + 1, 2)[..., 0]
    z = zc[k[..., 0]] + (zc[1] - zc[0]) * d0 / (d0 - d1)
    return np.where(crossing.any(axis=2), z, np.nan)


# %%
# Now the corrected model, with meshes for the 3D view.

# %%
corrected, seconds = run(meshes=True)
print(f"with the correction: {seconds:.2f} s")

# %%
# At each contact, the logged height, the macro surface and the corrected surface:

# %%
rows = []
for name, label, (x, y) in (("host", "A", (350, 310)), ("cover", "B", (730, 310))):
    i, j = np.argmin(abs(xc - x)), np.argmin(abs(yc - y))
    rows.append(
        {
            "contact": label,
            "logged z (m)": SUPPORTS[name][2, 3],
            "macro (m)": surface_z(base, name)[i, j],
            "corrected (m)": surface_z(corrected, name)[i, j],
        }
    )
pd.DataFrame(rows).set_index("contact").round(1)

# %%
# The section through both contacts. Dashed lines are the macro surfaces, solid lines
# the corrected ones.

# %%
lith = np.asarray(corrected.solutions.raw_arrays.lith_block).reshape(RESOLUTION)
fig, ax = plt.subplots()
ax.imshow(
    lith[:, J].T, origin="lower", extent=EXTENT[:2] + EXTENT[4:], vmin=1, vmax=3,
    alpha=0.7, cmap=UNIT_CMAP, aspect="equal",  # equal: no vertical exaggeration
)
curves = ((base, "--", "macro surfaces"), (corrected, "-", "corrected surfaces"))
for model, style, label in curves:
    for k, name in enumerate(BASES):
        z = surface_z(model, name)[:, J]
        ax.plot(xc, z, style, color="k", lw=1.5, label=None if k else label)
ax.plot([350, 730], [160, 385], "r*", ms=14, label="micro contacts A and B")
ax.legend(handles=ax.get_legend_handles_labels()[0] + UNIT_PATCHES, ncol=2)
ax.set(xlabel="x (m)", ylabel="z (m)")
ax.set_title(f"Section y = {yc[J]:.0f} m: corrected model")

# %%
# ``shift_map`` draws the vertical shift of a surface in plan. The support outline
# (dotted) is the unit circle mapped by the horizontal part of ``T``.

# %%
ANGLES = np.linspace(0, 2 * np.pi, 90)
circle = np.c_[np.cos(ANGLES), np.sin(ANGLES)]  # unit circle


def shift_map(ax, model, name, T, label):
    """Plan map of the vertical shift of a surface, with a support outline."""
    shift = surface_z(model, name) - BASES[name]
    image = ax.pcolormesh(xc, yc, shift.T, cmap="RdBu_r", vmin=-40, vmax=40)
    ax.plot(*(circle @ T[:2, :2].T + T[:2, 3]).T, "k:", lw=1, label=label)
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
    return image


# %%
# In plan, the shift of each surface follows its support outline.

# %%
fig, axes = plt.subplots(1, 2)
for ax, name, label in zip(axes, ("host", "cover"), ("A", "B")):
    image = shift_map(ax, corrected, name, SUPPORTS[name], "support in plan")
    ax.set_title(f"Shift of the base of {name} (contact {label})")
    ax.legend(loc="lower right")
_ = fig.colorbar(image, ax=axes, label="vertical shift (m)", shrink=0.8)

# %%
# The same shift in 3D, with the corrected surfaces colored by it and the flat macro
# surfaces in gray.

# %%

# sphinx_gallery_start_ignore
bar = dict(
    title="Vertical shift (m)",
    vertical=True,
    position_x=0.86,
    position_y=0.3,
    height=0.5,
    fmt="%.0f",
)
look = dict(cmap="RdBu_r", clim=(-40, 40), scalar_bar_args=bar)
title = (
    f"Surfaces cut at y = {yc[J]:.0f} m\n"
    "colored: corrected, by vertical shift; gray: macro (flat); red: micro contacts"
)
# sphinx_gallery_end_ignore
plotter = pv.Plotter()
for name, mesh in surfaces(corrected).items():
    mesh["vertical shift (m)"] = mesh.points[:, 2] - BASES[name]
    plotter.add_mesh(mesh.clip(**cut), scalars="vertical shift (m)", **look)
for mesh in surfaces(base).values():
    plotter.add_mesh(mesh.clip(**cut), color="grey", opacity=0.35)
contacts = np.array([SUPPORTS[name][:3, 3] for name in BASES])
plotter.add_points(contacts, color="r", point_size=14, render_points_as_spheres=True)
frame_3d(plotter, title, camera=(-700.0, -1300.0, 750.0))
plotter.show()

# %%
# Options of the correction
# -------------------------
# Four settings shape the footprint. ``kernel_range`` multiplies every support length.
# ``kernel_type`` picks the decay. ``strength`` scales the correction. The vertical
# support length ``lz`` must exceed the offset, or the surface does not move as one.
# The ``lz`` panel changes A only. The footprint is the plan area where the base of
# ``host`` moves by more than 2 m.

# %%
sweeps = {
    "kernel_range": [0.5, 1.0, 2.0],
    "kernel_type": ["exponential", "matern_3_2", "matern_5_2"],
    "strength": [0.5, 1.0, 1.5],
    "lz (m)": [20.0, 60.0, 120.0],
}
cell_area = (xc[1] - xc[0]) * (yc[1] - yc[0])
iA, jA = np.argmin(abs(xc - 350)), J  # jA: A's row, the section

# %%
# Two measures per run: how many times A's column crosses the base of ``host``, and
# the footprint (the 2 m threshold is a figure choice).

# %%
def column_crossings(model):
    """Crossings of the base of host in the column of contact A."""
    column = field_minus_surface(model, "host")[iA, jA]
    return int(np.sum(np.diff(np.sign(column)) != 0))


def footprint_ha(model, threshold=2.0):
    """Plan area (ha) where the base of host moves by more than ``threshold`` m."""
    shift = abs(surface_z(model, "host") - BASES["host"])
    return np.sum(shift > threshold) * cell_area / 1e4


# %%
# Each option value is one run. The table lists the height at A, the crossings, the
# footprint and the run time.

# %%
def sweep_run(option, value):
    """One run with ``option`` set to ``value`` (``lz`` changes A's support)."""
    if option == "lz (m)":
        return run(supports=micro_supports(lz_a=value))
    return run(**{option: value})


def sweep_row(option, value, model, seconds):
    """The table row of one run."""
    return {
        "option": option,
        "value": value,
        "z at A (m)": surface_z(model, "host")[iA, jA],
        "crossings": column_crossings(model),
        "footprint (ha)": footprint_ha(model),
        "time (s)": seconds,
    }


# %%
results, rows = {}, []
for option, values in sweeps.items():
    for value in values:
        model, seconds = sweep_run(option, value)
        results[option, value] = model
        rows.append(sweep_row(option, value, model, seconds))
pd.DataFrame(rows).round({"z at A (m)": 1, "footprint (ha)": 1, "time (s)": 2})

# %%
# One panel per option: the base of ``host`` along the section, with the star marking
# contact A. A run with a detached lens draws every crossing.

# %%

fig, axes = plt.subplots(2, 2, sharex=True, sharey=True)
# sphinx_gallery_start_ignore
fig.set_size_inches(8, 6)  # four panels need the room
fig.supxlabel("x (m)")
fig.supylabel("z of the base of host (m)")
# sphinx_gallery_end_ignore
for ax, (option, values) in zip(axes.flat, sweeps.items()):
    for k, value in enumerate(values):
        model = results[option, value]
        if column_crossings(model) > 1:  # a detached lens: draw every crossing
            d = field_minus_surface(model, "host")
            ax.contour(xc, zc, d[:, J].T, levels=[0], colors=f"C{k}")
            ax.plot([], [], f"C{k}", label=f"{value} (every crossing)")
        else:
            ax.plot(xc, surface_z(model, "host")[:, J], f"C{k}", label=f"{value}")
    ax.plot(350, 160, "r*", ms=12)
    ax.set(title=option, ylim=(140, 215), xlim=(0, 1000))
    ax.legend(title=option)
_ = fig.suptitle(f"Base of host along y = {yc[J]:.0f} m, one option changed per panel")

# %%
# Two more checks. A tall support on B, a contact on the base of ``cover``, and a
# larger ``kernel_range``, both act on the base of ``host`` away from A. The table
# gives its height under B (x = 730 m) and further along the section (x = 870 m).

# %%
def host_at(model, x):
    """Base of host (m) on the section, at the column nearest to ``x`` (m)."""
    return surface_z(model, "host")[np.argmin(abs(xc - x)), J]


# %%
cases = {
    "B with lz = 60 m": (dict(supports=micro_supports(lz_b=60.0)), 730.0),
    "B with lz = 120 m": (dict(supports=micro_supports(lz_b=120.0)), 730.0),
    "kernel_range = 2, with B": (dict(kernel_range=2.0), 870.0),
    "kernel_range = 2, A only": (
        dict(supports={"host": SUPPORTS["host"]}, kernel_range=2.0),
        870.0,
    ),
}

# %%
# One run per case, read at its x:

# %%
table = {
    label: {"x (m)": x, "base of host (m)": host_at(run(**options)[0], x)}
    for label, (options, x) in cases.items()
}
pd.DataFrame(table).T.round(1)

# %%
# The fit honors contact A in almost every run. ``kernel_range`` and A's ``lz`` change
# how far the trough reaches. ``strength`` below 1 stops short of the contact; above 1
# it overshoots. The exponential kernel's cusp at the contact is smoothed by 10 m
# cells. With ``lz`` = 20 m the correction is a closed bump: A's column crosses the
# surface three times. The surface dips only 8 m, and a lens of host forms around the
# contact (the crossings column of the first table).
#
# All surfaces of a stack share one scalar field. A tall support on B, a cover contact,
# also lifts the base of ``host`` below it (the ``B with lz`` rows of the last table).
# ``kernel_range`` = 2 scales B too. Its curve rises near x = 870 m: 203 m with B,
# about 200 m without (last two rows).

# %%
# Aligning supports to the layering
# ---------------------------------
# ``align_to_macro`` (on by default) turns each support's z axis to the macro normal.
# It keeps the three lengths. Here contact B is authored tilted 35 degrees, as if read
# in a deviated hole's frame. Alignment writes the turned supports back into the
# model's tables (shown below). B's thin axis is vertical again, so its dome becomes
# symmetric. A's long axis no longer trends 30 degrees: it now lies along y. Alignment
# does not keep an authored azimuth.

# %%
tilted = micro_supports(tilt_b=35.0)
runs = {align: run(supports=tilted, align_to_macro=align)[0] for align in (False, True)}

# %%
# The axes of each support (columns, in meters) as authored, and after the computation
# (written back).

# %%
def element_named(model, name):
    """The structural element called ``name``."""
    return next(e for e in model.structural_frame.structural_elements if e.name == name)


axes_table = {}
for name in BASES:
    written = element_named(runs[True], name).micro_points.support_transforms[0]
    for state, matrix in (("authored", tilted[name]), ("written back", written)):
        axes_table[name, state] = pd.DataFrame(
            matrix[:3, :3], index=["x", "y", "z"], columns=axes_names
        )
pd.concat(axes_table).round(1)

# %%
# The base of cover through contact B, with and without alignment.

# %%
fig, ax = plt.subplots()
for align, style in ((False, "--"), (True, "-")):
    z = surface_z(runs[align], "cover")[:, J]
    ax.plot(xc, z, style, label=f"align_to_macro={align}")
ax.plot(730, 385, "r*", ms=12, label="contact B")
ax.set(xlabel="x (m)", ylabel="z of the base of cover (m)", xlim=(500, 950))
ax.set_title(f"Base of cover at y = {yc[J]:.0f} m")
_ = ax.legend()

# %%
# The plan maps show the effect on A: the support outline after the computation, with
# and without alignment.

# %%
fig, axes = plt.subplots(1, 2)
for ax, align in zip(axes, (False, True)):
    host = element_named(runs[align], "host")
    T = host.micro_points.support_transforms[0]
    image = shift_map(ax, runs[align], "host", T, "support after compute")
    ax.set_title(f"Base of host, align_to_macro={align}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3))  # below the map
_ = fig.colorbar(image, ax=axes, label="vertical shift (m)", shrink=0.8)

# %%
# Keeping the macro contacts
# --------------------------
# With ``preserve_macro_points`` (default on) the fit also pins the correction to zero
# at the macro contacts. Off, a wide support drags those contacts too. Here
# ``kernel_range=2`` doubles A's support.

# %%
row = int(np.argmin(abs(yc - 490.0)))
columns = [int(np.argmin(abs(xc - x))) for x in (110.0, 510.0, 890.0)]
fig, ax = plt.subplots()
at_contacts = {}
for preserve, style in ((True, "-"), (False, "--")):
    model, _ = run(preserve_macro_points=preserve, kernel_range=2.0)
    z = surface_z(model, "host")
    at_contacts[f"preserve_macro_points={preserve}"] = z[columns, row]
    ax.plot(xc, z[:, row], style, label=f"preserve_macro_points={preserve}")
ax.plot([110, 510, 890], [200] * 3, "ks", label="macro contacts (z = 200 m)")
ax.set(xlabel="x (m)", ylabel="z of the base of host (m)")
ax.set_title("Base of host along y = 490 m, kernel_range = 2")
_ = ax.legend()

# %%
# The base of ``host`` (m) at the three contacts of the row y = 490 m:

# %%
pd.DataFrame(at_contacts, index=["x = 110 m", "x = 510 m", "x = 890 m"]).T.round(1)

# %%
# Current limits
# --------------
# The correction lives in ``gp.compute_model`` only. Tools that re-evaluate the solved
# fields at new points refuse it, such as the field evaluator. Its error name mentions
# faults, but it applies to any corrected model; this one has no fault. Joint dual
# contouring with a fault stack refuses it too; without a fault it meshed the
# corrected field in our test.

# %%
JOINT = gp.data.DualContouringOverlap.joint


def host_z_range(model):
    """Lowest and highest z (m) of the host mesh."""
    return surfaces(model)["host"].bounds[4:]


checks = {
    "gp.prepare_field_evaluator": lambda: gp.prepare_field_evaluator(corrected),
    "joint DC, no fault": lambda: host_z_range(run(meshes=True, overlap=JOINT)[0]),
    "joint DC with a fault": lambda: run(meshes=True, fault=True, overlap=JOINT),
}

# %%
# ``quietly`` runs a check with its warnings silenced.

# %%
def quietly(call):
    """Run ``call`` with its warnings silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


# %%
# Each check either runs or raises. The table shows which, with the start of the
# error message.

# %%
outcomes = {}
for label, call in checks.items():
    try:
        result = quietly(call)
        outcomes[label] = "ran"
        if label == "joint DC, no fault":
            low, high = result
            outcomes[label] += f"; host mesh z from {low:.1f} to {high:.1f} m"
    except (NotImplementedError, RuntimeError) as error:
        outcomes[label] = f"{type(error).__name__}: {str(error)[:90]}"
pd.Series(outcomes, name="outcome").to_frame()

# %%
# Unit volumes with and without the correction
# --------------------------------------------
# ``lith_block`` holds one unit id per cell of the regular grid. Counting the cells of
# each id and multiplying by the cell volume gives the unit volumes, in steps of one
# cell. Every changed cell becomes ``host``: basement in A's trough, cover under B's
# raised base. In 3D the regular grid is a ``pyvista.ImageData``, which orders cells x
# fastest: ``ravel(order='F')``.

# %%
cell_volume = float(np.prod(base.grid.dense_grid.dx_dy_dz))  # 20 m x 20 m x 10 m
blocks = (np.asarray(m.solutions.raw_arrays.lith_block) for m in (base, corrected))
before, after = (np.rint(b).astype(int).reshape(RESOLUTION) for b in blocks)
# unit id per cell: 1 cover, 2 host, 3 basement
print(f"cell volume {cell_volume:.0f} m3")

# %%
# The volume of each unit, before and after the correction:

# %%
rows = []
for lith_id, name in enumerate(COLORS, start=1):
    v0, v1 = (np.sum(ids == lith_id) * cell_volume for ids in (before, after))
    rows.append(
        {
            "unit": name,
            "macro (m3)": v0,
            "corrected (m3)": v1,
            "change (m3)": v1 - v0,
            "change (%)": 100 * (v1 - v0) / v0,
        }
    )
volumes = pd.DataFrame(rows).set_index("unit")
volumes.round({"change (%)": 2})

# %%
# The change per unit as bars, labelled in cells.

# %%
fig, ax = plt.subplots()
change = volumes["change (m3)"]
bars = ax.bar(change.index, change / 1e3, color=list(COLORS.values()))
ax.bar_label(bars, labels=[f"{v / cell_volume:+.0f} cells" for v in change])
ax.axhline(0, color="k", lw=0.8)
ax.margins(y=0.12)  # room for the bar labels
_ = ax.set(
    ylabel="volume change (thousand m3)",
    xlabel="unit",
    title=f"Volume change per unit (cells of {cell_volume:.0f} m3)",
)

# %%
# The cells that change unit, as a 3D view. First the changed cells, kept as a
# ``pyvista.ImageData`` with the unit they had before.

# %%
changed = before != after
print("units after, for the changed cells:", np.unique(after[changed]))
cells = pv.ImageData(
    dimensions=tuple(n + 1 for n in RESOLUTION),
    origin=EXTENT[::2],
    spacing=base.grid.dense_grid.dx_dy_dz,
)
unit_before = np.where(changed, before, 0).astype(float)
cells.cell_data["unit before"] = unit_before.ravel(order="F")
shown = cells.threshold(0.5, scalars="unit before").clip(crinkle=True, **cut)

# %%
# The changed cells, colored by the unit they were, with the corrected surfaces.

# %%

# sphinx_gallery_start_ignore
look = dict(show_edges=True, lighting=False, clim=(0.5, 3.5), show_scalar_bar=False)
# sphinx_gallery_end_ignore
plotter = pv.Plotter()
plotter.add_mesh(shown, scalars="unit before", cmap=list(COLORS.values()), **look)
for mesh in surfaces(corrected).values():
    plotter.add_mesh(mesh.clip(**cut), color="grey", opacity=0.4, smooth_shading=True)
    cut_line = mesh.slice(normal="y", origin=cut["origin"])
    # black cut edges moved 12 m forward, in front of the cells
    plotter.add_mesh(cut_line.translate((0.0, -12.0, 0.0)), color="k", line_width=3)
frame_3d(
    plotter,
    f"Cells that change unit (cut at y = {yc[J]:.0f} m), corrected surfaces gray\n"
    "yellow: was cover, now host; blue: was basement, now host;\n"
    "black: surfaces at the cut",
    camera=(-600.0, -1400.0, 850.0),
)
plotter.show()

# %%
# Choices made here
# -----------------
# * A flat three-unit model on 20 m x 20 m x 10 m cells: every bend is the correction.
# * Supports of 250 x 80 x 60 m and 120 x 120 x 60 m; ``align_to_macro=False`` for
#   authored ones.
# * Default ``matern_3_2`` and ``kernel_range=1``; the 2 m footprint and 35 degree tilt
#   are figure choices.
# * Unit volumes by counting regular-grid cells: steps of one 4000 m3 cell.

# %%
# With real data
# --------------
# * A support is a judgment of how far one log should reach. Record it.
# * Keep ``lz`` above the largest offset, or check sections for detached lenses.
# * A support reaches every surface of its stack. Check the other contacts near it.
# * Set ``align_to_macro=False`` for elongated supports with a mapped trend.
# * :ref:`sphx_glr_how_to_structures_k11_detail_with_micro_points.py` does this with three
#   sections of the Swiss Jura, and tests the result on data left out.
# * The field evaluator and tools built on it refuse a corrected model
#   (:ref:`sphx_glr_tutorials_d_meshing_d04_tetrahedral_volume_meshes.py`).

# %%
# Exercises
# ---------
# * Set ``nugget`` on contact A to 0.5 in ``from_transforms``. Does the trough still
#   reach 160 m?
# * Give contact B a 150 m vertical length and ``strength=0.5``. How much host volume
#   does B add?
# * Plot every crossing of the ``lz`` = 20 m run in plan. How large is the lens?

# %%
# Built with
# ----------
# The package versions this page was generated with. The correction is alpha and can
# change between releases, so compare these against your own environment. Each row
# shows the installed metadata (``importlib.metadata``) and the module actually
# imported (its ``__version__`` and folder); with editable installs the two can
# differ, and the imported one is the code that ran.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path



def package_row(package):
    """Installed metadata and imported module of one package."""
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    module = sys.modules.get(package)
    source = getattr(module, "__file__", None)
    imported = "not imported" if module is None else getattr(module, "__version__", "?")
    folder = str(Path(source).parent) if source else "no file"
    return {"installed metadata": installed, "imported": imported, "folder": folder}


# %%
# One row per package.

# %%
packages = ("gempy", "gempy_engine", "numpy", "matplotlib", "pyvista", "pandas")
pd.DataFrame({package: package_row(package) for package in packages}).T
