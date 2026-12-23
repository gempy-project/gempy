"""
Fine Detail with Micro Points
=============================

A smooth model from a few points, bent to all the others: a real example from the Swiss Jura

You often have many more contacts than a smooth model needs. If you give all of them to
GemPy as surface points, the model fits them, but it gets slow and restless between them.
*Micro points* offer a second way. A few surface points make a smooth model, and the
remaining contacts then bend it locally. You decide for each contact how far it reaches, and
in which direction. This page uses them on three real cross-sections and tests the result
on sections that the model has not seen.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-warning:`alpha`
   :bdg-secondary-line:`runs in about 1 min on a CPU, faster on a GPU`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy matplotlib pandas pooch pymupdf pyvista shapely
      git clone --depth 1 https://github.com/gempy-project/gempy gempy-examples
      export PYTHONPATH="$PWD/gempy-examples/examples/helpers"

   **Beyond core GemPy:** ``swissjura3d`` (reads the section sheets), ``pymupdf`` and
   ``shapely`` (used by it), ``pooch`` (downloads the sheets), ``matplotlib``,
   ``pandas``, ``pyvista``. ``torch`` is optional: the page uses a GPU when it finds one.

.. admonition:: Whose data and whose work this is
   :class: important

   **Data:** swissJURA3D, © Federal Office of Topography swisstopo, downloaded from
   swisstopo when the page runs and used under the `swisstopo terms of use
   <https://www.swisstopo.admin.ch/ogd-conditions>`_. The sections are interpretations,
   and the models on this page are not swisstopo products.

   **Method:** the code that reads the sheets is Florian Wellmann's, from the project
   *swissjura3d-gempy*.

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_b_fundamentals_g06_micro_points_step_by_step.py` introduces
   micro points on one simple surface, and
   :ref:`sphx_glr_how_to_questions_j10_leave_out_a_section.py` explains the test used here.
"""

# %%
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import pyvista as pv
import shapely
from shapely import geometry
from swissjura3d.faults import group_faults
from swissjura3d.pdfsection import contacts, parse_section, sample_contact

import gempy as gp

# %%
# The data
# --------
# Sections 20, 21 and 22 of swissJURA3D are parallel, 22 km long and 1 km apart. The
# preparation is the same as in :ref:`sphx_glr_examples_real_Swiss_Jura.py`, which explains
# it step by step, so it is not shown here. You find it in the script at the end
# of this page. It leaves us with these tables:
#
# * ``drawn``: a point every 100 m on every contact between two of the nine units;
# * ``orientations``: a few dips, about one for every 3 km;
# * ``faults``, ``fault_points`` and ``fault_orientations``: the same for four thrusts.
#
# ``thin`` keeps one point per given distance along each contact.

# %%

# sphinx_gallery_start_ignore
pooch.get_logger().setLevel("ERROR")

# keep the engine's progress messages off the page
import gempy.API.compute_API as _compute
import gempy.API.grid_API as _grid
import gempy_engine.modules.evaluator.generic_evaluator as _evaluator

for _module in (_compute, _grid, _evaluator):
    _module.print = lambda *args, **kwargs: None

SERVICE = ("https://api3.geo.admin.ch/rest/services/api/MapServer/find"
           "?layer=ch.swisstopo.geologie-swissjura3d_profile"
           "&searchField=profilnumm&searchText=swissJURA3D"
           "&returnGeometry=true&geometryFormat=geojson&sr=2056")

with urlopen(SERVICE, timeout=60) as response:
    found = json.load(response)["results"]
index = {item["properties"]["profilnumm"][-2:]: item for item in found}

SHA256 = {
    "20": "dfa881cf3010ccaaea9119c462eacba224baae527d3161821ee962953bcd43d0",
    "21": "54922248374489e00cab905aff35d7ee666af0eaf49d316ec8b8af8d3d5ce371",
    "22": "d21cc3b97c47d0b21a47f7c409564dfe38c8bcc409a8fce9fea02b947073919e",
}
sheets = {number: pooch.retrieve(index[number]["properties"]["link_profi"],
                                 known_hash=f"sha256:{digest}")
          for number, digest in SHA256.items()}

sections = {}
for number, pdf in sheets.items():
    line = index[number]["geometry"]["coordinates"][0]
    ends = tuple(line[0]), tuple(line[-1])
    sections[number] = parse_section(pdf, f"Section_{number}", ends)

FORMATIONS_PER_UNIT = {"Molasse": 1, "Cretaceous": 2, "Upper Malm": 3, "Lower Malm": 4,
                       "Dogger": 3, "Lias": 1, "Keuper": 1, "Muschelkalk": 1,
                       "Buntsandstein": 1}
units = list(FORMATIONS_PER_UNIT)
legend = sections["21"].legend
formations = [name for name, _ in legend]
unit_of = dict(zip(formations, np.repeat(units, list(FORMATIONS_PER_UNIT.values()))))

rows = []
for number, section in sections.items():
    for i, (above, below, line) in enumerate(contacts(section)):
        for point in sample_contact(section, above, below, line, spacing=100):
            rows.append((number, i, unit_of[above], unit_of[below], *point))
drawn = pd.DataFrame(rows, columns=["section", "line", "unit", "unit_below",
                                    "s", "z", "n_s", "n_z"])
drawn = drawn[drawn["unit"] != drawn["unit_below"]]

def thin(points, spacing, shortest):
    """Evenly spaced points along each line of a table."""
    kept = []
    for _, line in points.groupby(["section", "line"], sort=False):
        steps = np.hypot(line["s"].diff(), line["z"].diff()).fillna(0)
        along, length = steps.cumsum().to_numpy(), steps.sum()
        if length < shortest:
            continue
        n = max(1, round(length / spacing))
        targets = (np.arange(n) + 0.5) * length / n
        kept.append(line.iloc[[np.abs(along - t).argmin() for t in targets]])
    return pd.concat(kept)

surface_points = thin(drawn, spacing=500, shortest=300)
cells = [surface_points["section"], surface_points["s"] // 3000,
         surface_points["z"] // 1000]
orientations = []
for _, cell in surface_points.dropna().groupby(cells):
    agreement = cell["n_s"] * cell["n_s"].mean() + cell["n_z"] * cell["n_z"].mean()
    orientations.append(cell.loc[[agreement.idxmax()]])
orientations = pd.concat(orientations)

folder = Path(tempfile.mkdtemp(prefix="swissjura_"))
(folder / "sections").mkdir()
names = [(short, *rest) for short, rest in sections["21"].fault_names.items()]
pd.DataFrame(names, columns=["abbr", "name", "kind"]).to_csv(
    folder / "fault_names.csv", index=False)

for number, section in sections.items():
    lines = [{"geometry": geometry.mapping(fault["geom"]),
              "properties": {"kind": "fault", "id": f"{number}_{i}",
                             "abbr": fault["abbr"], "fault_kind": fault["kind"]}}
             for i, fault in enumerate(section.faults)]
    content = {"trace_lv95": section.georef.trace, "features": lines}
    (folder / "sections" / f"{section.name}.geojson").write_text(json.dumps(content))

THRUSTS = ["MR", "MT", "MTr", "MRr"]
_, _, chains = group_faults(folder)
rows = [(name[-2:], chain.cid, chain.group, s, z)
        for name, found in chains.items() for chain in found if chain.group in THRUSTS
        for s, z in chain.s_z]
faults = pd.DataFrame(rows, columns=["section", "line", "unit", "s", "z"])

def add_poles(line):
    """Dip and upward normal of a fault line, in the plane of the section."""
    ds = line["s"].shift(-2) - line["s"].shift(2)
    dz = line["z"].shift(-2) - line["z"].shift(2)
    length = np.hypot(ds, dz) * np.where(ds < 0, -1, 1)
    return line.assign(n_s=-dz / length, n_z=ds / length,
                       dip=np.degrees(np.arctan2(dz.abs(), ds.abs())))

faults = pd.concat([add_poles(line) for _, line in faults.groupby("line", sort=False)])

deep_flat = (faults["unit"] == "MR") & (faults["z"] < -1700) & (faults["dip"] < 15)
faults = faults[~deep_flat]
fault_points = thin(faults, spacing=1000, shortest=100)
fault_orientations = thin(faults.dropna(), spacing=3000, shortest=300)
fault_points, fault_orientations = [
    pd.concat([t, t[t["unit"] == "MT"].assign(z=lambda moved: moved["z"] - 10_000)])
    for t in (fault_points, fault_orientations)]

main = sections["21"].georef
along = np.array(main.direction)
axes = np.column_stack([along, [-along[1], along[0]]])

def to_model(table):
    """Model coordinates (x, y, z) of the points of a table."""
    xyz = np.empty((len(table), 3))
    for number, section in sections.items():
        here = (table["section"] == number).to_numpy()
        east, north, z = section.georef.sz_to_xyz(table["s"][here], table["z"][here])
        xyz[here, :2] = (np.column_stack([east, north]) - main.trace[0]) @ axes
        xyz[here, 2] = z
    return xyz

def pole_to_model(table):
    """Pole vectors of a table, from the plane of the section to model axes."""
    direction = np.array([sections[number].georef.direction @ axes
                          for number in table["section"]])
    return np.column_stack([direction * table[["n_s"]].to_numpy(), table["n_z"]])

try:
    import torch  # optional: only used to find a GPU
    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False
backends = gp.data.AvailableBackends
engine_config = gp.data.GemPyEngineConfig(
    backend=backends.PYTORCH if use_gpu else backends.numpy,
    use_gpu=use_gpu, dtype="float64")


# sphinx_gallery_end_ignore
all_points = thin(drawn, spacing=500, shortest=300)
few_points = thin(drawn, spacing=2000, shortest=300)
pd.Series({"drawn": len(drawn), "every 500 m": len(all_points),
           "every 2 km": len(few_points)}, name="points").to_frame()

# %%
# The smooth model
# ----------------
# ``build`` makes a model from any set of sections and points. Four thrusts offset the
# folded cover, but not the layers below the detachment. The Mont Tendre thrust (MT) ends at
# the main thrust (MR); :ref:`sphx_glr_examples_real_Swiss_Jura.py` shows how. The kernel
# range is the distance over which a point influences the model.

# %%
def make_tables(numbers, points):
    """GemPy tables with the points and dips of some of the sections."""
    ids = {name: i for i, name in enumerate(THRUSTS + units[:-1])}
    points, dips = [pd.concat([t[t["section"].isin(numbers)] for t in tables])
                    for tables in ((fault_points, points),
                                   (fault_orientations, orientations))]
    return (gp.data.SurfacePointsTable.from_arrays(
                *to_model(points).T, names=points["unit"].to_numpy(str),
                name_id_map=ids),
            gp.data.OrientationsTable.from_arrays(
                *to_model(dips).T, *pole_to_model(dips).T,
                names=dips["unit"].to_numpy(str), name_id_map=ids))


# %%
def build(numbers, points, reach):
    """A model from some of the sections."""
    model = gp.create_geomodel(
        project_name="Micro points", extent=[-300, 22300, -1300, 1300, -4000, 2500],
        structural_frame=gp.data.StructuralFrame.from_data_tables(
            *make_tables(numbers, points)))
    set_groups(model)
    model.update_transform()  # the same scale in all directions
    options = model.interpolation_options
    options.kernel_options.range = reach
    options.evaluation_options.mesh_extraction = False
    options.evaluation_options.evaluation_chunk_size = 5_000_000
    return model


# %%
def set_groups(model):
    """Four thrusts that offset the cover, but not the layers below it."""
    gp.map_stack_to_surfaces(model, {
        **{f"Thrust {name}": [name] for name in THRUSTS},
        "Cover": units[:6], "Below detachment": units[6:8]})
    gp.set_is_fault(model, [f"Thrust {name}" for name in THRUSTS])
    frame = model.structural_frame
    for name in THRUSTS:
        thrust = frame.get_group_by_name(f"Thrust {name}")
        thrust.fault_relations = [frame.get_group_by_name("Cover")]
    main_thrust = frame.get_group_by_name("Thrust MR")  # it also stops MT
    main_thrust.fault_relations = [frame.get_group_by_name("Thrust MT"),
                                   frame.get_group_by_name("Cover")]


# %%
# How far each contact reaches
# ----------------------------
# A micro point is a contact with its own reach, written as a 4 x 4 matrix: the first
# three columns are the axes of an ellipsoid, the last one is the position. We take the
# drawn contacts every 600 m and choose the reach with three simple rules:
#
# * **along the section and in depth:** 1200 m, twice the distance between the points;
# * **across the sections:** 2500 m, so that a contact also counts for the next section, 1 km
#   away. Folds and thrusts run in this direction, so the geology changes slowly;
# * **near a thrust:** not further than the thrust. Micro points do not know about faults and
#   would pull on the layers at the other side.

# %%
def distance_to_thrust(points):
    """Distance from each point to the nearest thrust on its section."""
    distance = pd.Series(np.inf, index=range(len(points)))
    for number in points["section"].unique():
        lines = [line[["s", "z"]].to_numpy()
                 for _, line in faults[faults["section"] == number].groupby("line")]
        here = (points["section"] == number).to_numpy()
        distance[here] = shapely.distance(
            geometry.MultiLineString(lines),
            shapely.points(points.loc[here, ["s", "z"]].to_numpy()))
    return distance.to_numpy()


# %%
# Contacts that are already surface points are left out: two points at the same place make the
# fit unstable.

# %%
def choose_micro_points(spacing, reach):
    """Contacts at a given spacing, each with a reach that stops at the next thrust."""
    points = thin(drawn, spacing=spacing, shortest=0)
    points = points[points["unit"].isin(units[:-1])
                    & ~points.index.isin(few_points.index)].reset_index(drop=True)
    points["reach"] = distance_to_thrust(points).clip(60, reach)
    return points


micro = choose_micro_points(spacing=600, reach=1200)
near = (micro["reach"] < 1200).sum()
print(len(micro), "micro points,", near, "of them near a thrust")


# %%
def add_micro_points(model, numbers, points=micro, across=2500):
    """Give the model the micro points of some of the sections."""
    here = points[points["section"].isin(numbers)]
    frame = model.structural_frame
    for name, mine in here.groupby("unit"):
        matrices = np.tile(np.eye(4), (len(mine), 1, 1))
        matrices[:, [0, 2], [0, 2]] = mine[["reach", "reach"]]
        matrices[:, 1, 1] = across
        matrices[:, :3, 3] = to_model(mine)
        table = gp.data.MicroPointsTable.from_transforms(
            matrices, name, name_id_map=frame.element_name_id_map)
        frame.get_element_by_name(name).micro_points = table
    model.interpolation_options.micro_options.enabled = True
    model.interpolation_options.micro_options.align_to_macro = False
    return model


# %%
# Where the points are
# --------------------
# The three sections in 3D, stretched six times across. **Black balls** are the surface
# points: they make the smooth model. **Red dots** are the micro points. The grey net is the reach
# of one of them, on Section 21 in the middle. It covers the same layer on the two other
# sections.

# %%

# sphinx_gallery_start_ignore


def points_figure(plotter):
    stretch = [1, 6, 1]
    for number, section in sections.items():
        for table, colour, width in ((drawn, "#b9b9b9", 2), (faults, "#444444", 4)):
            for _, line in table[table["section"] == number].groupby("line"):
                if len(line) > 1:
                    plotter.add_mesh(pv.lines_from_points(to_model(line) * stretch),
                                     color=colour, line_width=width)
        x, y, z = to_model(pd.DataFrame({"section": [number], "s": [0], "z": [2600]}))[0]
        plotter.add_point_labels([[x, 6 * y, z]], [f"Section {number}"], font_size=16,
                                 shape=None, show_points=False, text_color="black",
                                 always_visible=True)
    dots = dict(render_points_as_spheres=True)
    plotter.add_mesh(pv.PolyData(to_model(micro) * stretch), color="#e2231a",
                     point_size=6, **dots)
    plotter.add_mesh(pv.PolyData(to_model(few_points) * stretch), color="black",
                     point_size=11, **dots)
    middle = micro[(micro["section"] == "21") & (micro["unit"] == "Dogger")
                   & (micro["reach"] == 1200)]
    chosen = middle.iloc[[(middle["s"] - 16500).abs().argmin()]]
    net = pv.Sphere(radius=1.0, theta_resolution=30, phi_resolution=17)
    net.points = (net.points * [1200, 2500, 1200] + to_model(chosen)) * stretch
    plotter.add_mesh(net, color="#333333", style="wireframe", opacity=0.35)
    plotter.camera_position = [(2000, -34000, 26000), (10800, 0, -1500), (0, 0, 1)]
    plotter.camera.zoom(1.25)


# sphinx_gallery_end_ignore
plotter = pv.Plotter()
points_figure(plotter)
plotter.show()

# %%
# ``align_to_macro`` would turn every ellipsoid to the local layering. We switch it off. Our
# ellipsoids have a meaning in map directions, and with so many of them turned
# in different directions GemPy warned that the fit is not valid, and the model was useless.
#
# The effect on one section
# -------------------------
# We compare the two models with the drawing of Section 21. The black lines are the drawn
# contacts, the red lines the thrusts. The points are drawn too: black balls for surface
# points, small red dots for micro points.

# %%
sections_used = ["20", "21", "22"]
smooth = build(sections_used, few_points, reach=1.7)
detailed = add_micro_points(build(sections_used, few_points, reach=1.7), sections_used)

s, z = np.meshgrid(np.arange(50, 16000, 100), np.arange(-3000, 2000, 50))
plane = np.column_stack([s.ravel(), np.zeros(s.size), z.ravel()])


def unit_at(model, xyz):
    """Number of the unit at each point: 0 is Molasse, 8 is Buntsandstein."""
    ids = np.rint(gp.compute_model_at(model, xyz, engine_config)).astype(int)
    return ids - 1 - len(THRUSTS)


pictures = {"Surface points every 2 km": unit_at(smooth, plane),
            "The same with micro points": unit_at(detailed, plane)}

# sphinx_gallery_start_ignore
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

COLOURS = ["#fde1ae", "#bccb9d", "#a4d4e0", "#c4c4b8", "#c8ad7b", "#c4aed0", "#f9bca4",
           "#f99c2c", "#bf875b"]


def section_figure():
    fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for ax, (title, ids) in zip(axs, pictures.items()):
        ax.imshow(ids.reshape(s.shape), origin="lower", cmap=ListedColormap(COLOURS),
                  vmin=-0.5, vmax=8.5, extent=(0, 16000, -3025, 1975),
                  interpolation="nearest")
        for table, style in ((drawn, dict(color="black", lw=0.8)),
                             (faults, dict(color="#c1121f", lw=1.4))):
            for _, line in table[table["section"] == "21"].groupby("line"):
                ax.plot(line["s"], line["z"], **style)
        if ax is axs[1]:
            dots = micro[micro["section"] == "21"]
            ax.plot(dots["s"], dots["z"], ".", color="#e2231a", ms=4)
        balls = few_points[few_points["section"] == "21"]
        ax.plot(balls["s"], balls["z"], "o", color="black", ms=6)
        ax.set(title=title, ylabel="elevation (m)", xlim=(0, 16000), ylim=(-3000, 1950))
        ax.grid(False)
    axs[1].set_xlabel("distance along the section (m)")
    fig.legend(handles=[Patch(color=c, label=u) for c, u in zip(COLOURS, units)],
               loc="outside lower center", ncols=5, frameon=False)


# sphinx_gallery_end_ignore

# %%
section_figure()
plt.show()

# %%
# The upper model gets the large folds right, but its layers miss the lines by 100 m or more
# where the folds are tight. In the lower model the colours change
# where the lines are, also in the small folds.
#
# It is not perfect. Near 3 km a small patch of the wrong unit remains, mostly above today's
# ground: the drawing has more small thrusts there than our model. Near 10 km, just above
# the main thrust, a layer makes a small step where the drawn contact has a gap.
#
# **Patches like these are a message about the model.** Our first version had many more. The
# reason was not the micro points: the Mont Tendre thrust did not stop at the main thrust, and a
# thrust near 3 km was missing. So when you see odd patches, look at the faults first.

# %%
# Is it also right between the sections?
# --------------------------------------
# A close fit proves little: the micro points were put on those lines. So we leave each
# section out in turn, predict it from the other two, and measure two things:
#
# * **contacts:** the share of drawn contacts with the right unit 30 m to either side;
# * **area:** the share of the drawn section, below today's ground, with the right unit.

# %%
number_of = {unit: i for i, unit in enumerate(units)}
tests = {}
for number, section in sections.items():
    marks = drawn[drawn["section"] == number].dropna().sample(500, random_state=0)
    step = 30 * pole_to_model(marks)
    grid = np.meshgrid(np.arange(50, section.georef.length, 300),
                       np.arange(-3500, 2000, 100))
    area = pd.DataFrame({"section": number, "s": grid[0].ravel(), "z": grid[1].ravel()})
    ground = ~shapely.contains_xy(section.eroded_mask.buffer(5), area["s"], area["z"])
    for formation, shape in section.units.items():
        inside = ground & shapely.contains_xy(shape, area["s"], area["z"])
        area.loc[inside, "unit"] = number_of[unit_of[formation]]
    marks_xyz = to_model(marks)
    tests[number] = marks_xyz + step, marks_xyz - step, marks, area.dropna()


# %%
def score(model, number):
    """Contacts and area with the right unit on one section, in %."""
    above, below, marks, area = tests[number]
    found = unit_at(model, np.vstack([above, below, to_model(area)]))
    over, under, inside = np.split(found, [len(above), 2 * len(above)])
    hit = ((over == marks["unit"].map(number_of).to_numpy())
           & (under == marks["unit_below"].map(number_of).to_numpy()))
    return 100 * hit.mean(), 100 * (inside == area["unit"].to_numpy()).mean()


# %%
# Four models take the test. The first is built like the one on the page about leaving a
# section out: contacts every 500 m as surface points, and a short range. The third has micro points
# that are round in plan, with 1200 m across the sections instead of 2500 m.

# %%
RECIPES = {
    "surface points every 500 m": lambda use: build(use, all_points, reach=0.5),
    "surface points every 2 km": lambda use: build(use, few_points, reach=1.7),
    "+ micro points, 1200 m across": lambda use: add_micro_points(
        build(use, few_points, reach=1.7), use, across=1200),
    "+ micro points, 2500 m across": lambda use: add_micro_points(
        build(use, few_points, reach=1.7), use),
}

# %%
rows = {}
for title, recipe in RECIPES.items():
    results = {}
    for left_out in sections_used:
        model = recipe([number for number in sections_used if number != left_out])
        contacts_hit, area_right = score(model, left_out)
        results["contacts (%)", f"Section {left_out}"] = contacts_hit
        results["area (%)", f"Section {left_out}"] = area_right
    rows[title] = results
table = pd.DataFrame(rows).T
table[["contacts (%)", "area (%)"]].round().astype(int)

# %%
# The last row is the best one for every section and for both measures. Compared with surface
# points alone (first row), about a quarter of the wrong area is gone.
#
# Compare the last two rows as well. They have the same points, and only the reach across the
# sections is different. The gain on Section 21 comes almost only from the longer reach: 1200 m
# is not enough to get from one section to the next. So the shape of the reach matters as
# much as the points, and it has to come from the geology.
#
# How many are enough?
# --------------------
# We repeat the test with three times more micro points, and with half as many.

# %%
CHOICES = {"every 200 m": (200, 800), "every 600 m": (600, 1200),
           "every 1200 m": (1200, 1200)}

rows = {}
for title, (spacing, reach) in CHOICES.items():
    points = choose_micro_points(spacing, reach)
    rows[title] = {"micro points": len(points)}
    for left_out in sections_used:
        use = [number for number in sections_used if number != left_out]
        model = add_micro_points(build(use, few_points, reach=1.7), use, points)
        rows[title][f"Section {left_out}, contacts (%)"] = score(model, left_out)[0]
pd.DataFrame(rows).T.round().astype(int)

# %%
# Three times more points predict the left-out sections no better. With half as many, the
# prediction gets worse. So every 600 m is enough here. More points do follow the drawing more
# closely on the sections that the model has seen, but that is the easy part. Begin with few
# micro points, and add more only while the test improves.
#
# A fair remark: surface points alone can use the same idea. If the whole model is squeezed
# across the sections, so that they lie closer together, it gets about the same area right in our
# tests (88%, 93% and 88%). It hits more contacts on Section 21 (72%), but fewer on the outer
# sections (40% and 35%). So most of the gain comes from telling GemPy in which direction the
# geology continues. Micro points let you say this for each contact, and they leave the
# smooth model as it is.
#
# When to use micro points
# ------------------------
# * **Use them** when you have many contacts and the large structure is already right: dense
#   picks on sections, horizons from seismic data, closely spaced wells.
# * **Fix the smooth model first** if it has the wrong structure. A missing fault stays missing.
# * **Choose the reach from the geology:** about twice the distance between the points,
#   longer in the direction in which the structure continues, and not across a fault.
# * **Look at a picture** as well as at the score. Patches near faults hardly change the score.
# * **Know the limits.** The feature is still *alpha*. Some tools do not accept a model with micro
#   points; :ref:`sphx_glr_tutorials_b_fundamentals_g07_micro_anisotropy.py` lists them.
#
# These results come from three sections of one area. Before you trust the same settings in
# another area, repeat the test there.

# %%
# Where to go next
# ----------------
# * The full Swiss Jura model, with a 3D view:
#   :ref:`sphx_glr_examples_real_Swiss_Jura.py`.
# * The same kind of test with wells:
#   :ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`.
# * When a unit changes thickness between sections:
#   :ref:`sphx_glr_how_to_structures_j10_units_that_change_thickness.py`.

# %%
# Built with
# ^^^^^^^^^^
# The package versions this page was generated with.

# %%
from importlib.metadata import PackageNotFoundError, version


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


packages = ("gempy", "gempy_engine", "pandas", "pooch", "pymupdf", "pyvista", "shapely")
pd.Series({name: installed_version(name) for name in packages}, name="version")
