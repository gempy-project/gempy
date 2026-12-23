"""
Swiss Jura Fold-and-Thrust Belt, Switzerland
============================================

Three published cross-sections of the Jura mountains, turned into a 3D model

The Federal Office of Topography swisstopo publishes its 3D model of the Swiss Jura,
swissJURA3D, as a set of parallel cross-sections. This page downloads three neighbouring
sections, reads the contacts and thrusts from the drawings, builds a GemPy model from
them and measures how closely the model follows the original.

.. card:: Requirements

   :bdg-warning:`alpha` :bdg-secondary-line:`runs in about 40 s on a CPU, faster on a GPU`

   .. code-block:: bash

      pip install gempy matplotlib pandas pooch pymupdf pyvista shapely
      git clone --depth 1 https://github.com/gempy-project/gempy gempy-examples
      export PYTHONPATH="$PWD/gempy-examples/examples/helpers"

   **Beyond core GemPy:** ``swissjura3d`` (reads the section sheets), ``pymupdf`` and
   ``shapely`` (used by it), ``pooch`` (downloads the sheets), ``matplotlib``,
   ``pandas``, ``pyvista``. ``torch`` is optional: the page uses a GPU when it finds one.

.. admonition:: Whose data and whose work this is
   :class: important

   **Data:** swissJURA3D, © Federal Office of Topography swisstopo. The sections are not
   part of GemPy: this page downloads them from swisstopo when it runs. They are free to
   use under the `swisstopo terms of use <https://www.swisstopo.admin.ch/ogd-conditions>`_,
   which require naming the source. The sheets state that the sections are
   *interpretations*, and swisstopo does not guarantee that they are correct at any point.

   **Method:** Florian Wellmann wrote the ``swissjura3d`` code that reads the sheets and
   found out how to group the units and thrusts, in the project *swissjura3d-gempy*. This
   page is a shortened version of that work; the micro points are our addition.

   The GemPy model below is not a swisstopo product.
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
import pymupdf
import pyvista as pv
import shapely
from matplotlib.colors import to_hex
from swissjura3d.faults import group_faults
from swissjura3d.pdfsection import contacts, parse_section, sample_contact

import gempy as gp

# sphinx_gallery_start_ignore
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

pooch.get_logger().setLevel("ERROR")

# keep the engine's progress messages off the page
import gempy.API.compute_API as _compute
import gempy.API.grid_API as _grid
import gempy_engine.modules.evaluator.generic_evaluator as _evaluator

for _module in (_compute, _grid, _evaluator):
    _module.print = lambda *args, **kwargs: None
# sphinx_gallery_end_ignore

# %%
# Download three sections from swisstopo
# --------------------------------------
# The 30 sections run from north-west to south-east, 1 km apart, between St-Cergue and
# Le Sentier. We take numbers 20, 21 and 22. The swisstopo map service gives the line of
# each section on the map in Swiss coordinates (LV95, in metres) and the address of its
# sheet, a PDF of about 1 MB.

# %%
SERVICE = ("https://api3.geo.admin.ch/rest/services/api/MapServer/find"
           "?layer=ch.swisstopo.geologie-swissjura3d_profile"
           "&searchField=profilnumm&searchText=swissJURA3D"
           "&returnGeometry=true&geometryFormat=geojson&sr=2056")

with urlopen(SERVICE, timeout=60) as response:
    found = json.load(response)["results"]
index = {item["properties"]["profilnumm"][-2:]: item for item in found}
print(len(index), "sections available from swisstopo")

# %%
# ``pooch`` stores each sheet in your cache folder and checks its hash. If swisstopo
# publishes a new edition, the page stops here instead of silently giving other numbers.

# %%
SHA256 = {
    "20": "dfa881cf3010ccaaea9119c462eacba224baae527d3161821ee962953bcd43d0",
    "21": "54922248374489e00cab905aff35d7ee666af0eaf49d316ec8b8af8d3d5ce371",
    "22": "d21cc3b97c47d0b21a47f7c409564dfe38c8bcc409a8fce9fea02b947073919e",
}
sheets = {number: pooch.retrieve(index[number]["properties"]["link_profi"],
                                 known_hash=f"sha256:{digest}")
          for number, digest in SHA256.items()}

# %%
# Read the drawings
# -----------------
# The sheets are vector drawings: every formation is a coloured polygon and every fault a
# coloured line. ``parse_section`` finds the axes, the legend, the polygons and the faults,
# and converts them to metres: ``s`` is the distance along the section from its
# north-western end, ``z`` the elevation above sea level.

# %%
sections = {}
for number, pdf in sheets.items():
    line = index[number]["geometry"]["coordinates"][0]
    ends = tuple(line[0]), tuple(line[-1])
    sections[number] = parse_section(pdf, f"Section_{number}", ends)

pd.DataFrame({number: {"length (m)": round(section.georef.length),
                       "formations": len(section.units),
                       "fault lines": len(section.faults)}
              for number, section in sections.items()}).T


# %%
# This is Section 21 as swisstopo published it, cut out of the sheet and placed on the
# axes. Flat layers lie in the south-east, below the Swiss Plateau. To the north-west the
# same layers are folded, and from 0 to about 14 km they appear twice, one stack on top of
# the other: the upper stack was pushed over the lower one along the Mont Risoux thrust
# (MR). Pale colours above the ground surface are layers that erosion has removed.

# %%
def sheet_image(number):
    """The drawing of one section, and its extent in (s, z) metres."""
    frame = sections[number].georef
    top = frame.y_top - 30
    window = pymupdf.Rect(frame.x_left, top, frame.x_right, frame.y_bottom)
    pixels = pymupdf.open(sheets[number])[0].get_pixmap(dpi=250, clip=window)
    image = np.frombuffer(pixels.samples, np.uint8)
    image = image.reshape(pixels.height, pixels.width, pixels.n)[..., :3]
    elevation = [frame.z0 + frame.dz_dy * y for y in (frame.y_bottom, top)]
    return image, (0, frame.length, *elevation)


# %%
image, image_extent = sheet_image("21")
# sphinx_gallery_start_ignore
plt.figure(figsize=(11, 3.9))
# sphinx_gallery_end_ignore
plt.imshow(image, extent=image_extent)
plt.xlabel("distance along the section (m)")
plt.ylabel("elevation (m)")
plt.title("swissJURA3D Section 21, © swisstopo")
plt.show()

# %%
# From 17 formations to 9 model units
# -----------------------------------
# The legend has 17 formations. Many are thin and run parallel to their neighbours, so we
# merge them into nine units. The numbers say how many formations of the legend, from young
# to old, go into each unit. The oldest unit has no base in the drawings, so it becomes the
# basement of the model.

# %%
FORMATIONS_PER_UNIT = {"Molasse": 1, "Cretaceous": 2, "Upper Malm": 3, "Lower Malm": 4,
                       "Dogger": 3, "Lias": 1, "Keuper": 1, "Muschelkalk": 1,
                       "Buntsandstein": 1}
units = list(FORMATIONS_PER_UNIT)
legend = sections["21"].legend
formations = [name for name, _ in legend]
unit_of = dict(zip(formations, np.repeat(units, list(FORMATIONS_PER_UNIT.values()))))
pd.Series(unit_of, name="model unit").rename_axis("formation").to_frame()

# %%
# Contacts
# --------
# A contact is the line shared by two polygons. We put a point on it every 100 m, with the
# direction that points into the younger unit (``n_s``, ``n_z``), measured in the plane of the
# section. Contacts within 40 m of a fault are left out, and so are contacts inside a model
# unit. GemPy expects a surface point at the *base* of its unit, so each point takes the
# name of the younger unit.

# %%
rows = []
for number, section in sections.items():
    for i, (above, below, line) in enumerate(contacts(section)):
        for point in sample_contact(section, above, below, line, spacing=100):
            rows.append((number, i, unit_of[above], unit_of[below], *point))
drawn = pd.DataFrame(rows, columns=["section", "line", "unit", "unit_below",
                                    "s", "z", "n_s", "n_z"])
drawn = drawn[drawn["unit"] != drawn["unit_below"]]
print(len(drawn), "points on the contacts between model units")


# %%
# That is more than a smooth model needs. We use the contacts in two steps. One point about
# every 2 km makes a smooth model with the large structures. Some of the others come in
# later as *micro points*, which bend this model locally. ``thin`` picks evenly spaced points
# and drops contacts that are too short.

# %%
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


surface_points = thin(drawn, spacing=2000, shortest=300)

# %%
# Orientations stay sparse on purpose: one for every 3 km along the section and 1 km of
# depth. The dip seen in a section is an *apparent* dip. It carries no information about
# the direction across the section, and Wellmann's tests show that adding many of them makes
# the model worse. We look at a point every 500 m and take, in each cell, the orientation
# closest to the average.

# %%
candidates = thin(drawn, spacing=500, shortest=300).dropna()
cells = [candidates["section"], candidates["s"] // 3000, candidates["z"] // 1000]
orientations = []
for _, cell in candidates.groupby(cells):
    agreement = cell["n_s"] * cell["n_s"].mean() + cell["n_z"] * cell["n_z"].mean()
    orientations.append(cell.loc[[agreement.idxmax()]])
orientations = pd.concat(orientations)
print(len(surface_points), "surface points and", len(orientations), "orientations")

# %%
# Thrusts
# -------
# On each sheet a fault is drawn in pieces, and only one piece carries the name.
# ``group_faults`` joins the pieces and matches them between neighbouring sections. It reads
# the fault lines from files, so we write them to a temporary folder first.

# %%
folder = Path(tempfile.mkdtemp(prefix="swissjura_"))
(folder / "sections").mkdir()
names = [(short, *rest) for short, rest in sections["21"].fault_names.items()]
pd.DataFrame(names, columns=["abbr", "name", "kind"]).to_csv(
    folder / "fault_names.csv", index=False)

for number, section in sections.items():
    lines = [{"geometry": shapely.geometry.mapping(fault["geom"]),
              "properties": {"kind": "fault", "id": f"{number}_{i}",
                             "abbr": fault["abbr"], "fault_kind": fault["kind"]}}
             for i, fault in enumerate(section.faults)]
    content = {"trace_lv95": section.georef.trace, "features": lines}
    (folder / "sections" / f"{section.name}.geojson").write_text(json.dumps(content))

# %%
# The sections contain more than a dozen named faults. Four are enough for a first model:
# the Mont Risoux thrust (MR), which repeats the whole stack, the Mont Tendre thrust (MT), and
# a back-thrust of each (MRr and MTr). Back-thrusts dip the other way.

# %%
THRUSTS = ["MR", "MT", "MTr", "MRr"]
_, _, chains = group_faults(folder)
rows = [(name[-2:], chain.cid, chain.group, s, z)
        for name, found in chains.items() for chain in found if chain.group in THRUSTS
        for s, z in chain.s_z]
faults = pd.DataFrame(rows, columns=["section", "line", "unit", "s", "z"])
depths = faults.groupby(["unit", "section"])["z"].agg(["min", "max"])
depths.round().astype(int).unstack()


# %%
# Every fault needs orientations as well. We take them from the drawn line itself: the
# direction from two points before to two points after, turned by 90° so that it points up.

# %%
def add_poles(line):
    """Dip and upward normal of a fault line, in the plane of the section."""
    ds = line["s"].shift(-2) - line["s"].shift(2)
    dz = line["z"].shift(-2) - line["z"].shift(2)
    length = np.hypot(ds, dz) * np.where(ds < 0, -1, 1)
    return line.assign(n_s=-dz / length, n_z=ds / length,
                       dip=np.degrees(np.arctan2(dz.abs(), ds.abs())))


faults = pd.concat([add_poles(line) for _, line in faults.groupby("line", sort=False)])

# %%
# At depth the Mont Risoux thrust flattens and joins the basal detachment, the weak layer in
# the Keuper on which the whole mountain belt moved. A fault in GemPy is one surface that cuts
# through its whole fault block. If we kept the flat part, it would cut the layers above
# the detachment a second time. So we keep only the ramp, the inclined part.

# %%
deep_flat = (faults["unit"] == "MR") & (faults["z"] < -1700) & (faults["dip"] < 15)
faults = faults[~deep_flat]
fault_points = thin(faults, spacing=1000, shortest=100)
fault_orientations = thin(faults.dropna(), spacing=3000, shortest=300)
print(len(fault_points), "fault points and", len(fault_orientations), "orientations")

# %%
# In the drawing the Mont Tendre thrust ends at the Mont Risoux thrust. In GemPy a fault goes on
# until something stops it, and would cut the layers below as well. The trick from
# :ref:`sphx_glr_how_to_structures_h08_fault_networks.py` stops it: the main thrust offsets
# the other one so far that its continuation lies outside the model. For this we add a copy
# of its points 10 km deeper. They are a device for the model, not geology.

# %%
fault_points, fault_orientations = [
    pd.concat([t, t[t["unit"] == "MT"].assign(z=lambda moved: moved["z"] - 10_000)])
    for t in (fault_points, fault_orientations)]

# %%
# A model box along the sections
# ------------------------------
# The box of a GemPy model follows the coordinate axes, but the sections run diagonally over
# the map. We therefore turn the coordinates: ``x`` runs along Section 21 from its
# north-western end, ``y`` across the sections and ``z`` stays the elevation. Section 21
# lies at ``y = 0``, the two others about 1 km to each side.

# %%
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


# %%
# The orientations are turned in the same way:

# %%
def pole_to_model(table):
    """Pole vectors of a table, from the plane of the section to model axes."""
    direction = np.array([sections[number].georef.direction @ axes
                          for number in table["section"]])
    return np.column_stack([direction * table[["n_s"]].to_numpy(), table["n_z"]])


# %%
# Build the model
# ---------------
# The two tables share one list of names: thrusts first, then the units from young to old.

# %%
all_points = pd.concat([fault_points, surface_points])
all_poles = pd.concat([fault_orientations, orientations])
name_ids = {name: i for i, name in enumerate(THRUSTS + units[:-1])}

points_table = gp.data.SurfacePointsTable.from_arrays(
    *to_model(all_points).T, names=all_points["unit"].to_numpy(str),
    name_id_map=name_ids)
poles_table = gp.data.OrientationsTable.from_arrays(
    *to_model(all_poles).T, *pole_to_model(all_poles).T,
    names=all_poles["unit"].to_numpy(str), name_id_map=name_ids)

# %%
corners = to_model(pd.concat([drawn, faults]))
low, high = corners.min(axis=0) - 300, corners.max(axis=0) + 300

model = gp.create_geomodel(
    project_name="Swiss Jura",
    extent=np.column_stack([low, high]).ravel(),
    structural_frame=gp.data.StructuralFrame.from_data_tables(
        points_table, poles_table),
)

# %%
# The detachment runs inside the Keuper. Everything above it was folded and thrust, and
# everything below stayed in place. The model says the same with two groups: the *cover*
# down to the base of the Lias, which the thrusts offset, and the layers *below the
# detachment*, which they do not. The detachment itself is not a surface of the model.

# %%
cover, below_detachment = units[:6], units[6:8]
gp.map_stack_to_surfaces(model, {
    **{f"Thrust {name}": [name] for name in THRUSTS},
    "Cover": cover,
    "Below detachment": below_detachment,
})
gp.set_is_fault(model, [f"Thrust {name}" for name in THRUSTS])
frame = model.structural_frame
for name in THRUSTS:
    thrust = frame.get_group_by_name(f"Thrust {name}")
    thrust.fault_relations = [frame.get_group_by_name("Cover")]
main_thrust = frame.get_group_by_name("Thrust MR")
main_thrust.fault_relations = [frame.get_group_by_name("Thrust MT"),
                               frame.get_group_by_name("Cover")]

# %%
# Each unit gets the swisstopo colour of its middle formation, so that the model can be
# compared with the sheet.

# %%
colours = {}
for unit in units:
    members = [rgb for formation, rgb in legend if unit_of[formation] == unit]
    colours[unit] = to_hex(members[(len(members) - 1) // 2])

for unit in units[:-1]:
    frame.get_element_by_name(unit).color = colours[unit]
frame.basement_color = colours["Buntsandstein"]
frame

# %%
# One setting matters here. GemPy scales the coordinates before it computes, and by default it
# stretches the short side of a long, narrow box. Here that would push the three sections four
# times further apart, so that they hardly influence each other. ``update_transform``
# goes back to the same scale in all directions.
# :ref:`sphx_glr_how_to_questions_j10_leave_out_a_section.py` measures the difference.

# %%
model.update_transform()

# %%
# We only ask for units at points and not for surface meshes, so meshing is off.

# %%
options = model.interpolation_options
options.evaluation_options.mesh_extraction = False
options.evaluation_options.evaluation_chunk_size = 5_000_000

try:
    import torch  # optional: only used to find a GPU
    use_gpu = torch.cuda.is_available()
except ImportError:
    use_gpu = False
backends = gp.data.AvailableBackends
engine_config = gp.data.GemPyEngineConfig(
    backend=backends.PYTORCH if use_gpu else backends.numpy,
    use_gpu=use_gpu, dtype="float64")

# %%
# Add the detail
# --------------
# Now more of the contacts, one every 600 m. Each becomes a micro point with its own reach:
# 1200 m along the section and in depth, and 2500 m across, because the folds continue from one
# section to the next. Close to a thrust the reach is shorter, so that a contact does
# not pull on the layers at the other side.

# %%
micro = thin(drawn, spacing=600, shortest=0)
micro = micro[micro["unit"].isin(units[:-1])
              & ~micro.index.isin(surface_points.index)].reset_index(drop=True)
for number, lines in faults.groupby("section"):
    here = micro["section"] == number
    thrusts = [line[["s", "z"]].to_numpy() for _, line in lines.groupby("line")]
    to_thrust = shapely.distance(
        shapely.MultiLineString(thrusts),
        shapely.points(micro.loc[here, ["s", "z"]].to_numpy()))
    micro.loc[here, "reach"] = to_thrust.clip(60, 1200)

# %%
for unit, contacts_ in micro.groupby("unit"):
    matrices = np.tile(np.eye(4), (len(contacts_), 1, 1))
    matrices[:, [0, 2], [0, 2]] = contacts_[["reach", "reach"]]
    matrices[:, 1, 1] = 2500
    matrices[:, :3, 3] = to_model(contacts_)
    table = gp.data.MicroPointsTable.from_transforms(
        matrices, unit, name_id_map=frame.element_name_id_map)
    frame.get_element_by_name(unit).micro_points = table
options.micro_options.enabled = True
options.micro_options.align_to_macro = False
print(len(micro), "micro points")

# %%
# Micro points are an *alpha* feature.
# :ref:`sphx_glr_how_to_structures_k11_detail_with_micro_points.py` explains the choices made
# here and compares this model with simpler ones.
#
# Compute the model where we need it
# ----------------------------------
# We need the unit at two sets of points: a fine grid in the plane of Section 21, and points
# 30 m to either side of the drawn contacts on all three sections. ``compute_model_at``
# computes them in one run.

# %%
x, z = np.meshgrid(np.arange(60, main.length, 120), np.arange(-3570, 2400, 60))
section_grid = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])

checked = drawn.dropna().sample(1500, random_state=0)
step = 30 * pole_to_model(checked)
probes = [to_model(checked) + step, to_model(checked) - step]

points = np.vstack([section_grid, *probes])
ids = gp.compute_model_at(model, points, engine_config)
ids = np.rint(ids).astype(int)
print(len(points), "points computed")

# %%
# The result is a number for each point. Units are numbered from 1 in the order of the
# structural frame, thrusts included. We translate them to 0 (Molasse) to 8 (Buntsandstein).

# %%
names = [element.name for element in frame.structural_elements]
assert names == THRUSTS + units[:-1] + ["basement"]
unit_ids = ids - 1 - len(THRUSTS)
in_section, above, below = np.split(unit_ids, [x.size, x.size + len(checked)])

# sphinx_gallery_start_ignore
palette = ListedColormap([colours[unit] for unit in units])


def compare_figure():
    fig, axs = plt.subplots(2, 1, figsize=(11, 7.4), sharex=True, sharey=True)
    axs[0].imshow(image, extent=image_extent)
    axs[0].set_title("swissJURA3D Section 21, © swisstopo")
    axs[1].imshow(in_section.reshape(x.shape), origin="lower", cmap=palette, vmin=-0.5,
                  vmax=8.5, extent=(0, x.max() + 60, z.min() - 30, z.max() + 30),
                  interpolation="nearest")
    for table, style in ((drawn, dict(color="black", lw=0.7)),
                         (faults, dict(color="#c1121f", lw=1.4))):
        for _, line in table[table["section"] == "21"].groupby("line"):
            axs[1].plot(line["s"], line["z"], **style)
    axs[1].set_title("GemPy model (colours) with contacts and thrusts from the sheet "
                     "(lines)")
    axs[1].set_xlabel("distance along the section (m)")
    for ax in axs:
        ax.set(ylabel="elevation (m)", ylim=(-3600, 2400), xlim=(0, main.length))
        ax.grid(False)
    fig.legend(handles=[Patch(color=colours[unit], label=unit) for unit in units],
               loc="outside lower center", ncols=5, frameon=False)


# sphinx_gallery_end_ignore

# %%
# Compare it with the original
# ----------------------------
# In the lower picture the colours are the model. The black lines are the contacts of the
# sheet and the red lines its four thrusts. Where a black line follows a change of colour,
# the model agrees with the original.

# %%
compare_figure()
plt.show()

# %%
# To put a number on it we use the measure from Wellmann's project. A contact counts as *hit*
# if the model has the right unit both 30 m above and 30 m below it.

# %%
number_of = {unit: i for i, unit in enumerate(units)}
hit = ((above == checked["unit"].map(number_of).to_numpy())
       & (below == checked["unit_below"].map(number_of).to_numpy()))
score = pd.Series(hit).groupby(checked["unit"].to_numpy()).mean()[units[:-1]]
print(f"{hit.mean():.0%} of the drawn contacts are hit")
(100 * score).round().astype(int).rename("hit (%)").rename_axis("base of").to_frame()

# %%
# Most of the model follows the drawing closely, also in the small folds. The misses are close
# to faults, for two reasons:
#
# * We used four thrusts and left out the smaller ones. Near 3 km the sheet has several
#   more close to the surface. The model has to make folds out of them, which leaves a patch of
#   the wrong unit. Most of it lies above today's ground.
# * Near 10 km, just above the main thrust, the drawn contact has a gap. Nothing holds the
#   layer in place there, and it makes a small step.
#
# Two things the score does not say. It compares the model with an interpretation, not with
# the rock. It is also a *fit*: the model has seen these sections. Between sections it is less
# certain. When we left Section 21 out as a test, the model hit about 66% of its contacts.

# %%
# A block of the Jura in 3D
# -------------------------
# The sheets are three vertical planes. The model also fills the space between them. To see
# it we cut a block out of the model: Section 21 is the front, Section 22 lies just inside the
# back, and the top is today's ground surface. The sheets give us the ground: it is the
# upper edge of all layers that erosion has not removed.


# %%
def ground_level(section, distances):
    """Elevation of the ground along a section, from its drawing."""
    rock = shapely.unary_union(list(section.units.values()))
    rock = rock.difference(section.eroded_mask.buffer(5))
    return [rock.intersection(shapely.LineString([(s, -5000), (s, 5000)])).bounds[3]
            for s in distances]


x_block, y_block = np.arange(60, main.length, 120), np.linspace(0, high[1], 14)
profiles = []
for number in ("21", "22"):
    s = np.arange(30, sections[number].georef.length - 30, 60)
    line = to_model(pd.DataFrame({"section": number, "s": s,
                                  "z": ground_level(sections[number], s)}))
    profiles.append(np.interp(x_block, line[:, 0], line[:, 2]))

# %%
# Between the two sections the ground is interpolated. Each face of the block is a grid that
# follows the ground at its upper edge.

# %%
share = np.clip(y_block / 1000, 0, 1)[:, None]
ground = (1 - share) * profiles[0] + share * profiles[1]
x_top, y_top = np.meshgrid(x_block, y_block)


def wall(edge, rows):
    """A vertical face below one edge of the ground surface."""
    x_edge, y_edge, z_edge = x_top[edge], y_top[edge], ground[edge]
    z = np.linspace(-3570, z_edge, rows)
    return np.broadcast_to(x_edge, z.shape), np.broadcast_to(y_edge, z.shape), z


front, back = wall(np.s_[0, :], 90), wall(np.s_[-1, :], 45)
faces = [(x_top, y_top, ground), front, back,
         wall(np.s_[:, 0], 90), wall(np.s_[:, -1], 90)]

# %%
# One more run gives the unit at every point of the faces. We ask 10 m below the ground, so
# that the points of the top lie inside the rock.

# %%
points = np.vstack([np.column_stack([c.ravel() for c in face]) for face in faces])
points[:, 2] -= 10
block_ids = np.rint(gp.compute_model_at(model, points, engine_config)).astype(int)
block_ids = np.split(block_ids - 1 - len(THRUSTS),
                     np.cumsum([face[0].size for face in faces])[:-1])

# %%
# The thrusts continue in front of the block, up to Section 20. There we join the lines of
# the two sheets with a straight surface.


# %%
def ribbon(name, n=80):
    """Surface between the lines of one thrust on Sections 20 and 21."""
    sides = []
    for number in ("20", "21"):
        lines = faults[(faults["unit"] == name) & (faults["section"] == number)]
        longest = lines[lines["line"] == lines["line"].value_counts().idxmax()]
        xyz = to_model(longest.sort_values("s"))
        at = np.linspace(0, len(xyz) - 1, n)
        sides.append([np.interp(at, np.arange(len(xyz)), c) for c in xyz.T])
    return pv.StructuredGrid(*np.array(sides).transpose(1, 0, 2))


# %%
# The red bands are the thrusts. The top of the block is a geological map. The narrow
# yellow band on the left is Molasse, the youngest unit. It ends where the Mont Tendre
# thrust reaches the ground and brings up older layers. Open the *Interactive* tab to
# turn the block.

# %%
plotter = pv.Plotter()
for i, (face, face_ids) in enumerate(zip(faces, block_ids)):
    grid = pv.StructuredGrid(*face)
    grid["unit"] = face_ids.reshape(face[0].shape).ravel(order="F")
    plotter.add_mesh(grid, scalars="unit", cmap=[colours[unit] for unit in units],
                     clim=(-0.5, 8.5), lighting=(i == 0), ambient=0.5, diffuse=0.5,
                     show_scalar_bar=False)
for name in THRUSTS:
    plotter.add_mesh(ribbon(name), color="#c1121f", opacity=0.6)
plotter.camera_position = [(1500, -22000, 15000), (10500, 0, -900), (0, 0, 1)]
# sphinx_gallery_start_ignore
key = pv.PolyData([[11000.0, 600.0, -900.0]])     # an invisible point that carries the key
key["key"] = [0.0]
plotter.add_mesh(key, scalars="key", clim=(-0.5, 8.5), opacity=0.0, show_scalar_bar=False,
                 cmap=[colours[unit] for unit in reversed(units)])
plotter.add_scalar_bar(title="", n_labels=0, fmt=" ", vertical=True, label_font_size=14,
                       position_x=0.16, position_y=0.6, width=0.05, height=0.36)
list(plotter.scalar_bars.values())[-1].SetTextPositionToPrecedeScalarBar()
plotter.mapper.lookup_table.annotations = {
    float(i): unit for i, unit in enumerate(reversed(units))}
# sphinx_gallery_end_ignore
plotter.show()

# %%
# Where to go next
# ----------------
# * The same idea with sections you drew yourself:
#   :ref:`sphx_glr_how_to_data_f06_cross_sections_to_3d.py`.
# * How GemPy models thrusts, step by step:
#   :ref:`sphx_glr_how_to_structures_i09_thrusts.py`.
# * Why micro points help here, and how to choose their reach:
#   :ref:`sphx_glr_how_to_structures_k11_detail_with_micro_points.py`.
# * Leave a section out and predict it:
#   :ref:`sphx_glr_how_to_questions_j10_leave_out_a_section.py`.
# * When a unit changes thickness between sections:
#   :ref:`sphx_glr_how_to_structures_j10_units_that_change_thickness.py`.
#
# When you use or show results from this page, name both sources: *swissJURA3D,
# © Federal Office of Topography swisstopo*, and Florian Wellmann's *swissjura3d-gempy*.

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

# sphinx_gallery_thumbnail_number = 3
