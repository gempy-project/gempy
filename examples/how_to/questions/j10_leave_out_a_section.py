"""
Predict a Cross-Section You Left Out
====================================

A good fit does not mean a good prediction: test it with one of your own sections

A model built from parallel cross-sections matches those sections, because it was built from
them. What you want to know is how good it is *between* them. The test is simple: leave
one section out, build the model from the others, and compare its prediction with the
section you kept back. This page does it with three real sections of the Swiss Jura and uses
the result to choose two settings.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 1 min on a CPU, faster on a GPU`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy matplotlib pandas pooch pymupdf shapely
      git clone --depth 1 https://github.com/gempy-project/gempy gempy-examples
      export PYTHONPATH="$PWD/gempy-examples/examples/helpers"

   **Beyond core GemPy:** ``swissjura3d`` (reads the section sheets), ``pymupdf`` and
   ``shapely`` (used by it), ``pooch`` (downloads the sheets), ``matplotlib``,
   ``pandas``. ``torch`` is optional: the page uses a GPU when it finds one.

.. admonition:: Whose data and whose work this is
   :class: important

   **Data:** swissJURA3D, © Federal Office of Topography swisstopo, downloaded from
   swisstopo when the page runs and used under the `swisstopo terms of use
   <https://www.swisstopo.admin.ch/ogd-conditions>`_. The sections are interpretations,
   and the models on this page are not swisstopo products.

   **Method:** the code that reads the sheets and the idea of leaving out Section 21 are
   Florian Wellmann's, from the project *swissjura3d-gempy*.

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_examples_real_Swiss_Jura.py` explains each step of the data preparation,
   which is only summarised here.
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
from shapely import geometry
from swissjura3d.faults import group_faults
from swissjura3d.pdfsection import contacts, parse_section, sample_contact

import gempy as gp

# sphinx_gallery_start_ignore
pooch.get_logger().setLevel("ERROR")

# keep the engine's progress messages off the page
import gempy.API.compute_API as _compute
import gempy.API.grid_API as _grid
import gempy_engine.modules.evaluator.generic_evaluator as _evaluator

for _module in (_compute, _grid, _evaluator):
    _module.print = lambda *args, **kwargs: None
# sphinx_gallery_end_ignore

# %%
# Three sections, 1 km apart
# --------------------------
# Sections 20, 21 and 22 of swissJURA3D are parallel. We download them and read the
# drawings: contacts between nine units, and three thrusts. ``s`` is the distance along a
# section and ``z`` the elevation, both in metres.

# %%
SERVICE = ("https://api3.geo.admin.ch/rest/services/api/MapServer/find"
           "?layer=ch.swisstopo.geologie-swissjura3d_profile"
           "&searchField=profilnumm&searchText=swissJURA3D"
           "&returnGeometry=true&geometryFormat=geojson&sr=2056")

with urlopen(SERVICE, timeout=60) as response:
    found = json.load(response)["results"]
index = {item["properties"]["profilnumm"][-2:]: item for item in found}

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
sections = {}
for number, pdf in sheets.items():
    line = index[number]["geometry"]["coordinates"][0]
    ends = tuple(line[0]), tuple(line[-1])
    sections[number] = parse_section(pdf, f"Section_{number}", ends)

# %%
# The 17 formations of the legend become nine units. ``drawn`` holds a point every 100 m on
# every contact between two units, with the direction into the younger one.

# %%
FORMATIONS_PER_UNIT = {"Molasse": 1, "Cretaceous": 2, "Upper Malm": 3, "Lower Malm": 4,
                       "Dogger": 3, "Lias": 1, "Keuper": 1, "Muschelkalk": 1,
                       "Buntsandstein": 1}
units = list(FORMATIONS_PER_UNIT)
legend = sections["21"].legend
formations = [name for name, _ in legend]
unit_of = dict(zip(formations, np.repeat(units, list(FORMATIONS_PER_UNIT.values()))))

# %%
rows = []
for number, section in sections.items():
    for i, (above, below, line) in enumerate(contacts(section)):
        for point in sample_contact(section, above, below, line, spacing=100):
            rows.append((number, i, unit_of[above], unit_of[below], *point))
drawn = pd.DataFrame(rows, columns=["section", "line", "unit", "unit_below",
                                    "s", "z", "n_s", "n_z"])
drawn = drawn[drawn["unit"] != drawn["unit_below"]]
print(len(drawn), "points on the drawn contacts")


# %%
# The model gets fewer points: one every 500 m along each contact, and one dip for every
# 3 km by 1 km.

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


# %%
surface_points = thin(drawn, spacing=500, shortest=300)
cells = [surface_points["section"], surface_points["s"] // 3000,
         surface_points["z"] // 1000]
orientations = []
for _, cell in surface_points.dropna().groupby(cells):
    agreement = cell["n_s"] * cell["n_s"].mean() + cell["n_z"] * cell["n_z"].mean()
    orientations.append(cell.loc[[agreement.idxmax()]])
orientations = pd.concat(orientations)

# %%
# The three thrusts are prepared in the same way. ``group_faults`` finds which of the drawn
# lines belong to which thrust.

# %%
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

# %%
THRUSTS = ["MR", "MT", "MTr"]
_, _, chains = group_faults(folder)
rows = [(name[-2:], chain.cid, chain.group, s, z)
        for name, found in chains.items() for chain in found if chain.group in THRUSTS
        for s, z in chain.s_z]
faults = pd.DataFrame(rows, columns=["section", "line", "unit", "s", "z"])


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
deep_flat = (faults["unit"] == "MR") & (faults["z"] < -1700) & (faults["dip"] < 15)
faults = faults[~deep_flat]
fault_points = thin(faults, spacing=1000, shortest=100)
fault_orientations = thin(faults.dropna(), spacing=3000, shortest=300)

# %%
# The last step of the preparation turns the map coordinates, so that ``x`` runs along the
# sections and ``y`` across them.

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
def pole_to_model(table):
    """Pole vectors of a table, from the plane of the section to model axes."""
    direction = np.array([sections[number].georef.direction @ axes
                          for number in table["section"]])
    return np.column_stack([direction * table[["n_s"]].to_numpy(), table["n_z"]])


# %%
# A model from any set of sections
# --------------------------------
# To leave a section out we need a function that builds the model from the sections we name.
# It also takes the two settings we want to test:
#
# * ``reach``: the kernel range, the distance over which a point influences the model;
# * ``even_scale``: GemPy scales the coordinates before it computes. By default it
#   stretches the short side of a long, narrow box, and our box is 22 km long and
#   less than 3 km wide. ``update_transform`` goes back to one scale for all directions.

# %%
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
def make_tables(numbers):
    """GemPy tables with the points and dips of some of the sections."""
    ids = {name: i for i, name in enumerate(THRUSTS + units[:-1])}
    points, dips = [pd.concat([t[t["section"].isin(numbers)] for t in tables])
                    for tables in ((fault_points, surface_points),
                                   (fault_orientations, orientations))]
    return (to_model(points),
            gp.data.SurfacePointsTable.from_arrays(
                *to_model(points).T, names=points["unit"].to_numpy(str),
                name_id_map=ids),
            gp.data.OrientationsTable.from_arrays(
                *to_model(dips).T, *pole_to_model(dips).T,
                names=dips["unit"].to_numpy(str), name_id_map=ids))


# %%
def build(numbers, reach=0.5, even_scale=True):
    """A model from some of the sections."""
    xyz, points, dips = make_tables(numbers)
    box = np.column_stack([xyz.min(axis=0) - 300, xyz.max(axis=0) + 300]).ravel()
    model = gp.create_geomodel(
        project_name="Leave one out", extent=box,
        structural_frame=gp.data.StructuralFrame.from_data_tables(points, dips))
    set_groups(model)
    if even_scale:
        model.update_transform()
    options = model.interpolation_options
    options.kernel_options.range = reach
    options.evaluation_options.mesh_extraction = False
    options.evaluation_options.evaluation_chunk_size = 5_000_000
    return model


# %%
def set_groups(model):
    """Three thrusts that offset the cover, but not the layers below it."""
    gp.map_stack_to_surfaces(model, {
        **{f"Thrust {name}": [name] for name in THRUSTS},
        "Cover": units[:6], "Below detachment": units[6:8]})
    gp.set_is_fault(model, [f"Thrust {name}" for name in THRUSTS])
    frame = model.structural_frame
    for name in THRUSTS:
        thrust = frame.get_group_by_name(f"Thrust {name}")
        thrust.fault_relations = [frame.get_group_by_name("Cover")]


# %%
# The score
# ---------
# We need one number that means the same for the sections in the model and for the one left
# out. We take 500 points on the drawn contacts and ask the model for the unit 30 m to each
# side. The contact is *hit* if both are right. Hits are easy to read: 60% means that the
# model has six out of ten contacts in the right place, to within 30 m.

# %%
number_of = {unit: i for i, unit in enumerate(units)}


def is_hit(model, contacts_, distance=30):
    """For each drawn contact: is the right unit on both sides?"""
    step = distance * pole_to_model(contacts_)
    probes = np.vstack([to_model(contacts_) + step, to_model(contacts_) - step])
    ids = np.rint(gp.compute_model_at(model, probes, engine_config))
    above, below = np.split(ids - 1 - len(THRUSTS), 2)
    return ((above == contacts_["unit"].map(number_of).to_numpy())
            & (below == contacts_["unit_below"].map(number_of).to_numpy()))


def score(model, numbers):
    """Share of the contacts of some sections that the model hits, in %."""
    on_these = drawn[drawn["section"].isin(numbers)].dropna()
    return 100 * is_hit(model, on_these.sample(500, random_state=0)).mean()


# %%
# Fit and prediction do not agree
# -------------------------------
# For each setting we make two models. The first uses all three sections and is
# checked on the same three: this is the *fit*. The second is built from Sections 20 and
# 22 only and checked on Section 21, which it has never seen: this is the *prediction*.

# %%
everything = ["20", "21", "22"]
rows = []
for even_scale in (False, True):
    for reach in (0.35, 0.5, 1.0, 1.7):
        rows.append({
            "scale": "even" if even_scale else "stretched (default)",
            "kernel range": reach,
            "fit": score(build(everything, reach, even_scale), everything),
            "prediction": score(build(["20", "22"], reach, even_scale), ["21"])})
results = pd.DataFrame(rows).set_index(["scale", "kernel range"])

# sphinx_gallery_start_ignore


def settings_figure():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, column, title in zip(axs, ("fit", "prediction"),
                                 ("Fit: sections in the model",
                                  "Prediction: the section left out")):
        for scale, colour in (("stretched (default)", "#b0592b"), ("even", "#24608a")):
            line = results.loc[scale, column]
            ax.plot(line.index, line, "o-", color=colour, label=f"{scale} scale")
        ax.set(title=title, xlabel="kernel range", ylim=(0, 100))
    axs[0].set_ylabel("contacts hit (%)")
    axs[0].legend(loc="lower left", frameon=False)


# sphinx_gallery_end_ignore

# %%
settings_figure()
plt.show()

# %%
results.unstack("scale").round().astype(int)

# %%
# The two pictures tell different stories.
#
# * **Kernel range.** A shorter range gives a better fit, from 76% up to 93% with even scale. The
#   prediction does not follow: it stays near 50%. The shorter range only makes the
#   model follow its own points more closely. If you looked at the fit alone, you would
#   choose 0.35, the one with the worst prediction.
# * **Scale.** In the fit there is almost no difference between the two scales. In the
#   prediction it is the setting that counts: 54% instead of 30% at a range of 0.5. The
#   default scale moves the sections four times further apart, so the model between them
#   gets little help from its neighbours.
#
# So we take the even scale, and a range of 0.5, which is good in both.

# %%
# Which section to leave out
# --------------------------
# Leaving out the middle section asks the model to interpolate. Leaving out one at the edge
# asks it to extrapolate, which is harder. We do both with the better settings.

# %%
rows = {}
for left_out in everything:
    others = [number for number in everything if number != left_out]
    model = build(others)
    rows[f"Section {left_out}"] = {"built from": " and ".join(others),
                                   "contacts hit (%)": round(score(model, [left_out]))}
pd.DataFrame(rows).T.rename_axis("left out")

# %%
# The two outer sections are predicted less well, although each is only 1 km from the
# nearest section in the model. Section 21 is just as close to its neighbours but has one on
# each side. Trust a model between your sections more than beyond the last one.

# %%
# Look at the misses
# ------------------
# A score hides where the model is wrong. This is Section 21 again, predicted from its two
# neighbours.

# %%
hidden = drawn[drawn["section"] == "21"].dropna()
prediction = build(["20", "22"])
near = is_hit(prediction, hidden, distance=30)
far = is_hit(prediction, hidden, distance=100)

# sphinx_gallery_start_ignore


def miss_figure():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for _, line in faults[faults["section"] == "21"].groupby("line"):
        ax.plot(line["s"], line["z"], color="0.6", lw=1.2, zorder=0)
    for mask, colour, label in ((near, "#24608a", "hit within 30 m"),
                                (~near & far, "#e0a030", "hit within 100 m"),
                                (~near & ~far, "#c1121f", "missed")):
        ax.scatter(hidden["s"][mask], hidden["z"][mask], s=9, color=colour,
                   label=f"{label} ({mask.mean():.0%})")
    ax.set(aspect="equal", xlabel="distance along the section (m)",
           ylabel="elevation (m)", title="Section 21 predicted from Sections 20 and 22 "
                                         "(contacts © swisstopo)")
    ax.grid(False)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, markerscale=2)


# sphinx_gallery_end_ignore

# %%
miss_figure()
plt.show()

# %%
# Blue contacts are right to within 30 m, yellow ones to within 100 m, and red ones are further
# off. Most of the prediction is close: 90% is blue or yellow. The red contacts are not
# spread evenly. They sit around the thrusts and in the tight folds above them, where the
# geology changes most from one section to the next. In the flat layers to the south-east and
# below the thrusts there are almost none.
#
# This picture tells you more than the score. It shows for which questions the model is good
# enough, and where another section or a well would help.
#
# In your own project
# -------------------
# * Leave out whole sections, not single points. The points next to a missing point on the same
#   section give the answer away.
# * Compare settings by the prediction, never by the fit alone.
# * With many sections, leave out each one in turn. Three sections are enough to see a large
#   effect, such as the scale here, but not to choose between 52% and 54%.
# * For the final model, use all sections again, with the settings that predicted best.

# %%
# Where to go next
# ----------------
# * The same test with wells instead of sections:
#   :ref:`sphx_glr_how_to_questions_b02_cross_validation_boreholes.py`.
# * A model that does better in this test, 66% instead of 54% on Section 21:
#   :ref:`sphx_glr_how_to_structures_k11_detail_with_micro_points.py`.
# * One cause of poor predictions, and what to do about it:
#   :ref:`sphx_glr_how_to_structures_j10_units_that_change_thickness.py`.
# * Turn your own drawn sections into input:
#   :ref:`sphx_glr_how_to_data_f06_cross_sections_to_3d.py`.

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


packages = ("gempy", "gempy_engine", "pandas", "pooch", "pymupdf", "shapely")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 2
