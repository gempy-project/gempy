"""
Units That Change Thickness
===========================

When one unit thickens between two sections, and why a second group helps

Surfaces in the same GemPy group share one scalar field, so GemPy expects the distance
between them to stay about the same. Where a unit really becomes two or three times
thicker, the surfaces around it start to bend in places where nothing bends in the data.
This page shows the effect on a small folded model with a known answer, fixes it by
splitting the group, and says when the split is not worth it. All data are synthetic.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 20 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy matplotlib pandas

   **Beyond core GemPy:** ``matplotlib`` (figures), ``pandas`` (tables)

.. admonition:: Before this page
   :class: tip

   :ref:`sphx_glr_tutorials_first_steps_d04_how_groups_meet.py` explains groups and how
   they cut each other. Terms are collected in :doc:`/guides/glossary`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gempy as gp

# sphinx_gallery_start_ignore
# keep the engine's progress messages off the page
import gempy.API.compute_API as _compute
import gempy.API.grid_API as _grid
import gempy_engine.modules.evaluator.generic_evaluator as _evaluator

for _module in (_compute, _grid, _evaluator):
    _module.print = lambda *args, **kwargs: None
# sphinx_gallery_end_ignore

# %%
# A folded stack with one uneven unit
# -----------------------------------
# Four layers lie on a basement and are folded together along ``x``. The sandstone, the
# limestone and the marl keep their thickness. The shale does not: it is 120 m thick in
# the south and 520 m in the north, and most of the change happens within one kilometre,
# as over an old fault that moved while the shale was deposited. The functions below are
# the truth that the model has to find.

# %%
LAYERS = ["sandstone", "shale", "limestone", "marl"]


def shale_thickness(y):
    return 120 + 400 / (1 + np.exp(-(y - 1500) / 150))


def true_bases(x, y, thickness=shale_thickness):
    """Elevation of the base of each layer, from young to old."""
    sandstone = -500 + 250 * np.cos(2 * np.pi * x / 5000)
    shale = sandstone - thickness(y)
    return np.array([sandstone, shale, shale - 250, shale - 550])


# %%
# The data are five parallel sections, 1 km apart. On each one we pick every base every
# 500 m, and a dip every 2 km.

# %%
SECTIONS = np.arange(0, 4001, 1000)
x_picks = np.arange(250, 8000, 500)


def pick_sections(thickness=shale_thickness):
    """Points on every base along the sections, some of them with a dip."""
    tables = []
    for y in SECTIONS:
        for name, z in zip(LAYERS, true_bases(x_picks, y, thickness)):
            tables.append(pd.DataFrame({
                "layer": name, "x": x_picks, "y": float(y), "z": z,
                "slope": np.gradient(z, x_picks),
                "has_dip": np.arange(x_picks.size) % 4 == 1}))
    return pd.concat(tables)


# %%
picks = pick_sections()
pd.DataFrame({"section y (m)": SECTIONS,
              "shale (m)": shale_thickness(SECTIONS).round().astype(int)}).set_index(
    "section y (m)").T


# %%
# One group or two
# ----------------
# ``build`` makes the same model for any way of grouping the layers. Everything else
# stays the same: points, dips and settings.

# %%
def make_tables(picks):
    """GemPy tables from the picks."""
    ids = {name: i for i, name in enumerate(LAYERS)}
    dips = picks[picks["has_dip"]]
    points = gp.data.SurfacePointsTable.from_arrays(
        picks["x"], picks["y"], picks["z"], picks["layer"].to_numpy(str),
        name_id_map=ids)
    orientations = gp.data.OrientationsTable.from_arrays(
        dips["x"], dips["y"], dips["z"], -dips["slope"], 0 * dips["x"],
        0 * dips["x"] + 1, dips["layer"].to_numpy(str), name_id_map=ids)
    return points, orientations


# %%
def build(groups, picks=picks):
    """A model of the picks with the layers in the given groups."""
    points, orientations = make_tables(picks)
    frame = gp.data.StructuralFrame.from_data_tables(points, orientations)
    model = gp.create_geomodel(project_name="thickness", structural_frame=frame,
                               extent=[0, 8000, -500, 4500, -2500, 500])
    gp.map_stack_to_surfaces(model, groups)
    model.interpolation_options.evaluation_options.mesh_extraction = False
    return model


GROUPINGS = {
    "One group": {"Strata": LAYERS},
    "Two groups": {"Above": ["sandstone"], "Below": ["shale", "limestone", "marl"]},
}
models = {title: build(groups) for title, groups in GROUPINGS.items()}

# %%
# The split goes where the thickness changes. A layer lies between its own base and the
# base of the layer above. For the shale these are the base of the sandstone and the
# base of the shale, so those two surfaces must be in different groups.
#
# To compare a model with the truth we ask it for the unit down a set of vertical columns
# and note where each layer ends.


# %%
def model_bases(model, x, y):
    """Elevation of each base in the model at the columns (x, y)."""
    z = np.arange(-1950, 50, 10.0)
    columns = np.column_stack([np.repeat(x, z.size), np.repeat(y, z.size),
                               np.tile(z, x.size)])
    unit = np.rint(gp.compute_model_at(model, columns)).reshape(x.size, z.size)
    deeper = [(unit > i + 1).sum(axis=1) for i in range(len(LAYERS))]
    return z[0] - 5 + 10 * np.array(deeper)


# %%
# What one group does to a flat layer
# -----------------------------------
# We look at the model across the sections, along the crest of the fold at ``x = 5000``.
# In this direction the base of the sandstone is perfectly flat.

# %%
y_line = np.arange(0, 4001, 125.0)
x_line = np.full(y_line.size, 5000.0)
truth = true_bases(x_line, y_line)
found = {title: model_bases(model, x_line, y_line) for title, model in models.items()}

# sphinx_gallery_start_ignore
COLOURS = ["#d9a441", "#5b7f95", "#7aa874", "#9c6b8e"]


def compare_figure():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (title, bases) in zip(axs, found.items()):
        for y in SECTIONS:
            ax.axvline(y, color="0.85", lw=1, zorder=0)
        for name, colour, model_z, true_z in zip(LAYERS, COLOURS, bases, truth):
            ax.plot(y_line, true_z, color="black", lw=1, ls="--")
            ax.plot(y_line, model_z, color=colour, lw=2.5, label=f"base of {name}")
        ax.set(title=title, xlabel="y, across the sections (m)")
        ax.grid(False)
    axs[0].set_ylabel("elevation (m)")
    handles, labels = axs[0].get_legend_handles_labels()
    handles.append(axs[0].lines[len(SECTIONS)])
    fig.legend(handles, labels + ["truth"], loc="outside lower center", ncols=5,
               frameon=False)


# sphinx_gallery_end_ignore

# %%
compare_figure()
plt.show()

# %%
# The grey lines are the five sections. With one group the base of the sandstone is pushed up
# and down where the shale thickens, although its own points lie on a flat line. It does
# not even pass through them. With two groups it is flat again, and the base of the
# shale is closer to the truth as well.
#
# The reason is the shared scalar field. Two surfaces of a group are two values of one field,
# and the difference between those values is the same everywhere. The field can only make the
# shale four times thicker by changing four times more slowly there, and this disturbs the
# neighbouring surfaces. Two groups have two fields, and the distance between them is free.
#
# The table gives the error over the folded area, on the sections and halfway between them.

# %%
x_all, y_all = [g.ravel() for g in np.meshgrid(np.arange(1000, 7001, 1000.0),
                                               np.arange(0, 4001, 500.0))]


def largest_errors(model, thickness=shale_thickness):
    """Largest error of each base (m), on the sections and between them."""
    truth = true_bases(x_all, y_all, thickness)
    error = np.abs(model_bases(model, x_all, y_all) - truth)
    on = np.isin(y_all, SECTIONS)
    return pd.DataFrame({"on sections": error[:, on].max(axis=1),
                         "between": error[:, ~on].max(axis=1)},
                        index=[f"base of {name}" for name in LAYERS])


errors = {title: largest_errors(model) for title, model in models.items()}
pd.concat(errors, axis=1).round().astype(int)

# %%
# The columns are sampled every 10 m, so an error of 5 m means "exact". The errors that remain
# between the sections with two groups are of another kind: no section shows where
# exactly the shale thickens. Only another section could tell.
#
# What the split costs
# --------------------
# A shared field is also useful. It lets the surfaces help each other: where one of them
# has no data, it follows its neighbours. A surface alone in its group has only its own
# points. To see this, we make the shale 300 m thick everywhere and keep the
# sandstone picks only in the western third of the area.

# %%
def even(y):
    return 300 + 0 * y


few = pick_sections(even)
few = few[(few["layer"] != "sandstone") | (few["x"] < 2700)]
errors = {title: largest_errors(build(groups, few), even)
          for title, groups in GROUPINGS.items()}
pd.concat(errors, axis=1).round().astype(int)

# %%
# Now one group is right: the base of the sandstone follows the shale below it. With two
# groups it goes its own way where the picks end and is hundreds of metres off. The
# younger group also cuts everything below it, so the shale and the limestone are
# wrong too, although their own picks are complete.
#
# When to split
# -------------
# * **Split** where the thickness changes strongly between places you have data for, and
#   both surfaces have points and dips across the whole area.
# * **Keep one group** where the layers are close to parallel, or where one surface has
#   little data.
# * **In between**, split and copy the dips of the layers below into the lone group. They
#   give it the shape of the folds, and the thickness stays free. In the example above this
#   makes the layers below right again and brings the error of the sandstone down from 775 m
#   to 225 m. It does not replace the missing points.
#
# Florian Wellmann uses the third way in a model of the Swiss Jura (*swissjura3d-gempy*).
# In our own test with three swisstopo sections, splitting the folded layers into groups in
# this way raised the share of contacts predicted within 30 m, on a section left out of the
# model, from 54% to 60%.

# %%
# Where to go next
# ----------------
# * Choose between two models with data they have not seen:
#   :ref:`sphx_glr_how_to_questions_j10_leave_out_a_section.py`.
# * A unit that thins to nothing:
#   :ref:`sphx_glr_how_to_structures_b02_units_that_stop.py`.
# * A real case with parallel sections:
#   :ref:`sphx_glr_examples_real_Swiss_Jura.py`.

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


packages = ("gempy", "gempy_engine", "matplotlib", "pandas")
pd.Series({name: installed_version(name) for name in packages}, name="version")
