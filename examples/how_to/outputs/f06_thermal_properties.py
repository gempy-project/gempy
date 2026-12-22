"""
Thermal Properties per Unit and Export to a Heat-Flow Simulator
===============================================================

Give every unit a conductivity and a heat production, check the numbers with a 1D geotherm,
and write the property model for MOOSE and for any VTK reader.

A conductive heat-flow simulation needs a property in every cell of its mesh. GemPy gives
the unit of every cell, so a property model is a lookup from unit to value. This page
does that for a faulted graben, computes the temperature of every column of cells as a
sanity check, and writes two files: a MOOSE heat-conduction input with one material per
unit, and a VTK image file with the property arrays. The thermal values are illustrative
choices, not measurements.

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-success:`stable`
   :bdg-secondary-line:`runs in about 30 s`
   :bdg-secondary-line:`maintained in core GemPy`

   .. code-block:: bash

      pip install gempy gempy_viewer pyvista pandas matplotlib

   **Beyond core GemPy:** ``pyvista`` (the VTK image file), ``pandas`` (the property
   table), ``matplotlib`` (the figures), ``gempy_viewer`` (the geological section).
   Using the MOOSE file needs a compiled MOOSE application with the heat transfer
   module; this page never runs it.

.. admonition:: Before this page
   :class: tip

   The model is the graben of :ref:`sphx_glr_tutorials_b_fundamentals_e05_3d_visualization.py`.
   Writing only the unit ids to MOOSE, and the order of its elements, is explained in
   :ref:`sphx_glr_tutorials_c_advanced_j10_export_to_moose.py`. Other file formats are
   in :ref:`sphx_glr_how_to_outputs_e05_export_formats.py`. For properties in a
   groundwater model, see :ref:`sphx_glr_tutorials_c_advanced_i09_meshes_to_modflow.py`, and
   for units and volumes as numbers, :ref:`sphx_glr_tutorials_first_steps_j10_numbers_out.py`.
   Terms are collected in :doc:`/guides/glossary`.
"""

# %%
# The graben model
# ----------------
# The model is the faulted graben of the GemPy data repository: two normal faults
# striking along y that offset six units (Sandstone down to
# Gneiss) above a basement. The extent is 2 km by 2 km by 1.6 km and the regular grid
# is ``[50, 50, 40]``, so the cells are 40 m by 40 m by 40 m.

# %%

# sphinx_gallery_start_ignore
import warnings

warnings.filterwarnings("ignore")
# sphinx_gallery_end_ignore
import re
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv

import gempy as gp
import gempy_viewer as gpv

# %%
data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
path_to_data = data_path + "/data/input_data/lisa_models/"
hash_points = "8c72af50fc56389b620c6458a6af23915b121b5e655b3ce179a790636dc529a5"
hash_orientations = "87cf30b08b5be03b38c5e6d288fa7bb8855263704efb62c7c3cd77673eaae96d"

geo_model = gp.create_geomodel(
    project_name="Graben_thermal", extent=[0, 2000, 0, 2000, 0, 1600],
    resolution=[50, 50, 40], refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_to_data + "foliations7.csv",
        path_to_surface_points=path_to_data + "interfaces7.csv",
        hash_surface_points=hash_points,
        hash_orientations=hash_orientations,
    )
)

# %%
# ``map_stack_to_surfaces`` assigns the units to structural groups; *stack* is an older
# name for a group. Each fault gets a group of its own and is declared a fault, and the
# six rock units share one group.

# %%
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "Fault_1": 'Fault_1',
        "Fault_2": 'Fault_2',
        "Strat_Series": (
            'Sandstone', 'Siltstone', 'Shale', 'Sandstone_2', 'Schist', 'Gneiss'
        ),
    }
)
gp.set_is_fault(geo_model, ['Fault_1', 'Fault_2'])

# %%
gp.compute_model(
    geo_model,
    engine_config=gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy)
)

# %%
gpv.plot_2d(geo_model, show_data=False, cell_number="mid", direction='y')

# %%
# The unit of every cell
# ----------------------
# ``raw_arrays.lith_block`` holds one number per cell, the id of its unit. The id is
# the position of the unit in the structural frame, counted from 1. The two faults are
# surfaces, not rocks: they hold ids 1 and 2 but no cell carries them. GemPy fills the
# regular grid with z changing fastest, then y, then x, so the flat array is reshaped to
# ``(nx, ny, nz)``.

# %%
unit_names = [e.name for e in geo_model.structural_frame.structural_elements]
unit_colors = [e.color for e in geo_model.structural_frame.structural_elements]
nx, ny, nz = geo_model.grid.regular_grid.resolution
xmin, xmax, ymin, ymax, zmin, zmax = geo_model.grid.regular_grid.extent
dx, dy, dz = (xmax - xmin) / nx, (ymax - ymin) / ny, (zmax - zmin) / nz

lith = np.rint(geo_model.solutions.raw_arrays.lith_block).astype(int).reshape(
    nx, ny, nz)
print({name: i + 1 for i, name in enumerate(unit_names)},
      f"ids present: {np.unique(lith)}", sep="\n")

# %%
# A table of thermal properties
# -----------------------------
# One row per unit. **These numbers are illustrative**: they are in the range of
# published values for such rocks, chosen so that the units differ, and they are not
# measurements of any site. Replace them with your own. Conductivity is in W/m/K, heat
# production in microW/m3, density in kg/m3 and specific heat in J/kg/K. The faults have
# no row because they have no cells.

# %%
properties = pd.DataFrame(
    {
        "conductivity":    [3.0, 2.0, 1.4, 3.2, 2.6, 3.0, 3.0],
        "heat_production": [1.2, 1.5, 2.5, 0.9, 1.8, 0.8, 2.2],
        "density":         [2300, 2450, 2500, 2350, 2750, 2750, 2800],
        "specific_heat":   [800, 850, 900, 800, 790, 800, 800],
    },
    index=["Sandstone", "Siltstone", "Shale", "Sandstone_2", "Schist", "Gneiss",
           "basement"],
)
properties

# %%
# The lookup array is indexed by unit id, so ``table[lith]`` gives a property for every
# cell at once. The faults get NaN; the assertion proves that no cell has one.

# %%
def property_model(column):
    """Return the property of every cell, shape (nx, ny, nz), from the table above."""
    table = np.full(len(unit_names) + 1, np.nan)
    for name, value in properties[column].items():
        table[unit_names.index(name) + 1] = value
    return table[lith]


conductivity = property_model("conductivity")                 # W/m/K
heat_production = property_model("heat_production") * 1e-6    # W/m3
density = property_model("density")
specific_heat = property_model("specific_heat")
for array in (conductivity, heat_production, density, specific_heat):
    assert not np.isnan(array).any()
print("conductivity range:", conductivity.min(), "to", conductivity.max(), "W/m/K")

# %%
# The conductivity in the middle row of y, with the unit boundaries drawn over it:

# %%
mid = ny // 2
extent_xz = (xmin, xmax, zmin, zmax)
fig, ax = plt.subplots()
image = ax.imshow(conductivity[:, mid, :].T, origin='lower', extent=extent_xz,
                  cmap='viridis', interpolation='nearest')
ax.contour(np.linspace(xmin + dx / 2, xmax - dx / 2, nx),
           np.linspace(zmin + dz / 2, zmax - dz / 2, nz),
           lith[:, mid, :].T, levels=np.arange(2.5, len(unit_names) + 1), colors='k',
           linewidths=0.6)
ax.set_xlabel('x (m)')
ax.set_ylabel('z (m)')
ax.set_title('Thermal conductivity (middle row of y)')
fig.colorbar(image, ax=ax, label='W/m/K')

# %%
# A first geotherm in every column
# --------------------------------
# Before a 3D simulator, a 1D calculation per column is a quick check that the values
# give a reasonable temperature. The top of the model is taken as the ground surface,
# so depth is ``1600 - z``. (1.6 km is shallow for geothermal work.) The boundary
# conditions are a temperature of 10 C at the top and a heat flow of 0.065 W/m2 entering
# at the base.
#
# For a cell of thickness ``dz``, conductivity ``lam`` and heat production ``A``, the
# upward heat flow at its top is the basal heat flow plus the heat produced in that cell
# and in all cells below it:
# ``q_top = q_b + sum(A * dz)`` over the cells at and below it. Inside the cell the flow
# decreases linearly with depth, so the temperature rise from top to bottom is
# ``(q_top * dz - A * dz**2 / 2) / lam``. This is exact for properties that are constant
# in each cell, and it is done for all columns at once.

# %%
T0 = 10.0       # C at the top
q_b = 0.065     # W/m2 at the base

# Turn the z axis so index 0 is the top cell.
lam_down = conductivity[:, :, ::-1]
A_down = heat_production[:, :, ::-1]

q_top = q_b + np.cumsum((A_down * dz)[:, :, ::-1], axis=2)[:, :, ::-1]
T_top = T0 + np.concatenate(
    [np.zeros((nx, ny, 1)),
     np.cumsum((q_top * dz - A_down * dz ** 2 / 2) / lam_down, axis=2)[:, :, :-1]],
    axis=2)
T_bottom = T_top + (q_top * dz - A_down * dz ** 2 / 2) / lam_down
T_mid = (T_top + T_bottom) / 2

# back to the GemPy order: index 0 is the lowest cell
temperature = T_mid[:, :, ::-1]

# %%
# The temperature at the base of the model is compared between the column in the middle
# of the graben and one on its shoulder.

# %%
x_cells = xmin + dx * (np.arange(nx) + 0.5)
i_centre = int(np.argmin(abs(x_cells - 1000)))
i_shoulder = int(np.argmin(abs(x_cells - 250)))
columns = [i_centre, i_shoulder]
pd.DataFrame({"x (m)": x_cells[columns].round().astype(int),
              "temperature at the base (C)": T_bottom[columns, mid, -1].round(1)},
             index=["graben centre", "shoulder"])

# %%
# The shoulder is about 1.7 C warmer because its column has more low-conductivity
# Siltstone and Shale above the base than the graben-centre column.

# %%
# The column calculation ignores lateral conduction (heat refracts at faults and at
# conductivity contrasts), advection and transients. A 3D simulation of this file includes the first;
# transients need a transient run (density and specific heat are in the file for that),
# and advection needs coupled fluid flow. Use these temperatures to check the property table,
# not as a result.
#
# The temperature in the middle row of y, with isotherms every 5 C. The notches at the
# faults come from columns that cross the dipping fault plane (see the map below).

# %%
fig, ax = plt.subplots()
image = ax.imshow(temperature[:, mid, :].T, origin='lower', extent=extent_xz,
                  cmap='viridis', interpolation='nearest')
levels = np.arange(np.ceil(T0 / 5) * 5, temperature.max(), 5)
cs = ax.contour(x_cells, zmin + dz * (np.arange(nz) + 0.5), temperature[:, mid, :].T,
                levels=levels, colors='k', linewidths=0.5)
ax.clabel(cs, fmt='%d')
ax.set_xlabel('x (m)')
ax.set_ylabel('z (m)')
ax.set_title('Temperature from 1D columns (isotherms every 5 C)')
fig.colorbar(image, ax=ax, label='C')

# %%
# The two geotherms behind the numbers in the table, with the unit intervals shaded in the
# colours of the model. The graben centre is down-dropped, so the units of the two
# columns sit at different depths and the curves bend at different places.

# %%
depth_top_down = dz * (np.arange(nz) + 0.5)          # of the cell centres, from the top
fig, ax = plt.subplots()
for i, label in ((i_centre, 'graben centre'), (i_shoulder, 'shoulder')):
    ax.plot(T_mid[i, mid, :], depth_top_down, label=label)
# shade the intervals of the centre column
ids_top_down = lith[i_centre, mid, ::-1]
start = 0
for k in range(1, nz + 1):
    if k == nz or ids_top_down[k] != ids_top_down[start]:
        ax.axhspan(depth_top_down[start] - dz / 2, depth_top_down[k - 1] + dz / 2,
                   color=unit_colors[ids_top_down[start] - 1], alpha=0.35, lw=0)
        start = k
ax.invert_yaxis()
# sphinx_gallery_start_ignore
ax.set(xlabel='Temperature (C)', ylabel='Depth below the model top (m)',
       title='Geotherms (shading: units of the centre column)')
ax.legend()
# sphinx_gallery_end_ignore

# %%
# A map of the temperature at the top of Sandstone_2
# --------------------------------------------------
# For every column, the first cell from the top that belongs to ``Sandstone_2`` (so the
# temperature is that of the cell centre, up to half a 40 m cell below the true top,
# about 0.5 C warmer). The unit is cut by the faults, so it lies at different depths
# in the three blocks, and the column is NaN where the unit is absent (in this model it is present in every column).

# %%
sandstone_2 = unit_names.index("Sandstone_2") + 1
is_unit = lith[:, :, ::-1] == sandstone_2              # top-down
has_unit = is_unit.any(axis=2)
first = np.argmax(is_unit, axis=2)
t_map = np.where(has_unit,
                 np.take_along_axis(T_mid, first[:, :, None], axis=2)[:, :, 0], np.nan)
print(f"Columns with Sandstone_2: {int(has_unit.sum())} of {nx * ny}",
      f"Temperature at its top: {np.nanmin(t_map):.1f} to {np.nanmax(t_map):.1f} C",
      sep="\n")

# %%
# In map view the pattern of these temperatures can be compared with the position of
# the two faults, which run along y.

# %%
fig, ax = plt.subplots()
image = ax.imshow(t_map.T, origin='lower', extent=(xmin, xmax, ymin, ymax),
                  cmap='viridis', interpolation='nearest')
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.set_title('Temperature at the top of Sandstone_2')
fig.colorbar(image, ax=ax, label='C')

# %%
# The coldest strips lie along the two faults (x about 520-560 m and 1440-1480 m), and
# they are not an error. A vertical column there crosses the dipping fault plane, so it
# has mostly Sandstone (k = 3.0) of the hanging wall above the footwall Sandstone_2,
# with only 40 m of Shale (k = 1.4). The cover insulates less and the top of Sandstone_2
# is colder. Between y of about 800 and 1200 m the Shale there is 80 m thick, so that
# part of the strip is less cold. Inside the graben, near y = 0 and y = 2000, the top
# lies one 40 m cell deeper, which gives the brighter bands at the map edges.

# %%
# Writing the MOOSE input
# -----------------------
# MOOSE numbers its elements with x changing fastest, so the unit ids are written with
# ``lith.flatten('F')``; the reason is explained in
# :ref:`sphx_glr_tutorials_c_advanced_j10_export_to_moose.py`. The function writes one
# block per unit with its own materials and heat source, a fixed temperature at the top
# (``front``, the side at maximum z) and a heat flow at the base (``back``, the side at
# minimum z). Heat production enters in W/m3, so the table is multiplied by 1e-6.
#
# **The file was not run through MOOSE.** The object names follow the MOOSE heat
# transfer module as the author knows it; check them, and the sign convention of the
# ``NeumannBC``, against the documentation of your MOOSE version.

# %%
def moose_block(name, params):
    """One sub-block of a MOOSE input: ``[name]``, a line per parameter, ``[]``."""
    lines = "".join(f"    {key} = {value}\n" for key, value in params.items())
    return f"  [{name}]\n{lines}  []\n"


def moose_section(title, *blocks):
    """A top-level section of a MOOSE input, followed by an empty line."""
    return f"[{title}]\n{''.join(blocks)}[]\n\n"


# %%
# The mesh is a box with the resolution and extent of the regular grid. Each cell gets
# its unit id as subdomain, and a second generator renames the ids to the unit names.

# %%
def mesh_section(ids, resolution, extent, present):
    """``[Mesh]``: a box of cells with one named subdomain per unit."""
    nx, ny, nz = resolution
    xmin, xmax, ymin, ymax, zmin, zmax = extent
    box = {"type": "GeneratedMeshGenerator", "dim": 3, "nx": nx, "ny": ny, "nz": nz,
           "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
           "zmin": zmin, "zmax": zmax,
           "subdomain_ids": f"'{' '.join(str(int(u)) for u in ids.flatten('F'))}'"}
    rename = {"type": "RenameBlockGenerator", "input": "gmg",
              "old_block": f"'{' '.join(str(u) for u in present)}'",
              "new_block": f"'{' '.join(unit_names[u - 1] for u in present)}'"}
    return moose_section("Mesh", moose_block("gmg", box), moose_block("names", rename))


# %%
# Every unit present in the grid has two kernels, conduction and heat source, and two
# materials, built from its row of the property table.

# %%
def kernel_blocks(name, row):
    shared = {"variable": "T", "block": name}
    heat = f"{row.heat_production * 1e-6:.6g}"
    conduction = {"type": "HeatConduction", **shared}
    source = {"type": "HeatSource", **shared, "value": heat}
    return (moose_block(f"conduction_{name}", conduction)
            + moose_block(f"source_{name}", source))


def material_blocks(name, row):
    thermal = {"type": "HeatConductionMaterial", "block": name,
               "thermal_conductivity": row.conductivity,
               "specific_heat": row.specific_heat}
    density = {"type": "GenericConstantMaterial", "block": name,
               "prop_names": "density", "prop_values": row.density}
    return (moose_block(f"thermal_{name}", thermal)
            + moose_block(f"density_{name}", density))


# %%
# The boundary conditions are those of the column calculation, and the run is steady.

# %%
def closing_sections(t_top, q_base):
    """``[BCs]``, ``[Executioner]`` and ``[Outputs]``."""
    top = {"type": "DirichletBC", "variable": "T", "boundary": "front", "value": t_top}
    base = {"type": "NeumannBC", "variable": "T", "boundary": "back", "value": q_base}
    conditions = moose_section("BCs", moose_block("top_temperature", top),
                               moose_block("base_heat_flow", base))
    solver = "[Executioner]\n  type = Steady\n  solve_type = NEWTON\n[]\n\n"
    return conditions + solver + "[Outputs]\n  exodus = true\n[]\n"


# %%
# The writer puts the sections together and saves the file. The beginning of the file is
# printed, with the long list of cell ids cut short.

# %%
def write_moose_heat_input(path, ids, table, resolution, extent, t_top, q_base):
    """Write a steady heat-conduction input. ``ids`` is (nx, ny, nz) of unit ids."""
    present = sorted(set(int(u) for u in np.unique(ids)))
    rows = [(unit_names[u - 1], table.loc[unit_names[u - 1]]) for u in present]
    temperature_field = moose_block("T", {"initial_condition": t_top})
    Path(path).write_text(
        mesh_section(ids, resolution, extent, present)
        + moose_section("Variables", temperature_field)
        + moose_section("Kernels", *(kernel_blocks(*row) for row in rows))
        + moose_section("Materials", *(material_blocks(*row) for row in rows))
        + closing_sections(t_top, q_base))


# %%
work_dir = Path(tempfile.mkdtemp(prefix="gempy_thermal_")).resolve()
moose_file = work_dir / "graben_heat.i"
write_moose_heat_input(moose_file, lith, properties, (nx, ny, nz),
                       (xmin, xmax, ymin, ymax, zmin, zmax), T0, q_b)

text = moose_file.read_text()
short = re.sub(r"(subdomain_ids = '[^']{30})[^']*'", r"\1 ...'", text)
print(f"{short[:1500]} ...",
      f"file size: {moose_file.stat().st_size // 1024} kB", sep="\n")

# %%
# The files of this page are written to a temporary folder, so the documentation source
# is not changed. Use any folder you like.
#
# Writing the VTK image file
# --------------------------
# ``pyvista.ImageData`` is a regular grid. Its ``dimensions`` are the number of points,
# one more than the number of cells in each direction, and the cell data are flat arrays
# in x-fastest (Fortran) order. The temperature array is the 1D result from above.

# %%
grid = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1), spacing=(dx, dy, dz),
                    origin=(xmin, ymin, zmin))
arrays = {"unit": lith, "conductivity": conductivity,
          "heat_production": heat_production, "temperature_1d": temperature}
for name, array in arrays.items():
    grid.cell_data[name] = array.flatten('F')

vti_file = work_dir / "graben_properties.vti"
grid.save(vti_file)

back = pv.read(vti_file)
for name, array in arrays.items():
    assert np.array_equal(np.asarray(back.cell_data[name]), array.flatten('F'))
print("read back", list(back.cell_data.keys()), "- all equal to the arrays written")

# %%
# A check by eye: the temperature of the file on a slice through the middle of y.

# %%
slice_y = back.slice(normal='y', origin=(1000, 1000, 800))
plotter = pv.Plotter()
plotter.add_mesh(slice_y, scalars="temperature_1d", scalar_bar_args={"title": "T (C)"})
plotter.add_mesh(back.outline(), color="black")
plotter.camera_position = 'xz'
plotter.show()

# sphinx_gallery_start_ignore
import shutil
shutil.rmtree(work_dir, ignore_errors=True)
# sphinx_gallery_end_ignore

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


packages = ("gempy", "gempy_engine", "gempy_viewer", "pyvista", "pandas", "matplotlib")
pd.Series({name: installed_version(name) for name in packages}, name="version")

# sphinx_gallery_thumbnail_number = 3
