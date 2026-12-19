"""
Alès Basin, France
=====================

Cross-sections, topography, and geological maps of the Tertiary Alès basin

This model covers the Alès basin (Gard, southern France), a Tertiary onshore basin with
Triassic, Liassic, and Carboniferous series offset by three faults.

The input data come from 3D geological mapping courses for Master's students held near Alès
(Courrioux et al., 2015) and were used by Heim et al. (2019) to study uncertainty in geological
models. The text boxes below summarize the geological setting and that work.

References
----------

* Courrioux, G., Baudin, T., Lacquement, F., Gabalda, S., Allanic, C., Guillen, A., Bourgine, B.,
  Lebayon, B., Cagnard, F., Besse, J., Marquer, D., Trap, P., Leloup, H., & Schreiber, D. (2015).
  `Uncertainty factors identification from 3D cartography training sessions
  <https://meetingorganizer.copernicus.org/EGU2015/EGU2015-14156.pdf>`__.
  Geophysical Research Abstracts, 17, EGU2015-14156.
* Heim, E., Virgo, S., de la Varga, M., & Wellmann, F. (2019).
  `Is it possible to capture epistemic uncertainty in geological models?
  <https://meetingorganizer.copernicus.org/EGU2019/EGU2019-17448.pdf>`__.
  Geophysical Research Abstracts, 21, EGU2019-17448.
* de la Varga, M., Schaaf, A., & Wellmann, F. (2019).
  `GemPy 1.0: open-source stochastic geological modeling and inversion
  <https://doi.org/10.5194/gmd-12-1-2019>`__. Geoscientific Model Development, 12, 1–32.
* Sanchis, E., & Séranne, M. (2000). `Structural style and tectonic evolution of a polyphase
  extensional basin of the Gulf of Lion passive margin: the Tertiary Alès basin, southern France
  <https://doi.org/10.1016/S0040-1951(00)00097-4>`__. Tectonophysics, 322, 219–242.
* Thomasset, C., Ritz, J.-F., Pouliquen, S., Manchuel, K., & Le-Roux-Mallouf, R. (2024).
  `Geometry and tectonic history of the Northeastern Cévennes Fault System (Southeast Basin,
  France): new insights from deep seismic reflection profiles
  <https://doi.org/10.1051/bsgf/2024016>`__. BSGF – Earth Sciences Bulletin, 195.
"""

# %%
# .. admonition:: Explanation
#
#       This model is generally quite unstable and requires float64 precision to determine a solution.
#       The lack of data in one corner for the TRIAS and LIAS series causes the model to bend unrealistically,
#       eroding the CARBO layer, which disappears in that section.
#

import gempy as gp
import gempy_viewer as gpv
import os

# %%
# .. admonition:: Where the data come from
#
#       Courrioux et al. (2015) describe twelve ten-day 3D mapping courses in which Master's
#       students mapped the same geological structures near Alès. Each team built its 3D model
#       step by step, adding new field data every day, and the local models were then combined
#       into a regional model.
#
#       The input files hold 126 surface points (33 on CARBO, 38 on TRIAS, 31 on LIAS and 24 on
#       the three faults) and 198 orientations. Each of the 189 stratigraphic orientations stands
#       for a cluster of field measurements, 766 in total: ``n_points`` gives the size of the
#       cluster and ``kappa`` its concentration (higher means the measurements agree more
#       closely). GemPy reads only the position, dip, azimuth, polarity and surface name of each
#       orientation, so these extra columns are not used here.
#

# %%
# Setting up paths
cwd = os.getcwd()
data_path = os.path.join(cwd, 'examples') if 'examples' not in cwd else os.path.join(cwd, '../..')

path_interf = os.path.join(data_path, "data/input_data/AlesModel/2018_interf.csv")
path_orient = os.path.join(data_path, "data/input_data/AlesModel/2018_orient_clust_n_init5_0.csv")
path_dem = os.path.join(data_path, "data/input_data/AlesModel/_cropped_DEM_coarse.tif")

# %%
# Creating the geological model
geo_model = gp.create_geomodel(
    project_name='Ales',
    extent=[729550.0, 751500.0, 1913500.0, 1923650.0, -1800.0, 800.0],
    refinement=6,
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=path_orient,
        path_to_surface_points=path_interf,
    )
)

# %%
# Setting up the section grid
gp.set_section_grid(
    grid=geo_model.grid,
    section_dict={
            'section1': ([732000, 1916000], [745000, 1916000], [200, 150])
    }
)

# %%
# .. admonition:: Geological setting
#
#       The Alès basin formed during Oligo-Aquitanian rifting of the north-western Mediterranean
#       (Gulf of Lion margin). It lies along the Cévennes Fault, which was also active during the
#       Variscan orogeny, Liassic (Tethyan) rifting and the Pyrenean phase. In the late Eocene the
#       basin was a half-graben bounded by the Alès Fault, a listric fault that flattens at depth
#       into Triassic marls and evaporites. In the Oligocene a ramp-flat extensional system
#       reactivated the deep part of this fault system (Sanchis & Séranne, 2000).
#
#       Further north-east along the same fault system, deep seismic profiles show that the faults
#       shaping the top of the Carboniferous started as normal faults in the Lower Jurassic. They
#       were later reactivated during Pyrenean shortening and Oligocene extension
#       (Thomasset et al., 2024).
#
#       The stack below orders the units from youngest to oldest: Triassic and Liassic
#       (``TRIAS``, ``LIAS``) in one series, so they are modelled as conformable, then the
#       Carboniferous (``CARBO``), then the basement.
#

# %%
# Sorting lithologies
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
            'fault_left': 'fault_left',
            'fault_right': 'fault_right',
            'fault_lr': 'fault_lr',
            'Trias_Series': ('TRIAS', 'LIAS'),
            'Carbon_Series': 'CARBO',
            'Basement_Series': 'basement'
    },
    remove_unused_series=True
)

# %%
# Changing colors
geo_model.structural_frame.get_element_by_name("LIAS").color = "#015482"
geo_model.structural_frame.get_element_by_name("TRIAS").color = "#9f0052"
geo_model.structural_frame.get_element_by_name("CARBO").color = "#ffbe00"

# %%
# Plotting the 2D model
gpv.plot_2d(geo_model, direction='y')

# %%
# Plotting section traces
gpv.plot_section_traces(geo_model)

# %%
# .. admonition:: Fault interpretation
#
#       Courrioux et al. (2015) list differing interpretations of the fault system among the
#       factors behind the differences between the students' models, and Heim et al. (2019)
#       report high variability in fault surfaces as well as layer interfaces. In this dataset
#       the three faults are constrained by only 24 surface points and 9 orientations.
#

# %%
# Setting faults
gp.set_is_fault(
    geo_model,
    [
            geo_model.structural_frame.get_group_by_name('fault_left'),
            geo_model.structural_frame.get_group_by_name('fault_right'),
            geo_model.structural_frame.get_group_by_name('fault_lr')
    ]
)

# %%
# Setting topography from file
gp.set_topography_from_file(
    grid=geo_model.grid,
    filepath=path_dem,
    crop_to_extent=[729550.0, 751500.0, 1913500.0, 1923650.0]
)

# Plotting 3D model with topography
gpv.plot_3d(geo_model, show_topography=True, ve=1, image=True)

# %%
# Getting the Carbon Series
carbo = geo_model.structural_frame.get_group_by_name("Carbon_Series")

# %%
# Modifying interpolation options for better model fitting
geo_model.interpolation_options.number_octree_levels_surface = 4
geo_model.interpolation_options.kernel_options.range = 0.8
gp.modify_surface_points(
    geo_model=geo_model,
    elements_names=["CARBO", "LIAS", "TRIAS"],
    nugget=0.005
)

# %%
# Displaying the structural frame
print(geo_model.structural_frame)
geo_model.structural_frame

# %%
# .. admonition:: Why the default settings need adjusting
#
#       This model has characteristics that make it difficult to get the right default values:
#
#       * It is large, and we want high resolution.
#       * Some series have a large condition number, i.e. the model input is not very stable.
#
#       To address these issues:
#
#       * Reduce the chunk size during evaluation to trade speed for memory.
#       * Reduce the std of the error parameter in octree refinement, which evaluates fewer
#         voxels but may leave some without refinement.
#
#       Enable debugging options to help tune these parameters.
#

# %%
# Setting verbose and condition number options for debugging
geo_model.interpolation_options.evaluation_options.verbose = True
geo_model.interpolation_options.kernel_options.compute_condition_number = True

# %%
# Observations and parameter adjustments
# The octree refinement is making the octree grid almost dense, and smaller chunks are needed to avoid running out of memory.
# Adjusting parameters accordingly:

geo_model.interpolation_options.evaluation_options.octree_error_threshold = 0.5
geo_model.interpolation_options.evaluation_options.evaluation_chunk_size = 50_000

# %%
# Computing the model with the adjusted settings
geo_model.interpolation_options.mesh_extraction = False
gp.compute_model(
    geo_model,
    engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.PYTORCH,
        use_gpu=True,
        dtype="float64"
    )
)

# %%
# Plotting the 2D model with and without topography
gpv.plot_2d(geo_model, show_topography=False, section_names=['topography'], show_lith=True, show_boundaries=False)
gpv.plot_2d(geo_model, cell_number=[4], direction=['y'], show_topography=True, show_data=True)
gpv.plot_2d(geo_model, cell_number=[-4], direction=['y'], show_topography=True, show_data=True)

# %%
# Setting thumbnail number for Sphinx-Gallery
# sphinx_gallery_thumbnail_number = -1
gpv.plot_3d(geo_model, show_lith=True, show_topography=True, kwargs_plot_structured_grid={'opacity': 0.8})

# %%
# .. admonition:: From one model to many
#
#       The result above is a single deterministic model. Heim et al. (2019) start from the
#       twelve models that students built of this area, which differ considerably, and ask
#       whether that spread between interpretations (epistemic uncertainty) can be reproduced as
#       random measurement error (aleatory uncertainty). Their approach is Monte Carlo error
#       propagation: each field measurement gets an uncertainty estimate, the inputs are sampled
#       within those uncertainties, and an automatic interpolator such as GemPy builds one model
#       per sample. Areas with little data, such as the corner mentioned at the top of this
#       example, are the least constrained parts of such an ensemble.
#
