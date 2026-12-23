"""
Sandstone Greenstone Belt, Western Australia
===============================================

An Archean greenstone belt model from the Yilgarn Craton, WA

This model covers the Sandstone Greenstone Belt in the Yilgarn Craton of Western
Australia, combining an early granite intrusion, banded iron formation (BIF), and mafic
units above a basement.

The data ship with ``gempy_data``; we do not have a citation for their original source.
The model has three structural groups (see :doc:`/guides/glossary`; older pages and API
names such as ``map_stack_to_surfaces`` call them series or stacks). It has no faults
and shows how the order of groups, together with the default erosion relation, builds a
geological map from a few surface points and orientations.
"""
import os

# Importing gempy
import gempy as gp
import gempy_viewer as gpv

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def legend_outside():
    """Move the data legend of each open section to the right of its axes."""
    for num in plt.get_fignums():
        for ax in plt.figure(num).axes:
            legend = ax.get_legend()
            if legend is None:
                continue
            labels = [text.get_text() for text in legend.get_texts()]
            ax.legend(
                legend.legend_handles,
                labels,
                loc='upper left',
                bbox_to_anchor=(1.01, 1.0),
                ncols=2 if len(labels) > 8 else 1,
                frameon=False
            )
# sphinx_gallery_end_ignore

# %%
# The data
# --------
#
# Greenstone belts are Archean volcanic and sedimentary sequences that were folded and
# intruded by granites. In this model a granite (``EarlyGranite``) cuts a mafic
# volcanic sequence that contains a banded iron formation (BIF). The input is two
# tables: surface points (``SandStone_Points.csv``) and orientations
# (``SandStone_Foliations.csv``). The foliations are the dip measurements that give the
# surfaces their direction. The extent is in projected map coordinates (metres) and
# reaches 20 km below sea level, so the model is a deep block with its top near
# sea level. We use refinement 6, which sets how finely the octree subdivides near the
# surfaces.

data_path = os.path.abspath('../../data/input_data/tut_SandStone')

# Importing the data from csv
geo_model = gp.create_geomodel(
    project_name='Greenstone',
    # * Here we define the extent of the model
    extent=[696000, 747000, 6863000, 6930000, -20000, 200],
    refinement=6,
    # * The data files are read below.
    importer_helper=gp.data.ImporterHelper(
        path_to_orientations=data_path + "/SandStone_Foliations.csv",
        path_to_surface_points=data_path + "/SandStone_Points.csv",
        hash_surface_points=None,
        hash_orientations=None
    )
)

# %%
# The first figure is a map view of the input data. The granite surface has many
# orientations along the southern part of the map, while the mafic and BIF surfaces
# are constrained by a sparser set of points that run across the middle of the map.

# %% 
gpv.plot_2d(geo_model, direction=['z'])
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# Setting up the groups
# ---------------------
#
# The first entry of the mapping is the youngest group, so the order below says that
# the granite is the youngest, then the BIF, then the mafic unit. The basement is not a
# group: it is the unit GemPy adds below the lowest surface. The relation between groups is erosion by default: a younger group cuts
# across the older ones where it is present. That fits an intrusion, which truncates
# the rocks it intrudes. The ``BIF_Series`` group holds two surfaces
# (``SimpleMafic2`` and ``SimpleBIF``) that share one scalar field, so they are treated
# as conformable. ``SimpleMafic2`` has only 11 points and no orientations of its own, so
# it takes its shape from the BIF orientations. ``SimpleMafic1`` has its own field, so
# its geometry is independent of them.

# %% 
gp.map_stack_to_surfaces(
    gempy_model=geo_model,
    mapping_object={
        "EarlyGranite_Series": 'EarlyGranite',
        "BIF_Series": ('SimpleMafic2', 'SimpleBIF'),
        "SimpleMafic_Series": 'SimpleMafic1',
    }
)

# %% 
gp.compute_model(geo_model)

# %%
# The geological map
# ------------------
#
# ``cell_number=[-1]`` takes the top layer of cells in the z direction, so this is the
# map of what outcrops at the top of the model. Each colour is a unit. The mafic units
# and the thin BIF band wrap around in a curved, fold-like pattern, and the granite
# truncates them from the south. The dark purple unit is the basement. The stepped line
# inside the granite is a boundary of the eroded ``SimpleMafic1`` field, drawn where
# that field is cut away by the granite.

# %% 
gpv.plot_2d(geo_model, cell_number=[-1], direction=['z'], show_data=False)

# %%
# A section through the middle of the model (``'mid'`` in the x direction) shows how
# the units continue at depth. The mafic units and the BIF form a basin-shaped
# (synformal) body above the basement, and the granite contact dips steeply to the
# south. The geometry below a few kilometres is an extrapolation of the dips, so treat
# it as one plausible interpretation rather than a measurement.

# %% 
gpv.plot_2d(geo_model, cell_number=['mid'], direction='x')
# sphinx_gallery_start_ignore
legend_outside()
# sphinx_gallery_end_ignore

# %%
# The 3D view puts the map and the section together. Rotate it to see how the granite
# cuts the layered rocks.

# %%
gpv.plot_3d(geo_model, show_lith=True, show_boundaries=True, ve=None)

# sphinx_gallery_thumbnail_number = 4
