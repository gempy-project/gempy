Interpolating properties
------------------------

Once GemPy has built the geometry, the properties inside each unit (grades, porosity,
density, facies) still have to be interpolated. These pages use the ``property_estimation``
plugin in ``gempy_plugins`` to do that inside the units and fault blocks of a model:
kriging, Gaussian simulation with and without conditioning data, and facies from
truncated Gaussian fields. Each page shows its steps in 2D and 3D figures and ends with
the choices it made, what changes with real data, and a couple of exercises.

The geostatistics are plain `GSTools <https://geostat-framework.readthedocs.io>`_ objects
or the plugin's Gaussian-field simulators; the distances can be Euclidean or geological
(see the previous section). Each page opens with a **Requirements** box and ends with a
**Built with** cell; see :ref:`optional_plugins` for the plugin extras. The resource
series in the next section applies all of this to one deposit.

.. list-table::
   :header-rows: 1
   :widths: 6 30 64

   * - Page
     - Topic
     - What you learn
   * - 1
     - Kriging
     - Domain-aware kriging and simulation with GSTools, respecting units and fault blocks
   * - 2
     - Gaussian simulation
     - Unconditional Gaussian fields in a unit: variogram, range, anisotropy, realizations
       and their statistics
   * - 3
     - Conditional simulation
     - Conditioning realizations to data, kriging against simulation, and the spread of
       the realizations
   * - 4
     - Facies
     - Truncated Gaussian facies and continuity that changes from place to place
