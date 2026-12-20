Geological space and local anisotropy
-------------------------------------

Grades and other properties are continuous along the layering and change quickly across
it, and folds and faults bend and break that continuity. These pages show how the
``property_estimation`` plugin measures distance in *geological space*: a metric built
from the scalar-field gradients, with an anisotropy ratio and a continuity scale that can
vary from place to place. Each page shows its steps in 2D and 3D figures.
:ref:`sphx_glr_tutorials_g_resource_estimation_p16_anisotropy_and_the_estimate.py` shows
what the metric does to a resource estimate, and
:ref:`sphx_glr_tutorials_b_fundamentals_g07_micro_anisotropy.py` covers the engine's
micro-anisotropic correction, which shapes the surfaces themselves.

The plugin pages need ``gempy_plugins`` (alpha for the local maps, whose accuracy is still
provisional); they open with a **Requirements** box and end with a **Built with** cell.
The resource pages :ref:`sphx_glr_tutorials_g_resource_estimation_d04_spatial_continuity.py`
and :ref:`sphx_glr_tutorials_g_resource_estimation_e05_estimation.py` use the same metric
with a single ratio.

.. list-table::
   :header-rows: 1
   :widths: 6 30 64

   * - Page
     - Topic
     - What you learn
   * - 1
     - The geological metric
     - From scalar-field gradients to metric tensors, the anisotropy ratio, geological
       versus Euclidean distance, and faults as barriers
   * - 2
     - Local anisotropy maps
     - Ratio and continuity maps that vary in space, directional variograms, and what
       they do to simulated fields
   * - 3
     - Embeddings and tetrahedra
     - Landmarks, embedding dimensions and quality checks, the finite basis, and the same
       field model on the grid and on a tetrahedral mesh (whose graph distances are still
       biased long)
