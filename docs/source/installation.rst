Installation
------------

Quickstart
^^^^^^^^^^

GemPy needs Python 3.10 or newer (``setup.py`` lists 3.10, 3.11 and 3.12 as tested). To install GemPy with
the 2-D and 3-D plotting packages, run:

.. code-block:: bash

    pip install "gempy[base]" pyvista

This installs:

- ``gempy``, the package you import in your scripts.
- ``gempy_engine``, the computation core. It is a dependency of every GemPy install.
- ``gempy-viewer``, ``pandas`` and ``matplotlib``, through the ``base`` extra. ``gempy-viewer`` draws the
  2-D sections and the 3-D views.

``pyvista`` draws the 3-D views and is not part of ``gempy[base]``, so the command lists it
explicitly. ``pip install gempy`` alone installs only ``gempy`` and ``gempy_engine``. That is enough to
build and compute models, but not to plot them.

Check that it works
^^^^^^^^^^^^^^^^^^^

Run this in a Python session or a script. It builds a small example model, computes it and plots a
2-D section.

.. code-block:: python

    import gempy as gp
    import gempy_viewer as gpv
    from gempy.core.data.enumerators import ExampleModel

    print("gempy", gp.__version__)

    model = gp.generate_example_model(ExampleModel.ANTICLINE, compute_model=True)
    print(model.solutions.raw_arrays.lith_block.shape)

    gpv.plot_2d(model)

It prints the GemPy version and the shape of the computed lithology block, and then shows a section
through the model. To test the 3-D view as well, add ``gpv.plot_3d(model)``. This opens an interactive
window, or an inline scene in a notebook (see below).

Virtual environments
^^^^^^^^^^^^^^^^^^^^

Install GemPy into a dedicated environment, so that its dependencies do not clash with other projects.

With ``venv``:

.. code-block:: bash

    python -m venv gempy-env
    source gempy-env/bin/activate        # on Windows: gempy-env\Scripts\activate
    pip install "gempy[base]" pyvista

With ``conda`` or ``mamba`` (use ``conda`` in place of ``mamba`` if you do not have it). The packages
come from PyPI through ``pip``:

.. code-block:: bash

    mamba create -n gempy-env python=3.12
    mamba activate gempy-env
    pip install "gempy[base]" pyvista

Jupyter notebooks
^^^^^^^^^^^^^^^^^

To work in JupyterLab, install it in the same environment as GemPy and start it from there:

.. code-block:: bash

    pip install jupyterlab
    jupyter lab

2-D plots work in a notebook without further setup. Interactive 3-D views need the PyVista
``jupyter`` extra, which installs ``trame`` and the other packages PyVista uses to render in the browser:

.. code-block:: bash

    pip install "pyvista[jupyter]"

If 3-D views do not show in the notebook, select the ``trame`` backend once at the top of the notebook
(see also :doc:`/guides/jupyter`):

.. code-block:: python

    import pyvista as pv

    pv.set_jupyter_backend("trame")

See the `PyVista Jupyter documentation <https://docs.pyvista.org/user-guide/jupyter/index.html>`_ for
the other backends and for running on a remote server.

Optional installs
^^^^^^^^^^^^^^^^^

GemPy defines two extras:

- ``gempy[base]``: ``gempy-viewer``, ``pandas`` and ``matplotlib`` on top of the core install.
- ``gempy[opt]``: everything in ``base``, plus ``gempy_plugins`` and ``gstools`` (see :ref:`optional_plugins`),
  and ``pooch``, ``scipy`` and ``scikit-image``, which are used to download example data and to process
  it.

.. code-block:: bash

    pip install "gempy[opt]" pyvista

There is no ``dev`` extra on ``gempy``. To work on GemPy itself, see the manual installation below.

Which package does what
^^^^^^^^^^^^^^^^^^^^^^^

Several package names appear in the documentation. This table shows what each one does and when you
need to install it yourself.

.. list-table::
   :header-rows: 1
   :widths: 18 20 32 30

   * - Package (import name)
     - Install
     - What it does
     - You need it when
   * - ``gempy`` (``gempy``)
     - ``pip install gempy``
     - The model API: data, structural frame, grids, ``gp.compute_model``.
     - Always.
   * - ``gempy_engine`` (``gempy_engine``)
     - Installed with ``gempy``
     - The numerical core. You configure it through ``gp.data.GemPyEngineConfig``.
     - Never installed on its own for normal use.
   * - ``gempy-viewer`` (``gempy_viewer``)
     - ``pip install gempy-viewer``; installed by ``gempy[base]``
     - 2-D and 3-D plots (``gpv.plot_2d``, ``gpv.plot_3d``).
     - You want to look at a model.
   * - ``pyvista`` (``pyvista``)
     - ``pip install pyvista``; not part of any ``gempy`` extra
     - Renders the 3-D views.
     - You use ``gpv.plot_3d``.
   * - ``gempy_plugins`` (``gempy_plugins``)
     - ``pip install "gempy[opt]"`` or its own extras
     - Property estimation, topology and other workflows kept outside core GemPy
       (see :ref:`optional_plugins`).
     - You use one of those workflows.
   * - ``subsurface-terra`` (``subsurface``)
     - ``pip install subsurface-terra``; not installed by any ``gempy`` extra
     - Data formats and readers. GemPy uses it for ``gp.set_topography_from_file`` (together with
       ``rasterio``), borehole desurveying and data exchange.
     - You load a topography file or boreholes, or exchange data with other tools. See
       :ref:`sphx_glr_tutorials_c_advanced_h08_subsurface_io.py` and
       :ref:`sphx_glr_tutorials_first_steps_k11_topography_from_dem.py`.

Pages in the how-to section list the packages they need beyond core GemPy (for example ``geopandas``,
``rasterio`` or ``mplstereonet``) in a Requirements card at the top.

GPU and PyTorch
^^^^^^^^^^^^^^^

By default GemPy computes with NumPy on the CPU. Some features, such as GPU computation, use the PyTorch
backend and require `PyTorch <https://pytorch.org/get-started/locally/>`_. Follow the PyTorch
instructions to pick the build that matches your CUDA version, then select the backend and GPU in the
engine configuration, for example:

.. code-block:: python

    import gempy as gp

    config = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.PYTORCH, use_gpu=True)

Pass it to ``gp.compute_model(model, engine_config=config)``. The default backend and the ``use_gpu`` default are read from the
``DEFAULT_BACKEND`` and ``GEMPY_USE_GPU`` environment variables (or a ``.env`` file such as
``~/.env_gempy_engine``). The default backend is NumPy unless ``DEFAULT_BACKEND`` is set; installing
PyTorch does not change it. See :doc:`/guides/performance`.

.. _optional_plugins:

Optional plugins
^^^^^^^^^^^^^^^^

Some workflows, such as property estimation and topology analysis, live in ``gempy_plugins``,
a separate package maintained in its own repository rather than in core GemPy.
``pip install "gempy[opt]"`` already pulls in ``gempy_plugins`` and ``gstools``. To install only
what a given workflow needs, use the matching extra:

.. code-block:: bash

    pip install "gempy_plugins[property-estimation]"

The extras are:

- ``property-estimation`` and ``property-estimation-viz``: domain-aware kriging and simulation, and their plots.
- ``topology``: adjacency graphs and topology look-up tables for computed models.
- ``volume-mesh``: tetrahedral volume meshes.
- ``resource-reporting``, ``resource-reporting-viz`` and ``resource-reporting-ensembles``: resource-reporting
  evidence, its plots, and ensemble runs (alpha).
- ``geological-simulation`` and ``geological-simulation-viz``: geological simulation and its plots.
- ``property-estimation-drillholes``: ``subsurface-terra`` and ``pandas``, for ``DrillholeSamples.from_borehole_set``.
- ``resource-reporting-report``: ``weasyprint`` for report output (HTML output also needs ``pandoc`` on the PATH).
- ``dev``: test tooling only (``pytest``, ``approvaltests``). Combine it with the extras of the plugins you
  test, for example ``pip install "gempy_plugins[dev,topology]"``.

The ``gempy_plugins`` ``setup.py`` and README are the source of truth for what each extra installs.

Every tutorial that uses a plugin follows the same convention. It opens with a **Requirements**
box that gives the install command, each package used beyond core GemPy and what it is used
for, the module's maturity (``stable``, ``beta``, ``alpha`` or ``wip``) and where it is maintained. It ends with a
**Built with** cell that prints the package versions the page was generated with. See
:ref:`sphx_glr_tutorials_f_interpolation_a01_kriging.py` and
:ref:`sphx_glr_tutorials_c_advanced_d04_topology.py` for examples.

Manual installation
^^^^^^^^^^^^^^^^^^^

To work on the latest development version, clone the repository and install it in editable mode:

.. code-block:: bash

    git clone https://github.com/gempy-project/gempy.git
    cd gempy
    pip install -e .
    pip install -r requirements/dev-requirements.txt

``requirements/dev-requirements.txt`` includes the optional and base requirements, ``pytest`` and PyTorch.
The documentation build uses ``requirements/docs_requirements.txt``.
