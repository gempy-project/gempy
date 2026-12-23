.. role:: raw-html-m2r(raw)
   :format: html

Installation
------------

Installing ``GemPy``
^^^^^^^^^^^^^^^^^^^^

The latest release version of ``GemPy`` is available via **PyPi**. To install the core version, simply use pip:

.. code-block:: bash

    $ pip install gempy

This will install ``GemPy`` with the minimal required dependencies.

GemPy viewer
^^^^^^^^^^^^

For visualization in 2-D and 3-D, the additional package ``gempy-viewer`` can be used and installed with:

.. code-block:: bash

     $ pip install gempy-viewer

The 3-D visualization is based on `pyvista`. This package needs to be installed separately. Please check:

- PyVista: Installation guide available on the `PyVista installation page <https://docs.pyvista.org/getting-started/installation.html>`_.



Enhanced Installation Options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For additional features, ``GemPy`` offers enhanced installation options:

- Base Features: For the majority of functionalities, install with base dependencies:

  .. code-block:: bash

      $ pip install gempy[base]

- Optional Features: To access optional features such as data download support, install with optional dependencies:

  .. code-block:: bash

      $ pip install gempy[opt]

- Development Version: For development purposes, including testing tools:

  .. code-block:: bash

      $ pip install gempy[dev]


Note: Some advanced functionalities in ``GemPy`` require `PyTorch`. For installation, please follow the
instructions on the `PyTorch installation page <https://pytorch.org/get-started/locally/>`_.

.. _optional_plugins:

Optional plugins
^^^^^^^^^^^^^^^^

Some workflows, such as property estimation and topology analysis, live in ``gempy_plugins``,
a separate package maintained in its own repository rather than in core ``GemPy``.
``pip install gempy[opt]`` already pulls in ``gempy_plugins`` and ``gstools``. To install only
what a given workflow needs, use the matching extra:

.. code-block:: bash

    $ pip install "gempy_plugins[property-estimation]"

The extras are:

- ``property-estimation`` and ``property-estimation-viz``: domain-aware kriging and simulation, and their plots.
- ``topology``: adjacency graphs and topology look-up tables for computed models.
- ``volume-mesh``: tetrahedral volume meshes.
- ``resource-reporting``, ``resource-reporting-viz`` and ``resource-reporting-ensembles``: resource-reporting
  evidence, its plots, and ensemble runs (alpha).
- ``geological-simulation`` and ``geological-simulation-viz``: geological simulation and its plots.
- ``dev``: everything needed to run the ``gempy_plugins`` test suite.

The ``gempy_plugins`` ``setup.py`` and README are the source of truth for what each extra installs.

Every tutorial that uses a plugin follows the same convention. It opens with a **Requirements**
box that gives the install command, each package used beyond core ``GemPy`` and what it is used
for, the module's maturity (``stable``, ``beta``, ``alpha`` or ``wip``) and where it is maintained. It ends with a
**Built with** cell that prints the package versions the page was generated with. See
:ref:`sphx_glr_tutorials_f_interpolation_a01_kriging.py` and
:ref:`sphx_glr_tutorials_c_advanced_d04_topology.py` for examples.

Manual Installation
^^^^^^^^^^^^^^^^^^^

For the latest, cutting-edge version of ``GemPy``, you can clone the repository and install it manually:

1. Clone the repository:

   .. code-block:: bash

       $ git clone https://github.com/cgre-aachen/gempy.git

2. Navigate to the root of the cloned repository and install using pip:

   .. code-block:: bash

       $ pip install -e .

Dependencies
^^^^^^^^^^^^

``GemPy`` relies on numerous open-source libraries. Core dependencies are automatically installed with the package. Enhanced functionalities require additional dependencies, structured as follows:

- Core Dependencies: Installed with the basic package.
- Base Dependencies: Additional libraries for extended functionalities (`base-requirements.txt`).
- Optional Dependencies: Libraries for optional features (`optional-requirements.txt`).
- Development Dependencies: Tools needed for development (`dev-requirements.txt`).

