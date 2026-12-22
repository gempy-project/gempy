.. _writing_docs:

Writing a documentation page
============================

This guide is for contributors who want to add a tutorial to the gallery or a guide like this
one. It covers where files go, how a gallery page is built, the house style, the Requirements
card and **Built with** cell for pages that need extra packages, how to run a single page,
and how to build the whole site. For code contributions in general, see
`CONTRIBUTING.md <https://github.com/gempy-project/gempy/blob/main/CONTRIBUTING.md>`_; for the
release and publishing procedure of the documentation, see the "Documentation update" section of
`DevelopersGuide.md <https://github.com/gempy-project/gempy/blob/main/DevelopersGuide.md>`_.

Two kinds of page
-----------------

* **Gallery pages** are Python scripts: tutorials in ``examples/tutorials/<section>/``, recipes for
  one task in ``examples/how_to/<section>/`` and finished models in ``examples/examples/<section>/``.
  The documentation build runs them with `sphinx-gallery <https://sphinx-gallery.github.io/>`_ and
  turns them into pages under ``docs/source/tutorials/<section>/`` (or ``how_to``, or
  ``examples``), with their output and figures. Use a gallery
  page whenever the reader should see code run.
* **Guides** are reStructuredText files in ``docs/source/`` (this page is
  ``docs/source/guides/writing_docs.rst``). Use a guide for concepts, reference and
  procedures, where the text matters more than a live run. Add a new guide to a card and
  a toctree in ``docs/source/guides/index.rst``; a page that no toctree lists is built with a warning.

Gallery layout
--------------

Each section of the gallery is a folder, here one under ``examples/tutorials/``::

    examples/tutorials/
        README.rst                  title and intro of the whole gallery
        b_fundamentals/
            README.rst              title and intro of this section
            a01_basics.py           one page per file
            b02_cross_section.py
            ...
            _hidden/                scripts that are not part of the gallery

Rules that the build relies on:

* Every section folder has a ``README.rst``. Its first heading is the section title, followed by
  a short paragraph on what the section covers and what it needs (core GemPy, or which plugins).
  A subfolder without a ``README.rst`` is skipped by sphinx-gallery without any warning, so a
  new section whose README is missing simply does not appear. The same rule keeps ``_hidden``
  folders, such as ``examples/tutorials/b_fundamentals/_hidden``, out of the gallery: they hold
  scripts that are not pages. A subfolder with a README inside a section becomes a nested
  section (see ``c_advanced/json_io``).
* Files are named ``<letter><two digits>_<topic>.py``, for example ``c03_grids.py``. Pages are
  sorted by file name (``within_subsection_order`` is ``FileNameSortKey``), so the prefix sets
  the reading order. The file stem is part of the page's URL and cross-reference label, so
  choose it once.
* The order of the sections is set by ``subsection_order`` in ``sphinx_gallery_conf`` in
  ``docs/source/conf.py``, which lists the section folders explicitly. A new section has to be
  added there, otherwise it falls under the ``"*"`` entry at the end. The folder letter does not
  decide the order: ``c_advanced`` is listed last on purpose. ``conf.py`` is shared, so change it
  in a separate, small commit and mention it in the pull request.

To link to a gallery page from another page, use the label sphinx-gallery generates from the section
and the file stem:

.. code-block:: rst

    :ref:`sphx_glr_tutorials_b_fundamentals_a01_basics.py`

To link to a guide, use ``:doc:`` with the path from ``docs/source`` and no extension, for example
``:doc:`/guides/writing_docs```.

Anatomy of a gallery page
-------------------------

A page has a module docstring and a series of cells. The docstring becomes the top of the page: a
title underlined with ``===``, a one-line subtitle, and a short introduction that says what the
reader will do and learn. Cells start with ``# %%``. The comment lines right after a ``# %%``
line form a text block written in reStructuredText; the rest of the cell is code, and all code
runs in order, in one shared namespace. Comments inside a code block stay code comments. A
heading inside a prose cell is a comment line followed by a comment line of dashes.
A page ends with the ``sphinx_gallery_thumbnail_number`` line.

This is a minimal template. It runs on the default CPU engine in about 20 seconds:

.. code-block:: python

    """
    Title of the Page
    =================

    One-line subtitle saying what the page shows

    The introduction: two or three sentences on what the reader does here, what they need to
    know first, and what they will have at the end. Define a term the first time it appears.
    """

    # sphinx_gallery_start_ignore
    import warnings

    import matplotlib.pyplot as plt

    warnings.filterwarnings("ignore")


    def legend_outside():
        """Move the input-data legend of the last 2D plot to the right of the section."""
        legend = plt.gcf().axes[0].get_legend()
        legend.set_loc("upper left")
        legend.set_bbox_to_anchor((1.01, 1.0))
    # sphinx_gallery_end_ignore
    import gempy as gp
    import gempy_viewer as gpv

    # %%
    # Load the data
    # -------------
    # Surface points and orientations come from the ``gempy_data`` repository. The hashes make
    # ``pooch`` check the download.

    # %%
    data_path = 'https://raw.githubusercontent.com/cgre-aachen/gempy_data/master/'
    input_dir = data_path + "data/input_data/getting_started/"

    geo_model = gp.create_geomodel(
        project_name='template',
        extent=[0, 2000, 0, 2000, 0, 750],
        refinement=4,
        importer_helper=gp.data.ImporterHelper(
            path_to_orientations=input_dir + "simple_fault_model_orientations.csv",
            path_to_surface_points=input_dir + "simple_fault_model_points.csv",
            hash_surface_points="4cdd54cd510cf345a583610585f2206a2936a05faaae05595b61febfc0191563",
            hash_orientations="7ba1de060fc8df668d411d0207a326bc94a6cdca9f5fe2ed511fd4db6b3f3526",
        )
    )

    # %%
    # The file holds points for one fault surface and four stratigraphic surfaces. ``map_stack_to_surfaces`` puts them
    # into two groups, and ``set_is_fault`` marks the first group as a fault.

    # %%
    gp.map_stack_to_surfaces(
        gempy_model=geo_model,
        mapping_object={
            "Fault_Series": 'Main_Fault',
            "Strat_Series": ('Sandstone_2', 'Siltstone', 'Shale', 'Sandstone_1'),
        },
    )
    gp.set_is_fault(geo_model, ["Fault_Series"])

    # %%
    # Compute and look at the model
    # -----------------------------
    # Every figure a cell creates is shown below it. A table or other value is shown only if it
    # is the last expression of the cell.

    # %%
    gp.compute_model(geo_model)
    gpv.plot_2d(geo_model, cell_number=5)
    legend_outside()

    # %%
    # What to take away
    # -----------------
    # * One sentence per point the page made.

    # sphinx_gallery_thumbnail_number = 1

Conventions for the parts of a page:

* **Title and subtitle.** Title in title case, subtitle a single line without a final full stop.
* **Cells.** One idea per cell. Put the prose that explains a result before or after the cell
  that produces it, not inside the code.
* **Headings.** Inside a page use ``# ---`` underlines, as in the template. Keep to one level
  below the title where you can.
* **Thumbnail.** ``# sphinx_gallery_thumbnail_number = N`` picks the Nth figure of the page
  (counting from 1; ``-1`` is the last) as the card image in the gallery index. Choose the figure
  that best represents the page, usually a model section or a 3D view, not a plot of an axis.
* **Speed.** The documentation build runs every page. Aim for under a minute on a CPU: small
  resolutions and a ``refinement`` of 4 or 5 unless the page is about refinement itself.
* **Files.** A page may write files while it runs, for example a saved model. Delete them before
  you commit, and check ``git status``.

Terminology
^^^^^^^^^^^

Use "GemPy" in prose and ``gempy`` only for the package and the import. A *surface* is a boundary;
a *unit* (or layer) is the rock between two surfaces. *Surface points* are points on a surface and
*orientations* are dip measurements, the gradient of the surface. Units are grouped into
*structural groups*, "groups" for short. Older pages and API names call them "series" or "stacks"
(for example ``map_stack_to_surfaces``); say so once where it is relevant. The first entry of
the group order is the youngest. The relations are erode, onlap, fault and basement. Link new terms
to :doc:`/guides/glossary` where they first appear on pages for beginners.

Write plain, direct sentences, and define a term once. Avoid "simply", "just" and "easy". Every
statement about GemPy's behaviour must hold for the current code; when you are unsure, read the
source.

House style
-----------

The look of the figures is set once, for the whole gallery, in
``docs/source/gp_gallery_style.py`` and ``docs/source/gempy.mplstyle``. Before every page,
sphinx-gallery calls ``reset_style`` from that module (the ``reset_modules`` entry in
``sphinx_gallery_conf``), which applies the matplotlib style, the PyVista theme (document theme,
a fixed window size, fonts and colours), and the pandas display options. As a result:

* **No per-page styling.** Do not set fonts, font sizes, colours, colormaps, figure sizes or
  PyVista themes in a page, and do not call ``plt.style.use``. If the style needs to change, change
  it in ``gp_gallery_style.py`` so that every page changes with it.
* **Let the viewer choose colours.** The unit colours come from the model, so the same unit has
  the same colour on every figure.
* **Legend outside the axes.** ``gempy_viewer`` places the legend of a 2D section inside the
  axes, where it can hide data. Move it to the right of the axes. The pattern, used in
  ``examples/tutorials/b_fundamentals/a01_basics.py``, is a helper defined inside an ignore block
  and called after the plot:

  .. code-block:: python

      # sphinx_gallery_start_ignore
      import matplotlib.pyplot as plt


      def legend_outside():
          """Move the input-data legend of the last 2D plot to the right of the section."""
          legend = plt.gcf().axes[0].get_legend()
          legend.set_loc("upper left")
          legend.set_bbox_to_anchor((1.01, 1.0))
      # sphinx_gallery_end_ignore

  Pages that build their own matplotlib figures use a variant that takes the axes, such as
  ``legend_outside(ax, handles)`` in ``g_resource_estimation/l12_extrapolation.py``.
* **Ignore blocks.** Code between ``# sphinx_gallery_start_ignore`` and
  ``# sphinx_gallery_end_ignore`` runs but is not shown on the page. Use it for what would distract
  the reader: silencing a warning, or a plot helper such as ``legend_outside``. Do not hide code
  that the reader needs to reproduce a result.
* **Config comments.** ``remove_config_comments`` is on, so ``# sphinx_gallery_*`` lines never
  show on the page.

Requirements card and Built with cell
-------------------------------------

Core GemPy means ``gempy``, ``gempy_engine`` and ``gempy_viewer`` with the default numpy backend.
A page that needs anything else, such as ``gempy_plugins``, ``subsurface``, ``flopy`` or PyTorch,
follows the convention described under :ref:`optional_plugins` in the installation guide. It has
two parts.

**Requirements card.** In the module docstring, after the introduction, a card with the ``gp-requirements``
class (styled in ``docs/source/_static/gempy.css``). It holds the maturity of the module
(``stable``, ``beta``, ``alpha`` or ``wip``), the run time, where the package is maintained, the
install command, and the packages used beyond core GemPy with what each is used for:

.. code-block:: rst

    .. card:: Requirements
       :class-card: gp-requirements

       :bdg-success:`stable` :bdg-secondary-line:`runs in about 1 s`
       :bdg-secondary-line:`maintained in gempy_plugins`

       .. code-block:: bash

          pip install "gempy_plugins[topology]"

       **Beyond core GemPy:** ``gempy_plugins`` (topology analysis: adjacency graph,
       centroids, look-up tables), ``matplotlib`` (adjacency-matrix plot)

Take the extra to install from the list in :ref:`optional_plugins`; the ``gempy_plugins``
``setup.py`` and README are the source of truth. The maturity badge is ``:bdg-success:`` for ``stable``, ``:bdg-info:`` for ``beta`` and
``:bdg-warning:`` for ``alpha``. There is no convention for ``wip`` yet; ask in the pull request. Pages that use only core GemPy and still carry a card say
``maintained in core GemPy``. See ``examples/tutorials/f_interpolation/a01_kriging.py`` for a
page with a full card.

**Built with cell.** The last cells of the page: a prose cell titled "Built with" and a code cell
that tabulates the versions of the packages the page used, so a reader can compare their
environment with the one that produced the page. Copy the cell from
``examples/tutorials/c_advanced/e05_gradients_and_pytorch.py`` and change the package tuple to
the packages your page imports. The cell imports ``sys`` itself and uses pandas as ``pd``, so
import pandas in the page. Keep it as the last cell. Pages that use only core GemPy need neither the card nor the cell, and the section
``README.rst`` says so in its "Needs" line.

Data
----

Pages must run on a clean checkout, so they do not read files from your machine. Input data comes
from the ``gempy_data`` repository, `cgre-aachen/gempy_data
<https://github.com/cgre-aachen/gempy_data>`_, through raw GitHub URLs, as in the template. Give
every downloaded file a SHA-256 hash. ``ImporterHelper`` takes ``hash_surface_points`` and
``hash_orientations`` and hands them to ``pooch``, which refuses a file that does not match. To
get the hash of a new file, run the page once without the hash arguments: GemPy prints
``Surface points hash:`` and ``Orientations hash:`` for each file it fetched. Check that the file is the
one you meant, then paste the values. New data files go into ``gempy_data`` first, in a pull request
to that repository; the page links to the file by path on its ``master`` branch. Data
for pages outside the ``ImporterHelper`` path can be fetched directly with ``pooch.retrieve`` and a
``known_hash``.

Running one page
----------------

While you write, run the page as a script from its own folder. Relative paths then behave as
they do in the build, and a failed cell is easy to see:

.. code-block:: bash

    $ cd examples/tutorials/b_fundamentals
    $ python a01_basics.py

Run this way, the plots open in windows, and PyVista needs a display. Without one, set
``MPLBACKEND=Agg`` and ``PYVISTA_OFF_SCREEN=true``. The figures then are not saved, and the house
style is not applied, because sphinx-gallery applies it. To see the page as readers will, build only that page
with the Sphinx option that overrides the gallery's ``filename_pattern`` (a regular expression
matched against the file path):

.. code-block:: bash

    $ cd docs
    $ make html SPHINXOPTS="-D sphinx_gallery_conf.filename_pattern=/a01_basics\.py"

Every other gallery page is then listed but not executed. Open ``docs/build/html/index.html`` and
find the page in its section. Check that each figure shows what the prose says about it, that the
legend does not cover data, and that the thumbnail is the figure you meant.

Building the docs
-----------------

The documentation needs the packages in ``requirements/docs_requirements.txt``, which includes
Sphinx, sphinx-gallery, the theme and the other packages the gallery pages import. The build
also needs your checkout of GemPy installed in editable mode, so the pages run against your
branch (``docs/source/conf.py`` imports ``gempy``). From the repository root:

.. code-block:: bash

    $ pip install -e .
    $ pip install -r requirements/docs_requirements.txt
    $ cd docs
    $ make html

``make html`` runs every gallery page, so the first full build can take a long time. The result is
in ``docs/build/html``. sphinx-gallery caches the output of pages it has run, and re-executes a page
when its source changes. To build the text and layout without running any page, use the
target defined in ``docs/Makefile``:

.. code-block:: bash

    $ make html-noplot

``html-noplot`` passes ``-D plot_gallery=0``: the gallery pages appear with their code and prose,
but with no output and no figures. The target ignores ``SPHINXOPTS``, so the single-page
``-D`` option above works only with ``make html``. Use it to check reStructuredText, cross-references and the
toctree. Gallery pages are generated into ``docs/source/tutorials/`` and ``docs/source/how_to/``, as are the backreference
files in ``docs/source/gen_modules``; these folders are build output, so do not commit them.

Before you open a pull request
------------------------------

#. The page runs from top to bottom without errors on the default CPU engine, in under a minute.
#. Every figure shows what the text says. Open them; do not trust the code.
#. No fonts, colours or sizes are set in the page, and no stray files are left next to it.
#. Pages that need extra packages have the Requirements card and the Built with cell, and the
   section ``README.rst`` mentions them.
#. Cross-references resolve: build with ``make html-noplot`` and read the warnings for your page.
#. The commit message starts with a type tag in brackets, ``[DOC]`` (``DevelopersGuide.md`` writes the types as ``DOC:``; the git history uses the bracket form), and the pull request follows ``CONTRIBUTING.md``.
