Working in Jupyter
==================

This page is for readers who run GemPy in a Jupyter notebook (JupyterLab, classic
Notebook, VS Code, Colab). It covers how to get the gallery pages as notebooks, how the
interactive 3D plots work, and what to do on a machine without a screen.

.. contents::
   :local:
   :depth: 1

Download a gallery page as a notebook
-------------------------------------

Every page in the getting-started tutorials and the other
gallery sections is a Python script that sphinx-gallery also converts to a notebook. At the
bottom of each page there are three links:

* **Download Jupyter notebook** (``.ipynb``)
* **Download Python source code** (``.py``)
* **Download zipped**, a zip file with both

The same links appear in the right-hand sidebar of the page. The notebook has the page's
prose as Markdown cells and its code as code cells, in the same order. Its first cell
is added by the documentation build, not by the page author::

    %matplotlib inline
    from pyvista import set_plot_theme
    set_plot_theme('document')

It sets the inline Matplotlib backend and PyVista's ``document`` theme (white
background). You can keep it or replace it with your own settings.

A few things to know when you run a downloaded notebook:

* The notebook does not contain the figures of the web page. Run the cells to produce
  them.
* The 3D figures on the web page are rendered off screen when the documentation is
  built. In your notebook, ``gpv.plot_3d`` behaves as described in the next section,
  so read it before you run the first 3D cell.
* Pages that need packages beyond core GemPy list them in a *Requirements* card at the
  top. Install them in the kernel's environment (see below).

Install into the kernel's environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A common source of ``ModuleNotFoundError`` in a notebook is that ``pip`` installed the
package into a different Python than the one the kernel uses. Inside a notebook, use the
``%pip`` magic, which targets the kernel's Python, and restart the kernel afterwards:

.. code-block:: python

    # Illustrative: this is a notebook cell, not a script.
    %pip install gempy gempy_viewer "pyvista[jupyter]"

``pyvista[jupyter]`` pulls in the packages for PyVista's interactive notebook backends
(``trame`` and its helpers, ``ipywidgets``, ``IPython``). See the
:doc:`installation page </installation>` for the other GemPy extras.

3D plots in a notebook
----------------------

``gempy_viewer.plot_3d`` draws with PyVista. Two of its settings matter in a notebook.

``plot_3d`` does not auto-detect the notebook
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PyVista can detect that it runs inside a Jupyter kernel and then show plots inline.
``plot_3d`` turns that detection off: it creates the PyVista plotter with
``notebook=False`` unless you pass ``notebook`` yourself in ``kwargs_plotter``. With the
default, ``plot_3d`` calls ``Plotter.show()`` the desktop way and opens a separate VTK
window on a machine with a display. It does not draw into the notebook. On a machine
without a display PyVista only warns that the system does not appear to run an X
server, and the kernel will likely crash or restart when it renders (see
:ref:`jupyter-errors`).

To get an inline plot, tell the plotter it is in a notebook:

.. code-block:: python

    # Illustrative: needs a running notebook.
    import gempy_viewer as gpv

    gpv.plot_3d(geo_model, kwargs_plotter={"notebook": True})

With ``notebook=True`` PyVista renders off screen and hands the result to the notebook
backend set in its theme. Which backend that is, and how to choose it, is the next
section. If the default ``trame`` backend is not installed, PyVista warns and falls
back to a static picture.

The other ``plot_3d`` arguments that matter here:

``show``
    ``True`` by default. ``show=False`` builds the scene and returns without displaying
    it. The return value is a ``GemPyToVista`` object whose ``.p`` attribute is the
    PyVista plotter, so you can add your own meshes and call ``.p.show()`` later.

``image``
    ``image=True`` renders off screen, copies the picture into a Matplotlib figure and
    closes the plotter. The result is a static picture that works in any notebook and
    in any script, and it needs no notebook backend. It is the most portable option and
    the one to use in a headless environment. You cannot rotate it.

``kwargs_plotter``
    A dictionary passed to ``pyvista.Plotter``. This is where ``notebook=True`` goes.
    Other ``Plotter`` arguments, such as ``off_screen`` and ``window_size``, also go
    here.

``plotter_type``
    Only ``'basic'`` (the default) is implemented. ``'notebook'`` and ``'background'``
    raise ``NotImplementedError``. The notebook behavior comes from the
    ``notebook`` argument above, not from ``plotter_type``.

``fig_path``
    Saves a screenshot to this path. ``plot_3d`` passes it to ``Plotter.show``, which
    closes the plotter afterwards, so use it together with ``show=False`` and call
    ``.p.show(screenshot=...)`` yourself if you need more control. With the default
    ``show=True`` a later ``.p.show()`` on the returned object raises ``RuntimeError:
    This plotter has been closed and cannot be shown.``

The following script runs anywhere. It builds a one-surface model and draws it as a
static image, which is what the ``image=True`` route gives you in a notebook as well:

.. code-block:: python

    import gempy as gp
    import gempy_viewer as gpv

    geo_model = gp.create_geomodel(
        project_name="notebook_demo",
        extent=[0, 1000, 0, 1000, 0, 1000],
        refinement=4,
        structural_frame=gp.data.StructuralFrame.initialize_default_structure(),
    )
    gp.add_surface_points(
        geo_model, x=[300, 700, 500], y=[500, 500, 300], z=[300, 300, 300],
        elements_names=["surface1"] * 3,
    )
    gp.add_orientations(
        geo_model, x=[500], y=[500], z=[300], elements_names=["surface1"],
        pole_vector=[[0, 0, 1]],
    )
    gp.compute_model(geo_model)

    gpv.plot_3d(geo_model, image=True)

Choosing a PyVista notebook backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the plotter has ``notebook=True``, the backend decides how the scene reaches the
page. Do not use ``pv.set_jupyter_backend(...)`` for this with ``plot_3d``: every
``plot_3d`` call resets PyVista's global theme to ``document``, which reloads the
backend from the ``PYVISTA_JUPYTER_BACKEND`` environment variable (``trame`` if it is
unset) and discards your setting. Use one of these two routes instead.

Set the environment variable in the first cell, before the first ``plot_3d`` call:

.. code-block:: python

    # Illustrative: needs a running notebook.
    import os

    os.environ["PYVISTA_JUPYTER_BACKEND"] = "static"

Or choose the backend for a single plot, by building the scene with ``show=False`` and
showing it yourself:

.. code-block:: python

    # Illustrative: needs a running notebook.
    gpv_plot = gpv.plot_3d(geo_model, show=False, kwargs_plotter={"notebook": True})
    gpv_plot.p.show(jupyter_backend="static")

To set it for a whole environment, export ``PYVISTA_JUPYTER_BACKEND`` before starting
Jupyter. The default is ``trame`` in the PyVista version this page was checked against
(0.47), whether or not trame is installed.

.. list-table::
   :header-rows: 1
   :widths: 14 46 40

   * - Backend
     - What you get
     - Needs
   * - ``static``
     - One picture. No rotation. Works in any notebook, including exported ones.
     - Nothing beyond PyVista and IPython. On a headless server it still needs a
       virtual framebuffer.
   * - ``trame``
     - Interactive scene, rendered by the Python process and streamed to the browser.
       Rotation stays smooth for large meshes, with some lag on slow connections.
     - ``pyvista[jupyter]``. On a remote or cloud Jupyter,
       ``jupyter-server-proxy`` must be installed in the Jupyter *server's*
       environment, which can differ from the kernel's. A virtual framebuffer on a
       headless server.
   * - ``client``
     - Interactive scene rendered by the browser (vtk.js). No round trip to Python
       while you rotate, but the whole scene is sent to the browser and some VTK
       features are not available there.
     - ``pyvista[jupyter]``. Works without a display on the server.
   * - ``html``
     - Like ``client``, embedded as static HTML, so the scene stays interactive in the
       saved notebook and on a web page.
     - ``pyvista[jupyter]``. Large scenes make large notebook files.
   * - ``none``
     - Nothing is drawn in the notebook; PyVista uses a desktop window.
     - A display.

A reasonable choice:

* Local JupyterLab with a display: ``trame``. Use ``client`` if the scene feels slow.
* Remote or cloud Jupyter, or a notebook you will share as a file: ``client`` or
  ``html``, which do not need rendering on the server. Use ``static`` if you only need
  a picture.
* Nothing works, or you only need a figure: ``plot_3d(..., image=True)``.

This is also how the gallery pages behave: their 3D figures are captured by
sphinx-gallery's PyVista scraper and shown as a static picture with an interactive tab.

.. _jupyter-headless:

Headless servers, remote Jupyter and Colab
------------------------------------------

A *headless* machine has no screen. This includes most servers, containers, CI runners
and hosted notebooks. VTK can render without a screen only through a virtual or
off-screen mechanism. Pick the one your machine supports:

1. **Off-screen rendering.** Set the environment variable ``PYVISTA_OFF_SCREEN=true``
   before PyVista is imported (or set ``pyvista.OFF_SCREEN = True`` right after the
   import). ``plot_3d(..., image=True)`` already sets off-screen rendering for the
   plotter it creates. Whether off-screen rendering works without an X server depends on
   how the installed VTK was built (EGL or OSMesa). If it fails with an X server error,
   use option 2.
2. **A virtual framebuffer (Xvfb).** On Debian or Ubuntu, install it once:

   .. code-block:: bash

       sudo apt-get install -y xvfb libgl1

   Then either start it for the whole session with ``xvfb-run jupyter lab``, or start
   it from the notebook before the first plot:

   .. code-block:: python

       # Illustrative: needs Xvfb installed on the machine.
       import pyvista as pv

       pv.start_xvfb()

   (Older Debian and Ubuntu releases call the OpenGL package ``libgl1-mesa-glx``; it no
   longer exists on Ubuntu 24.04 or Debian 12.)
3. **The ``client`` or ``html`` backend.** These render in your browser and do not need
   the server to draw anything. PyVista's own check for a display skips them.
   Choose them with ``PYVISTA_JUPYTER_BACKEND`` as described above.

Remote Jupyter (JupyterHub, a server you reach over SSH or through a port forward)
    The ``trame`` backend has to reach a second web server that PyVista starts next to
    the kernel. ``jupyter-server-proxy`` (a dependency of ``pyvista[jupyter]``) must be
    installed in the Jupyter *server's* environment, which can differ from the
    kernel's. Install it there and restart Jupyter. If you cannot change the server, use ``client``, ``html`` or ``static``,
    which send everything through the notebook connection.

Google Colab
    Colab has no display. The usual recipe is to install the packages and start Xvfb in
    the first cell, then pick a backend:

    .. code-block:: python
       :force:

        # Illustrative: a Colab notebook cell.
        !apt-get -qq install xvfb libgl1
        %pip install gempy gempy_viewer "pyvista[jupyter]"

        import os
        import pyvista as pv
        pv.start_xvfb()
        os.environ["PYVISTA_JUPYTER_BACKEND"] = "html"   # or "static"

    We have not tested these cells on a current Colab image. Colab's pre-installed
    package versions change, so if an import fails after the install, restart the runtime
    and run the cells again. ``plot_3d(..., kwargs_plotter={"notebook": True})`` is still
    needed for inline output.

2D plots (``gpv.plot_2d``) use Matplotlib, not PyVista, and work in every notebook with
the inline backend.

.. _jupyter-errors:

Common errors
-------------

A warning ``Failed to use notebook backend ... Falling back to a static output``, and a plain picture
    PyVista's default notebook backend is ``trame`` and its packages are not installed.
    Showing a plot then warns and falls back to a static image. Install
    ``pyvista[jupyter]`` in the kernel's environment (see ``%pip`` above) and restart
    the kernel to get the interactive scene. To avoid the warning, set
    ``PYVISTA_JUPYTER_BACKEND=static``.

``ImportError: Please install trame dependencies: pip install "pyvista[jupyter]"``
    PyVista raises this only when you select a backend explicitly (for example
    ``pv.set_jupyter_backend("trame")``, or ``jupyter_backend="trame"`` in
    ``Plotter.show``) and trame is missing. Install the extra as above.

``ImportError: Install IPython to display with pyvista in a notebook.``
    PyVista checks for IPython when you set a notebook backend. Run the line inside a
    notebook kernel, or install ``ipython`` in the environment. This error also appears
    if you run a script that calls ``pv.set_jupyter_backend`` outside Jupyter in an
    environment without IPython.

A VTK window opens on the desktop (or nothing appears inline) instead of a notebook plot
    ``plot_3d`` was called without ``kwargs_plotter={"notebook": True}``. See above.

No display: an X server warning, an error such as ``bad X server connection``, or the kernel dies
    On a machine without ``DISPLAY`` or EGL, PyVista warns that the system does not
    appear to run an X server and will likely crash when rendering. The usual outcome is
    a dead or restarted kernel rather than a Python exception; some VTK builds render
    anyway. Use
    ``plot_3d(..., image=True)``, or start Xvfb (``pv.start_xvfb()``) and set
    ``PYVISTA_OFF_SCREEN=true``, or use the ``client`` or ``html`` backend with
    ``notebook=True``. With ``notebook=True`` the plotter is already off screen, so the
    window itself is not the problem, but the ``static`` and ``trame`` backends still
    need a virtual framebuffer to render the picture.

The scene is blank or the cell hangs with ``trame``
    The browser cannot reach PyVista's trame server. On a remote Jupyter, install
    ``jupyter-server-proxy`` and restart the server; behind a corporate proxy, try
    ``client``, ``html`` or ``static``.

``gpv.plot_3d`` shows nothing and returns an object
    You passed ``show=False``. Call ``.p.show()`` on the returned object to display
    it.

See also :doc:`/installation` for installing GemPy and its extras. The glossary
(:doc:`/guides/glossary`) defines the modeling terms used in the gallery pages.
