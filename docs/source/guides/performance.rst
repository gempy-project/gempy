Performance and hardware
========================

This page is for models that are slow to compute or that run out of memory. It
lists what drives the cost of a model and which settings change it. Timings on
this page were measured on one CPU with a small example model. Use the snippets
to measure your own model, because the numbers depend on your machine and data.

What costs time and memory
--------------------------

A computation has three kinds of step. The groups are the structural groups
that share one scalar field; older pages and API names call them "series" or
"stacks".

1. Once per group and per call of ``gp.compute_model``, it builds the kernel
   matrix from the surface points and orientations and solves a linear system.
   The default ``cache_mode`` of the interpolation options keeps the solved
   weights in memory, so every octree level reuses them (with ``compute_grads=True`` the cache is
   off and the solve repeats per level). This cost grows with
   the number of input points, not with the grid.
2. Per octree level and per group, it evaluates the scalar field at every cell
   centre of the level. This cost grows with the number of cells.
3. Per octree level, it selects the cells to refine for the next level. If mesh
   extraction is on, it then extracts the surfaces.

So a model is slow for one of two reasons: many input points (step 1) or many
cells (steps 2 and 3). Because step 1 runs once, extra octree levels mostly add
evaluation cost. The sections below deal with each, after the choice of
backend.

Backends and precision
----------------------

``gp.data.GemPyEngineConfig`` selects how a model is computed. It is passed as
the second argument of ``gp.compute_model``. Its fields are:

* ``backend``: ``gp.data.AvailableBackends.numpy`` or
  ``gp.data.AvailableBackends.PYTORCH``. The default comes from the
  ``DEFAULT_BACKEND`` environment variable (``numpy`` if it is not set).
* ``dtype``: ``"float64"`` or ``"float32"``. ``None`` uses the
  ``DEFAULT_TENSOR_DTYPE`` environment variable (``float64`` if it is not set).
* ``use_gpu``: run on a CUDA GPU. The default is ``True`` only if the
  environment variable ``GEMPY_USE_GPU`` is set to ``True``.
* ``use_pykeops``: use PyKeOps to evaluate the scalar field on the grid. ``None`` keeps the
  ``DEFAULT_PYKEOPS`` environment default, which is ``False``.
* ``compute_grads``: keep the gradient graph. Leave it ``False`` unless you
  differentiate through the model, for example for inference.

The simplest way to use the environment variables is to set them in the shell
before you start Python and import ``gempy``. Both ``gempy`` and ``gempy_engine``
also load a ``.env`` file when they are imported, and a variable that is already
set is never overridden, so the first source that defines a variable wins.
``GEMPY_USE_GPU`` is read when ``gempy`` is imported, as the default of
``GemPyEngineConfig``. ``GEMPY_GPU_FALLBACK`` is read on every call of
``gp.compute_model``. Fields passed in ``GemPyEngineConfig`` take effect on
every call.

The two backends compute the same model. numpy is the default and is the
simplest to run. PyTorch is needed for gradients and to run the whole
computation on a GPU; with numpy, only the PyKeOps evaluation (next section)
can use the GPU. Both backends run on the CPU as well.

float32 halves the memory of the arrays and is faster, especially on a GPU. It
is also less accurate. The kernel matrix of a group can be badly conditioned,
and in float32 some inputs make a few per cent of the cells change unit
compared with float64. The default stays at float64 for this reason. Read
:doc:`/numerical_robustness` before you switch a real model to float32, and
compare the lithology block (``solutions.raw_arrays.lith_block``) of the two
precisions on your own model.

GPU and PyKeOps
---------------

PyKeOps evaluates the scalar field on the grid without building the full
cells-by-points kernel matrix in memory, which helps when the grid has many
cells. It does not make the solve for the weights lazy: the solve stays dense,
so PyKeOps does not allow many more input points. (A lazy PyKeOps solve exists
behind the environment variable ``PYKEOPS_SOLVER=True``, but it needs the
PyTorch backend and raises an error with numpy. It falls back to a dense solve
with a warning for groups with faults, with symmetric equilibration or with
condition-number optimization. Treat it as experimental.)
PyKeOps is an optional package. It needs a C++ compiler, and ``nvcc`` for the
GPU, and it compiles its kernels on first use, which can take a while and is
cached afterwards. Enable it with:

.. code-block:: python

    config = gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.PYTORCH,
        use_gpu=True,
        use_pykeops=True,
        dtype="float32",
    )

What each flag does, according to the engine code:

* With the PyTorch backend, ``use_gpu=True`` moves the computation to CUDA. If
  PyTorch has no CUDA device, ``gp.compute_model`` raises a ``RuntimeError``,
  unless the environment variable ``GEMPY_GPU_FALLBACK`` is ``True``. In that
  case it prints a message and computes on the CPU.
* With the numpy backend, ``use_gpu`` only has an effect together with
  ``use_pykeops=True``: the PyKeOps grid evaluation then runs on the GPU, while
  the solve stays on the CPU. Without PyKeOps the numpy backend always runs on
  the CPU.
* ``use_pykeops=True`` raises an error if ``pykeops`` is not installed.

The same settings can be made once for a session with environment variables:
``DEFAULT_BACKEND=PYTORCH``, ``DEFAULT_PYKEOPS=True``,
``DEFAULT_TENSOR_DTYPE=float32`` and ``GEMPY_USE_GPU=True``. Note that
``DEFAULT_BACKEND`` takes the enum member name, so it is ``numpy`` or
``PYTORCH``. An explicit ``GemPyEngineConfig`` field overrides the environment
default.

A GPU pays off for large models. For a model with few points and cells, the
transfer and start-up time can exceed the gain. This page does not give GPU
timings, because there is no GPU in the documentation build; measure on your
hardware with the benchmark below.

Octree levels and resolution
----------------------------

Most models use an octree grid. The octree starts from a coarse grid and refines
only the cells that the surfaces cross. These settings control it, on
``model.interpolation_options.evaluation_options``:

* ``number_octree_levels``: the number of levels. Each level halves the cell
  size along every axis.
* ``number_octree_levels_surface``: the number of levels used for mesh
  extraction. It cannot be larger than ``number_octree_levels``.
* ``octree_min_level``: levels below this index are refined everywhere, not only
  near surfaces (default 2).
* ``mesh_extraction``: set it to ``False`` if you only need the lithology block.

Cost grows with the level because every extra level adds cells near the
surfaces. The snippet below counts the cells evaluated per level and the time
for an example model.

.. code-block:: python

    import time
    import gempy as gp
    from gempy.core.data.enumerators import ExampleModel

    model = gp.generate_example_model(ExampleModel.COMBINATION, compute_model=False)
    evaluation = model.interpolation_options.evaluation_options
    evaluation.mesh_extraction = False
    config = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy, dtype="float64")

    for levels in (3, 4, 5, 6):
        evaluation.number_octree_levels = levels
        evaluation.number_octree_levels_surface = levels
        start = time.perf_counter()
        solutions = gp.compute_model(model, config)
        seconds = time.perf_counter() - start
        cells = [level.grid.octree_grid.values.shape[0] for level in solutions.octrees_output]
        print(f"levels={levels}  time={seconds:.2f} s  cells per level={cells}")

On the example model the last level had 1,024, 4,320, 19,560 and 81,616 cells
for 3, 4, 5 and 6 levels: about four times more per level, as the surfaces are
two-dimensional. A dense grid grows by a factor of eight per halving of the
cell size, so an octree is cheaper for the same final resolution. With the default
numpy evaluation, time grows roughly with the cell count once the model has a
few thousand cells. PyKeOps, even on the CPU, flattens this growth a lot.

Choose the lowest number of levels that gives the detail you need. For
exploring, use 3 or 4 levels. Raise it for the final computation and the mesh.
See :ref:`sphx_glr_tutorials_d_meshing_a01_octrees.py` for what the levels look
like, and :doc:`/meshing_and_field_queries` for the other evaluation options.

Memory
------

Memory use follows the same split as time.

**Dense grids.** A dense grid evaluates every cell. Its coordinates alone take
``n_cells * 3 * 8`` bytes: a 100 x 100 x 100 grid has 1,000,000 cells and 24 MB
of coordinates, and every scalar field and block is another array of that
length. Doubling the resolution multiplies the memory by eight. Prefer an
octree, or a coarser dense grid, for large volumes. For a grid that is only
needed at some places, ``gp.set_custom_grid`` evaluates the model at the
coordinates you give. Without PyKeOps, the evaluation runs in chunks. The option
``evaluation_options.evaluation_chunk_size`` (default 500,000) caps the number
of grid points times the number of kernel weights per chunk, so lowering it
cuts the peak memory.

**Number of input points.** The kernel matrix has one row per surface point,
minus one reference point per surface, plus three rows per orientation (one per
gradient component), plus a few rows for drift and faults. It is solved per
group, so the memory grows with the square of the number of rows in the largest
group, and the solve time grows faster still. Reduce the points in a group
before you reach for hardware: thin out dense point clouds, and avoid putting
hundreds of points on a surface that is nearly flat. PyKeOps does not lift this
limit (see above).

**Flat extents.** The coarsest octree level is built from the aspect ratio of
the extent. ``Grid.init_octree_grid`` takes the extent lengths, divides each by
the shortest one, rounds, and doubles the result. A cubic extent gives a
2 x 2 x 2 base grid. An extent of 100 x 100 x 1 gives 200 x 200 x 2 = 80,000
cells at the first level, and ``octree_min_level`` forces the first levels to be
refined everywhere. At three levels the final resolution of that grid is
800 x 800 x 8 cells, and since levels 0 and 1 are refined everywhere, the third
level evaluates 5,120,000 cells. A very flat or very thin model is therefore much more
expensive than its volume suggests. ``Grid.init_octree_grid`` accepts a
``base_resolution`` argument if you build the grid yourself, which replaces
this rule; assign the result to ``model.grid``. ``gp.create_geomodel`` does not
expose ``base_resolution``, but its keyword ``legacy_octree_init=True`` forces a
2 x 2 x 2 base grid for any extent, at the price of very anisotropic cells on a
flat extent. Check the base resolution of your grid before a large run.

Another source of memory is what the solution keeps. ``gp.compute_model`` stores
raw arrays in ``solutions.raw_arrays``. The engine skips them if the
environment variable ``SET_RAW_ARRAYS_IN_SOLUTION`` is ``False`` when
``gempy_engine`` is imported. Then ``solutions.raw_arrays`` is ``None``, so
``solutions.raw_arrays.lith_block``, the ``gempy_viewer`` plots and
``gp.compute_model_at`` stop working. Turn it off only for runs that read other
outputs, such as the octree levels or meshes.

Timing a model
--------------

The first call of ``gp.compute_model`` includes one-off costs (lazy imports and
set-up, and PyKeOps kernel compilation if you use it), so time a later call and
take the best of a few. Validation of the model is not one-off: it runs on
every call unless you pass ``skip_validation=True``, which is worth doing in a
timing loop or repeated runs. Every call also prints a ``Setting Backend To``
line, and a ``Chunking done`` line when the evaluation needs more than five
chunks, so the output of the script is noisy. Weights solved by a call may be
reused by a call with identical inputs that starts in the same second, so on a
very small model the best of many calls can leave out the solve.

The script below runs on a CPU in about ten to twenty seconds, plus the import and the download of the example data (it needs network access). It compares numpy in float64
and float32 and PyTorch in float64 on the example model of the last section, at
its default of four octree levels.

.. code-block:: python

    import time
    import gempy as gp
    from gempy.core.data.enumerators import ExampleModel

    model = gp.generate_example_model(ExampleModel.COMBINATION, compute_model=False)
    model.interpolation_options.evaluation_options.mesh_extraction = False

    def best_time(config, repeats=3):
        gp.compute_model(model, config, skip_validation=True)  # warm-up
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            gp.compute_model(model, config, skip_validation=True)
            times.append(time.perf_counter() - start)
        return min(times)

    numpy_backend = gp.data.AvailableBackends.numpy
    torch_backend = gp.data.AvailableBackends.PYTORCH
    for name, config in {
        "numpy float64": gp.data.GemPyEngineConfig(backend=numpy_backend, dtype="float64"),
        "numpy float32": gp.data.GemPyEngineConfig(backend=numpy_backend, dtype="float32"),
        "torch float64": gp.data.GemPyEngineConfig(backend=torch_backend, dtype="float64"),
    }.items():
        print(f"{name}: {best_time(config):.2f} s")

The numbers depend on the machine and vary between runs. At this size the
differences between the three are small and within the noise of a shared
machine. They show up with larger models. To find out where the time
goes inside a call, run the script with the standard ``cProfile`` module.

A checklist
-----------

1. Turn off what you do not use, such as ``mesh_extraction``.
2. Lower ``number_octree_levels`` while you build the model.
3. Check the extent for a very flat or thin aspect ratio.
4. Reduce the points of the largest group.
5. Only then move to PyTorch, a GPU and PyKeOps, and check the float32
   result against float64 (:doc:`/numerical_robustness`).
