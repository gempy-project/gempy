Advanced
--------

Tutorials on GemPy plugins and examples of using GemPy for specific workflows, building
on the Fundamentals section.

The later pages show what else a GemPy model can do: gradients of the model with
respect to its inputs on the PyTorch backend, finite faults whose throw dies out away from
the fault center, fast field queries at arbitrary points, import and export of boreholes,
surfaces and block models through ``subsurface``, and a GemPy model turned into a
MODFLOW 6 groundwater model.

Several of these tutorials use ``gempy_plugins``, a separate package that is maintained in
its own repository rather than by the core GemPy developers, and which can change on its own
release schedule. Each plugin tutorial opens with a **Requirements** box that gives the exact
``pip install`` command (including the plugin extra), every package it needs beyond core GemPy
and what that package is used for, the maturity of the plugin module (``stable``, ``beta``, ``alpha`` or ``wip``),
and where it is maintained. Each one also ends with a **Built with** cell that prints the
package versions the page was generated with. See :ref:`optional_plugins` for the list of
plugin extras.
