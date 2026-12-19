"""Lint the documentation convention for examples that use ``gempy_plugins``.

Every example that imports ``gempy_plugins`` must open with a Requirements admonition
(Install, Beyond core GemPy, Maturity, Maintained in) and end with a "Built with" cell that
prints package versions. This test only parses the example sources; it does not import
gempy or run the examples.
"""
import ast
import re
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

# Examples that import gempy_plugins but are exempt from the convention, with the reason.
EXEMPT = {
    # Not part of the sphinx-gallery build ("integrations" is commented out of
    # examples_dirs in docs/source/conf.py) and still written against the GemPy v2 API.
    "integrations/gempy_export_MOOSE.py",
}

# Plugin tutorials that must be discovered; guards against a path bug passing vacuously.
KNOWN_PLUGIN_EXAMPLES = {
    "tutorials/f_interpolation/b02_gaussian_simulation.py",
    "tutorials/f_interpolation/c03_conditional_simulation.py",
    "tutorials/f_interpolation/d04_facies.py",
    "tutorials/g_resource_estimation/q17_resource_report.py",
    "tutorials/c_advanced/h08_subsurface_io.py",
    "tutorials/c_advanced/i09_meshes_to_modflow.py",
    "tutorials/f_interpolation/a01_kriging.py",
    "tutorials/c_advanced/d04_topology.py",
    "tutorials/g_resource_estimation/a01_drillhole_data.py",
    "tutorials/g_resource_estimation/b02_domains_and_block_model.py",
    "tutorials/g_resource_estimation/c03_compositing_capping_declustering.py",
    "tutorials/g_resource_estimation/d04_spatial_continuity.py",
    "tutorials/g_resource_estimation/e05_estimation.py",
    "tutorials/g_resource_estimation/f06_validation.py",
    "tutorials/g_resource_estimation/g07_simulation.py",
    "tutorials/g_resource_estimation/h08_geological_uncertainty.py",
    "tutorials/g_resource_estimation/i09_confidence_indicators.py",
    "tutorials/g_resource_estimation/j10_classification.py",
    "tutorials/g_resource_estimation/k11_economic_extraction.py",
    "tutorials/g_resource_estimation/l12_extrapolation.py",
    "tutorials/g_resource_estimation/m13_statement_and_run_record.py",
    "tutorials/g_resource_estimation/n14_industrial_minerals.py",
    "tutorials/g_resource_estimation/o15_3d_resource_model.py",
    "tutorials/d_meshing/b02_surface_meshes.py",
    "tutorials/d_meshing/c03_watertight_and_joint_meshes.py",
    "tutorials/d_meshing/d04_tetrahedral_volume_meshes.py",
    "tutorials/d_meshing/e05_volumes_and_tonnage.py",
    "tutorials/e_geological_space/a01_geological_metric.py",
    "tutorials/e_geological_space/b02_local_anisotropy_maps.py",
    "tutorials/e_geological_space/c03_embeddings_and_tetrahedra.py",
    "tutorials/g_resource_estimation/p16_anisotropy_and_the_estimate.py",
}

REQUIRED_FIELDS = ("Install", "Beyond core GemPy", "Maturity", "Maintained in")
ALLOWED_MATURITY = {"stable", "beta", "alpha", "wip"}

_ADMONITION = re.compile(r"^\.\. admonition:: Requirements\s*$", re.MULTILINE)
_BUILT_WITH = re.compile(r"^# Built with\s*\n# ([-=^~\"'`#*+])\1{3,}\s*$", re.MULTILINE)


def imports_gempy_plugins(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "gempy_plugins" for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and node.module.split(".")[0] == "gempy_plugins":
                return True
    return False


def convention_problems(source: str) -> list[str]:
    """Return a list of convention violations for an example source (empty if it complies)."""
    tree = ast.parse(source)
    problems = []
    docstring = ast.get_docstring(tree, clean=False) or ""

    match = _ADMONITION.search(docstring)
    if match is None:
        problems.append("module docstring has no '.. admonition:: Requirements' box")
    else:
        box = docstring[match.end():]
        # The box body is the indented block that follows the directive.
        body_lines = []
        for line in box.splitlines()[1:]:
            if line.strip() and not line.startswith((" ", "\t")):
                break
            body_lines.append(line)
        body = "\n".join(body_lines)
        if not re.search(r"^\s+:class:\s+note\s*$", body, re.MULTILINE):
            problems.append("Requirements box is missing ':class: note'")
        for field in REQUIRED_FIELDS:
            if not re.search(rf"^\s+:{re.escape(field)}:\s+\S", body, re.MULTILINE):
                problems.append(f"Requirements box is missing the ':{field}:' field")
        maturity = re.search(r"^\s+:Maturity:\s+(\S+)\s*$", body, re.MULTILINE)
        if maturity and maturity.group(1) not in ALLOWED_MATURITY:
            problems.append(
                f"Maturity must be one of {sorted(ALLOWED_MATURITY)}, got {maturity.group(1)!r}"
            )
        install = re.search(r"^\s+:Install:\s+(.*)$", body, re.MULTILINE)
        if install and "gempy_plugins" not in install.group(1):
            problems.append("':Install:' field does not mention gempy_plugins")

    if _BUILT_WITH.search(source) is None:
        problems.append("no '# Built with' sphinx-gallery section")
    elif "importlib.metadata" not in source:
        problems.append("'Built with' cell does not use importlib.metadata")

    return problems


def _plugin_examples() -> list[str]:
    found = []
    for path in sorted(EXAMPLES_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if imports_gempy_plugins(tree):
            found.append(path.relative_to(EXAMPLES_DIR).as_posix())
    return found


PLUGIN_EXAMPLES = _plugin_examples()


def test_known_plugin_examples_are_discovered():
    assert KNOWN_PLUGIN_EXAMPLES <= set(PLUGIN_EXAMPLES)


def test_exemptions_are_not_stale():
    stale = {rel for rel in EXEMPT if rel not in PLUGIN_EXAMPLES}
    assert not stale, f"Remove these from EXEMPT (missing or no longer import gempy_plugins): {stale}"


@pytest.mark.parametrize("rel_path", [p for p in PLUGIN_EXAMPLES if p not in EXEMPT])
def test_plugin_example_follows_convention(rel_path):
    source = (EXAMPLES_DIR / rel_path).read_text(encoding="utf-8")
    problems = convention_problems(source)
    assert not problems, f"{rel_path}:\n  " + "\n  ".join(problems)


_GOOD = '''"""
Title
=====

.. admonition:: Requirements
   :class: note

   :Install: ``pip install "gempy_plugins[topology]"``
   :Beyond core GemPy: ``matplotlib`` (plots)
   :Maturity: wip
   :Maintained in: the ``gempy_plugins`` repository, not core GemPy
"""
from gempy_plugins.topology_analysis import topology

# %%
# Built with
# ----------

# %%
from importlib.metadata import version
'''


def test_checker_accepts_compliant_source():
    assert convention_problems(_GOOD) == []


@pytest.mark.parametrize(
    "mutation, expected",
    [
        ((".. admonition:: Requirements", ".. note::"), "no '.. admonition:: Requirements'"),
        (("   :Maturity: wip\n", ""), "':Maturity:'"),
        (("   :Maturity: wip", "   :Maturity: experimental"), "Maturity must be one of"),
        (("   :Maintained in: the", "   :Maintainer: the"), "':Maintained in:'"),
        (("   :class: note\n", ""), "':class: note'"),
        (("# Built with\n# ----------\n", ""), "'# Built with'"),
    ],
)
def test_checker_rejects_violations(mutation, expected):
    old, new = mutation
    assert old in _GOOD
    problems = convention_problems(_GOOD.replace(old, new))
    assert any(expected in problem for problem in problems), problems


def test_prose_mention_does_not_count_as_import():
    tree = ast.parse('"""Uses ``gempy_plugins`` in prose only."""\nimport gempy\n')
    assert not imports_gempy_plugins(tree)
