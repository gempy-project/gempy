"""Lint the documentation conventions of the sphinx-gallery examples.

1. Every example that imports ``gempy_plugins`` opens with a Requirements card (a
   maturity badge, the ``pip install`` line with the plugin extra, what it needs beyond
   core GemPy, where it is maintained) and ends with a "Built with" cell that prints
   package versions.
2. Every gallery page follows the house style for what a reader sees: at most
   ``MAX_CELL_LINES`` lines of code per cell, lines of at most ``MAX_LINE`` characters,
   at most one ``print`` per cell and none with padded alignment (tables are returned as
   DataFrames), and no backend set-up, warning filters or figure sizes in visible code
   (those go between ``# sphinx_gallery_start_ignore`` and ``# sphinx_gallery_end_ignore``,
   or are set once by ``docs/source/gempy.mplstyle``).

This test only parses the example sources; it does not import gempy or run the examples.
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

# Maturity badge of the Requirements card: the sphinx-design badge role for each level.
MATURITY_BADGES = {"stable": "success", "beta": "info", "alpha": "warning", "wip": "danger"}

_CARD = re.compile(r"^\.\. card:: Requirements\s*$", re.MULTILINE)
_MATURITY = re.compile(r":bdg-(success|info|warning|danger):`(\w+)`")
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


def _directive_body(text: str, end: int) -> str:
    """The indented block that follows a directive ending at ``end``."""
    body_lines = []
    for line in text[end:].splitlines()[1:]:
        if line.strip() and not line.startswith((" ", "\t")):
            break
        body_lines.append(line)
    return "\n".join(body_lines)


def convention_problems(source: str) -> list[str]:
    """Return a list of convention violations for an example source (empty if it complies)."""
    tree = ast.parse(source)
    problems = []
    docstring = ast.get_docstring(tree, clean=False) or ""

    match = _CARD.search(docstring)
    if match is None:
        problems.append("module docstring has no '.. card:: Requirements'")
    else:
        body = _directive_body(docstring, match.end())
        if not re.search(r"^\s+:class-card:\s+gp-requirements\s*$", body, re.MULTILINE):
            problems.append("Requirements card is missing ':class-card: gp-requirements'")
        maturity = _MATURITY.search(body)
        if maturity is None:
            problems.append("Requirements card has no maturity badge (:bdg-info:`beta` etc.)")
        elif MATURITY_BADGES.get(maturity.group(2)) != maturity.group(1):
            allowed = [f":bdg-{role}:`{level}`" for level, role in MATURITY_BADGES.items()]
            problems.append(f"maturity badge must be one of {allowed}, got {maturity.group(0)!r}")
        if not re.search(r"^\s+\.\. code-block:: bash\s*$", body, re.MULTILINE):
            problems.append("Requirements card has no '.. code-block:: bash' install line")
        install = re.search(r"pip install[^\n]*(?:\n[^\n]*){0,2}", body)
        if install is None or "gempy_plugins" not in install.group(0):
            problems.append("Requirements card install line does not mention gempy_plugins")
        if "**Beyond core GemPy:**" not in body:
            problems.append("Requirements card is missing '**Beyond core GemPy:**'")
        if "maintained in" not in body:
            problems.append("Requirements card has no 'maintained in' badge")

    if _BUILT_WITH.search(source) is None:
        problems.append("no '# Built with' sphinx-gallery section")
    elif "importlib.metadata" not in source:
        problems.append("'Built with' cell does not use importlib.metadata")

    return problems


# ---------------------------------------------------------------------------
# House style of every gallery page
# ---------------------------------------------------------------------------

MAX_CELL_LINES = 15
MAX_LINE = 88
_HIDDEN_ONLY = ("matplotlib.use(", "warnings.filterwarnings", "figsize=", "fontsize=",
                "hasattr(sys, 'ps1')")
# Gallery folders the docs build (docs/source/conf.py examples_dirs); "integrations" is not built.
GALLERY_DIRS = ("tutorials", "how_to", "examples")


def house_style_problems(path) -> list[str]:
    """What a reader would see that breaks the house style, for one gallery page."""
    from sphinx_gallery.py_source_parser import remove_ignore_blocks, split_code_and_text_blocks

    _, blocks = split_code_and_text_blocks(str(path))
    problems = []
    for block in blocks:
        if block.type == "text":
            # a marker or config comment right after '# %%' is read as prose and printed
            if re.search(r"(?m)^\s*sphinx_gallery_\w+\s*(=.*)?$", block.content):
                problems.append(f"text at line {block.lineno} holds a sphinx_gallery marker or "
                                f"config comment: put an empty line after '# %%'")
            continue
        where = f"cell at line {block.lineno}"
        try:
            visible = remove_ignore_blocks(block.content)
        except Exception as error:                     # unmatched start/end ignore markers
            problems.append(f"{where}: {error}")
            continue
        code = [ln for ln in visible.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if len(code) > MAX_CELL_LINES:
            problems.append(f"{where}: {len(code)} lines of code (max {MAX_CELL_LINES})")
        problems += [f"{where}: {len(ln)}-character line: {ln.strip()[:50]}"
                     for ln in visible.splitlines() if len(ln) > MAX_LINE]
        n_print = len(re.findall(r"\bprint\(", visible))
        if n_print > 1:
            problems.append(f"{where}: {n_print} print calls (max 1; return a DataFrame)")
        if re.search(r"\{[^}\n]*:[<>^]\d+", visible):
            problems.append(f"{where}: padded alignment in an f-string (return a DataFrame)")
        problems += [f"{where}: visible {bad!r} (hide it in an ignore block)"
                     for bad in _HIDDEN_ONLY if bad in visible]
    return problems


def _gallery_pages() -> list[str]:
    """The pages sphinx-gallery builds: in a gallery folder or one subsection below it.

    Deeper folders (``c_advanced/json_io``, ``_hidden``) are not part of the build.
    """
    pages = []
    for folder in GALLERY_DIRS:
        root = EXAMPLES_DIR / folder
        for path in sorted([*root.glob("*.py"), *root.glob("*/*.py")]):
            if path.name != "__init__.py":
                pages.append(path.relative_to(EXAMPLES_DIR).as_posix())
    return pages


GALLERY_PAGES = _gallery_pages()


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


def test_gallery_pages_are_discovered():
    assert len(GALLERY_PAGES) > 50 and "tutorials/b_fundamentals/a01_basics.py" in GALLERY_PAGES


@pytest.mark.parametrize("rel_path", GALLERY_PAGES)
def test_gallery_page_follows_house_style(rel_path):
    pytest.importorskip("sphinx_gallery")
    problems = house_style_problems(EXAMPLES_DIR / rel_path)
    assert not problems, f"{rel_path}:\n  " + "\n  ".join(problems)


_GOOD = '''"""
Title
=====

.. card:: Requirements
   :class-card: gp-requirements

   :bdg-danger:`wip` :bdg-secondary-line:`runs in about 2 s`
   :bdg-secondary-line:`maintained in gempy_plugins`

   .. code-block:: bash

      pip install "gempy_plugins[topology]"

   **Beyond core GemPy:** ``matplotlib`` (plots)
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
        ((".. card:: Requirements", ".. note::"), "no '.. card:: Requirements'"),
        ((":bdg-danger:`wip` ", ""), "no maturity badge"),
        ((":bdg-danger:`wip`", ":bdg-info:`wip`"), "maturity badge must be one of"),
        (("maintained in gempy_plugins", "kept in gempy_plugins"), "'maintained in' badge"),
        (("   :class-card: gp-requirements\n", ""), "':class-card: gp-requirements'"),
        (("**Beyond core GemPy:**", "**Needs:**"), "'**Beyond core GemPy:**'"),
        (('pip install "gempy_plugins[topology]"', "pip install gempy"), "does not mention gempy_plugins"),
        (("   .. code-block:: bash\n", ""), "'.. code-block:: bash'"),
        (("# Built with\n# ----------\n", ""), "'# Built with'"),
    ],
)
def test_checker_rejects_violations(mutation, expected):
    old, new = mutation
    assert old in _GOOD
    problems = convention_problems(_GOOD.replace(old, new))
    assert any(expected in problem for problem in problems), problems


def test_house_style_flags_dense_cells(tmp_path):
    pytest.importorskip("sphinx_gallery")
    page = tmp_path / "page.py"
    page.write_text('"""\nT\n=\n"""\n\n# %%\n' + "x = 1\n" * 16
                    + 'print(f"{x:<22}")\nprint(x)\nfig = plt.figure(figsize=(3, 3))\n'
                    + "y = '" + "a" * 90 + "'\n")
    problems = "\n".join(house_style_problems(page))
    for expected in ("lines of code", "print calls", "padded alignment", "figsize=", "-character line"):
        assert expected in problems, problems


def test_house_style_ignores_hidden_code(tmp_path):
    pytest.importorskip("sphinx_gallery")
    page = tmp_path / "page.py"
    page.write_text('"""\nT\n=\n"""\n\n# %%\nx = 1\n# sphinx_gallery_start_ignore\n'
                    + "y = 2\n" * 20 + "matplotlib.use('Agg')\n# sphinx_gallery_end_ignore\n")
    assert house_style_problems(page) == []


def test_house_style_flags_marker_read_as_text(tmp_path):
    pytest.importorskip("sphinx_gallery")
    page = tmp_path / "page.py"
    page.write_text('"""\nT\n=\n"""\n\n# %%\n# sphinx_gallery_start_ignore\nimport sys\n'
                    '# sphinx_gallery_end_ignore\nx = 1\n')
    assert any("marker" in problem for problem in house_style_problems(page))


def test_house_style_flags_config_comment_read_as_text(tmp_path):
    pytest.importorskip("sphinx_gallery")
    page = tmp_path / "page.py"
    page.write_text('"""\nT\n=\n"""\n\n# %%\n# sphinx_gallery_thumbnail_number = 2\nx = 1\n')
    assert any("config comment" in problem for problem in house_style_problems(page))
    page.write_text('"""\nT\n=\n"""\n\n# %%\nx = 1\n\n# sphinx_gallery_thumbnail_number = 2\n')
    assert house_style_problems(page) == []


def test_prose_mention_does_not_count_as_import():
    tree = ast.parse('"""Uses ``gempy_plugins`` in prose only."""\nimport gempy\n')
    assert not imports_gempy_plugins(tree)
