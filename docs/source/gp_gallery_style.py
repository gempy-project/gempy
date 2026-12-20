"""House style for the GemPy gallery figures.

``apply_style()`` runs before every gallery page (sphinx-gallery ``reset_modules``) and
in the page checker, so a page never sets fonts, sizes or colours itself.
"""
from pathlib import Path

STYLE_FILE = Path(__file__).with_name('gempy.mplstyle')
WINDOW_SIZE = (1000, 640)           # every PyVista figure, in pixels


def quiet_engine():
    """Silence the engine's 'Setting Backend To' print (until gempy_engine logs it instead)."""
    try:
        import gempy_engine.core.backend_tensor as bt
    except ImportError:
        return
    bt.print = lambda *args, **kwargs: None      # shadows the builtin in that module only


def apply_style():
    import matplotlib.pyplot as plt
    import pyvista as pv

    plt.style.use(STYLE_FILE)
    pv.set_plot_theme('document')
    theme = pv.global_theme
    theme.window_size = list(WINDOW_SIZE)
    theme.font.family = 'arial'
    theme.font.color = '#24323f'
    theme.font.title_size = 16
    theme.font.label_size = 12
    theme.background = 'white'
    theme.cmap = 'viridis'
    try:                                          # tables: same options on every page
        import warnings

        import pandas as pd
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pd.reset_option('all')
        pd.set_option('display.max_colwidth', 120)
        pd.set_option('display.precision', 3)
    except ImportError:
        pass
    quiet_engine()


def reset_style(gallery_conf, fname):
    """sphinx-gallery ``reset_modules`` hook."""
    apply_style()
