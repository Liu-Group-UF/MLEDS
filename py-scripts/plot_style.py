"""Project-wide figure style: fonts, sizes, colors, and save rules.

Import this once at the top of any plotting script to get a consistent,
publication-ready look. Importing it applies the rcParams immediately:

    import matplotlib
    matplotlib.use("Agg")          # (headless scripts only, before this import)
    import plot_style              # applies the house style on import
    from plot_style import NATURE_COLORS, savefig
    ...
    savefig(fig, "figures/my_plot.png")   # writes .png + .pdf + .svg

FIGURE-MAKING RULES enforced here
---------------------------------
* Font family: Arial. On hosts without Arial (e.g. our Linux nodes) the
  metric-identical open clones Liberation Sans / Nimbus Sans render in its
  place, so the output looks like Arial and picks up real Arial when opened on
  a machine that has it.
* Editable vector text: pdf/ps fonttype 42 and svg.fonttype "none" keep text as
  *text* (not outlines), so axis labels stay editable in Illustrator/Inkscape.
* Font sizes: base 16, axis labels & titles 18, tick labels 16, legend 14.
* Color scheme: the Nature Publishing Group (NPG) 10-color qualitative palette
  (as used by ggsci::npg) is the default color cycle. Use NATURE_COLORS /
  nature_color() when assigning colors explicitly.
* Every figure is saved as PNG (300 dpi) + PDF + SVG via savefig(), so there is
  always an editable vector alongside the raster.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from cycler import cycler

# Nature Publishing Group (NPG) qualitative palette -- the "Nature" color style.
NATURE_COLORS = [
    "#E64B35",  # red
    "#4DBBD5",  # cyan
    "#00A087",  # teal green
    "#3C5488",  # dark blue
    "#F39B7F",  # salmon
    "#8491B4",  # slate blue-grey
    "#91D1C2",  # light teal
    "#DC0000",  # bright red
    "#7E6148",  # brown
    "#B09C85",  # taupe
]

# Named handles for the most-used hues (convenience for explicit assignment).
NATURE_PALETTE = {
    "red": "#E64B35", "cyan": "#4DBBD5", "green": "#00A087", "blue": "#3C5488",
    "salmon": "#F39B7F", "slate": "#8491B4", "teal": "#91D1C2",
    "brightred": "#DC0000", "brown": "#7E6148", "taupe": "#B09C85",
}

# Sequential/continuous default (for heatmaps, density colorbars, etc.).
SEQUENTIAL_CMAP = "viridis"

# Font sizes in one place so scripts can reference them instead of hard-coding.
FONTSIZE = {"base": 16, "label": 18, "title": 18, "tick": 16, "legend": 14}

_RCPARAMS = {
    # --- fonts ---
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans",
                        "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",  # mathtext (subscripts) matches sans body
    # --- editable vector text ---
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    # --- sizes ---
    "font.size": FONTSIZE["base"],
    "axes.titlesize": FONTSIZE["title"],
    "axes.labelsize": FONTSIZE["label"],
    "xtick.labelsize": FONTSIZE["tick"],
    "ytick.labelsize": FONTSIZE["tick"],
    "legend.fontsize": FONTSIZE["legend"],
    # --- color scheme ---
    "axes.prop_cycle": cycler(color=NATURE_COLORS),
    "image.cmap": SEQUENTIAL_CMAP,
    # --- save defaults ---
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    # --- misc house style ---
    "axes.linewidth": 1.0,
    "axes.grid": False,
    "legend.frameon": False,
}


def apply() -> None:
    """(Re)apply the house style to matplotlib's global rcParams."""
    mpl.rcParams.update(_RCPARAMS)


def nature_color(i: int) -> str:
    """Return the i-th Nature (NPG) color, cycling if i >= len(palette)."""
    return NATURE_COLORS[i % len(NATURE_COLORS)]


def savefig(fig, path, formats=("png", "pdf", "svg"), **kwargs):
    """Save `fig` to `path` in every `formats` extension (raster + vectors).

    The extension of `path` is ignored; one file per entry in `formats` is
    written next to it (e.g. path="figures/x.png" -> x.png, x.pdf, x.svg).
    Returns the list of written paths.
    """
    stem = Path(path).with_suffix("")
    written = []
    for ext in formats:
        out = f"{stem}.{ext}"
        fig.savefig(out, **kwargs)
        written.append(out)
    return written


# Apply on import so a bare `import plot_style` is enough.
apply()
