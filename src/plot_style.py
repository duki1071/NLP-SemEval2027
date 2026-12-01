"""Shared matplotlib style for paper figures (static PDF + PNG).

Label colors are slots 1-4 of the dataviz reference categorical palette, in fixed order,
validated (light mode, adjacent pairs): CVD dE >= 11.8, normal-vision dE >= 23.8.
FWD/BWD/NEG are below 3:1 contrast on white, so every figure names labels on an axis or
in a legend, and every figure has a CSV table with the same numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABEL_SHORT = {
    "EQUIVALENCE": "EQ",
    "FORWARD_ENTAILMENT": "FWD",
    "BACKWARD_ENTAILMENT": "BWD",
    "NEGATIVE_OTHER": "NEG",
}
LABEL_COLORS = {
    "EQUIVALENCE": "#257de0",  # blue
    "FORWARD_ENTAILMENT": "#f47230",  # orange
    "BACKWARD_ENTAILMENT": "#00b894",  # aqua
    "NEGATIVE_OTHER": "#f2a600",  # yellow
}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def apply_style() -> None:
    """Thin marks, recessive axes/grid, text in neutral inks."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelcolor": TEXT_PRIMARY,
        "ytick.labelcolor": TEXT_PRIMARY,
        "legend.frameon": False,
        "text.color": TEXT_PRIMARY,
        "pdf.fonttype": 42,  # embed TrueType (editable text, accepted by ACL-style checks)
        "savefig.bbox": "tight",
    })


def save_fig(fig, stem: str | Path, dpi: int = 200) -> None:
    """Save `fig` as `<stem>.pdf` and `<stem>.png` (reproducible: no PDF timestamp) and close it."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=dpi)
    plt.close(fig)
