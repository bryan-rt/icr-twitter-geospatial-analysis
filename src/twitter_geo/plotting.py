"""Shared basemap and style helpers for figures."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from twitter_geo.grid import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN

FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"

# Consistent palette: timezone zone colours
TZ_COLORS: dict[int, str] = {
    1: "#1b9e77",  # Eastern  — teal
    2: "#d95f02",  # Central  — orange
    3: "#7570b3",  # Mountain — purple
    4: "#e7298a",  # Pacific  — pink
}
TZ_LABELS: dict[int, str] = {
    1: "Eastern",
    2: "Central",
    3: "Mountain",
    4: "Pacific",
}

# Shared style defaults
STYLE_DEFAULTS = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
}


def apply_style() -> None:
    """Apply the project's matplotlib style defaults."""
    plt.rcParams.update(STYLE_DEFAULTS)


def _load_land() -> gpd.GeoDataFrame:
    """Load Natural Earth land polygons, clipped to the grid bounding box."""
    import geodatasets
    land = gpd.read_file(geodatasets.get_path("naturalearth.land"))
    from shapely.geometry import box
    bbox = box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)
    land = land.clip(bbox)
    return land


_LAND_CACHE: gpd.GeoDataFrame | None = None


def add_basemap(
    ax: Axes,
    color: str = "#e0e0e0",
    edgecolor: str = "#cccccc",
) -> None:
    """Draw a land basemap on the given axes, clipped to the grid bbox."""
    global _LAND_CACHE
    if _LAND_CACHE is None:
        _LAND_CACHE = _load_land()
    _LAND_CACHE.plot(ax=ax, color=color, edgecolor=edgecolor, linewidth=0.3)
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect("auto")


def save_fig(fig: Figure, name: str, dpi: int = 150) -> Path:
    """Save figure to figures/ as PNG. Returns the saved path."""
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path
