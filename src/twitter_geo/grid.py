"""Fixed 0.25-degree grid over the continental US."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Continental-US bounding box
LON_MIN, LON_MAX = -125.0, -66.0
LAT_MIN, LAT_MAX = 24.0, 50.0
CELL_SIZE = 0.25

# Fixed bin edges (computed once at import time)
LON_EDGES: np.ndarray = np.arange(LON_MIN, LON_MAX + CELL_SIZE, CELL_SIZE)
LAT_EDGES: np.ndarray = np.arange(LAT_MIN, LAT_MAX + CELL_SIZE, CELL_SIZE)


def assign_cell_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Add integer lat_idx and lon_idx columns. Out-of-bounds cells get -1."""
    lon_idx = np.searchsorted(LON_EDGES, df["longitude"].values, side="right") - 1
    lat_idx = np.searchsorted(LAT_EDGES, df["latitude"].values, side="right") - 1

    lon_oob = (lon_idx < 0) | (lon_idx >= len(LON_EDGES) - 1)
    lat_oob = (lat_idx < 0) | (lat_idx >= len(LAT_EDGES) - 1)

    df = df.copy()
    df["lon_idx"] = np.where(lon_oob | lat_oob, -1, lon_idx).astype(np.int32)
    df["lat_idx"] = np.where(lon_oob | lat_oob, -1, lat_idx).astype(np.int32)
    return df


def assign_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Add lat_bin and lon_bin columns (left edge of the 0.25-degree cell).

    Points outside the bounding box get NaN.
    """
    lon_idx = np.searchsorted(LON_EDGES, df["longitude"].values, side="right") - 1
    lat_idx = np.searchsorted(LAT_EDGES, df["latitude"].values, side="right") - 1

    # Mark out-of-bounds as -1
    lon_oob = (lon_idx < 0) | (lon_idx >= len(LON_EDGES) - 1)
    lat_oob = (lat_idx < 0) | (lat_idx >= len(LAT_EDGES) - 1)

    df = df.copy()
    df["lon_bin"] = np.where(lon_oob, np.nan, LON_EDGES[np.clip(lon_idx, 0, len(LON_EDGES) - 2)])
    df["lat_bin"] = np.where(lat_oob, np.nan, LAT_EDGES[np.clip(lat_idx, 0, len(LAT_EDGES) - 2)])
    return df


def density_grid(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a 2D histogram of tweet counts on the fixed grid.

    Returns (counts, lon_edges, lat_edges) where counts has shape
    (len(lat_edges)-1, len(lon_edges)-1).
    """
    counts, _, _ = np.histogram2d(
        df["latitude"].values,
        df["longitude"].values,
        bins=[LAT_EDGES, LON_EDGES],
    )
    return counts, LON_EDGES, LAT_EDGES
