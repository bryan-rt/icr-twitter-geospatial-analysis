"""Tests for regions module (density tiers, HDBSCAN, naming)."""

import numpy as np
import pandas as pd

from twitter_geo.grid import LAT_EDGES, LON_EDGES, CELL_SIZE
from twitter_geo.regions import (
    TIER_NAMES,
    _haversine_km,
    compute_cell_counts,
    density_tiers,
    hdbscan_clusters,
    kmeans_diagnostics,
)


def _make_cell_counts(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Synthetic cell counts for testing."""
    rng = np.random.RandomState(seed)
    n_lat = len(LAT_EDGES) - 1
    n_lon = len(LON_EDGES) - 1

    lat_idx = rng.randint(0, n_lat, size=n)
    lon_idx = rng.randint(0, n_lon, size=n)
    counts = rng.exponential(scale=500, size=n).astype(int) + 1

    df = pd.DataFrame({
        "lat_idx": lat_idx,
        "lon_idx": lon_idx,
        "count": counts,
        "dominant_tz": rng.choice([1, 2, 3, 4], size=n),
        "lat_center": LAT_EDGES[lat_idx] + CELL_SIZE / 2,
        "lon_center": LON_EDGES[lon_idx] + CELL_SIZE / 2,
    })
    return df.drop_duplicates(subset=["lat_idx", "lon_idx"]).reset_index(drop=True)


class TestDensityTiers:
    def test_tiers_ordered_by_center(self):
        cc = _make_cell_counts(500)
        result, km = density_tiers(cc, k=4)
        tier_means = result.groupby("tier")["count"].mean()
        assert tier_means.is_monotonic_increasing

    def test_all_cells_assigned(self):
        cc = _make_cell_counts(200)
        result, _ = density_tiers(cc, k=3)
        assert result["tier"].notna().all()
        assert set(result["tier"].unique()) == {0, 1, 2}


class TestKmeansDiagnostics:
    def test_returns_all_k(self):
        cc = _make_cell_counts(200)
        diag = kmeans_diagnostics(cc, k_range=range(2, 5))
        assert list(diag["k"]) == [2, 3, 4]
        assert (diag["silhouette"] > 0).all()


class TestHaversine:
    def test_same_point_zero(self):
        assert _haversine_km(40.0, -74.0, 40.0, -74.0) == 0.0

    def test_known_distance(self):
        # NYC to LA is roughly 3940 km
        d = _haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
        assert 3900 < d < 4000
