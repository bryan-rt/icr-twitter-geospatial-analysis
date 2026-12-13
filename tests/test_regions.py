"""Tests for regions module (density tiers, HDBSCAN, naming)."""

import numpy as np
import pandas as pd

from twitter_geo.grid import LAT_EDGES, LON_EDGES, CELL_SIZE
from twitter_geo.regions import (
    TIER_NAMES,
    _city_in_or_adjacent,
    _haversine_km,
    density_tiers,
    kmeans_diagnostics,
    name_clusters,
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
        d = _haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
        assert 3900 < d < 4000


class TestNaming:
    def test_inside_city_named(self):
        """A synthetic cluster containing NYC cells should be named New York."""
        # NYC is at ~40.71, -74.01 — create cluster cells around it
        nyc_lat_idx = int(np.searchsorted(LAT_EDGES, 40.71, side="right") - 1)
        nyc_lon_idx = int(np.searchsorted(LON_EDGES, -74.01, side="right") - 1)
        rows = []
        for di in range(-1, 2):
            for dj in range(-1, 2):
                li = nyc_lat_idx + di
                lj = nyc_lon_idx + dj
                rows.append({
                    "lat_idx": li, "lon_idx": lj,
                    "count": 10000,
                    "dominant_tz": 1,
                    "lat_center": LAT_EDGES[li] + CELL_SIZE / 2,
                    "lon_center": LON_EDGES[lj] + CELL_SIZE / 2,
                    "cluster_id": 0,
                })
        cc = pd.DataFrame(rows)
        info = name_clusters(cc)
        assert len(info) == 1
        assert "New York" in info.iloc[0]["cluster_name"]
        assert "region" in info.iloc[0]["cluster_name"]
        assert info.iloc[0]["n_cities_inside"] >= 1
        assert info.iloc[0]["max_extent_km"] > 0

    def test_fallback_nearest(self):
        """A cluster far from any city falls back to nearest or Unnamed."""
        # Middle of nowhere in Montana
        rows = [{
            "lat_idx": 80, "lon_idx": 50,
            "count": 100,
            "dominant_tz": 3,
            "lat_center": LAT_EDGES[80] + CELL_SIZE / 2,
            "lon_center": LON_EDGES[50] + CELL_SIZE / 2,
            "cluster_id": 0,
        }]
        cc = pd.DataFrame(rows)
        info = name_clusters(cc)
        assert len(info) == 1
        # Should have 0 cities inside
        assert info.iloc[0]["n_cities_inside"] == 0
