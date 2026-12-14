"""K-means density tiers and HDBSCAN city clustering with gazetteer naming."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import silhouette_score

from twitter_geo.grid import CELL_SIZE, LAT_EDGES, LON_EDGES
from twitter_geo.timeutils import TZ_OFFSET_HOURS

CELL_REGIONS_PARQUET = "cell_regions.parquet"

TIER_NAMES: dict[int, str] = {0: "Rural", 1: "Suburban", 2: "Metro", 3: "Urban core"}


# ---------------------------------------------------------------------------
# Cell counts
# ---------------------------------------------------------------------------

def compute_cell_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count in-week tweets per grid cell with dominant timezone.

    Parameters
    ----------
    df : DataFrame with lat_idx, lon_idx, in_week, tz_code columns.

    Returns
    -------
    DataFrame with lat_idx, lon_idx, count, dominant_tz, lat_center, lon_center.
    Only non-empty, in-bounds cells.
    """
    mask = (df["lat_idx"] >= 0) & (df["lon_idx"] >= 0) & df["in_week"]
    sub = df.loc[mask]

    counts = sub.groupby(["lat_idx", "lon_idx"]).size().reset_index(name="count")

    tz_counts = (
        sub.groupby(["lat_idx", "lon_idx", "tz_code"])
        .size()
        .reset_index(name="n")
    )
    idx = tz_counts.groupby(["lat_idx", "lon_idx"])["n"].idxmax()
    dominant = (
        tz_counts.loc[idx, ["lat_idx", "lon_idx", "tz_code"]]
        .rename(columns={"tz_code": "dominant_tz"})
    )

    counts = counts.merge(dominant, on=["lat_idx", "lon_idx"])
    counts["lat_center"] = LAT_EDGES[counts["lat_idx"].values] + CELL_SIZE / 2
    counts["lon_center"] = LON_EDGES[counts["lon_idx"].values] + CELL_SIZE / 2
    return counts


# ---------------------------------------------------------------------------
# K-means density tiers
# ---------------------------------------------------------------------------

def kmeans_diagnostics(
    cell_counts: pd.DataFrame, k_range: range = range(2, 7),
) -> pd.DataFrame:
    """Inertia and silhouette for each k."""
    X = np.log1p(cell_counts["count"].values).reshape(-1, 1)
    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        records.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(records)


def density_tiers(cell_counts: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """Assign K-means density tiers, ordered by center (0 = rural)."""
    X = np.log1p(cell_counts["count"].values).reshape(-1, 1)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    centers = km.cluster_centers_.ravel()
    order = np.argsort(centers)
    label_map = {int(old): int(new) for new, old in enumerate(order)}

    result = cell_counts.copy()
    result["tier"] = pd.Series(labels, index=result.index).map(label_map)
    result["tier_center"] = centers[labels]
    return result, km


# ---------------------------------------------------------------------------
# HDBSCAN city clusters (per timezone)
# ---------------------------------------------------------------------------

def hdbscan_clusters(
    cell_counts: pd.DataFrame,
    min_cluster_size: int = 15,
    min_samples: int = 3,
) -> pd.Series:
    """Run HDBSCAN per timezone with density-weighted distance.

    Returns a Series of global cluster IDs (-1 = noise), aligned with cell_counts index.
    """
    cluster_ids = pd.Series(-1, index=cell_counts.index, dtype=int)
    offset = 0

    for tz in sorted(cell_counts["dominant_tz"].unique()):
        tz_mask = cell_counts["dominant_tz"] == tz
        sub = cell_counts.loc[tz_mask]
        if len(sub) < min_cluster_size:
            continue

        coords = sub[["lat_center", "lon_center"]].values
        geo_dist = cdist(coords, coords, metric="euclidean")

        log_counts = np.log1p(sub["count"].values)
        dens_weight = np.sqrt(np.outer(log_counts, log_counts))
        dens_weight[dens_weight == 0] = 1e-10
        weighted_dist = geo_dist / dens_weight

        hdb = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="precomputed",
            cluster_selection_method="leaf",
            copy=True,
        )
        hdb.fit(weighted_dist)

        labels = hdb.labels_
        n_found = labels.max() + 1 if labels.max() >= 0 else 0
        remapped = np.where(labels >= 0, labels + offset, -1)
        cluster_ids.loc[tz_mask] = remapped
        offset += n_found

    return cluster_ids


def stability_check(
    cell_counts: pd.DataFrame,
    sizes: list[int] | None = None,
) -> pd.DataFrame:
    """Rerun HDBSCAN at different min_cluster_size, report Jaccard vs default (15)."""
    if sizes is None:
        sizes = [10, 15, 25]

    runs: dict[int, pd.Series] = {}
    for mcs in sizes:
        runs[mcs] = hdbscan_clusters(cell_counts, min_cluster_size=mcs)

    default_ids = runs[15]
    default_df = cell_counts.copy()
    default_df["cid"] = default_ids
    default_top10 = (
        default_df[default_df["cid"] >= 0]
        .groupby("cid")["count"]
        .sum()
        .nlargest(10)
        .index
    )
    default_cells = set(default_df[default_df["cid"].isin(default_top10)].index)

    records = []
    for mcs in sizes:
        alt_ids = runs[mcs]
        alt_df = cell_counts.copy()
        alt_df["cid"] = alt_ids
        n_total = int(alt_ids[alt_ids >= 0].nunique())
        alt_top10 = (
            alt_df[alt_df["cid"] >= 0]
            .groupby("cid")["count"]
            .sum()
            .nlargest(10)
            .index
        )
        alt_cells = set(alt_df[alt_df["cid"].isin(alt_top10)].index)

        intersection = len(default_cells & alt_cells)
        union = len(default_cells | alt_cells)
        jaccard = intersection / union if union > 0 else 0.0

        records.append({
            "min_cluster_size": mcs,
            "n_clusters": n_total,
            "top10_jaccard_vs_default": round(jaccard, 3),
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Gazetteer naming
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in km between two points."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def _load_us_cities(min_pop: int = 100_000) -> pd.DataFrame:
    """Load US cities from geonamescache with population >= min_pop."""
    import geonamescache

    gc = geonamescache.GeonamesCache()
    cities = gc.get_cities()
    us_states = gc.get_us_states()
    state_abbrevs = set(us_states.keys())

    rows = []
    for info in cities.values():
        if info.get("countrycode") != "US":
            continue
        if info.get("population", 0) < min_pop:
            continue
        admin1 = info.get("admin1code", "")
        st = admin1 if admin1 in state_abbrevs else ""
        rows.append({
            "city_name": info["name"],
            "state": st,
            "lat": float(info["latitude"]),
            "lon": float(info["longitude"]),
            "pop": info["population"],
        })
    return pd.DataFrame(rows)


def _city_in_or_adjacent(
    city_lat: float, city_lon: float,
    cluster_lats: np.ndarray, cluster_lons: np.ndarray,
) -> bool:
    """True if the city falls inside a cluster cell or within one cell of one."""
    # Cell index of the city
    city_lat_idx = int(np.searchsorted(LAT_EDGES, city_lat, side="right") - 1)
    city_lon_idx = int(np.searchsorted(LON_EDGES, city_lon, side="right") - 1)

    # Cluster cell indices
    c_lat_idxs = np.searchsorted(LAT_EDGES, cluster_lats - CELL_SIZE / 2 + 0.001, side="left")
    c_lon_idxs = np.searchsorted(LON_EDGES, cluster_lons - CELL_SIZE / 2 + 0.001, side="left")

    lat_diffs = np.abs(c_lat_idxs.astype(int) - city_lat_idx)
    lon_diffs = np.abs(c_lon_idxs.astype(int) - city_lon_idx)
    return bool(np.any((lat_diffs <= 1) & (lon_diffs <= 1)))


def name_clusters(
    cell_counts: pd.DataFrame,
    min_pop: int = 100_000,
    max_dist_km: float = 75.0,
) -> pd.DataFrame:
    """Name clusters using cities inside or adjacent to cluster cells.

    For each cluster, find geonamescache US cities (pop >= min_pop) located in
    a cluster cell or within one cell of one. Name = largest such city; append
    the second-largest if its pop >= 400k or >= 0.5x the largest. Falls back to
    nearest-city logic if no city is inside/adjacent.

    Returns a DataFrame with one row per cluster.
    """
    us_cities = _load_us_cities(min_pop)
    clustered = cell_counts[cell_counts["cluster_id"] >= 0].copy()

    records = []
    for cid in sorted(clustered["cluster_id"].unique()):
        sub = clustered[clustered["cluster_id"] == cid]
        weights = sub["count"].values.astype(float)
        total = int(weights.sum())
        lat_c = float(np.average(sub["lat_center"].values, weights=weights))
        lon_c = float(np.average(sub["lon_center"].values, weights=weights))
        tz = int(sub["dominant_tz"].iloc[0])

        # Max extent: largest pairwise distance between cluster cell centers
        if len(sub) > 1:
            coords = sub[["lat_center", "lon_center"]].values
            pw = cdist(coords, coords, metric="euclidean")
            # Convert degrees to approx km (rough mid-latitude)
            max_pair = pw.max()
            # More precise: use haversine for the max pair
            i_max, j_max = np.unravel_index(pw.argmax(), pw.shape)
            max_extent = _haversine_km(
                coords[i_max, 0], coords[i_max, 1],
                coords[j_max, 0], coords[j_max, 1],
            )
        else:
            max_extent = 0.0

        # Find cities inside or adjacent to cluster cells
        c_lats = sub["lat_center"].values
        c_lons = sub["lon_center"].values
        inside_mask = us_cities.apply(
            lambda r: _city_in_or_adjacent(r["lat"], r["lon"], c_lats, c_lons),
            axis=1,
        )
        inside_cities = us_cities[inside_mask].sort_values("pop", ascending=False)
        n_cities_inside = len(inside_cities)

        if n_cities_inside > 0:
            largest = inside_cities.iloc[0]
            name = f"{largest['city_name']}, {largest['state']}"
            # Find second city: skip cities within 50 km of the primary (boroughs/neighbourhoods)
            second = None
            for _, candidate in inside_cities.iloc[1:].iterrows():
                dist_to_primary = _haversine_km(
                    largest["lat"], largest["lon"], candidate["lat"], candidate["lon"]
                )
                if dist_to_primary < 50:
                    continue
                if candidate["pop"] >= 400_000 or candidate["pop"] >= 0.5 * largest["pop"]:
                    second = candidate
                    break
            if second is not None:
                if second["state"] == largest["state"]:
                    name = f"{largest['city_name']}\u2013{second['city_name']}, {largest['state']}"
                else:
                    name = f"{largest['city_name']}, {largest['state']}\u2013{second['city_name']}, {second['state']}"
            name += " region"
            # Distance from centroid to the named city
            best_dist = _haversine_km(lat_c, lon_c, largest["lat"], largest["lon"])
        else:
            # Fallback: nearest city to centroid
            if len(us_cities) > 0:
                dists = us_cities.apply(
                    lambda r: _haversine_km(lat_c, lon_c, r["lat"], r["lon"]),
                    axis=1,
                )
                best_idx = dists.idxmin()
                best_dist = float(dists[best_idx])
                if best_dist <= max_dist_km:
                    c = us_cities.loc[best_idx]
                    name = f"{c['city_name']}, {c['state']} region"
                else:
                    name = f"Unnamed ({lat_c:.1f}, {lon_c:.1f})"
            else:
                name = f"Unnamed ({lat_c:.1f}, {lon_c:.1f})"
                best_dist = np.nan

        records.append({
            "cluster_id": cid,
            "cluster_name": name,
            "centroid_lat": round(lat_c, 2),
            "centroid_lon": round(lon_c, 2),
            "dominant_tz": tz,
            "n_cells": int(len(sub)),
            "n_tweets": total,
            "n_cities_inside": n_cities_inside,
            "max_extent_km": round(max_extent, 1),
            "dist_to_city_km": round(best_dist, 1),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Persist and attach
# ---------------------------------------------------------------------------

def build_cell_regions(
    df: pd.DataFrame, dest_dir: str | Path = "data", k: int = 4,
) -> pd.DataFrame:
    """Full pipeline: compute cell counts, tiers, clusters, names. Save parquet."""
    from twitter_geo.grid import assign_cell_indices

    df = assign_cell_indices(df)
    cc = compute_cell_counts(df)

    cc_tiered, _ = density_tiers(cc, k=k)
    cc_tiered["cluster_id"] = hdbscan_clusters(cc_tiered)

    cluster_names = name_clusters(cc_tiered)
    cc_tiered = cc_tiered.merge(
        cluster_names[["cluster_id", "cluster_name"]],
        on="cluster_id",
        how="left",
    )
    cc_tiered["cluster_name"] = cc_tiered["cluster_name"].fillna("")

    out = cc_tiered[
        ["lat_idx", "lon_idx", "tier", "cluster_id", "cluster_name", "dominant_tz"]
    ].copy()

    dest = Path(dest_dir) / CELL_REGIONS_PARQUET
    out.to_parquet(dest, index=False)
    return cc_tiered


def attach_regions(df: pd.DataFrame, dest_dir: str | Path = "data") -> pd.DataFrame:
    """Join tier, cluster_id, cluster_name, dominant_tz onto tweets via cell indices."""
    from twitter_geo.grid import assign_cell_indices

    regions = pd.read_parquet(Path(dest_dir) / CELL_REGIONS_PARQUET)
    if "lat_idx" not in df.columns:
        df = assign_cell_indices(df)
    df = df.merge(regions, on=["lat_idx", "lon_idx"], how="left")
    return df
