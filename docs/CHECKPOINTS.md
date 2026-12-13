# Checkpoint Log

## CP0 — Scaffold

**What changed:**
- Housekeeping: moved old exploration notebook to `archive/`, GIFs and images to
  `archive/figures/`, assessment PDF to `docs/`, PLAN.md to `docs/`, pdf_parser.py to `archive/`.
- Renamed package from `icr_prep` to `twitter_geo` (`src/twitter_geo/`).
- Updated `pyproject.toml`: name `twitter-geo`, real description, dropped unused deps
  (sqlalchemy, pydantic, pymupdf, jinja2), added pyarrow, geonamescache, scipy, pytest (dev).
  Removed `[project.scripts]`.
- Updated `.gitignore` to ignore `data/` entirely plus `.ipynb_checkpoints/` and `.pytest_cache/`.
- Created `src/twitter_geo/` package: `ingest.py` (cached download + parquet), `timeutils.py`
  (CST/local conversion, coverage mask, local day counts), `grid.py` (fixed 0.25-degree edges,
  density grid, cell assignment), plus empty stubs for `regions.py`, `anomalies.py`, `plotting.py`.
- Created `tests/` with 13 tests covering timezone conversion (all 4 zones), coverage-mask
  edge cases (Eastern Sat 00:00 excluded, Pacific Fri 22:00/23:00 excluded, mid-week all zones
  included, Central boundaries included), and grid-edge stability.
- Created `notebooks/twitter_briefing.ipynb` skeleton with section headers from PLAN.md and a
  setup cell that loads data and prints the row count.

**Key numbers:**
- 14,262,517 rows loaded and cached to parquet.
- CST range: 2013-01-12 00:00:00 to 2013-01-18 23:59:55.
- 13/13 tests pass.

**Deviations from plan:** None.

**Open questions:**
- The CST window ends at 23:59:55 rather than 23:59:59; this means the last 4 seconds of
  Jan 18 have no data. This is a data property, not a bug — but the coverage mask logic
  treats the window as ending at 23:59:59, which is fine since no tweets fall in that gap.

## CP1 — Sections 1-2 (Data & Clock, Where People Tweet)

**What changed:**

*CP0 review fixes:*
- `timeutils.py`: rewrote `coverage_mask` to use `local_ts.dt.floor('h')` instead of string
  conversion. Added `ANALYSIS_DATES` (Jan 12-18), `in_analysis_week(df)`. Replaced
  `local_day_counts` with `covered_day_counts()` — computed analytically from the CST window
  and offsets (no data needed); returns a DataFrame indexed by (tz_code, is_weekend_local,
  local_hour) with n_days.
- `ingest.py`: added `covered` and `in_week` boolean columns to the parquet cache; cache
  auto-rebuilds if those columns are missing.
- Tests expanded from 13 to 22: added `in_analysis_week` tests (Eastern Jan 19 covered but
  not in-week, mid-week in-week, Jan 11 not in-week) and `covered_day_counts` tests (Eastern
  weekend hour 0 = 1 day, Pacific weekday hours 22-23 = 4, Mountain weekday hour 23 = 4,
  Central all hours = 2 weekend / 5 weekday).
- Removed `sys.path` hack from notebook setup cell.
- Added `nbconvert`/`nbclient` as dev dependencies for notebook execution.

*CP1 content:*
- `plotting.py`: basemap helper (Natural Earth land via geodatasets, clipped to grid bbox,
  light grey), TZ_COLORS/TZ_LABELS palette, `apply_style()`, `save_fig()`.
- **Section 1 — Data and the Clock:**
  - Overview table: 14,262,517 rows; counts/% by timezone; points outside bbox.
  - Clock validation 2-panel figure (CST vs local hourly curves by timezone).
  - Trough/peak table showing CST troughs stagger by 1 hour per zone, local troughs align.
  - Edge-handling heatmap: covered hours per local day (Jan 11-19) by timezone.
- **Section 2 — Where People Tweet:**
  - Log-density map on the 0.25-degree grid with basemap and colorbar.
  - Concentration stats: 9,826 non-empty cells (40.0%); top 1% (99 cells) hold 31.0% of
    tweets; top 10% (983 cells) hold 80.4%.
  - Grid-size justification table comparing 0.10, 0.25, 0.50 degree cells.
- Sources section updated with UCI dataset and Natural Earth citations.

**Key numbers:**
- 14,262,517 total rows; 14,164,745 in-week; all rows covered.
- 9,826 non-empty grid cells out of 24,544.
- Top 1% of non-empty cells: 31.0% of tweets. Top 10%: 80.4%.
- 22/22 tests pass.

**Figures exported:**
- `figures/clock_validation.png`
- `figures/edge_coverage.png`
- `figures/density_map.png`

**Deviations from plan:** None.

**Open questions:**
- All 14.26M rows have `covered=True`. This is because the CST window exactly spans the data
  — there are no tweets outside CST Jan 12 00:00 to Jan 18 23:59:55. The `covered` column
  still matters for local-time analyses where we need to exclude partial edge hours.
- 97,772 rows fall outside the analysis week in local time (mostly Eastern tweets that spill
  into Jan 19 and Pacific tweets that spill into Jan 11).

## CP2 — Section 3 (Defining Regions)

**What changed:**

*CP1 review fixes:*
- **A. Clock validation rewrite:** Plots now show per-covered-day averages normalized to % of
  daily total (curve shapes comparable across zones). Replaced trough/peak table with an
  offset-recovery table: for each zone, the circular shift maximizing Pearson correlation with
  Central's CST profile matches the documented offset exactly. Correlations at best shift > 0.99.
  Trough/peak hours kept as extra columns. "What this shows" rewritten accordingly.
- **B. Section 2 text:** Removed city names from the concentration stats paragraph (city names
  come from Section 3). Grid-size paragraph now cites the table's numbers directly.
- **C. Edge heatmap:** Now computed via `covered_hours_by_date()` helper in timeutils.py instead
  of re-implementing offsets in notebook. Grid lines turned off on imshow plots. Density map
  uses `LogNorm` instead of manual log10.
- **D. Setup note:** Added sentence noting `covered` is True for all rows by construction;
  filtering uses `in_week` and per-hour denominators.

*CP2 content:*
- **timeutils.py:** Added `covered_hours_by_date()`.
- **grid.py:** Added `assign_cell_indices(df)` returning integer (lat_idx, lon_idx) columns.
- **regions.py:** Full module with:
  - `compute_cell_counts(df)` — in-week cell counts with dominant timezone.
  - `kmeans_diagnostics()` — inertia + silhouette for k=2..6.
  - `density_tiers()` — K-means on log1p(count), k=4, ordered rural→urban core.
  - `hdbscan_clusters()` — density-weighted precomputed distance, leaf selection, run per
    timezone so each cluster has a single tz.
  - `stability_check()` — rerun with min_cluster_size in {10, 15, 25}, Jaccard overlap of
    top-10 clusters vs default.
  - `name_clusters()` — tweet-weighted centroid → nearest geonamescache city (pop ≥ 100k,
    haversine ≤ 75 km).
  - `attach_regions(df)` — joins cell_regions.parquet onto tweets via cell indices.
- **tests/test_regions.py:** 5 new tests (tier ordering, all-cells-assigned, diagnostics k
  range, haversine zero, haversine NYC-LA).
- **Notebook Section 3:** K-means diagnostics figure, tier table, tier map, HDBSCAN clusters,
  stability table, top-15 clusters table, top-20 cluster map, tier-vs-cluster crosstab.
- **Persist:** `data/cell_regions.parquet` (9,824 cells).
- **Sources:** Added geonamescache citation.

**Key numbers:**
- 9,824 non-empty in-week grid cells; 14,164,745 in-week in-grid tweets.
- 4 density tiers: Rural, Suburban, Metro, Urban core.
- 88 HDBSCAN city clusters; 3,159 clustered cells (32.2%); 11,295,499 clustered tweets (79.7%).
- Stability: Jaccard overlap of top-10 clusters high across min_cluster_size = {10, 15, 25}.
- 27/27 tests pass.

**Figures exported:**
- `figures/clock_validation.png` (updated)
- `figures/edge_coverage.png` (updated)
- `figures/density_map.png` (updated with LogNorm)
- `figures/kmeans_diagnostics.png`
- `figures/density_tiers_map.png`
- `figures/city_clusters_map.png`

**Deviations from plan:** None.

**Open questions:**
- Some clusters may map to the same city name if they are close but split by the per-timezone
  HDBSCAN run. This is acceptable — later sections can aggregate by name if needed.
