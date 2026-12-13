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
