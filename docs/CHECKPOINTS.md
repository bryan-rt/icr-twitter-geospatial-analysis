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
