# CLAUDE.md — Twitter Geospatial Briefing (ICR Take-Home)

## What this project is
A take-home data science assessment. Dataset: UCI "Twitter Geospatial Data" (id 1050).
The deliverable is a briefing that answers two questions, with visuals, a detailed methodology
and a confidence assessment, backed by a public GitHub repo:

- **Q1:** Where and when are high- and low-activity anomalies, segmented by location/region?
- **Q2:** Are there any trends or seasonality?

The plan and the checkpoints are in `docs/PLAN.md`. **Work only on the checkpoint named in the
current prompt.** Do not start later checkpoints, and do not rewrite earlier sections unless
the prompt says to. If an earlier section looks wrong, stop and flag it in the checkpoint notes
instead of silently changing it.

## Facts about the data (do not re-derive or contradict these)
- 14,262,517 rows. Columns: `longitude`, `latitude`, `timestamp`, `timezone`.
- `timestamp` is an integer `YYYYMMDDHHMMSS` in **Central Standard Time (CST)**, **not UTC**.
  Parse it via a string: `pd.to_datetime(ts.astype(str), format="%Y%m%d%H%M%S")`.
- `timezone` codes: 1 = Eastern, 2 = Central, 3 = Mountain, 4 = Pacific.
- Local time = CST + offset, where offset_hours = {1: +1, 2: 0, 3: -1, 4: -2}.
- The CST window is Sat 2013-01-12 00:00:00 through Fri 2013-01-18 23:59:59.
- **Edge effect:** in local time, the first and last local days are incomplete for non-Central
  zones. Eastern is missing local Sat 00:00–00:59 and spills into Jan 19. Pacific spills into
  Jan 11 and is missing local Fri 22:00–23:59. Mountain does the same by one hour.
  Every local-time aggregate must either use a *complete-coverage mask* (only (zone, local
  hour, local day) cells that the CST window fully covers) or explicitly drop the partial
  cells. **Never** count local days with `nunique()` on local dates.
- Never call any time column "UTC". Use `cst_*` for the raw clock and `local_*` for the
  shifted clock.

## Analytical rules
- **Anomalies happen in absolute time (CST); daily rhythms are measured in local time.**
  Use CST for event and anomaly detection, and local time for daily and weekly patterns.
- **CST-clock analyses use ALL rows; local-clock analyses use `in_week` rows.**
  Section 4.1 (daily totals by CST date) and all of Section 5 (anomaly detection) use the
  full 14.26M rows because the CST window is complete for every timezone. `in_week` and
  `covered_day_counts` apply only to local-clock rhythm analyses (Sections 4.2–4.4).
  Reason: `in_week` removes Eastern CST Fri 23:00 and Pacific/Mountain CST Sat 00:00–01:59
  because those hours map to local dates outside the Jan 12–18 analysis week.
- **Same-time-of-day baselines must be leave-one-out.** A z-score whose baseline includes the
  point itself is capped at (n-1)/sqrt(n) (≈2.27 for n=7). Always exclude the day being scored.
- **Regional anomalies use shares:** a region's share of national tweets in a time bin is
  compared with its leave-one-out baseline share for that time slot. This removes effects that
  hit every region at once (for example, "Sunday is busy everywhere").
- Weekday and weekend behave differently. Never call a weekend-rhythm deviation an anomaly
  without accounting for day type. Report this as a caveat wherever it applies.
- Correct for the number of tests (or state the count you would expect by chance) whenever
  you scan many bins against a threshold.
- Percent-change maps need a minimum-count threshold (default: baseline ≥ 20 tweets per cell).
- The grid is 0.25° cells. Edges are fixed once in `src/grid.py` and reused everywhere.
- Clustering and region definitions use the **full week's** counts, never a single day.
  Do not reuse a variable name like `counts` for different subsets.
- Random seeds: `random_state=42` everywhere.

## Outside information
The assessment allows any resources, as long as the methods can be described.
- City names come from an offline gazetteer (`geonamescache`): each cluster's tweet-weighted
  center is matched to the nearest large city. Document this.
- Real-world events (for example, NFL games) may be used **only after** detection, in a
  section titled **"External validation"**. Event dates never go into a model.
- List every outside source in the notebook's Sources section.

## Code structure
```
src/twitter_geo/       # importable package: pure functions, docstrings, type hints
  ingest.py            # download (cached, raise_for_status), parse, write parquet cache
  timeutils.py         # CST/local conversion, coverage mask, day-type flags
  grid.py              # bin edges, density grids, cell lookup for tweets
  regions.py           # K-means density tiers, HDBSCAN cities, naming
  rhythms.py           # per-day averages, daily cycle, weekend effect helpers
  anomalies.py         # leave-one-out baselines, national and regional (share) scoring
  plotting.py          # shared basemap and style helpers
notebooks/twitter_briefing.ipynb   # the single narrative notebook
figures/               # PNG/GIF exports referenced by the notebook and the site
tests/                 # pytest for timeutils, grid, anomalies
data/                  # gitignored (raw zip + parquet cache)
docs/PLAN.md, docs/CHECKPOINTS.md
```
- The notebook imports from `src/twitter_geo`. Logic longer than about 15 lines belongs in `src/`.
- Use vectorized pandas/numpy. No Python loops over the 14M rows.
- Load the raw zip once and cache it as `data/tweets.parquet` with derived time columns.

## Notebook style
- Write in a first-person analyst voice: no tutorial hints, no "YOUR CODE HERE", no worksheet steps.
- Every section opens with the question it answers. Every figure is followed by a 1–3 sentence
  **"What this shows"** takeaway that cites the actual numbers from the output.
- **Never write a number in markdown that the code did not produce.** Put `TODO(number)`
  placeholders in markdown until the cells have run, then fill them in from the outputs.
- Figures have titles, axis labels with units, and a consistent palette (from `plotting.py`).
  Save each key figure to `figures/` with a descriptive file name.
- GIFs are saved to `figures/` and shown with a markdown image link, never embedded as base64.
  Keep the committed notebook under about 15 MB.

## Definition of done for each checkpoint
1. `pytest` passes.
2. Restart the kernel, then "Run All" on the notebook with no errors. **Commit it with outputs.**
2b. Claim check: after Run All, invoke the claim-checker subagent
   (`.claude/agents/claim-checker.md`), fix every flagged claim, re-run until clean, and
   paste its final table into the CHECKPOINTS entry under "Claim check".
3. Key figures are exported to `figures/`.
4. Add an entry to `docs/CHECKPOINTS.md` with: what changed; the key numbers produced; any
   deviations from the plan; open questions or concerns for the reviewer.
5. Stop. Do not start the next checkpoint.
