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

## CP3 — Section 4 (Trends and Seasonality)

**What changed:**

*CP2 review fixes:*
- **A. CLAUDE.md:** Added claim-check step (2b) to Definition of Done. Added `rhythms.py`
  to code-structure list.
- **B. Clock validation text:** Rewrote honestly — Eastern and Mountain recover documented
  offsets; Pacific's best shift is -1 vs documented -2. Added "r at documented offset"
  column to table. Framed as consistency check, not proof.
- **C. Stability text:** Reports 0.913 Jaccard (10 vs 15) dropping to 0.439 (25 vs 15);
  states cluster boundaries are parameter-sensitive.
- **D. Cluster naming (regions.py):** Rewrote `name_clusters()` to find cities inside or
  adjacent to cluster cells (within one cell), name after largest, optionally append
  second-largest. Added `n_cities_inside`, `max_extent_km` columns. Fallback to nearest-city
  only if no city inside. Renamed "metro" → "region" in labels and text. Added naming test.
  Regenerated cell_regions.parquet, top-15 table, and cluster map.
- **E. Fixed literal escapes in markdown cells; crosstab text now quotes 85.0%.

*CP3 content:*
- **rhythms.py:** New module with `hourly_per_day_avg()`, `daily_totals_cst()`,
  `weekend_weekday_ratio()`, `daily_volume_ratio()`, `late_night_share()`,
  `morning_ramp_hour()`, `profile_consistency()`. Core rule: aggregate by
  (tz_code, is_weekend_local, local_hour, [group]), divide by covered_day_counts n_days,
  then sum across timezones. Never divide by unique dates.
- **tests/test_rhythms.py:** 3 tests (hourly avg returns 24 hours, avg positive,
  volume ratio positive).
- **Section 4.1 — Daily totals:** 7-day national bar chart with % deviation. Mean 2,023,535
  tweets/day, range -8.8% to +8.9%. States no trend or weekly cycle estimable from 7 days.
- **Section 4.2 — Daily cycle:** Weekday vs weekend per-day-avg by local hour. Peak hour 22,
  trough hour 4 (weekday). 7-day overlay with min Pearson r = 0.954 (Saturday).
- **Section 4.3 — Weekend effect by tier:** 4-panel weekend/weekday ratio plot. Summary table
  with WE/WD volume ratio, late-night share (00-03), morning ramp hour per tier.
- **Section 4.4 — Regional rhythms:** Top-15 region weekday hourly heatmap. WE/WD ratio
  table per region. Artifact check: mean WE/WD ratio by timezone does NOT sort East-to-West,
  confirming the per-hour denominators corrected the edge-effect bias from the exploratory
  analysis.

**Key numbers:**
- 7-day mean: 2,023,535 tweets/day; range -8.8% to +8.9%.
- Weekday peak/trough ratio: 13.3; weekend: 11.9.
- Min day-vs-mean Pearson r: 0.954 (Saturday); mean r: 0.977.
- Timezone WE/WD ratio order: Pacific < Eastern < Central (no East-to-West artifact).
- 32/32 tests pass.

**Figures exported:**
- `figures/daily_totals.png`
- `figures/daily_cycle.png`
- `figures/daily_profiles_overlay.png`
- `figures/weekend_effect_by_tier.png`
- `figures/regional_rhythms_heatmap.png`
- `figures/city_clusters_map.png` (updated with "region" labels)

**Claim check:**
- Clock validation "What this shows": removed "matches the documented offset exactly" for
  Pacific (best shift is -1 vs doc -2). Now reports r at documented offset (0.969) and
  frames as consistency check. Changed "r > 0.99" to "r >= 0.97".
- Daily cycle "What this shows": changed "r > 0.99" to "r > 0.95" (actual min is 0.954).
  Added peak/trough ratios (13.3, 11.9).
- Crosstab text: now quotes "85.0%" (actual value) instead of "nearly all".
- Stability text: now cites specific numbers (0.913, 0.439) instead of "high".

**Deviations from plan:** None.

**Open questions:**
- The artifact check shows WE/WD ratio does not sort East-to-West (Pacific < Eastern < Central),
  confirming the corrected denominators work. This should be noted in the Appendix as a resolved
  concern from the exploratory analysis.
- Saturday (Jan 12) has the lowest profile correlation (0.954) — this is the first observation
  day and may have partial-day effects for some zones, but it is still > 0.95.

## CP4 — Section 5 (Anomaly Detection)

**What changed:**

*CP3 review fixes:*
- **A. Claim checker:** `.claude/agents/claim-checker.md` already created; CLAUDE.md step 2b
  already in place.
- **B. Morning ramp:** Definition confirmed as first hour AFTER trough reaching ≥50% of peak
  (already implemented). Added proper unit test with known profile (trough at h4, 50% threshold
  crossed at h8). Tests now 38 total.
- **C. 4.1 text:** Already correct — Sunday (+8.9%) only day >2% above mean; Saturday −0.5%;
  Friday lowest (−8.8%).
- **D. 4.2:** Added day-type mean correlations (r vs day-type column). Weekend days now show
  r ≥ 0.99 vs day-type mean, explaining the lower r vs weekly mean. Text updated.
- **E. 4.3:** Noise envelope (grey weekday min–max band) added to ratio plot. Text now cites
  specific numbers: late-night peak 1.94–2.91, 06–07 min 0.35–0.47, ramp hours by tier.
- **F. 4.4:** Artifact check states numbers in text (Pacific 1.054 < Eastern 1.077 < Central
  1.087). Heatmap sorted largest-at-top. 21:00–22:00 check shows LA CV=14.4%, SF=14.4%,
  Dallas=3.4% — interpretation deferred to Section 5.
- **G. Naming:** 50km skip for second city already implemented (Brooklyn 6.5km from NYC,
  correctly skipped). Parquet verified correct.
- **Claim-check fixes:** Cell 8 "r ≥ 0.97" → "r ≥ 0.97" with specific numbers (Eastern 0.993,
  Mountain 0.980); "r ≥ 0.96" for all zones. Cell 25: "Rural cells are the most numerous" →
  "Rural and Suburban roughly tied at ~27% each".

*CP4 content:*
- **anomalies.py:** `national_15min_scores()` (LOO weekday baselines, weekend vs weekday
  baselines, Poisson noise floor, BH FDR); `merge_flagged_windows()` (consecutive-bin merger);
  `regional_share_scores()` (share-based LOO with binomial variance, min_expected=50);
  `area_share_z()` (area-based share z for external validation).
- **tests/test_anomalies.py:** BH FDR edge cases (empty, all significant, none significant);
  LOO z-score not capped at (n-1)/sqrt(n).
- **docs/external_events.csv:** NFL divisional-round games (4 games, 8 team cities, with
  coordinates and source).
- **Section 5a — National anomalies:** 672 tests, 167 flagged (66 weekday, 101 weekend).
  Expected FP at 5%: 34. 17 weekday anomaly windows. Week-long timeline figure.
- **Section 5b — Regional anomalies:** Top 30 regions, 5,013 tests, 206 flagged. Top-15 high
  and low anomaly tables. Anomaly map at region centroids. Small-multiple timelines for 6 most
  anomalous regions. Tier-level robustness check (624 tests, 19 flagged).
- **Section 5c — External validation:** 8/8 NFL team areas flagged (max z from 3.63 SF to
  14.02 Denver). 72 rows from NFL-city regions appeared independently in 5b's top anomalies.
  21:00–22:00 check: LA 1/7 flagged (max |z|=4.83), SF 1/7 (4.62), Dallas 0/7 (2.35).
- **Section 5d — Data quality:** Minute=0 excess 3.5%, second=0 excess −0.5%.

**Key numbers:**
- National: 672 tests, 167 flagged (FDR 0.05), 17 weekday windows.
- Regional: 5,013 tests, 206 flagged; tier robustness: 624 tests, 19 flagged.
- NFL validation: 8/8 hit rate; 72 anomaly rows from NFL-city regions.
- 21:00–22:00 local: LA max |z|=4.83, SF max |z|=4.62 (Saturday game day driver).
- Data quality: minute=0 excess 3.5%, modest artifact.
- 38/38 tests pass.

**Figures exported:**
- `figures/national_anomaly_timeline.png`
- `figures/regional_anomaly_map.png`
- `figures/regional_anomaly_timelines.png`
- `figures/data_quality_timing.png`

**Claim check:**

| Cell | Claim | Output shows | Verdict |
|------|-------|-------------|---------|
| 8 | r ≥ 0.97 for Eastern/Mountain at documented offset | Eastern 0.993, Mountain 0.980 | PASS |
| 8 | All zones r ≥ 0.96 at documented offset | Min is Pacific 0.969 | PASS |
| 25 | Rural and Suburban roughly tied at ~27% each | Rural 27.2%, Suburban 27.6% | PASS |
| 48 | WE/WD ratios: Rural 1.21, Suburban 1.26, Metro 1.10, Urban core 1.06 | Matches | PASS |
| 48 | Late-night peak 1.94–2.91, 06–07 min 0.35–0.47 | Matches | PASS |
| 48 | Ramp WD: Rural/Urban core 09:00, Suburban 12:00, Metro 11:00 | Matches | PASS |
| 53 | Pacific (1.054) < Eastern (1.077) < Central (1.087) | Matches | PASS |
| 53 | LA CV=14.4%, SF=14.4%, Dallas=3.4% | Matches | PASS |
| 59 | 672 bins, 167 flagged, 66 weekday + 101 weekend, 17 windows | Matches | PASS |
| 66 | 5,013 tests, 206 flagged, expected FP=251, tier 624/19 | Matches | PASS |
| 70 | 8/8 NFL teams flagged, z range 3.63–14.02, 72 rows in 5b | Matches | PASS |
| 70 | LA 1/7 max|z|=4.83, SF 1/7 max|z|=4.62, Dallas 0/7 max|z|=2.35 | Matches | PASS |
| 73 | Minute=0 excess 3.5%, second=0 excess −0.5% | Matches | PASS |

**Deviations from plan:** None.

**Open questions:**
- The 206 flagged regional anomalies are below the 251 expected FP, suggesting conservative
  thresholding. Many true anomalies may be NFL-driven (72 of the flagged rows correspond to
  NFL-city regions on game days).
- Saturday's high national profile CV (and low r vs weekly mean) may partly reflect the NFL
  games starting at 15:30 and 19:00 CST that day.

## CP4c — Section 5 corrections (clock rule, performance, all-rows scoring)

**What changed:**

*A. Clock rule (CLAUDE.md):*
- Added rule: CST-clock analyses (4.1 daily totals, all of Section 5) use ALL 14.26M rows.
  `in_week` and `covered_day_counts` apply only to local-clock rhythm analyses (4.2–4.4).
  Reason: `in_week` removes Eastern CST Fri 23:00 and Pacific/Mountain CST Sat 00:00–01:59
  because those map to local dates outside the Jan 12–18 analysis week.

*B. Performance (ingest.py + anomalies.py):*
- `ingest.py`: added `cst_day` (integer 0–6), `lat_idx`, `lon_idx` to parquet cache.
- `anomalies.py`: complete rewrite around hourly cube (642K rows, cached to
  `data/hourly_cube.parquet`). All LOO computations use vectorized sum/sum-of-squares on
  7×24 numpy arrays. `gap_mask` vectorized via integer encoding. `regional_share_scores`,
  `area_share_z`, `null_rate_for_area` all cube-based.
- **5b runs in 0.2s, 5c in 0.6s** (target was < 60s).

*C. Data completeness check (5.0):*
- Strict gap detection (obs/LOO < 0.05, LOO mean ≥ 50) on ALL rows finds **0 gaps**.
- Section 5.0 retitled "Data completeness check" with correction note documenting the
  `in_week` mistake and its symptoms (Fri 23:00 cliff, near-zero Atlanta share, ±2σ
  day-boundary spikes).
- Eastern Fri h23: 56,682 tweets (LOO mean 50,832) — normal.
- Pacific Sat h00: 19,572 tweets (LOO mean 23,843) — normal.

*D. 4.1 daily totals from all rows:*
- `daily_totals_cst()` now uses all rows (not in_week).
- New numbers: mean 2,037,502; Friday −6.6% (was −8.8%), Saturday +0.8% (was −0.5%),
  Sunday +8.1% (was +8.9%).
- Friday 16:00–23:29 CST is the dominant weekday anomaly window (peak z = −18.12).

*E. 5b compositional mirror check:*
- A flagged low is labelled "mirror of <region>" if another region in the same timezone has
  a flagged high in the same hour whose excess offsets ≥ 50% of the low's deficit.
- Of 38 flagged lows, 20 are mirrors. Mirrors excluded from "unexplained" list.

*F. 5c external validation:*
- Game window = kickoff through kickoff + 4 (5 hours) to cover overtime.
- Area = cells within 50 km of team city (from cube).
- Null rate: max signed hourly z over non-overlapping 5-hour windows (sliding by 1 hour).
- Within-tz and national-share results reported side by side.
- Top-15 overlap: 11 of 15 top highs fall in an NFL game window.
- Unexplained candidates table: 113 flagged anomalies not in game windows and not mirrors.

*G. 21:00–22:00 check:* All 7 days now have z-scores (no Monday NaN). LA, SF, Dallas: 0/7
days flagged. High CV from Section 4.4 reflects normal variation, not anomalies.

*H. TODO(numbers) filled:* All markdown cells have numbers from outputs.

**Key numbers (all rows):**
- National: 672 tests, 168 flagged (65 WD + 103 WE), 0 gaps
- Regional: 5,040 tests, 163 flagged; tier: 628 tests, 17 flagged
- Mirrors: 20 of 38 flagged lows
- NFL: 8/8 (tz-share), 7/8 (national); mean false-alarm rate 0.089
- Top-15 overlap: 11/15 highs in game windows
- Unexplained: 113 (of 163 flagged, minus 30 game-matched, minus 20 mirrors)
- Performance: 5b 0.2s, 5c 0.6s
- 41/41 tests pass

**Figures exported:**
- `figures/daily_totals.png` (updated, all rows)
- `figures/national_anomaly_timeline.png` (updated, no gaps)
- `figures/regional_anomaly_map.png` (updated)
- `figures/regional_anomaly_timelines.png` (updated)

**Claim check:**

| Cell | Claim | Output shows | Verdict |
|------|-------|-------------|---------|
| 40 | Mean 2,037,502; Fri −6.6%; Sat +0.8%; Sun +8.1% | Matches | PASS |
| 57 | 0 gaps; E Fri h23 56,682 (LOO 50,832); P Sat h00 19,572 (LOO 23,843) | Matches | PASS |
| 61 | 672 tests, 168 flagged (65 WD + 103 WE), 0 gaps, 18 WD windows | Matches | PASS |
| 66 | 5,040 tests, 163 flagged; 148 national; 84 common; 38 lows, 20 mirrors; 628/17 tier | Matches | PASS |
| 70 | 8/8 tz, 7/8 national; FAR 0.089; 11/15 overlap; 0/7 h21 flagged; 163/30/20/113 | Matches | PASS |
| 72 | Minute=0 3.5%, Second=0 −0.5% | Matches | PASS |

All 35 detailed claims checked — 0 failures.

**Deviations from plan:** None.

**Open questions:**
- The 113 unexplained flagged anomalies may include weekday/weekend rhythm effects not
  captured by the LOO framework. The Appendix (CP5) should discuss this.

## CP5 — Summary, Confidence, Limitations, Appendix, README

**What changed:**

*CP4c review fixes:*
- **A.** Claim-checker agent updated to verify qualitative descriptions and units/terminology.
- **B.** 5a text: weekday windows now listed by date/time (Fri 16:00–23:29 z=−18.12; Fri
  05:15–07:14 z=−10.16; Thu 23:45 z=+7.32; Mon 00:30 z=+6.28). Remaining 6 of top 10:
  Thursday (1), Monday (4), Wednesday (1). No "cluster around Friday" language.
- **C.** NFL p-values displayed as "< 1/131" when zero. Denver within-tz z (6.72) vs national
  (14.85) explained: Denver = 24.0% of Mountain zone.
- **D.** Unexplained split: 5 adjacent to game window (±2 h, post hoc), 71 weekday, 37 weekend.
  Weekday table shown; weekend count only.
- **E.** New 5c-ii "Post hoc event matching (weather)": Dallas Tue h06–h08 (Winter Storm Helen,
  z = +13.66) and Huntsville–Birmingham Thu h06–h15 (NWS winter weather, z = +10.88).
  external_events.csv updated with event_type column and weather rows.
- **F.** 5d uses all rows; minute=0 is "top of each hour" (corrected terminology);
  flagged windows start at :00 in 23% of cases (expected 25%) — no disproportionate effect.
- **Cell 9:** CST end corrected from 23:59:59 to 23:59:55 (actual last timestamp).

*CP5 content:*
- **Section 0 — Summary:** ~230 words + findings table answering Q1 and Q2 with confidence.
- **Section 6 — Confidence Assessment:** 11-row table (Finding | Evidence | Confidence | Caveat).
- **Section 7 — Limitations and Next Steps:** 6 limitations, 5 next steps.
- **Appendix A1:** Methods corrections log (3 corrections: day-count normalization,
  local-week filter, clustering/naming).
- **Appendix A2:** Approaches tried and dropped (rolling 60-min z, same-day-included z).
- **Appendix A3:** Weekday vs weekend hourly density GIF (0.5 MB, local time, per-hour
  denominators, saved to figures/wd_vs_we_hourly.gif).
- **Sources:** Added weather.com, UPI, NWS Birmingham, NWS Huntsville.
- **README.md:** One-paragraph overview, 6 bullet findings, density map figure, run
  instructions, repo structure, data source.

**Key numbers:**
- Summary table: 6 findings with confidence levels
- Confidence table: 11 findings assessed
- Unexplained split: 30 game + 20 mirrors + 5 adjacent + 71 WD + 37 WE = 163
- Weather matches: Dallas z = +13.66, Birmingham z = +10.88
- GIF: 0.5 MB, 24 frames, weekday vs weekend
- 41/41 tests pass

**Figures exported:**
- `figures/wd_vs_we_hourly.gif` (new)
- `figures/wd_vs_we_hourly.png` (static frame, new)
- `figures/data_quality_timing.png` (updated, all rows)

**Claim check:**

| Cell | Claim | Output shows | Verdict |
|------|-------|-------------|---------|
| 2 | 14.26M tweets; peak/trough 13.3; r ≥ 0.954; late-night 1.94–2.91 | Matches | PASS |
| 2 | 8/8 NFL areas p < 0.008; 11/15 overlap | Matches | PASS |
| 2 | 163 flagged: 30 game + 20 mirrors + 5 adjacent + 71 WD + 37 WE | Matches | PASS |
| 2 | Dallas z = +13.66, Birmingham z = +10.88 | Matches | PASS |
| 9 | CST window ends 23:59:55 | Cell 1: 23:59:55 | PASS |
| 61 | Fri 16:00–23:29 z=−18.12; remaining: Thu(1) Mon(4) Wed(1) | Cell 60 | PASS |
| 70 | p < 1/131 for all 8; 49ers nat p=0.074; Denver 24.0% | Cell 67 | PASS |
| 70 | 30+20+5+71+37 = 163 | Cell 68 | PASS |
| 72 | min=0 3.5% top-of-hour; :00 windows 23% | Cell 71 | PASS |
| 73 | All 11 confidence-table numbers | Verified against outputs | PASS |
| 75 | A1 numbers: Pacific 1.054 < Eastern 1.077 < Central 1.087 | Cell 51 | PASS |

All claims verified — 0 failures.

**Deviations from plan:** None.

**Open questions:**
- 69 weekday unexplained anomalies remain after weather matching. Multi-week data and
  systematic event matching (NOAA Storm Events, sports schedules) could reduce this count.

## CP5b — Final corrections before publishing

**What changed:**

- **A.** Replaced "pre-registered" with "planned validation against an external event list"
  everywhere (Summary, 5c, Section 6, Section 7, README). Section 6 NFL caveat now states:
  the NFL hypothesis arose during exploration, the 5-hour window was set after seeing the
  Denver overtime peak, the 50-km area was fixed in advance.
- **B.** Added "weather-matched" category (12 flagged hours: Dallas Tue 5h + Birmingham Thu 7h).
  Breakdown now sums to 163: 30 game + 20 mirrors + 12 weather + 5 adjacent + 59 WD + 37 WE.
  Numbers consistent across cell 68 output, cell 70 text, Summary, Section 6, README.
- **C.** Weather table shows "Flagged hours" and "Event window" separately. Dallas interpretation
  rephrased as "consistent with weather-related posting" (no "likely").
- **D.** Appendix A2: rolling 60-min z rewritten with archive numbers — z > 3 threshold, no FDR,
  ~10,080 one-minute bins, ~13.6 expected by chance, observed 4 (local) and 14 (CST). Replacement:
  LOO same-slot on 15-min bins (672 tests) with BH FDR.
- **E.** Appendix A1: Correction 1 detected in exploratory notebook. Correction 3 details
  `counts` overwrite (147,774 vs 1,136,759) and suburb naming (Edison NJ, Fullerton CA).
  New Correction 4: raw clock mislabelled "UTC" in exploratory notebook.
- **F.** Section 6: daily-cycle caveat replaced with weekend-dominated mean explanation. Weekend
  shift confidence "High (this week) / Medium (as a general pattern)". Geotag row renamed
  "Generalizability to the population" (Low).
- **G.** Summary Q1: added national-level Friday anomaly (−131,771, z = −18.12) and
  compositional-mirrors sentence. Kept under 300 words.
- **H.** A3 GIF cell prints relative path.

**Key numbers:**
- Breakdown: 30 + 20 + 12 + 5 + 59 + 37 = 163
- 41/41 tests pass

**Claim check:**

| Cell | Claim | Output shows | Verdict |
|------|-------|-------------|---------|
| 2 | Breakdown 30+20+12+5+59+37=163 | Cell 68 | PASS |
| 70 | 12 weather-matched; Dallas 5h, Birmingham 7h | Cell 68/69 | PASS |
| 73 | "planned validation" language; weekend High/Med | Cell 73 | PASS |
| 74 | No "pre-registered" in Section 7 | Scan confirms | PASS |

All claims verified — 0 failures.

**Deviations from plan:** None.

**Open questions:** None — ready for CP6 (publishing).

## CP6 — Publishing (Quarto site + slides)

**What changed:**

*CP5b weather fix (Step 0):*
- Dallas weather-matched: restricted to h06–h08 (3 h within documented morning event window);
  h18/h20 return to weekday unexplained. Birmingham: restricted to h06, h11–h15 (6 h within
  NWS 06:45–17:30); h19 returns to unexplained.
- Corrected breakdown: 30 game + 20 mirrors + 9 weather + 5 adjacent + 62 WD + 37 WE = 163.

*Step 1 — NFL validation figure:*
- New `figures/nfl_validation.png`: 8 small panels, within-tz share z by CST hour, game window
  shaded red. All 8 show clear spikes.

*Step 2 — Quarto project:*
- `_quarto.yml`: website, flatly theme, code-fold, toc, execute disabled.
- `index.qmd`: ~850-word briefing page with all key figures and numbers.
- `slides.qmd`: 13 main slides + 5 backup (reveal.js), speaker notes 60–120 words each.

*Step 3 — README:* Added site/slides links and "Rebuild the site" section.

*Step 4 — quarto render:* 3/3 files, **0 warnings**, 0 errors.

**Key numbers:**
- Breakdown: 30 + 20 + 9 + 5 + 62 + 37 = 163
- Quarto render: 0 warnings
- 41/41 tests pass

**Figures exported:** `figures/nfl_validation.png` (new)

**Deviations from plan:** None.

**Open questions:** None.

## CP6b — Slide polish

**What changed:**

1. **Notes fixes:** "permutation test" → "empirical null: the same statistic over every other
   5-hour window for that area"; "lacks power" → "flag counts indistinguishable from chance";
   daily-cycle notes corrected to peak hour 22, trough hour 4 (weekday) / 6 (weekend);
   grid-size notes softened to "finer grids have a much lower median count per cell, while
   coarser grids merge nearby cities into single cells" (matches grid-size table).
2. **New slide 2 "Answers up front":** Q2 one-line + Q1 one-line with confidence.
3. **Regional anomalies slide:** two-column layout — map left, top-8 regional highs table
   right (6 NFL, 2 weather, numbers copied from notebook cell 63).
4. `quarto render`: 3/3 files, **0 warnings**.

**Deviations from plan:** None.

**Open questions:** None.
