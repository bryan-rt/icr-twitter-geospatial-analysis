# Briefing plan and checkpoints

## Story arc (the notebook follows this order)
0. **Summary**: answers to Q1 and Q2, each with a confidence level (written last, at CP5).
1. **Data and the clock**: what the data is; proof that the raw clock is CST (aligned overnight
   lows + the UCI documentation); how the edge days are handled.
2. **Where people tweet**: log-density map; why 0.25° grid cells.
3. **Defining regions**: K-means density tiers (urban to rural) and HDBSCAN city clusters,
   named with a gazetteer; one comparison table between the two as validation.
4. **Q2, trends and seasonality**: daily totals (one week cannot show a trend or a weekly
   cycle; say so); daily cycle; weekday vs weekend ratio curves by tier; city rhythm heatmap.
5. **Q1, anomalies**: CST time, 15-minute bins, leave-one-out baselines.
   5a national; 5b regional share-based; ranked table of highs and lows plus a map;
   5c External validation (NFL divisional round, Jan 12–13 2013); top-of-hour posting note.
6. **Confidence assessment**: table of claim → evidence → confidence → main caveat.
7. **Limitations and next steps.**
Appendix: GIF animations, day-over-day change maps, approaches tried and dropped
(the 60-minute rolling z-score and why it was dropped).

## Checkpoints
- **CP0, Scaffold:** package layout, `pyproject.toml` / requirements, `.gitignore`, `ingest.py`
  (cached download + parquet), `timeutils.py` (CST/local conversion + coverage mask),
  `grid.py`, tests for the time logic. Notebook skeleton with section headers only.
- **CP1, Sections 1–2:** data overview, clock validation figure, edge handling, density map.
- **CP2, Section 3:** full-week density tiers, HDBSCAN cities, gazetteer naming, comparison table.
- **CP3, Section 4:** seasonality, with corrected weekday/weekend normalization.
- **CP4, Section 5:** national and regional anomalies, ranked tables, map, external validation.
- **CP5, Sections 0, 6, 7 and the Appendix:** summary, confidence, limitations, README.
- **CP6, Publishing:** Quarto site (briefing + methods) on GitHub Pages, plus reveal.js slides.
