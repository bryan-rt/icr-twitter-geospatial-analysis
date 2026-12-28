# Twitter Geospatial Activity Briefing

**[Read the briefing](https://bryan-rt.github.io/icr-twitter-geospatial-analysis/)** | **[View the slides](https://bryan-rt.github.io/icr-twitter-geospatial-analysis/slides.html)**

An analysis of 14.26 million geotagged tweets from January 12–18, 2013 across four US timezones, answering two questions: (1) where and when are high- and low-activity anomalies, segmented by region? and (2) are there trends or seasonality? The analysis uses leave-one-out baselines on a precomputed hourly cube, Benjamini–Hochberg FDR control, and external validation against NFL game schedules and winter-weather records.

## Key findings

- **Strong 24-hour daily cycle** with peak/trough ratio of 13.3 (weekday) and minimum day-vs-mean correlation r = 0.954. *Confidence: High.*
- **Weekend rhythm shift**: late-night activity roughly doubles (ratio 1.94–2.91 by tier); early morning drops to 0.35–0.47×. Rural/suburban tiers show the largest weekend lift.
- **NFL game-day anomalies detected**: 8/8 team areas flagged (empirical p < 0.008), and 11 of 15 top regional highs overlap an NFL game window. *Confidence: High (planned validation against an external event list).*
- **Winter-weather anomalies**: Dallas Tuesday morning (z = +13.66, Winter Storm Helen) and Huntsville–Birmingham Thursday (z = +10.88, NWS winter weather) matched post hoc — 9 flagged hours within documented event windows. *Confidence: Medium.*
- **Data completeness verified**: no collection gaps in the CST observation window (0 bins flagged at strict threshold).
- **Friday lowest (−6.6%), Sunday highest (+8.1%)** — but one week is insufficient for trend or weekly-seasonality estimation.

![National anomaly timeline](figures/national_anomaly_timeline.png)

## How to run

```bash
uv sync                # install dependencies
uv run pytest          # run tests (41 pass)
# Open and execute:
notebooks/twitter_briefing.ipynb
# Data downloads automatically on first run and is cached to data/
```

## Repository structure

```
src/twitter_geo/       # importable package (ingest, timeutils, grid, regions, rhythms, anomalies, plotting)
notebooks/twitter_briefing.ipynb   # single narrative notebook (the briefing)
figures/               # PNG/GIF exports
tests/                 # pytest suite
data/                  # gitignored (raw zip + parquet caches)
docs/                  # PLAN.md, CHECKPOINTS.md, external_events.csv
```

## Rebuild the site

```bash
quarto render            # build _site/ locally
quarto publish gh-pages  # deploy to GitHub Pages
```

## Data source

UCI Machine Learning Repository, ["Twitter Geospatial Data"](https://archive.ics.uci.edu/dataset/1050/twitter+geospatial+data) (ID 1050). External validation sources: NFL divisional-round schedule (atlantafalcons.com); weather.com; UPI; NWS Birmingham/Huntsville storm data.
