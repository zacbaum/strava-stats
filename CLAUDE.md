# Strava Stats Dashboard

A personal Strava training dashboard deployed on Render. Pulls activity data daily from the Strava API and renders an interactive Dash/Plotly view of training load, routes, and PRs.

## Files

| File | Purpose |
|---|---|
| `app.py` | Dash app. ~1700 LOC organised into `#######################` section blocks: imports, config, data prep, model, metrics, layouts, callback |
| `get_data.py` | Strava API fetcher. `FORCE_REFRESH=true` env var bypasses the existing-id skip to backfill new columns across all activities |
| `activities.csv` | Raw activity data, 2020–present. Includes `summary_polyline`, `timezone`, `location_*` columns |
| `import_export.py` | Imports new activities from a Strava bulk-export zip (how new data arrives now the API is paywalled). Dry run by default; `--write` updates `activities.csv` |
| `travel_timeline.csv` | Where the athlete was, from each UTC moment onwards (IANA timezone). The export is UTC-only, so the import takes local time from here |
| `best_efforts.csv` | Fastest 1k/5k/10k/half (moving seconds) inside each recorded run. Recomputed for every run on each import; drives the Fastest 5K/10K cards |
| `assets/style.css` | Inter font + card hover styling (auto-loaded by Dash) |
| `requirements.txt` | pandas, numpy, plotly, dash, dash-bootstrap-components, requests, python-dotenv, pytz |
| `render.yaml` | Render deploy config |
| `.github/workflows/update_data.yml` | Daily 10:00 UTC cron pulling new Strava activities |
| `.github/workflows/ci.yml` | Syntax + import smoke test on every push to main |

## Local commands

```bash
# Syntax check (also runs in CI)
python -m py_compile app.py get_data.py

# Re-pull all activity history (slower; useful when adding columns)
FORCE_REFRESH=true PYTHONIOENCODING=utf-8 python get_data.py

# Incremental pull (what the cron runs)
python get_data.py

# Import a Strava bulk export (add new trips to travel_timeline.csv first)
python import_export.py ~/Downloads/export_123.zip           # dry run: report + checks
python import_export.py ~/Downloads/export_123.zip --write   # then: python build_static.py

# Run the dashboard locally
python app.py   # serves on http://0.0.0.0:10000
```

## Architectural decisions worth knowing

- **Fitness model**: Banister TRIMP via HR reserve. `HR_MAX=195`, `HR_REST=55` (both configurable up top). CTL=42-day EWMA, ATL=7-day EWMA, TSB=CTL−ATL. No-HR fallback is `duration_hr × 100`.
- **Sport categories**: `SPORT_CATEGORIES` in `app.py` maps the full Strava sport-type enum into display buckets (Run, Ride, Walk, Hike, Racquet Sports, Weight Training, Cardio, Water Sports, Winter Sports, Mind & Body, Other). Generic "Workout" uploads are name-sniffed via `WORKOUT_NAME_CATEGORIES` (padel/pickleball/squash/tennis → Racquet Sports, etc.). Run/Ride/Hike/Walk names are load-bearing — PR cards and pace logic reference them directly.
- **Year projection**: pattern-based (`ytd + (prev_year_total − prev_year_at_same_day)`), not linear. Lines up with the YoY trajectory chart.
- **Global filter dropdown** (top of trend section): controls only the 4 filter-aware charts (fitness, rolling, heatmap, cumulative). Pies/PRs/KPIs always show full history. Defaults to "Past Year".
- **Map**: 270 routes rendered as two passes (warm base + heat overlay) for log-like saturation. Activity-weighted home centring + dynamic zoom. Region cluster circles fade out past zoom 6.5.
- **Date range**: no hardcoded cutoffs. Data flows the full 2020–present span everywhere; the dropdown handles time windowing.
- **Fastest 5K / 10K cards** (and their yearly sparklines) use best efforts: the fastest moving-time stretch of that distance inside any run, so a fast 10k counts towards the 5K record. "Stopped" means under 0.5 m/s between samples (including auto-pause gaps), which matches Strava's per-run moving time to a ~3 s median on watch-recorded runs. GPS-only tracks are scaled to Strava's official distance first, since raw GPS overstates it (up to 25% on old short runs). Runs with no usable recording (old manual/NRC imports) fall back to the original rule: whole-run moving pace if the run is 4–6 km / 9–11 km. Fastest Long Run is still whole-run pace (≥15 km).
- **Bulk-export import** (`import_export.py`): reads the zip directly, adds only ids not already in the CSV, recomputes `best_efforts.csv` for every run in the export (all years), and refuses to write if any existing row would change. Ids missing from the export are reported, never deleted. Local time comes from `travel_timeline.csv`, cross-checked against FIT watch-clock offsets and GPS start longitude (errors that block `--write`: usually a trip missing from the timeline) and Strava's Morning/Lunch/Afternoon/Evening/Night names (warnings only, because watch auto-detected walks sometimes get named by a stale clock). Routes are rebuilt from the raw GPX/TCX/FIT files, simplified to Strava's own ~350-point `summary_polyline` density; the athlete has no privacy zones, so raw starts match what the API published. `kilojoules` is left empty (export units unverified; the app doesn't use it), and average HR comes in whole bpm.

## Conventions

- **Ask before committing**. Make changes, summarise pending diffs, offer tweaks, then push when the user says "ship it."
- **All decimals ≤ 2 places** in hovers/tooltips/displayed numbers.
- **Form zones** (TSB): `>+5` Fresh · `−10 to +5` Optimal · `−30 to −10` Productive · `<−30` Overreaching.
- **Plotly traces use the `SERIES` dict** at the top of `app.py` for semantic colors (`fitness`, `fatigue`, `form`, `rolling_7/28/365`, etc.) so the same meaning gets the same colour everywhere.
- **Activity colours** live in `color_map` (harmonised saturation; Run blue, Ride amber, Hike slate, etc.).
- **Sparkline height** in PR cards: 56 px.
- **Windows quirk**: get_data.py prints emoji; set `PYTHONIOENCODING=utf-8` when running from PowerShell to avoid `UnicodeEncodeError`.

## Deployment

- Render auto-deploys on push to `main`.
- The daily cron writes to `activities.csv` and commits via a PAT token (see `update_data.yml`).
- CI smoke test catches deploy-breakers (e.g. import errors, syntax errors) before Render does.

## Known open items

- **Google Maps Timeline integration**: not started. Google killed API access in 2024; would require user to export via Google Takeout and a parser would read the JSON. Discussed, not pursued.
- **`comparative_stats_df` "Overall"** uses the full unfiltered dataset; could optionally tie to the global filter dropdown.
- **Pace-at-150bpm narrative insight** currently shows the user as slower vs prior year — real signal, not a bug.
- **Strava API access after the premium trial ends**: since June 30 2026, Standard-tier API access (including this repo's `get_data.py` cron) requires a paid Strava subscription; Strava's MCP connector is subscriber-only too. The subscription has lapsed: the API has returned `403 Application Inactive` since about Sep 2026. The cron still runs every 3h, but `get_data.py` stops at the 403 without touching the CSV (the deletion check never fires), and the workflow still rebuilds `docs/` so date-relative numbers stay current. New activities now arrive via `import_export.py` from Strava's bulk export (first import Dec 19 2026, covering Sep 2 – Dec 19). Automated alternative, agreed plan, deliberately not built yet: relay new activities through intervals.icu (free Extended-tier Strava partner; athlete needs no subscription) and rewrite `get_data.py` against intervals.icu's free personal API (API-key auth, two new repo secrets); optionally upgrade later to HealthFit → intervals.icu to remove Strava from the pipeline entirely. Free intervals.icu syncs new activities only — fine, history is already in the CSV. New-activity route polylines would need a per-activity FIT/GPX fetch + encode in the cron. If resubscribing instead: migrate the base URL to `https://www.api-v3.strava.com` before June 1 2027.
