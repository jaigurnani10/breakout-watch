# Breakout Watch

Who becomes a star next? Breakout Watch scores every NBA non-star (chance of a first All-Star or All-NBA team within four seasons) and every NFL player in his first ten seasons (chance of a first AP All-Pro team within three seasons). It updates weekly and keeps every version so its calls can be graded.

Built by Jai.

## How it's organized

| Folder | What's in it |
|---|---|
| `docs/` | The website. `index.html` is the page, `data.json` the current numbers, `archive/` every past version (never edited). |
| `pipeline/` | The model. `run.py` does a full update; `scrape.py` reads this season's stats from Basketball-Reference. |
| `pipeline/static/` | Inputs that don't change during a season (the 2026 draft class's college results). |
| `pipeline/nfl/` | The NFL model and its weekly update. |
| `data/nfl/allpro.csv` | AP All-Pro first and second teams since 2003. |
| `pipeline/college_model_reference/` | How the college comparison was built, for reference. |
| `.github/workflows/weekly.yml` | Runs the update every Monday and saves it. |

## Weekly update

GitHub runs `pipeline/run.py` (NBA) and `pipeline/nfl/run_nfl.py` (NFL) every Tuesday morning, after Monday Night Football. It:

1. downloads the base dataset (Basketball-Reference data via `sumitrodatta/bball-reference-datasets`) and combine measurements;
2. reads this season's stat pages from Basketball-Reference (three pages plus the award pages, several seconds apart);
3. reruns the model, rebuilds `docs/data.json`, and saves a dated copy in `docs/archive/`.

If the stats look incomplete or any step fails, nothing on the site changes and GitHub emails you that the run failed. You can start an update any time from **Actions > Weekly update > Run workflow**.

## NFL

`pipeline/nfl/run_nfl.py` downloads the season's stats, snap counts, draft and combine data from [nflverse](https://github.com/nflverse), reruns the NFL model and rebuilds `docs/nfl.json`. If the NFL step fails, the NBA update still goes through.

**Once a year, in January:** add the new AP All-Pro teams to `data/nfl/allpro.csv` (season, Pro-Football-Reference player id, 1 or 2 for first or second team). Pro-Football-Reference blocks requests from GitHub's servers, so this step is done by hand. The next weekly run then grades the Receipts page against the locked list (`docs/archive/nfl-2026-12-21.json`).

## The All-Star reveal

Once this season's All-Star rosters appear on Basketball-Reference, the next weekly run adds them and the Receipts page grades them against the locked December 21, 2026 version automatically.

## Run it yourself

```
pip install -r requirements.txt
git clone --depth 1 https://github.com/sumitrodatta/bball-reference-datasets /tmp/bref
git clone --depth 1 https://github.com/sdhutchins/nba-draft-combine-anthro /tmp/combine
BW_RAW=/tmp/bref/Data BW_COMBINE=/tmp/combine/data/anthro_data.csv python pipeline/run.py
```

## Season rollover (once a year, after the Finals)

The season years are set in a few places (`BW_SEASON` in the workflow, `SCORE_SEASON`/`LAST_LABELED` in `pipeline/build.py`, and the 2027 references in the pipeline scripts). Roll them forward by one, add the new draft class, and lock a new version for the next All-Star reveal.

## Data and credit

Stats from [Basketball-Reference](https://www.basketball-reference.com) (directly and via [bball-reference-datasets](https://github.com/sumitrodatta/bball-reference-datasets)). Combine measurements from [nba-draft-combine-anthro](https://github.com/sdhutchins/nba-draft-combine-anthro). Check Sports Reference's terms of use before increasing how often or how much the scraper reads.

### NFL award odds (manual, in season)
`data/nfl/award_odds.csv` holds sportsbook odds for MVP, Offensive and Defensive Player of the Year (one row per player per award, American odds, `as_of` date). The weekly update turns them into win chances (bookmaker margin removed) and combines them with the stats model for players who haven't made All-Pro yet. Update the file roughly weekly; if the newest `as_of` is more than 21 days old, the site falls back to the stats model. The first time odds are used each season, a separate lock (`docs/archive/nfl-odds-<date>.json`) is saved so the odds version is graded beside the stats model.

### NFL Pro Bowl (manual, late December)
`data/nfl/probowl.csv` (season, pfr_id, replacement) holds Pro Bowl selections from 1991 on, from Pro-Football-Reference (replacements flagged and ignored). The Pro Bowl features switch on only when the current season's roster is in the file, so add it once the roster is announced (Pro-Football-Reference blocks GitHub's servers, so this is a manual step).

### NFL season handling (automatic)
- The season is detected from game results; no setting to change each year.
- When this season's All-Pro teams are added to `data/nfl/allpro.csv` (January), the NFL page rolls over: the window becomes the next three seasons' votes, scored on the season just finished. No new lock is made after the vote.
- A new lock (`docs/archive/nfl-<season>-lock.json`) is created once a new season reaches week 15.
- Weekly snapshots of every player's stats-model chance go in `docs/archive/nfl-weekly/`; the page shows risers and fallers against the previous week.
- Injured-reserve status comes from nflverse weekly rosters and is shown on player cards (tested as a model input: no gain, so it doesn't change scores).

### Site check (keeps broken pages off the live site)
`tests/site_check.py` opens all 20 pages (NBA, NFL and a player card for each) in a real browser at desktop and phone size, and fails on any JavaScript error, "Couldn't load" message, or nearly empty page.
- It runs on every push (`.github/workflows/check.yml`); a failure shows a red X on the commit and GitHub emails you.
- The weekly update runs it before saving; if the new data breaks a page, nothing is saved and the live site keeps the previous version.
- Each section of a page draws on its own, so if one part ever breaks, the rest still shows.
Run it yourself with `pip install playwright && python -m playwright install chromium && python tests/site_check.py`.

### Pages added Dec 22
- Landing page (`#start`, the default) with both sports' headlines, top five and track record.
- Teams (`#teams`, `#nfl/teams`): expected future stars per team (sum of chances).
- Watchlist (`#watch`, `#nfl/watch`): players starred on a lookup card, saved in the browser only.
- NFL re-draft (`#nfl/draft`): recent classes re-ordered, players who already made All-Pro first.
- Link previews: title, description and `docs/og.png` (redrawn by `pipeline/make_og.py` in the weekly update).

### NBA awards race (`#awards`)
`pipeline/awards.py` models MVP, Rookie of the Year, Most Improved, Defensive Player of the Year and Sixth Man from every vote since 1985 (conditional logit within each season; leave-one-season-out backtest 2001–2026: MVP 18 of 26 winners vs 12 for the top value-by-BPM player, ROY 23, MIP 12, DPOY 16 vs 10, Sixth Man 18 vs 14), simulates the rest of the season (rate drift ±30% x sqrt(share of season left), availability, one team-record change per team, 65-game rule for MVP, MIP and DPOY; Sixth Man needs more bench games than starts) and writes `docs/awards.json`. An award added mid-season gets its own early lock file (`-early-2`), so earlier locks are never edited. It runs in the weekly update.
- `data/nba/award_odds.csv`: market odds for comparison only (manual; hidden after 35 days).
- `data/nba/award_shares_extra.csv`: award votes the data collection doesn't have yet (2025-26 ROY shares, MIP winner). Add each season's winners here if the collection lags, so the locked lists get graded.
- Locks: `docs/archive/nba-awards-<season>-early.json` (first run of the season) and `-final.json` (once teams reach 78 games). Never edited.
