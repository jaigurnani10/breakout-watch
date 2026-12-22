# Breakout Watch

Which NBA players will make their first All-Star or All-NBA team within four seasons? Breakout Watch scores every non-star from rookies through year 12, updates weekly, and keeps every version so its calls can be graded.

Built by Jai.

## How it's organized

| Folder | What's in it |
|---|---|
| `docs/` | The website. `index.html` is the page, `data.json` the current numbers, `archive/` every past version (never edited). |
| `pipeline/` | The model. `run.py` does a full update; `scrape.py` reads this season's stats from Basketball-Reference. |
| `pipeline/static/` | Inputs that don't change during a season (the 2026 draft class's college results). |
| `pipeline/college_model_reference/` | How the college comparison was built, for reference. |
| `.github/workflows/weekly.yml` | Runs the update every Monday and saves it. |

## Weekly update

GitHub runs `pipeline/run.py` every Monday morning. It:

1. downloads the base dataset (Basketball-Reference data via `sumitrodatta/bball-reference-datasets`) and combine measurements;
2. reads this season's stat pages from Basketball-Reference (three pages plus the award pages, several seconds apart);
3. reruns the model, rebuilds `docs/data.json`, and saves a dated copy in `docs/archive/`.

If the stats look incomplete or any step fails, nothing on the site changes and GitHub emails you that the run failed. You can start an update any time from **Actions > Weekly update > Run workflow**.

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
