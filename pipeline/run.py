"""Weekly update: pull stats, rerun the model, rebuild docs/data.json and archive this week's version.

Environment:
  BW_RAW       folder with the bball-reference-datasets CSVs (cloned by the workflow)
  BW_COMBINE   path to anthro_data.csv from nba-draft-combine-anthro
  BW_SEASON    season being played, by the year it ends (2027 for 2026-27)
  BW_SKIP_SCRAPE=1 to reuse fresh/fresh.pkl already in the work folder

Nothing in docs/ changes unless every step succeeds and the output passes its checks.
"""
import datetime as dt, json, os, shutil, subprocess, sys
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")
WORK = os.path.join(ROOT, ".work")

STEPS = ["patch_fresh.py", "build.py", "explain.py", "refresh.py", "rookies.py", "college_only.py",
         "comps.py", "drivers.py", "make_site_data.py"]


def run(script, *args):
    print(f"== {script}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=WORK)
    if r.returncode:
        raise SystemExit(f"{script} failed; docs/ left unchanged")


def main():
    for k in ("BW_RAW", "BW_COMBINE"):
        if not os.environ.get(k):
            raise SystemExit(f"set {k}")
    os.makedirs(os.path.join(WORK, "out3"), exist_ok=True)
    os.makedirs(os.path.join(WORK, "fresh"), exist_ok=True)
    shutil.rmtree(os.path.join(WORK, "Data_fresh"), ignore_errors=True)
    shutil.copy(os.path.join(HERE, "static", "college_scores_2026.pkl"), os.path.join(WORK, "out3"))
    # the pipeline writes site/data.json and reads site/archive: build into a staging copy of docs
    stage = os.path.join(WORK, "site")
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(DOCS, stage)

    if os.environ.get("BW_SKIP_SCRAPE") != "1":
        run("scrape.py")

    import pandas as pd
    f = pd.read_pickle(os.path.join(WORK, "fresh", "fresh.pkl"))
    now = dt.datetime.now(ZoneInfo("America/New_York"))
    through = now.date() - dt.timedelta(days=1)
    lab = lambda d: d.strftime("%B %-d, %Y")
    ver = now.date().isoformat()
    meta = dict(version=ver, version_label=lab(now.date()), data_through=through.isoformat(),
                data_through_label=lab(through), games_max=int(f.g.max()))
    json.dump(meta, open(os.path.join(WORK, "fresh", "meta.json"), "w"))

    # list this week's archive before the site data is built, so the page links to it
    idx_path = os.path.join(stage, "archive", "index.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else []
    # archives are never overwritten: a second run on the same day gets its own file
    name, k = f"{ver}.json", 2
    while os.path.exists(os.path.join(DOCS, "archive", name)) or any(a["file"] == name for a in idx):
        name, k = f"{ver}-{k}.json", k + 1
    label = lab(now.date()) + (f" (update {k - 1})" if k > 2 else "")
    idx = idx + [dict(file=name, label=label, note=f"weekly update, stats through {lab(through)}")]
    json.dump(idx, open(idx_path, "w"), indent=1, ensure_ascii=False)

    for s in STEPS:
        run(s, "Data_fresh", "out3") if s == "build.py" else run(s)

    d = json.load(open(os.path.join(stage, "data.json")))
    if len(d.get("players", [])) < 300 or not d.get("calib") or not d.get("rookies"):
        raise SystemExit("site data failed its checks; docs/ left unchanged")
    shutil.copy(os.path.join(stage, "data.json"), os.path.join(stage, "archive", name))
    # publish: data, archive and manifest only (index.html is edited by hand)
    shutil.copy(os.path.join(stage, "data.json"), os.path.join(DOCS, "data.json"))
    if os.path.exists(os.path.join(DOCS, "archive", name)):
        raise SystemExit("refusing to overwrite an archive")
    shutil.copy(os.path.join(stage, "archive", name), os.path.join(DOCS, "archive", name))
    shutil.copy(idx_path, os.path.join(DOCS, "archive", "index.json"))
    print(f"updated docs/ with version {ver}: {len(d['players'])} players, {len(d['rookies'])} rookies")


if __name__ == "__main__":
    main()
