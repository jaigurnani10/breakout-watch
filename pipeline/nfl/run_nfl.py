"""Weekly NFL update: download nflverse data, rerun the NFL model, rebuild docs/nfl.json.

All-Pro history (data/nfl/allpro.csv) is added by hand once a year, in January, because
Pro-Football-Reference doesn't answer automated requests from GitHub's servers.
Nothing in docs/ changes unless every step succeeds and the output passes its checks.
"""
import datetime as dt, json, os, shutil, subprocess, sys, urllib.request
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DOCS = os.path.join(ROOT, "docs")
WORK = os.path.join(ROOT, ".work")
CUR = int(os.environ["NFL_SEASON"]) if os.environ.get("NFL_SEASON") else None   # default: latest season with games played
RAW = os.environ.get("NFL_RAW") or os.path.join(WORK, "nfl_raw")
URL = "https://github.com/nflverse/nflverse-data/releases/download/"


def fetch(rel, name):
    path = os.path.join(RAW, name)
    if os.path.exists(path) and os.environ.get("NFL_KEEP") == "1":
        return
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(URL + rel, path)
            return
        except Exception as e:
            err = e
    raise SystemExit(f"could not download {rel}: {err}")


def run(script, *args):
    print(f"== {script}", flush=True)
    env = dict(os.environ, NFL_RAW=RAW, NFL_ALLPRO=os.path.join(ROOT, "data", "nfl", "allpro.csv"), NFL_SEASON=str(CUR))
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, script), *args], cwd=WORK, env=env)
    if r.returncode:
        raise SystemExit(f"{script} failed; docs/ left unchanged")


def main():
    global CUR
    os.makedirs(RAW, exist_ok=True)
    fetch("players/players.csv", "players.csv")
    fetch("combine/combine.csv", "combine.csv")
    try:                                    # team records (win %, point margin); keep the last copy if the download fails
        urllib.request.urlretrieve("https://github.com/nflverse/nfldata/raw/master/data/games.csv", os.path.join(RAW, "games.csv"))
    except Exception as e:
        print("games.csv download failed, using cached copy:", e)
    if CUR is None:
        import pandas as pd
        g = pd.read_csv(os.path.join(RAW, "games.csv"), usecols=["season", "game_type", "result"])
        CUR = int(g[(g.game_type == "REG") & g.result.notna()].season.max())
        print("season detected from game results:", CUR, flush=True)
    for y in range(2001, CUR + 1):
        if y >= 2002 and (not os.path.exists(os.path.join(RAW, f"roster_weekly_{y}.csv")) or y >= CUR - 1):   # injured reserve status (2002+)
            try: fetch(f"weekly_rosters/roster_weekly_{y}.csv", f"roster_weekly_{y}.csv")
            except Exception as e: print("no weekly roster for", y, e)           # depth charts (and so start counts) begin in 2001
        fetch(f"stats_player/stats_player_reg_{y}.csv", f"stats_player_reg_{y}.csv")
        if y >= 2013:
            fetch(f"snap_counts/snap_counts_{y}.csv", f"snap_counts_{y}.csv")
        else:   # no snap counts before 2013: starts come from weekly depth charts (they don't change, so keep them)
            if not os.path.exists(os.path.join(RAW, f"depth_charts_{y}.csv")):
                fetch(f"depth_charts/depth_charts_{y}.csv", f"depth_charts_{y}.csv")
    stage = os.path.join(WORK, "site")
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(DOCS, stage)
    os.makedirs(os.path.join(WORK, "fresh"), exist_ok=True)
    now = dt.datetime.now(ZoneInfo("America/New_York")).date()
    json.dump(dict(version_label=now.strftime("%B %-d, %Y")), open(os.path.join(WORK, "fresh", "nfl_meta.json"), "w"))
    run("build_nfl.py", "nfl_out")
    run("past_nfl.py", "nfl_out")
    run("make_nfl_data.py")
    d = json.load(open(os.path.join(stage, "nfl.json")))
    if len(d["players"]) < 700 or not d.get("calib"):
        raise SystemExit("NFL data failed its checks; docs/ left unchanged")
    shutil.copy(os.path.join(stage, "nfl.json"), os.path.join(DOCS, "nfl.json"))
    for f in os.listdir(os.path.join(stage, "archive")):          # a newly created lock file, never an overwrite
        if f.startswith("nfl-") and f.endswith(".json") and not os.path.exists(os.path.join(DOCS, "archive", f)):
            shutil.copy(os.path.join(stage, "archive", f), os.path.join(DOCS, "archive", f))
    wk = os.path.join(stage, "archive", "nfl-weekly")                 # weekly score snapshots (for risers and fallers)
    if os.path.isdir(wk):
        os.makedirs(os.path.join(DOCS, "archive", "nfl-weekly"), exist_ok=True)
        for f in os.listdir(wk):
            shutil.copy(os.path.join(wk, f), os.path.join(DOCS, "archive", "nfl-weekly", f))
    print(f"updated docs/nfl.json: {len(d['players'])} players, data through week {d.get('weeks')}")


if __name__ == "__main__":
    main()
