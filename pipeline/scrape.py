"""Pull this season's player stats (and recent award teams) from Basketball-Reference.

Writes:
  fresh/fresh.pkl   one row per player (season total row for traded players), same columns the patch step expects
  fresh/awards.csv  All-NBA teams for last season and, once announced, this season's All-Star rosters

Polite by design: a handful of pages per run, several seconds apart.
"""
import os, re, sys, time, json
import pandas as pd
import requests

SEASON = int(os.environ.get("BW_SEASON", "2027"))
BASE = "https://www.basketball-reference.com"
HEAD = {"User-Agent": "BreakoutWatch/1.0 (weekly student project; one visit per page per week)"}
DELAY = 6

ADV = "age team_name_abbr pos games games_started mp per ts_pct fg3a_per_fga_pct fta_per_fga_pct orb_pct drb_pct trb_pct ast_pct stl_pct blk_pct tov_pct usg_pct ws_per_48 obpm dbpm bpm".split()
P100 = "fg2_per_poss fg3_per_poss fg3a_per_poss fg3_pct fta_per_poss ft_pct trb_per_poss ast_per_poss stl_per_poss blk_per_poss pts_per_poss off_rtg def_rtg".split()
SHOT = "avg_dist pct_fga_00_03 pct_fga_03_10 pct_fga_10_16 pct_fga_16_xx pct_fga_fg3a fg_pct_00_03 fg_pct_10_16 fg_pct_16_xx pct_ast_fg2 pct_ast_fg3 pct_fga_dunk pct_fg3a_corner3 fg_pct_03_10".split()
COLS = ("id age team pos g gs mp per ts x3par ftr orb drb trb ast stl blk tov usg ws48 obpm dbpm bpm "
        "fg2 fg3 fg3a fg3p fta ftp trb100 ast100 stl100 blk100 pts100 ortg drtg "
        "dist f0 f3 f10 f16 f3a fg0 fg10 fg16 ast2 ast3 dunk c3 fg3_10").split()


def get(path, ok404=False):
    for attempt in range(3):
        r = requests.get(BASE + path, headers=HEAD, timeout=60)
        if r.status_code == 200:
            time.sleep(DELAY)
            return re.sub(r"<!--|-->", "", r.text)
        if r.status_code == 404 and ok404:
            time.sleep(DELAY)
            return None
        time.sleep(DELAY * (attempt + 2) * 5 if r.status_code == 429 else DELAY * (attempt + 2))
    raise SystemExit(f"could not load {path}: HTTP {r.status_code}")


ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
CELL = re.compile(r'<t[hd][^>]*data-stat="([^"]+)"[^>]*>(.*?)</t[hd]>', re.S)
PID = re.compile(r'data-append-csv="([^"]+)"')
TAG = re.compile(r"<[^>]+>")


def table(html):
    out = {}
    for row in ROW.findall(html):
        m = PID.search(row)
        if not m:
            continue
        cells = {k: TAG.sub("", v).strip() for k, v in CELL.findall(row)}
        pid = m.group(1)
        mp = float(cells.get("mp") or 0)
        if pid not in out or mp > float(out[pid].get("mp") or 0):
            out[pid] = cells
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stats():
    a = table(get(f"/leagues/NBA_{SEASON}_advanced.html"))
    p = table(get(f"/leagues/NBA_{SEASON}_per_poss.html"))
    s = table(get(f"/leagues/NBA_{SEASON}_shooting.html"))
    rows = []
    for pid, r in a.items():
        pr, sr = p.get(pid, {}), s.get(pid, {})
        vals = [r.get(k) for k in ADV] + [pr.get(k) for k in P100] + [sr.get(k) for k in SHOT]
        rows.append([pid] + vals)
    f = pd.DataFrame(rows, columns=COLS)
    for c in COLS:
        if c not in ("id", "team", "pos"):
            f[c] = f[c].map(num)
    f["age"] = f.age.fillna(0).astype(int)
    for c in ("g", "gs"):
        f[c] = f[c].fillna(0).astype(int)
    return f[f.mp >= 1].reset_index(drop=True)


def awards():
    rows = []
    html = get("/awards/all_league.html")
    for row in re.split(r"<tr[\s>]", html):
        m = re.search(r"NBA_(\d{4})\.html", row)
        if not m or int(m.group(1)) < SEASON - 1 or "/players/" not in row:
            continue
        team = re.search(r">\s*(1st|2nd|3rd)\s*<", row)
        for pid, name in re.findall(r'href="/players/[a-z]/([a-z0-9]+)\.html"[^>]*>([^<]+)</a>', row):
            rows.append(dict(season=int(m.group(1)), type="All-NBA", number_tm=team.group(1) if team else None, player=name, player_id=pid))
    if not rows:
        print("warning: no All-NBA rows found on the awards page")
    seen = set()
    rows = [r for r in rows if (r["season"], r["player_id"]) not in seen and not seen.add((r["season"], r["player_id"]))]
    for y in {r["season"] for r in rows}:
        n = sum(r["season"] == y for r in rows)
        if n != 15:
            print(f"warning: {n} All-NBA players found for {y} (expected 15)")
    html = get(f"/allstar/NBA_{SEASON}.html", ok404=True)
    if html:
        seen, star = set(), []
        for pid, name in re.findall(r'data-append-csv="([a-z0-9]+)"[^>]*>(?:<a[^>]*>)?([^<]+)', html):
            if pid not in seen:
                seen.add(pid)
                star.append(dict(season=SEASON, type="All-Star", number_tm=None, player=name, player_id=pid))
        if 20 <= len(star) <= 40:   # only a real roster page, not a placeholder
            rows += star
    return pd.DataFrame(rows, columns=["season", "type", "number_tm", "player", "player_id"])


def per_game_and_teams():
    """For the awards race: this season's per-game numbers and team records (the base data collection lags weeks)."""
    pg = table(get(f"/leagues/NBA_{SEASON}_per_game.html"))
    keys = dict(team="team_name_abbr", pos="pos", age="age", g="games", gs="games_started", mp_per_game="mp_per_g",
                pts_per_game="pts_per_g", trb_per_game="trb_per_g", ast_per_game="ast_per_g", stl_per_game="stl_per_g",
                blk_per_game="blk_per_g", player="name_display")
    rows = [dict(player_id=pid, **{k: r.get(v) for k, v in keys.items()}) for pid, r in pg.items()]
    pgdf = pd.DataFrame(rows)
    html = get(f"/leagues/NBA_{SEASON}_ratings.html")
    teams = []
    for row in ROW.findall(html):
        m = re.search(r'href="/teams/([A-Z]{3})/\d{4}\.html"', row)
        cells = {k: TAG.sub("", v).strip() for k, v in CELL.findall(row)}
        if m and cells.get("wins") not in (None, ""):
            teams.append(dict(abbreviation=m.group(1), w=num(cells.get("wins")), l=num(cells.get("losses"))))
    return pgdf, pd.DataFrame(teams)


if __name__ == "__main__":
    os.makedirs("fresh", exist_ok=True)
    f = stats()
    n100 = int((f.mp >= 100).sum())
    print(f"players: {len(f)}, with 100+ minutes: {n100}, most games: {int(f.g.max())}")
    # sanity checks: a broken page or a block should stop the run, not publish bad numbers
    if len(f) < 300 or n100 < 200 or f.bpm.notna().mean() < 0.9 or f.ast2.notna().mean() < 0.6:
        raise SystemExit("scrape looks incomplete; keeping last week's site")
    f.to_pickle("fresh/fresh.pkl")
    try:                                   # the awards race uses these; never let them stop the main update
        pgdf, tdf = per_game_and_teams()
        if len(pgdf) >= 300 and pgdf.pts_per_game.notna().mean() > 0.9:
            pgdf.to_csv("fresh/per_game.csv", index=False)
        else:
            print("per-game page looks incomplete; awards race will use the base data")
        if len(tdf) == 30:
            tdf.to_csv("fresh/teams.csv", index=False)
        else:
            print(f"team records: found {len(tdf)} teams, expected 30; awards race will use the base data")
    except Exception as e:
        print("per-game/teams scrape failed:", e)
    aw = awards()
    aw.to_csv("fresh/awards.csv", index=False)
    print("award rows:", aw.groupby(["season", "type"]).size().to_dict() if len(aw) else {})
