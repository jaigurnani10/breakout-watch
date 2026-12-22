"""NBA award odds: Rookie of the Year and Most Improved Player.

How it works
- Learns how voters have actually picked winners, from every vote since 1985 (ROY) / 1986 (MIP), using
  Basketball-Reference season stats and award voting (the same public data collection as the main model).
- The model is a "conditional logit": within each season it compares the candidates against each other, so the
  win chances in a season always add up to 100%.
- Mid-season, the rest of the season is simulated: each player's numbers so far can drift (role changes, slumps,
  improvement) and he plays the remaining games at his current rate. Most Improved also needs 65 games
  (the rule since 2023-24), so a player who can't reach 65 has no chance, and one who might miss it is discounted.
- Backtest: every season from 2001 on is predicted by a model trained on all the other seasons (full-season
  stats), and compared with a simple rule (ROY: the top-scoring rookie; MIP: the biggest jump in points per game).

Usage:  python awards.py <Data dir> <out json> [<odds csv>]
"""
import json, os, sys, datetime as dt
import numpy as np, pandas as pd
from scipy.optimize import minimize

DATA = sys.argv[1] if len(sys.argv) > 1 else "Data_fresh"
OUT = sys.argv[2] if len(sys.argv) > 2 else "awards.json"
ODDS = sys.argv[3] if len(sys.argv) > 3 else None
SIMS = int(os.environ.get("AW_SIMS", "2000"))
# How much a player's per-game numbers can still change over the rest of the season (one standard deviation):
# about 30% x sqrt(share of the season left), so roughly ±26% after a quarter of the season and 0 at the end.
# This is an assumption (there is no free history of mid-season stats to fit it on); the page says so.
DRIFT = float(os.environ.get("AW_DRIFT", "0.30"))
rng = np.random.default_rng(7)

rd = lambda f: pd.read_csv(os.path.join(DATA, f + ".csv"))
pg, adv, info, draft, teams, aw, asg = (rd(f) for f in ["Player Per Game", "Advanced", "Player Season Info",
                                                        "Draft Pick History", "Team Summaries", "Player Award Shares", "All-Star Selections"])
pg, adv, info, teams = (x[x.lg == "NBA"] for x in (pg, adv, info, teams))
# this season's per-game numbers and team records from the weekly scrape (the base data collection lags weeks)
FRESH = os.path.join(os.path.dirname(os.path.abspath(DATA)), "fresh")
FRESH_NOTE = "base data"
_cur = int(pg.season.max())
if os.path.exists(os.path.join(FRESH, "per_game.csv")):
    fp = pd.read_csv(os.path.join(FRESH, "per_game.csv"))
    fp = fp[fp.player_id.notna()].copy(); fp["season"], fp["lg"] = _cur, "NBA"
    keep = pg[pg.season == _cur].drop_duplicates("player_id").set_index("player_id")
    fp["player"] = [keep.player.get(i, n) for i, n in zip(fp.player_id, fp.player)]
    pg = pd.concat([pg[pg.season != _cur], fp[[c for c in pg.columns if c in fp.columns]]], ignore_index=True)
    FRESH_NOTE = "weekly scrape"
if os.path.exists(os.path.join(FRESH, "teams.csv")):
    ft = pd.read_csv(os.path.join(FRESH, "teams.csv")); ft["season"], ft["lg"] = _cur, "NBA"
    teams = pd.concat([teams[teams.season != _cur], ft], ignore_index=True)
# award votes the data collection doesn't have yet (added by hand from Basketball-Reference / NBA.com)
EXTRA = os.environ.get("AW_EXTRA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "nba", "award_shares_extra.csv")
if os.path.exists(EXTRA):
    ex = pd.read_csv(EXTRA)
    ex = ex[~ex.set_index(["season", "award"]).index.isin(aw.set_index(["season", "award"]).index)]   # the collection wins once it has them
    aw = pd.concat([aw, ex[["season", "award", "player", "player_id", "share", "winner"]]], ignore_index=True)
CUR = int(pg.season.max())

# one row per player-season: the combined row for traded players ("2TM", "3TM", ... or the old "TOT")
def one(d):
    d = d.copy(); d["multi"] = d.team.astype(str).str.match(r"^(\dTM|TOT)$")
    d = d.sort_values(["season", "player_id", "multi"], ascending=[True, True, False])
    return d.drop_duplicates(["season", "player_id"])
pg, adv = one(pg), one(adv)
# a traded player's team for the record: the last team he played for
last_team = (rd("Player Per Game").query("lg=='NBA'").loc[lambda d: ~d.team.astype(str).str.match(r"^(\dTM|TOT)$")]
             .groupby(["season", "player_id"]).team.last())
df = pg.merge(adv[["season", "player_id", "mp", "per", "ts_percent", "usg_percent", "bpm", "vorp", "ws_48"]], on=["season", "player_id"], how="left")
df["tm"] = [last_team.get((s, p), t) for s, p, t in zip(df.season, df.player_id, df.team)]
df = df.merge(info.drop_duplicates(["season", "player_id"])[["season", "player_id", "experience"]], on=["season", "player_id"], how="left")
first_season = df.groupby("player_id").season.transform("min")
df["experience"] = df.experience.fillna((df.season == first_season).map({True: 1.0, False: np.nan}))
teams = teams.assign(gp=teams.w + teams.l, wpct=teams.w / (teams.w + teams.l))
df = df.merge(teams[["season", "abbreviation", "gp", "wpct"]].rename(columns={"abbreviation": "tm"}), on=["season", "tm"], how="left")
df["gp"] = df.gp.fillna(df.groupby("season").gp.transform("median")); df["wpct"] = df.wpct.fillna(0.5)
df["g_frac"] = (df.g / df.gp).clip(0, 1)
lg_ts = df[df.mp > 500].groupby("season").ts_percent.median()
df["ts_rel"] = df.ts_percent - df.season.map(lg_ts)
pick = draft.drop_duplicates("player_id").set_index("player_id").overall_pick
df["log_pick"] = np.log(df.player_id.map(pick).fillna(61).clip(1, 61))
# All-Star selections before this season
asg = asg[asg.lg == "NBA"] if "lg" in asg else asg
asgs = asg.groupby("player_id").season.apply(sorted)
df["prev_as"] = [sum(1 for s in asgs.get(p, []) if s < S) for p, S in zip(df.player_id, df.season)]
# the season a player is compared against for Most Improved: the latest of the last three with a real role
# (40+ games and 800+ minutes); if none, last season if he played 300+ minutes. Voters compare an injured
# player's year with his last full one (Ty Jerome in 2026-27 is judged against 2024-25, not his injured 2025-26).
PCOLS = ["pts_per_game", "mp_per_game", "ast_per_game", "trb_per_game", "usg_percent", "bpm", "ts_rel", "g", "mp"]
base = df[["season", "player_id"] + PCOLS]
full = base[(base.g >= 40) & (base.mp >= 800)]
picks = []
for lag in (1, 2, 3):
    x = full.copy(); x["season"] += lag; x["lag"] = lag; picks.append(x)
x = base[base.mp >= 300].copy(); x["season"] += 1; x["lag"] = 9; picks.append(x)      # fallback: last season, smaller role
prev = pd.concat(picks).sort_values("lag").drop_duplicates(["season", "player_id"])
prev = prev.rename(columns={c: c + "_prev" for c in PCOLS})
df = df.merge(prev, on=["season", "player_id"], how="left")
df["gap"] = (df.lag.isin([2, 3])).astype(float)
df["top5_young"] = ((df.log_pick <= np.log(5)) & (df.experience <= 3)).astype(float)

roy_sh = aw[aw.award == "nba roy"].groupby(["season", "player_id"]).share.max()
df["prev_roy_share"] = [float(roy_sh.get((S - 1, p), 0.0)) for S, p in zip(df.season, df.player_id)]   # last year's Rookie of the Year vote
aw = aw[aw.award.isin(["nba roy", "nba mip"])]
winners = {a: dict(zip(t.season, t.player_id)) for a, t in aw[aw.winner == True].groupby("award")}
shares = {a: {(s, p): sh for s, p, sh in zip(t.season, t.player_id, t.share)} for a, t in aw.groupby("award")}

def rank_desc(x, grp):
    return x.groupby(grp).rank(ascending=False, method="min")

# ---------------- candidates and features ----------------
def roy_frame(d):
    c = d[(d.experience == 1)].copy()
    c = c[(c.g >= 5) | (c.season == CUR)]
    c["pts"], c["reb"], c["ast"] = c.pts_per_game, c.trb_per_game, c.ast_per_game
    c["stk"] = c.stl_per_game + c.blk_per_game
    c["mpg"] = c.mp_per_game
    c["pts_rank"] = np.log(rank_desc(c.pts, c.season))
    c["bpm_rank"] = np.log(rank_desc(c.bpm.fillna(-10) * np.minimum(c.mp, 2000) / 2000, c.season))
    c["bpm_c"] = c.bpm.clip(-10, 12).fillna(-10)
    c["ts_c"] = c.ts_rel.clip(-0.15, 0.15).fillna(-0.1)
    return c
ROY_F = ["pts", "reb", "ast", "stk", "mpg", "g_frac", "bpm_c", "ts_c", "usg_percent", "log_pick", "wpct", "pts_rank", "bpm_rank"]

def mip_frame(d):
    c = d[(d.experience >= 2) & d.pts_per_game_prev.notna() & (d.prev_as == 0)].copy()   # no MIP winner had ever been an All-Star
    c = c[(c.g >= 20) | (c.season == CUR)]
    c["pts"], c["d_pts"] = c.pts_per_game, c.pts_per_game - c.pts_per_game_prev
    c["d_mpg"] = c.mp_per_game - c.mp_per_game_prev
    c["d_ast"] = c.ast_per_game - c.ast_per_game_prev
    c["d_reb"] = c.trb_per_game - c.trb_per_game_prev
    c["d_usg"] = (c.usg_percent - c.usg_percent_prev).clip(-15, 15)
    c["d_bpm"] = (c.bpm - c.bpm_prev).clip(-10, 10)
    c["d_ts"] = (c.ts_rel - c.ts_rel_prev).clip(-0.15, 0.15)
    c["d_pts_rank"] = np.log(rank_desc(c.d_pts, c.season))
    c["pts_rank"] = np.log(rank_desc(c.pts, c.season))
    c["as_before"] = (c.prev_as > 0).astype(float)
    c["exp_c"] = c.experience.clip(2, 10)
    return c
MIP_F = ["pts", "d_pts", "d_mpg", "d_ast", "d_reb", "d_usg", "d_bpm", "d_ts", "d_pts_rank", "pts_rank", "exp_c", "age", "g_frac", "wpct", "gap"] + (["top5_young"] if os.environ.get("AW_TOP5", "1") == "1" else []) + (["prev_roy_share"] if os.environ.get("AW_ROYS", "1") == "1" else [])

# ---------------- conditional logit ----------------
class CLogit:
    def __init__(self, feats, lam=1.0): self.f, self.lam = feats, lam
    def fit(self, c, win):
        X = c[self.f].astype(float).fillna(0).values
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        X = (X - self.mu) / self.sd
        groups = [np.where(c.season.values == s)[0] for s in sorted(set(c.season))]
        ys = [np.where(c.player_id.values[g] == win.get(s))[0] for s, g in zip(sorted(set(c.season)), groups)]
        keep = [(g, y[0]) for g, y in zip(groups, ys) if len(y)]
        def nll(b):
            v, grad = self.lam * b @ b, 2 * self.lam * b
            for g, y in keep:
                s = X[g] @ b; m = s.max(); e = np.exp(s - m); p = e / e.sum()
                v -= s[y] - m - np.log(e.sum()); grad -= X[g][y] - p @ X[g]
            return v, grad
        self.b = minimize(nll, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
        return self
    def score(self, c):
        X = (c[self.f].astype(float).fillna(0).values - self.mu) / self.sd
        return X @ self.b
def softmax_by(s, seasons):
    out = np.zeros_like(s)
    for v in set(seasons):
        m = seasons == v; e = np.exp(s[m] - s[m].max()); out[m] = e / e.sum()
    return out

# ---------------- backtest (leave one season out, full seasons) ----------------
def backtest(c, feats, win, base_col, first, lam):
    rows = []
    for S in range(first, CUR):
        if S not in win: continue
        tr, te = c[(c.season != S) & (c.season < CUR) & (c.season >= 1985)], c[c.season == S]
        if not (te.player_id == win[S]).any(): continue
        p = softmax_by(CLogit(feats, lam).fit(tr, win).score(te), te.season.values)
        w = (te.player_id == win[S]).values
        order = np.argsort(-p)
        rows.append(dict(season=S, winner=te.player.values[w][0], p_win=float(p[w][0]), rank=int(np.where(order == np.where(w)[0][0])[0][0]) + 1,
                         pick=te.player.values[order[0]], pick_p=float(p[order[0]]),
                         base_hit=bool(te[base_col].values.argmax() == np.where(w)[0][0])))
    b = pd.DataFrame(rows)
    return b, dict(seasons=len(b), top1=int((b["rank"] == 1).sum()), top3=int((b["rank"] <= 3).sum()),
                   base_top1=int(b.base_hit.sum()), avg_p_winner=float(b.p_win.mean()),
                   logloss=float(-np.log(b.p_win.clip(1e-4)).mean()),
                   fav_calib=dict(n=int(len(b)), fav_p=float(b.pick_p.mean()), fav_won=float((b["rank"] == 1).mean())))

# ---------------- mid-season simulation ----------------
RAW = ["pts_per_game", "trb_per_game", "ast_per_game", "stl_per_game", "blk_per_game", "mp_per_game", "usg_percent", "bpm", "ts_rel"]
def simulate(cur, frame_fn, model, needs65):
    """cur: this season's rows (all players, so ranks can be recomputed). Returns win chances and the chance of 65 games."""
    played = cur.gp.values
    rem = np.maximum(82 - played, 0)
    # rest-of-season availability: half his rate so far, half a typical 85% (most absences are one-off injuries)
    p_play = np.where(played > 0, 0.5 * (cur.g.values / np.maximum(played, 1)).clip(0, 1) + 0.5 * 0.85, 0.85)
    wins = np.zeros(len(cur)); elig = np.zeros(len(cur))
    base = cur.copy()
    for _ in range(SIMS):
        sim = base.copy()
        fut_g = rng.binomial(rem.astype(int), p_play)
        G = cur.g.values + fut_g
        drift = rng.normal(0, DRIFT * np.sqrt(rem / 82), len(cur))  # role / form change for the rest of the season
        w_old = cur.g.values / np.maximum(G, 1)
        for col in RAW:
            x = cur[col].values.astype(float)
            fut = x * (1 + drift) if col not in ("bpm", "ts_rel") else x + drift * (8 if col == "bpm" else 0.08)
            sim[col] = np.where(G > 0, w_old * x + (1 - w_old) * fut, x)
        sim["g"] = G; sim["g_frac"] = (G / 82).clip(0, 1)
        sim["mp"] = sim.mp_per_game * G
        team_w = cur.wpct.values + rng.normal(0, 0.08, len(cur)) * np.sqrt(rem / 82)
        sim["wpct"] = team_w.clip(0, 1)
        f = frame_fn(sim)
        s = model.score(f)
        ok = (f.g.values >= 65) if needs65 else np.ones(len(f), bool)
        s = np.where(ok, s, -np.inf)
        if np.isfinite(s).any():
            i = np.argmax(s + rng.gumbel(size=len(s)))                 # voters' own noise, as in the fitted model
            wins[base.index.get_loc(f.index.values[i])] += 1
        elig[[base.index.get_loc(i) for i in f.index.values[f.g.values >= 65]]] += 1
    return wins / SIMS, elig / SIMS

# ---------------- run ----------------
out = dict(season=CUR, generated=str(dt.date.today()), sims=SIMS, drift=DRIFT, stats_from=FRESH_NOTE, awards={})
cfg = {"roy": ("nba roy", roy_frame, ROY_F, "pts", 2001, False, "Rookie of the Year"),
       "mip": ("nba mip", mip_frame, MIP_F, "d_pts", 2001, True, "Most Improved Player")}
odds = pd.read_csv(ODDS) if ODDS and os.path.exists(ODDS) else None
for key, (aname, fn, feats, basecol, first, needs65, title) in cfg.items():
    win = winners[aname]
    c = fn(df)
    best = None
    for lam in (0.3, 1.0, 3.0):                                       # pick the penalty on the backtest
        bt, m = backtest(c, feats, win, basecol, first, lam)
        if best is None or m["logloss"] < best[1]["logloss"]: best = (bt, m, lam)
    bt, m, lam = best
    model = CLogit(feats, lam).fit(c[(c.season < CUR) & (c.season >= 1985)], win)
    cur_all = df[df.season == CUR].copy()
    cand_now = fn(cur_all)
    p_now = softmax_by(model.score(cand_now), cand_now.season.values)       # "if the season ended today"
    sims_p, elig = simulate(cur_all, fn, model, needs65)
    cur_all["p_sim"], cur_all["p65"] = sims_p, elig
    cand_now = cand_now.assign(p_today=p_now).merge(cur_all[["player_id", "p_sim", "p65"]], on="player_id", how="left")
    cand_now = cand_now.sort_values("p_sim", ascending=False)
    ob = {}
    if odds is not None:
        o = odds[(odds.season == CUR) & (odds.award == key.upper())].copy()
        if len(o) and (pd.Timestamp(dt.date.today()) - pd.to_datetime(o.as_of).max()).days <= 35:   # shown for comparison only
            o["imp"] = np.where(o.odds < 0, -o.odds / (-o.odds + 100), 100 / (o.odds + 100))
            o["q"] = o.imp / max(o.imp.sum(), 1.0)
            ob = {r.player: dict(market=round(float(r.q), 3), odds=int(r.odds)) for r in o.itertuples()}
            out.setdefault("odds_source", {})[key] = sorted(set(o.source.str.replace(r" \(.*\)$", "", regex=True)))
            out.setdefault("odds_as_of", {})[key] = str(pd.to_datetime(o.as_of).max().date())
    coef = sorted(zip(feats, model.b), key=lambda t: -abs(t[1]))
    top = pd.concat([cand_now.head(15), cand_now[cand_now.player.isin(ob) & ~cand_now.player.isin(cand_now.head(15).player)]])
    # players the market lists that the model doesn't consider, and why
    not_in = []
    for nm in ob:
        if nm in set(cand_now.player): continue
        r = df[(df.season == CUR) & (df.player == nm)]
        why = "not in this season's data yet"
        if len(r):
            r = r.iloc[0]
            if key == "mip" and r.prev_as > 0: why = "a past All-Star: no past All-Star has ever won Most Improved"
            elif key == "mip" and pd.isna(r.pts_per_game_prev): why = "no earlier season to compare with"
            elif key == "roy" and r.experience != 1: why = "not a rookie"
        not_in.append(dict(player=nm, why=why, **ob[nm]))
    out["awards"][key] = dict(
        title=title, needs65=needs65, lam=lam, metrics=m, not_in=not_in, coef=[[f, round(float(b), 3)] for f, b in coef],
        backtest=[dict(season=int(r.season), winner=r.winner, p=round(r.p_win, 3), rank=int(r["rank"]), pick=r.pick) for _, r in bt.iterrows()],
        players=[dict(id=r.player_id, player=r.player, team=r.tm, age=None if pd.isna(r.age) else int(r.age), g=int(r.g), team_g=int(r.gp),
                      pts=round(float(r.pts_per_game), 1), reb=round(float(r.trb_per_game), 1), ast=round(float(r.ast_per_game), 1),
                      d_pts=None if key == "roy" else round(float(r.pts_per_game - r.pts_per_game_prev), 1),
                      prev_pts=None if key == "roy" else round(float(r.pts_per_game_prev), 1),
                      pick=None if key != "roy" or r.log_pick >= np.log(61) - 1e-9 else int(round(np.exp(r.log_pick))),
                      p=round(float(r.p_sim), 3), p_today=round(float(r.p_today), 3),
                      p65=None if not needs65 else round(float(r.p65), 3), **ob.get(r.player, {}))
                 for _, r in top.iterrows()])
    print(title, "lam", lam, json.dumps(m))
    print("  now:", [(p["player"], p["p"], p.get("p65")) for p in out["awards"][key]["players"][:6]])
# ---------------- locks and grading ----------------
# Two lists are archived each season and never edited: an early read (first run of the season) and a final one
# once teams have played 78 games (before the votes). When the winners are in, both are graded.
ARCH = os.path.join(os.path.dirname(os.path.abspath(OUT)), "archive")
os.makedirs(ARCH, exist_ok=True)
team_g = int(teams[teams.season == CUR].gp.median()) if (teams.season == CUR).any() else 0
out["team_games"] = team_g
def snapshot():
    return dict(season=CUR, locked=str(dt.date.today()), team_games=team_g,
                awards={k: [dict(id=p["id"], player=p["player"], p=p["p"]) for p in a["players"]] for k, a in out["awards"].items()})
locks = []
for tag, due in (("early", True), ("final", team_g >= 78)):
    f = os.path.join(ARCH, f"nba-awards-{CUR}-{tag}.json")
    if not os.path.exists(f) and due:
        json.dump(snapshot(), open(f, "w"), separators=(",", ":"))
    if os.path.exists(f):
        L = json.load(open(f)); L["file"] = os.path.basename(f)[:-5]; L["tag"] = tag; locks.append(L)
graded = {}
for key, (aname, *_r) in cfg.items():
    w = winners.get(aname, {}).get(CUR)
    if not w: continue
    wn = df[(df.season == CUR) & (df.player_id == w)].player
    graded[key] = dict(winner=wn.iloc[0] if len(wn) else w, locks=[])
    for L in locks:
        lst = L["awards"].get(key, [])
        hit = next((i for i, x in enumerate(lst) if x["id"] == w), None)
        graded[key]["locks"].append(dict(tag=L["tag"], locked=L["locked"], rank=None if hit is None else hit + 1,
                                         p=None if hit is None else lst[hit]["p"], favorite=lst[0]["player"] if lst else None))
out["locks"] = [dict(file=L["file"], tag=L["tag"], locked=L["locked"], team_games=L.get("team_games")) for L in locks]
out["graded"] = graded
json.dump(out, open(OUT, "w"), separators=(",", ":"))
print("wrote", OUT)
