"""Build docs/nfl.json from the NFL model outputs (run from the work folder)."""
import json, os, pickle
import numpy as np, pandas as pd

O = "nfl_out"
SITE = "site"
CUR = int(os.environ.get("NFL_SEASON", "2026"))
LOCK = os.environ.get("NFL_LOCK") or ("nfl-2026-12-22" if CUR == 2026 else f"nfl-{CUR}-lock")   # archived list graded at the All-Pro reveal
m = json.load(open(f"{O}/metrics.json"))
M = pickle.load(open(f"{O}/model.pkl", "rb"))
df = pd.read_pickle(f"{O}/all.pkl")
cur = pd.read_pickle(f"{O}/current.pkl")
hist = pd.read_pickle(f"{O}/history.pkl")
bt = pd.read_pickle(f"{O}/backtest.pkl")
ap = pd.read_csv(os.environ.get("NFL_ALLPRO", "../data/nfl/allpro.csv"))
FEATS, PROD = M["feats"], M["prod"]
OFF = int(CUR in set(ap.season))      # 1 once this season's All-Pro teams are out: the window rolls to the next three votes

POS = {"QB": "Quarterback", "RB": "Running back", "WR": "Wide receiver", "TE": "Tight end", "OL": "Offensive line",
       "DL": "Defensive line", "LB": "Linebacker / edge", "DB": "Defensive back"}
# readable reason groups
R = {"age": "age and career stage", "exp": "age and career stage", "log_pick": "draft position", "undrafted": "draft position", "log_pick_fade": "draft position", "undrafted_fade": "draft position", "win_pct": "team success", "pdiff_pg": "team success", "qb_win": "team success", "qb_pdiff": "team success",
     "share": "role and snap share", "snaps_pg": "role and snap share", "games_frac": "availability (games played)",
     "start_frac": "role and snap share", "prev_share": "role and snap share", "d_share": "growth in role from last season",
     "cum_seasons_start": "years as a starter", "pos_top1": "where he ranks at his position", "pos_top3": "where he ranks at his position", "pos_top10": "where he ranks at his position", "pos_rank_log": "where he ranks at his position", "pb_prior": "Pro Bowl history", "pb_this": "Pro Bowl this season"}
for c in ["forty", "vertical", "broad_jump", "cone", "shuttle", "bench"]: R[f"z_{c}"] = "athletic testing"
R["z_ht_in"] = R["z_wt"] = "size for his position"
PR = {"qb_epa_db": "passing efficiency", "qb_cpoe": "accuracy", "qb_ypa": "passing efficiency", "qb_td_rate": "touchdown passes",
      "qb_int_rate": "interceptions", "qb_sack_rate": "sacks taken", "db_pg": "passing volume", "rush_ypg": "rushing",
      "scrim_ypg": "workload and yards", "carries_pg": "workload and yards", "rush_epa_c": "rushing efficiency", "ypc": "rushing efficiency",
      "tgt_pg": "targets and receiving role", "td_pg": "touchdowns", "rec_ypg": "receiving yards", "yds_tgt": "efficiency per target",
      "rec_epa_t": "efficiency per target", "target_share": "targets and receiving role", "air_yards_share": "targets and receiving role",
      "wopr": "targets and receiving role", "pen_pg": "penalties", "pass_rush": "pass rush (sacks and QB hits)",
      "sacks_pg": "pass rush (sacks and QB hits)", "qbh_pg": "pass rush (sacks and QB hits)", "tfl_pg": "tackles for loss",
      "tkl_pg": "tackles", "ff_pg": "forced fumbles", "pd_pg": "ball production (INTs, passes defended)",
      "int_pg": "ball production (INTs, passes defended)", "prss_pg": "pressures", "cov_rat_neg": "coverage (passer rating allowed)", "cov_ydt_neg": "coverage (yards per target allowed)", "mtkl_neg": "missed tackles", "yac_r": "yards after catch", "brk_rec_pg": "broken tackles", "drop_neg": "drops", "yaco_att": "yards after contact", "brk_att": "broken tackles", "on_tgt": "accuracy", "bad_neg": "accuracy"}
for g, cs in PROD.items():
    for c in cs: R[f"{g}_{c}"] = PR[c]

lr = M["models"]["logistic"]
imp, sc, clf = lr.steps[0][1], lr.steps[1][1], lr.steps[2][1]
def contrib(frame):
    Z = sc.transform(imp.transform(frame[FEATS]))
    return pd.DataFrame(Z * clf.coef_[0], columns=FEATS, index=frame.index)

now = cur[cur.season == CUR].copy()
C = contrib(now)
gm = C.groupby(now.grp).transform("mean")       # relative to others at his position this season
rel = (C - gm)
def reasons(i):
    s = rel.loc[i].groupby(pd.Series(R)).sum()
    s = s.drop([k for k in s.index if k not in set(R.values())], errors="ignore")
    up = [[k, round(float(v), 2)] for k, v in s.sort_values(ascending=False).items() if v > 0.12][:3]
    dn = [[k, round(float(v), 2)] for k, v in s.sort_values().items() if v < -0.12][:2]
    return dict(up=up, down=dn)

# historical base rate by position, career stage and draft range (test seasons 2013 onward, labeled rows)
lab = df[(df.season >= 2001) & (df.season <= CUR - 3 - OFF) & df.not_yet & df.exp.between(1, 11) & (df.snaps >= 150) & df.ap_known].copy()
tier = lambda p: np.select([p <= 10, p <= 32, p <= 100, p < 300], ["top-10 picks", "other first-rounders", "rounds 2–3", "later picks"], "undrafted players")
lab["dt"] = tier(lab.pick); lab["st"] = lab.exp.clip(upper=5)
BR = lab.groupby(["grp", "st", "dt"]).y.agg(["mean", "size"])
BRg = lab.groupby(["grp", "st"]).y.mean()

H = {k: [[int(s), round(float(p), 3)] for s, p in zip(g.season, g.p)] for k, g in hist.sort_values("season").groupby("pfr_id")}
prev = hist[hist.season == CUR - 1].set_index("pfr_id").p

def I(x):
    try:
        return 0 if pd.isna(x) else int(x)
    except Exception:
        return 0
def stat_line(r):
    g = r.grp; f = lambda x, d=1: None if pd.isna(x) else round(float(x), d)
    G = max(r.games, 1)
    if g == "QB": return [["Pass yds/g", f(r.passing_yards / G, 0)], ["TD–INT", f"{I(r.passing_tds)}–{I(r.passing_interceptions)}"], ["EPA/dropback", f(r.qb_epa_db, 2)], ["Rush yds/g", f(r.rush_ypg, 0)]]
    if g == "RB": return [["Scrim. yds/g", f(r.scrim_ypg, 0)], ["Yds/carry", f(r.ypc)], ["Targets/g", f(r.tgt_pg)], ["TDs", I(r.rushing_tds) + I(r.receiving_tds)]]
    if g in ("WR", "TE"): return [["Rec. yds/g", f(r.rec_ypg, 0)], ["Targets/g", f(r.tgt_pg)], ["Yds/target", f(r.yds_tgt)], ["TDs", I(r.receiving_tds)]]
    if g == "OL": return [["Snap share", f"{round(r.share * 100)}%"], ["Games", int(r.games)], ["Penalties", I(r.penalties)]]
    if g in ("DL", "LB"): return [["Sacks", f(r.def_sacks)], ["QB hits", I(r.def_qb_hits)], ["TFL", I(r.def_tackles_for_loss)], ["Tackles", I(r.def_tackles_solo) + I(r.def_tackle_assists)]]
    return [["INT", I(r.def_interceptions)], ["Passes defended", I(r.def_pass_defended)], ["Tackles", I(r.def_tackles_solo) + I(r.def_tackle_assists)], ["TFL", I(r.def_tackles_for_loss)]]

now = now.sort_values("p", ascending=False).reset_index()
players = []
for k, r in now.iterrows():
    i = r["index"]
    st = min(int(r.exp), 5); dtier = str(tier(np.array([r.pick]))[0])
    b = BR.loc[(r.grp, st, dtier)] if (r.grp, st, dtier) in BR.index else None
    base = dict(rate=round(float(b["mean"]), 3), label=f"{POS[r.grp].lower()}s from {dtier} in season {st}{'+' if st == 5 else ''}") if b is not None and b["size"] >= 25 else \
        dict(rate=round(float(BRg.get((r.grp, st), np.nan)), 3), label=f"{POS[r.grp].lower()}s in season {st}{'+' if st == 5 else ''}")
    players.append(dict(id=r.pfr_id, player=r.display_name, grp=r.grp, pos=r.snap_pos, team=r.team,
        age=None if pd.isna(r.age) else int(r.age), exp=int(r.exp), pick=None if r.pick >= 300 else int(r.pick),
        rd=None if pd.isna(r.draft_round) else int(r.draft_round), college=None if pd.isna(r.college_name) else r.college_name,
        prob=round(float(r.p), 3), rank=k + 1, games=int(r.games), share=round(float(r.share), 3), ir=bool(getattr(r, "res_end", 0) == 1),
        prev=None if r.pfr_id not in prev.index else round(float(prev[r.pfr_id]), 3),
        h=H.get(r.pfr_id, []), drivers=reasons(i), baseline=base, stats=stat_line(r)))
# ---------------- re-draft: players from recent classes who have already made All-Pro (they lead each class)
apn = ap.groupby("pfr_id").agg(n_ap=("season", "size"), first=("season", "min"), n1=("team", lambda t: int((t == 1).sum())))
last_row = df.sort_values("season").groupby("pfr_id").tail(1).set_index("pfr_id")
already = []
for pid_, r in apn.iterrows():
    if pid_ not in last_row.index: continue
    x = last_row.loc[pid_]
    cls = int(x.rookie) if pd.notna(x.rookie) else None
    if cls is None or cls < CUR - 5 or cls > CUR: continue
    already.append(dict(id=pid_, player=x.display_name, grp=x.grp, cls=cls, pick=None if pd.isna(x.pick) else int(x.pick),
                        n_ap=int(r.n_ap), n1=int(r.n1), first=int(r["first"])))
already.sort(key=lambda a_: (-a_["n_ap"], -a_["n1"], a_["first"]))

# ---------------- closest past players: same position, same career year (±1), whose three votes are all in
ZA = pd.DataFrame(sc.transform(imp.transform(lab[FEATS])), columns=FEATS, index=lab.index)
ZN = pd.DataFrame(sc.transform(imp.transform(now.set_index("index")[FEATS])), columns=FEATS, index=now["index"])
CF = {g: [f"{g}_{c}" for c in cs if f"{g}_{c}" in FEATS] + [f for f in ["share", "start_frac", "games_frac", "pos_rank_log"] if f in FEATS] for g, cs in PROD.items()}
def comps(i, g, exp):
    cols = CF.get(g) or [f for f in ["share", "start_frac", "games_frac"] if f in FEATS]
    pool = lab[(lab.grp == g) & ((lab.exp - exp).abs() <= 1)]
    pool = pool[pool[cols].notna().mean(axis=1) >= 0.8]      # only seasons where the same stats were recorded
    if not len(pool): return []
    d = ((ZA.loc[pool.index, cols] - ZN.loc[i, cols]) ** 2).sum(axis=1)
    out = []
    for j in d.nsmallest(3).index:
        r = lab.loc[j]
        made = bool(r.y == 1)
        out.append(dict(player=r.display_name, season=int(r.season), exp=int(r.exp), made=made, year=int(r.first_ap) if made else None))
    return out
for p_, (_, r) in zip(players, now.iterrows()):
    p_["comps"] = comps(r["index"], r.grp, int(r.exp))

# ---------------- weekly snapshots: stats-model chance each week, for risers and fallers
WKD = f"{SITE}/archive/nfl-weekly"
os.makedirs(WKD, exist_ok=True)
wk_now = int(m.get("weeks") or 0)
snap = {p_["id"]: p_["prob"] for p_ in players}
json.dump(dict(season=CUR, week=wk_now, off=OFF, p=snap), open(f"{WKD}/{CUR}-w{wk_now:02d}{'-post' if OFF else ''}.json", "w"), separators=(",", ":"))
prev_snaps = sorted(f for f in os.listdir(WKD) if f.startswith(f"{CUR}-w") and f < f"{CUR}-w{wk_now:02d}" and "-post" not in f)
weekly = None
if prev_snaps and not OFF:
    P0 = json.load(open(f"{WKD}/{prev_snaps[-1]}"))
    for p_ in players:
        if p_["id"] in P0["p"]: p_["wk"] = round(p_["prob"] - P0["p"][p_["id"]], 3)
    mv = sorted([p_ for p_ in players if "wk" in p_], key=lambda x: x["wk"])
    pick = lambda xs: [dict(id=x["id"], player=x["player"], grp=x["grp"], prob=x["prob"], wk=x["wk"]) for x in xs]
    weekly = dict(prev_week=P0["week"], week=wk_now, risers=pick([x for x in mv[::-1] if x["wk"] >= 0.02][:6]), fallers=pick([x for x in mv if x["wk"] <= -0.02][:6]))

# ---------------- award-race adjustment (layer on top of the stats model, never trained on)
# Since 2003, the MVP, Offensive and Defensive Player of the Year were named All-Pro the same season 69 of 70 times.
# So a player's market chance of winning one of those awards is close to a floor on his All-Pro chance.
AP_GIVEN_AWARD = 0.98
ODDS = os.environ.get("NFL_ODDS") or os.path.join(os.path.dirname(os.environ.get("NFL_ALLPRO", "../data/nfl/allpro.csv")), "award_odds.csv")
odds_info = dict(status="none")
if os.path.exists(ODDS):
    od = pd.read_csv(ODDS)
    od = od[od.season == CUR]
    import datetime as _dt
    today = _dt.date.today()
    od = od[[(today - d).days <= 21 for d in pd.to_datetime(od.as_of).dt.date]]   # each award board counts for three weeks
    if CUR in set(ap.season):
        odds_info = dict(status="done", note="This season's All-Pro teams are out, so award odds no longer apply.")
    elif not len(od):
        odds_info = dict(status="stale")
    else:
        newest = pd.to_datetime(od.as_of).max().date()
        if False:
            pass
        else:
            od["imp"] = np.where(od.odds < 0, -od.odds / (-od.odds + 100), 100 / (od.odds + 100))
            od["q"] = od.imp / od.groupby("award").imp.transform(lambda x: max(x.sum(), 1.0))   # remove the bookmaker's margin
            odds_info = dict(status="live", as_of=str(newest), sources=sorted(set(od.source)))
            byp = {pid: g for pid, g in od.groupby("pfr_id")}
            for p in players:
                g = byp.get(p["id"])
                if g is None: continue
                q_any = 1 - float(np.prod(1 - g.q.values))
                a_ = AP_GIVEN_AWARD * q_any
                p["model"] = p["prob"]
                p["prob"] = round(a_ + (1 - a_) * p["model"], 3)
                p["odds"] = dict(awards=[[r.award, round(float(r.q), 3)] for r in g.sort_values("q", ascending=False).itertuples()],
                                 as_of=str(pd.to_datetime(g.as_of).max().date()))
            players.sort(key=lambda p: -p["prob"])
            for k, p in enumerate(players): p["rank"] = k + 1
for p in players:
    p["grank"] = 1 + sum(1 for q in players if q["grp"] == p["grp"] and q["prob"] > p["prob"])

# receipts: first-time All-Pros each season vs. what the model said a season earlier (time-honest history)
fa = ap.groupby("pfr_id").season.min()
names = df.drop_duplicates("pfr_id").set_index("pfr_id")
hh = hist.copy(); hh["rank"] = hh.groupby("season").p.rank(ascending=False, method="min"); hh["n"] = hh.groupby("season").p.transform("size")
past = []
for S in (CUR - 3, CUR - 2, CUR - 1):
    rows = []
    for pid in fa[fa == S].index:
        q = hh[(hh.pfr_id == pid) & (hh.season == S)]       # scored after season S, before its vote
        team = int(ap[(ap.pfr_id == pid) & (ap.season == S)].team.min())
        nm = names.display_name.get(pid, pid) if pid in names.index else pid
        grp = names.grp.get(pid) if pid in names.index else None
        rows.append(dict(player=nm, grp=grp, team=team, p=None if q.empty else round(float(q.p.iloc[0]), 3),
                         rank=None if q.empty else int(q["rank"].iloc[0]), n=None if q.empty else int(q.n.iloc[0])))
    rows.sort(key=lambda x: (x["rank"] is None, x["rank"] or 0))
    past.append(dict(season=S, rows=rows))

# locked list for the 2026 All-Pro reveal: last full season's scores, never this season's
lock_path = f"{SITE}/archive/{LOCK}.json"
if os.path.exists(lock_path):
    L = json.load(open(lock_path))
elif OFF or int(m.get("weeks") or 0) < 15:   # lock at week 15 each season (like 2026), never after the vote
    L = dict(locked=None, season_scored=CUR, players=[])
else:
    h25 = hist[hist.season == CUR].sort_values("p", ascending=False).reset_index(drop=True)
    import datetime as _dt1
    L = dict(locked=LOCK, lock_date=str(_dt1.date.today()), season_scored=CUR, players=[dict(id=r.pfr_id, player=r.display_name, grp=r.grp, exp=int(r.exp),
             prob=round(float(r.p), 3), rank=k + 1) for k, r in h25.iterrows()])
    json.dump(L, open(lock_path, "w"), separators=(",", ":"))
Lp = {p["id"]: p for p in L["players"]}
odds_lock = f"{SITE}/archive/{os.environ.get('NFL_ODDS_LOCK') or ('nfl-odds-2026-12-21' if CUR == 2026 else f'nfl-odds-{CUR}')}.json"        # award-odds version, locked once and graded beside the stats model
if os.path.exists(odds_lock):
    LO = json.load(open(odds_lock))
elif odds_info.get("status") == "live":
    LO = dict(locked=os.path.basename(odds_lock)[:-5], as_of=odds_info["as_of"], players=[dict(id=p["id"], player=p["player"], model=p["model"],
              prob=p["prob"], awards=p["odds"]["awards"]) for p in players if "odds" in p])
    json.dump(LO, open(odds_lock, "w"), separators=(",", ":"))
else:
    LO = None
LOp = {p["id"]: p for p in LO["players"]} if LO else {}
graded = []
for pid in fa[fa == CUR].index:
    q = Lp.get(pid)
    graded.append(dict(player=names.display_name.get(pid, pid) if pid in names.index else pid, team=int(ap[(ap.pfr_id == pid) & (ap.season == CUR)].team.min()),
                       prob=None if q is None else q["prob"], rank=None if q is None else q["rank"],
                       prob_odds=LOp[pid]["prob"] if pid in LOp else None))
graded.sort(key=lambda x: (x["rank"] is None, x["rank"] or 9999))
calls = [p for p in L["players"] if p["rank"] <= 40]

# past predictions: each season scored by a model trained only on seasons whose three votes were already in
past_pred = []
if os.path.exists("nfl_out/past.csv"):
    pp = pd.read_csv("nfl_out/past.csv")
    fap = df.groupby("pfr_id").first_ap.first()
    apteam = ap.groupby("pfr_id").apply(lambda t: int(t.sort_values("season").team.iloc[0]), include_groups=False)
    last_vote = int(ap.season.max())
    for S, t in pp.groupby("season"):
        t = t.sort_values("rank")
        fa_ = t.pfr_id.map(fap)
        made = fa_.between(S, S + 2)
        closed = S + 2 <= last_vote
        def row(r, f):
            st = "made" if pd.notna(f) and S <= f <= S + 2 else ("missed" if closed or (pd.notna(f) and f < S) else "open")
            return dict(id=r.pfr_id, player=r.player, grp=r.grp, exp=int(r.exp), p=round(float(r.p), 3), rank=int(r["rank"]), status=st,
                        year=None if st != "made" else int(f), team=None if st != "made" else int(apteam.get(r.pfr_id, 2)))
        top = [row(r, f) for (_, r), f in zip(t.head(25).iterrows(), fa_.head(25))]
        n_made = int(made.sum())
        outside = t[made & (t["rank"] > 25)]
        past_pred.append(dict(season=int(S), closed=bool(closed), n=int(len(t)), made_total=n_made,
                              top10=sum(x["status"] == "made" for x in top[:10]), top25=sum(x["status"] == "made" for x in top),
                              outside=[dict(player=r.player, rank=int(r["rank"]), grp=r.grp) for _, r in outside.head(6).iterrows()],
                              n_outside=int(len(outside)), rows=top))
    cl = [x for x in past_pred if x["closed"]]
    tot = sum(x["n"] for x in cl); tm = sum(x["made_total"] for x in cl)
    past_summary = dict(first=past_pred[0]["season"] if past_pred else None, last_closed=cl[-1]["season"] if cl else None,
                        top10=sum(x["top10"] for x in cl), top10_n=10 * len(cl), top25=sum(x["top25"] for x in cl), top25_n=25 * len(cl),
                        base=tm / tot if tot else None)
else:
    past_summary = None

# track record
bt_stars = bt[bt.y == 1].sort_values("rank")
caught = bt_stars.groupby("pfr_id").agg(player=("display_name", "first"), grp=("grp", "first"), best=("rank", "min"),
                                        first_ap=("first_ap", "first"), pick=("pick", "first")).sort_values("best").head(16)
tiers = [("Likely star", .70, 1.01), ("Strong candidate", .45, .70), ("Real shot", .25, .45), ("Long shot", .10, .25), ("Unlikely", 0, .10)]
calib = [dict(name=n, lo=lo, hi=min(hi, 1), n=int(((bt.p >= lo) & (bt.p < hi)).sum()), pred=float(bt.p[(bt.p >= lo) & (bt.p < hi)].mean()) if ((bt.p >= lo) & (bt.p < hi)).any() else None,
              stars=int(bt.y[(bt.p >= lo) & (bt.p < hi)].sum())) for n, lo, hi in tiers]
yrs = bt.groupby("season").apply(lambda t: dict(season=int(t.name), stars=int(t.y.sum()), top50=int(((t.y == 1) & (t["rank"] <= 50)).sum())), include_groups=False).tolist()
meta = json.load(open("fresh/nfl_meta.json")) if os.path.exists("fresh/nfl_meta.json") else {}
out = dict(season=CUR, weeks=m.get("weeks"), version_label=meta.get("version_label", "December 21, 2026"),
           data_through_label=meta.get("data_through_label", f"week {m.get('weeks')} of the {CUR} season"),
           players=players, metrics={k: v for k, v in m.items()}, calib=calib, years=yrs,
           caught=[dict(player=r.player, grp=r.grp, best=int(r.best), first_ap=int(r.first_ap), pick=None if r.pick >= 300 else int(r.pick)) for _, r in caught.iterrows()],
           receipts=dict(past=past, next=dict(season=CUR, locked=LOCK, status="graded" if graded else "pending", calls=calls, graded=graded,
                         n_locked=len(L["players"]), odds_lock=None if not LO else dict(file=LO["locked"], as_of=LO["as_of"], players=LO["players"]))),
           odds=odds_info, past=past_pred, past_summary=past_summary, pos=POS,
           already=already, window=dict(off=OFF, start=CUR + OFF, end=CUR + OFF + 2), weekly=weekly, lock_date=L.get("lock_date") or (LOCK[4:] if LOCK and LOCK[4:8].isdigit() else None))
def clean(x):
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list): return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)): return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer): return int(x)
    return x
json.dump(clean(out), open(f"{SITE}/nfl.json", "w"), separators=(",", ":"), allow_nan=False)
print("nfl.json:", len(players), "players;", "top:", [(p["player"], p["prob"]) for p in players[:5]])
print("receipts past:", [(x["season"], len(x["rows"]), sum(1 for r in x["rows"] if r["rank"] and r["rank"] <= 50)) for x in past])
