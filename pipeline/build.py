import os
"""NBA star-probability model (phase 1).
Question for each player-season: given everything so far, will this player
become a star (All-Star or All-NBA) within the next 4 seasons?
Only players who are NOT yet stars are scored, so early stars and late
bloomers come out of the same model.
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score

D = sys.argv[1]
OUT = sys.argv[2]
HORIZON = 4
FIRST_SEASON = 1980            # 3-point era
LAST_LABELED = 2022            # needs outcomes through 2026
SCORE_SEASON = 2026            # last complete season

def one_row(df):
    df = df[df.lg == "NBA"]
    return (df.sort_values("mp", ascending=False)
              .drop_duplicates(["player_id", "season"]))

adv = one_row(pd.read_csv(f"{D}/Advanced.csv"))
p100 = one_row(pd.read_csv(f"{D}/Per 100 Poss.csv"))
info = pd.read_csv(f"{D}/Player Season Info.csv")
info = info[info.lg == "NBA"].drop_duplicates(["player_id", "season"])
career = pd.read_csv(f"{D}/Player Career Info.csv")
draft = pd.read_csv(f"{D}/Draft Pick History.csv")
draft = draft[draft.lg == "NBA"].sort_values("season").drop_duplicates("player_id")
asg = pd.read_csv(f"{D}/All-Star Selections.csv")
eos = pd.read_csv(f"{D}/End of Season Teams.csv")

star = pd.concat([
    asg[asg.lg == "NBA"][["player_id", "season"]],
    eos[(eos.lg == "NBA") & (eos.type == "All-NBA")][["player_id", "season"]],
]).drop_duplicates()
first_star = star.groupby("player_id").season.min().rename("first_star")

p100_cols = ["pts_per_100_poss", "ast_per_100_poss", "trb_per_100_poss",
             "stl_per_100_poss", "blk_per_100_poss", "x3pa_per_100_poss",
             "fta_per_100_poss", "ft_percent", "x3p_percent", "o_rtg", "d_rtg"]
df = adv.merge(p100[["player_id", "season"] + p100_cols], on=["player_id", "season"], how="left")
df = df.merge(info[["player_id", "season", "experience"]], on=["player_id", "season"], how="left")
df = df.merge(career[["player_id", "ht_in_in", "wt"]], on="player_id", how="left")
df = df.merge(draft[["player_id", "overall_pick"]], on="player_id", how="left")
import combine
df = df.merge(combine.load(os.environ["BW_COMBINE"], D), on="player_id", how="left")
df["has_combine"] = df.wingspan.notna().astype(int)
df["overall_pick"] = df.overall_pick.fillna(61)       # undrafted / 2nd-round-missing -> 61
df = df.merge(first_star, on="player_id", how="left")
df = df[df.season >= 1977].sort_values(["player_id", "season"])

# ---- features
df["mpg"] = df.mp / df.g.clip(lower=1)
df["gs_share"] = df.gs / df.g.clip(lower=1)
sched = df.groupby("season").g.transform("max")
df["g_share"] = df.g / sched
g = df.groupby("player_id")
for c in ["bpm", "obpm", "dbpm", "ws_48", "usg_percent", "ts_percent", "mpg",
          "pts_per_100_poss", "ast_percent", "x3pa_per_100_poss"]:
    df[f"prev_{c}"] = g[c].shift(1)
    df[f"d_{c}"] = df[c] - df[f"prev_{c}"]
# reliability-weighted BPM: shrink small-minute seasons toward replacement (-2)
df["bpm_rel"] = (df.bpm * df.mp + (-2.0) * 500) / (df.mp + 500)
df["best_bpm_rel"] = g.bpm_rel.cummax()
df["cum_mp"] = g.mp.cumsum()
df["age_x_bpm"] = (25 - df.age) * df.bpm_rel

# ================= PHYSICAL =================
df["bmi"] = 703 * df.wt / df.ht_in_in ** 2
df["pos1"] = df.pos.astype(str).str.split("-").str[0]
pos_ht = df.groupby(["season", "pos1"]).ht_in_in.transform("mean")
pos_wt = df.groupby(["season", "pos1"]).wt.transform("mean")
df["ht_vs_pos"] = df.ht_in_in - pos_ht          # tall for his position?
df["wt_vs_pos"] = df.wt - pos_wt
df["ht_vs_league"] = df.ht_in_in - df.groupby("season").ht_in_in.transform("mean")

# ================= SITUATION =================
# primary team for traded players = team where he played most minutes
raw = pd.read_csv(f"{D}/Advanced.csv")
raw = raw[(raw.lg == "NBA") & ~raw.team.astype(str).str.contains("TM|TOT")]
prim = raw.sort_values("mp", ascending=False).drop_duplicates(["player_id", "season"])[["player_id", "season", "team"]]
prim = prim.rename(columns={"team": "prim_team"})
df = df.merge(prim, on=["player_id", "season"], how="left")
df["prim_team"] = df.prim_team.fillna(df.team)
df["traded_midseason"] = df.team.astype(str).str.contains("TM|TOT").astype(int)
df = df.sort_values(["player_id", "season"])
df["new_team"] = (df.prim_team != df.groupby("player_id").prim_team.shift(1)).astype(int)
df.loc[df.groupby("player_id").cumcount() == 0, "new_team"] = np.nan

ts = pd.read_csv(f"{D}/Team Summaries.csv")
ts = ts[ts.lg == "NBA"].assign(win_pct=lambda x: x.w / (x.w + x.l))
ts = ts.rename(columns={"abbreviation": "prim_team", "srs": "team_srs", "age": "team_age", "pace": "team_pace"})
df = df.merge(ts[["season", "prim_team", "team_srs", "win_pct", "team_age", "team_pace"]],
              on=["season", "prim_team"], how="left")

# role on team: rank by minutes and usage among teammates (primary-team rows)
rt = raw.copy()
rt["usg_min"] = rt.usg_percent * rt.mp
rt["min_rank_team"] = rt.groupby(["season", "team"]).mp.rank(ascending=False)
rt["usg_rank_team"] = rt[rt.mp >= 500].groupby(["season", "team"]).usg_percent.rank(ascending=False)
rt = rt.rename(columns={"team": "prim_team"})
df = df.merge(rt[["player_id", "season", "prim_team", "min_rank_team", "usg_rank_team"]],
              on=["player_id", "season", "prim_team"], how="left")

# established stars already on his team (made All-Star/All-NBA before this season)
star_before = star.rename(columns={"season": "s_season"})
roster = raw[["player_id", "season", "team"]].merge(star_before, on="player_id")
roster = roster[roster.s_season < roster.season].drop_duplicates(["player_id", "season", "team"])
team_stars = roster.groupby(["season", "team"]).size().rename("team_star_count").reset_index()
team_stars = team_stars.rename(columns={"team": "prim_team"})
df = df.merge(team_stars, on=["season", "prim_team"], how="left")
df["team_star_count"] = df.team_star_count.fillna(0)

# competition at his position: teammates' minutes at same position
rp = raw.assign(pos1=raw.pos.astype(str).str.split("-").str[0])
posmin = rp.groupby(["season", "team", "pos1"]).mp.sum().rename("pos_team_min").reset_index()
posmin = posmin.rename(columns={"team": "prim_team"})
df = df.merge(posmin, on=["season", "prim_team", "pos1"], how="left")
df["pos_competition_min"] = (df.pos_team_min - df.mp).clip(lower=0)
# --- offseason opportunity (known before the next season tips off)
nxt = prim.rename(columns={"prim_team": "next_team"}).assign(season=lambda x: x.season - 1)
df = df.merge(nxt, on=["player_id", "season"], how="left")
df["moved_offseason"] = ((df.next_team.notna()) & (df.next_team != df.prim_team)).astype(int)
# minutes at his position on his next team that walked out the door
rp2 = rp.merge(nxt.rename(columns={"next_team": "nt"}), on=["player_id", "season"], how="left")
rp2["left"] = rp2.nt.isna() | (rp2.nt != rp2.team)
gone = rp2[rp2.left].groupby(["season", "team", "pos1"]).mp.sum().rename("pos_min_lost").reset_index()
gone_all = rp2[rp2.left].groupby(["season", "team"]).usg_percent.apply(
    lambda u: 0).rename("x").reset_index()
usg_gone = (rp2[rp2.left].assign(um=lambda x: x.usg_percent * x.mp)
            .groupby(["season", "team"]).um.sum().rename("usage_min_lost").reset_index())
dest = df.next_team.fillna(df.prim_team)
df["dest"] = dest
df = df.merge(gone.rename(columns={"team": "dest"}), on=["season", "dest", "pos1"], how="left")
df = df.merge(usg_gone.rename(columns={"team": "dest"}), on=["season", "dest"], how="left")
# if he moved, his own old minutes don't count as an opening on the new team; if he left, he's in "gone"
own = (df.moved_offseason == 0) & df.next_team.isna()
df.loc[df.next_team.isna(), ["pos_min_lost", "usage_min_lost"]] = np.nan   # retired/unknown next season
df[["pos_min_lost", "usage_min_lost"]] = df[["pos_min_lost", "usage_min_lost"]].fillna(0)
df = df.sort_values(["player_id", "season"]).reset_index(drop=True)


# ================= SHOT CREATION (1997+) =================
sh = one_row(pd.read_csv(f"{D}/Player Shooting.csv"))
pb = one_row(pd.read_csv(f"{D}/Player Play By Play.csv"))
p100x = one_row(pd.read_csv(f"{D}/Per 100 Poss.csv"))[["player_id", "season", "x2p_per_100_poss", "x3p_per_100_poss"]]
shc = ["avg_dist_fga", "percent_fga_from_x0_3_range", "percent_fga_from_x3_10_range", "percent_fga_from_x10_16_range",
       "percent_fga_from_x16_3p_range", "percent_fga_from_x3p_range", "fg_percent_from_x0_3_range",
       "fg_percent_from_x10_16_range", "fg_percent_from_x16_3p_range", "percent_assisted_x2p_fg",
       "percent_assisted_x3p_fg", "percent_dunks_of_fga", "percent_corner_3s_of_3pa"]
df = df.merge(sh[["player_id", "season"] + shc], on=["player_id", "season"], how="left")
df = df.merge(p100x, on=["player_id", "season"], how="left")
df["unast_2p_per100"] = df.x2p_per_100_poss * (1 - df.percent_assisted_x2p_fg)
df["unast_3p_per100"] = df.x3p_per_100_poss * (1 - df.percent_assisted_x3p_fg.fillna(1))
df["unast_fg_per100"] = df.unast_2p_per100 + df.unast_3p_per100
mid = df.percent_fga_from_x10_16_range + df.percent_fga_from_x16_3p_range
df["midrange_fg"] = (df.fg_percent_from_x10_16_range * df.percent_fga_from_x10_16_range +
                     df.fg_percent_from_x16_3p_range * df.percent_fga_from_x16_3p_range) / mid.replace(0, np.nan)
SHOT = shc + ["unast_2p_per100", "unast_3p_per100", "unast_fg_per100", "midrange_fg"]

# ================= PLAY-BY-PLAY IMPACT (1997+) =================
pbc = ["on_court_plus_minus_per_100_poss", "net_plus_minus_per_100_poss", "pg_percent", "c_percent"]
pb = pb.copy(); m36 = 36 / pb.mp.clip(lower=1)
pb["shoot_fouls_drawn_36"] = pb.shooting_foul_drawn * m36
pb["and1_36"] = pb.and1 * m36
pb["ast_pts_36"] = pb.points_generated_by_assists * m36
pb["bad_tov_36"] = (pb.bad_pass_turnover + pb.lost_ball_turnover) * m36
pb["off_fouls_drawn_36"] = pb.offensive_foul_drawn * m36
pb["pos_versatility"] = pb[["pg_percent", "sg_percent", "sf_percent", "pf_percent", "c_percent"]].fillna(0).gt(15).sum(axis=1)
pbn = ["shoot_fouls_drawn_36", "and1_36", "ast_pts_36", "bad_tov_36", "off_fouls_drawn_36", "pos_versatility"]
df = df.merge(pb[["player_id", "season"] + pbc + pbn], on=["player_id", "season"], how="left")
PBP = pbc + pbn
g2 = df.sort_values(["player_id", "season"]).groupby("player_id")
for c in ["unast_fg_per100", "shoot_fouls_drawn_36", "on_court_plus_minus_per_100_poss"]:
    df["d_" + c] = df[c] - g2[c].shift(1)
SHOT += ["d_unast_fg_per100"]; PBP += ["d_shoot_fouls_drawn_36", "d_on_court_plus_minus_per_100_poss"]

# ================= BACKGROUND =================
car2 = career[["player_id", "birth_date", "colleges"]].copy()
car2["birth_year"] = pd.to_datetime(car2.birth_date, errors="coerce").dt.year
dr2 = draft[["player_id", "season", "college"]].rename(columns={"season": "draft_year"})
car2 = car2.merge(dr2, on="player_id", how="left")
car2["age_at_draft"] = car2.draft_year - car2.birth_year
car2["no_college"] = car2.colleges.isna().astype(int)
car2["prep_to_pro"] = ((car2.no_college == 1) & (car2.age_at_draft <= 19)).astype(int)
car2["international_path"] = ((car2.no_college == 1) & (car2.age_at_draft > 19)).astype(int)
car2["undrafted"] = car2.draft_year.isna().astype(int)
df = df.merge(car2[["player_id", "age_at_draft", "no_college", "prep_to_pro", "international_path", "undrafted"]],
              on="player_id", how="left")
BACK = ["age_at_draft", "no_college", "prep_to_pro", "international_path", "undrafted"]

# ================= HEALTH (games missed) =================
df = df.sort_values(["player_id", "season"])
g3 = df.groupby("player_id")
df["career_g_share"] = g3.g_share.cumsum() / (g3.cumcount() + 1)
df["n_short_seasons"] = (df.g_share < 0.5).astype(int).groupby(df.player_id).cumsum()
df["prev_g_share"] = g3.g_share.shift(1)
df["min_g_share"] = g3.g_share.cummin()
HEALTH = ["career_g_share", "n_short_seasons", "prev_g_share", "min_g_share"]
df = df.reset_index(drop=True)

PHYS = ["ht_in_in", "wt", "bmi", "ht_vs_pos", "wt_vs_pos", "ht_vs_league"]
SIT = ["traded_midseason", "new_team", "team_srs", "win_pct", "team_age", "team_pace",
       "min_rank_team", "usg_rank_team", "team_star_count", "pos_competition_min"]
FEATS = ["age", "experience", "overall_pick",
         "mp", "mpg", "g_share", "gs_share", "per", "ts_percent", "x3p_ar", "f_tr",
         "orb_percent", "drb_percent", "ast_percent", "stl_percent", "blk_percent",
         "tov_percent", "usg_percent", "ws_48", "obpm", "dbpm", "bpm", "bpm_rel",
         "best_bpm_rel", "cum_mp", "age_x_bpm"] + p100_cols + \
        [c for c in df.columns if c.startswith("prev_") or c.startswith("d_")]
BASE = [f for f in dict.fromkeys(FEATS) if f not in set(SHOT + PBP + HEALTH + BACK)]

# ---- rows eligible: not yet a star, career years 1-11, real minutes
not_star_yet = df.first_star.isna() | (df.first_star > df.season)
elig = not_star_yet & (df.experience <= 11) & (df.mp >= 200) & (df.season >= FIRST_SEASON)
df["y"] = (df.first_star > df.season) & (df.first_star <= df.season + HORIZON)
df["y"] = df.y.fillna(False).astype(int)

lab = df[elig & (df.season <= LAST_LABELED)].copy()
TRAIN_END = 2010
tr, te = lab[lab.season <= TRAIN_END], lab[lab.season > TRAIN_END]

def make_models():
    return {
    "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
    "boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                               min_samples_leaf=40, l2_regularization=1.0,
                                               class_weight="balanced", random_state=0)}

def evaluate(feats, tr=tr, te=te):
    feats = [f for f in dict.fromkeys(feats) if tr[f].notna().any()]
    ps = []
    for m in make_models().values():
        m.fit(tr[feats], tr.y); ps.append(pd.Series(m.predict_proba(te[feats])[:, 1]).rank(pct=True).values)
    p = sum(ps) / 2
    t = te.assign(p=p)
    t["r"] = t.groupby("season").p.rank(ascending=False)
    fsx = df[df.season == df.first_star][["player_id", "experience"]].rename(columns={"experience": "sy"})
    t = t.merge(fsx, on="player_id", how="left")
    lbm = (t.y == 1) & (t.sy >= 6)
    return {"auc": roc_auc_score(te.y, p), "avg_precision": average_precision_score(te.y, p),
            "top15": t[t.y == 1].r.le(15).mean(), "top30": t[t.y == 1].r.le(30).mean(),
            "late_bloomer_top30": t[lbm].r.le(30).mean()}

OPP = ["moved_offseason", "pos_min_lost", "usage_min_lost"]
ablation = {name: evaluate(f) for name, f in {
    "stats only": BASE, "+ physical": BASE + PHYS, "+ situation": BASE + SIT,
    "+ offseason opening": BASE + OPP,
    "+ physical + situation + opening": BASE + PHYS + SIT + OPP}.items()}
COMB = ["wingspan", "reach", "ape_index", "reach_minus_ht", "body_fat", "hand_len", "hand_wid", "has_combine"]
df["wing_vs_pos"] = df.wingspan - df.groupby(["season", "pos1"]).wingspan.transform("mean")
lab["wing_vs_pos"] = df.loc[lab.index, "wing_vs_pos"]; tr = lab[lab.season <= TRAIN_END]; te = lab[lab.season > TRAIN_END]
COMB.append("wing_vs_pos")
ablation["+ combine measurements"] = evaluate(BASE + COMB, tr, te)
# fair test inside the combine era: only players with combine data, train 2002-2014, test 2015-2022
ce = lab[lab.has_combine == 1]
ctr, cte = ce[ce.season <= 2014], ce[ce.season > 2014]
ablation["combine-era: stats only"] = evaluate(BASE, ctr, cte)
ablation["combine-era: + combine"] = evaluate(BASE + COMB, ctr, cte)
print("combine-era rows", len(ctr), len(cte), "future stars in test", int(cte.y.sum()))

# ================= MODERN-ERA TEST (shot + play-by-play data exist from 1997) =================
# broader "star-level season" label: official star OR top-15 VORP that season (less popularity noise)
df["vorp_rank"] = df.groupby("season").vorp.rank(ascending=False)
lvl = pd.concat([star, df[df.vorp_rank <= 15][["player_id", "season"]]]).drop_duplicates()
first_lvl = lvl.groupby("player_id").season.min()
df["first_lvl"] = df.player_id.map(first_lvl)
df["y_broad"] = ((df.first_lvl > df.season) & (df.first_lvl <= df.season + HORIZON)).astype(int)
for c in SHOT + PBP + BACK + HEALTH + ["y_broad"]:
    lab[c] = df.loc[lab.index, c]
mo = lab[lab.season >= 1997]
mtr, mte = mo[mo.season <= 2012], mo[mo.season > 2012]
print("modern rows", len(mtr), len(mte), "future stars in test", int(mte.y.sum()))
LIVE0 = BASE + ["ht_in_in", "wt"] + COMB
for name, f in {"modern: current model": LIVE0, "modern: + shot creation": LIVE0 + SHOT,
                "modern: + play-by-play": LIVE0 + PBP, "modern: + background": LIVE0 + BACK,
                "modern: + health": LIVE0 + HEALTH,
                "modern: + all four": LIVE0 + SHOT + PBP + BACK + HEALTH}.items():
    ablation[name] = evaluate(f, mtr, mte)
def evaluate_broad(feats, tr, te):
    tr2 = tr.copy(); tr2["y"] = tr2[["y", "y_broad"]].max(axis=1)
    return evaluate(feats, tr2, te)
atr, ate = mo[mo.season <= 2008], mo[(mo.season > 2008) & (mo.season <= 2016)]
ablation["second check (test 2009-16): current model"] = evaluate(LIVE0, atr, ate)
ablation["second check (test 2009-16): + shot creation"] = evaluate(LIVE0 + SHOT, atr, ate)
ablation["modern: all four, trained on broader label"] = evaluate_broad(LIVE0 + SHOT + PBP + BACK + HEALTH, mtr, mte)
abl = pd.DataFrame(ablation).T
print(abl.round(3).to_string())
abl.to_csv(f"{OUT}/ablation.csv")
# Tested Dec 2026: rough physical, situation and offseason-opening features did not beat
# stats-only out of sample (differences within noise), so the live model keeps
# the simpler feature set plus height/weight.
FEATS = BASE + ["ht_in_in", "wt"] + COMB + SHOT   # combine + shot creation helped out of sample
# live model now trains and backtests on the play-by-play era (1996-97+), where shot data exists
lab = mo; tr, te = mtr, mte
FEATS = [f for f in FEATS if tr[f].notna().any()]   # hand size only measured from 2009 on
print("dropped:", [f for f in BASE + COMB if f not in FEATS])

models = {
    "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
    "boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                               min_samples_leaf=40, l2_regularization=1.0,
                                               class_weight="balanced", random_state=0),
}
res = {}
preds = {}
for name, m in models.items():
    m.fit(tr[FEATS], tr.y)
    p = m.predict_proba(te[FEATS])[:, 1]
    preds[name] = p
    res[name] = {"auc": roc_auc_score(te.y, p), "ap": average_precision_score(te.y, p)}
te = te.copy()
te["p_ens"] = (pd.Series(preds["logistic"]).rank(pct=True).values +
               pd.Series(preds["boosting"]).rank(pct=True).values) / 2
res["ensemble"] = {"auc": roc_auc_score(te.y, te.p_ens), "ap": average_precision_score(te.y, te.p_ens)}

# baselines
res["baseline_bpm_only"] = {"auc": roc_auc_score(te.y, te.bpm_rel), "ap": average_precision_score(te.y, te.bpm_rel)}
res["baseline_draft_pick"] = {"auc": roc_auc_score(te.y, -te.overall_pick), "ap": average_precision_score(te.y, -te.overall_pick)}

# ---- backtest detail: per test season, how many eventual stars in top 15
te["rank_in_season"] = te.groupby("season").p_ens.rank(ascending=False)
hits = te.groupby("season").apply(lambda s: pd.Series({
    "future_stars": int(s.y.sum()),
    "caught_in_top15": int(s[s.rank_in_season <= 15].y.sum()),
    "caught_in_top30": int(s[s.rank_in_season <= 30].y.sum())}))
res["top15_recall"] = hits.caught_in_top15.sum() / hits.future_stars.sum()
res["top30_recall"] = hits.caught_in_top30.sum() / hits.future_stars.sum()

# late bloomers: first star season in career year >= 6
fs_exp = df[df.season == df.first_star][["player_id", "experience"]].rename(columns={"experience": "star_year"})
te = te.merge(fs_exp, on="player_id", how="left")
lb = te[(te.y == 1) & (te.star_year >= 6)]
res["late_bloomer_rows"] = int(len(lb))
res["late_bloomer_top30_recall"] = float((lb.rank_in_season <= 30).mean())
te[["player","player_id","season","experience","overall_pick","y","rank_in_season","first_star","star_year"]].to_pickle(f"{OUT}/backtest_rows.pkl")
lb_players = (lb.sort_values("season").groupby("player").agg(
    first_star=("first_star", "first"), star_year=("star_year", "first"),
    best_rank=("rank_in_season", "min"), seasons_flagged=("rank_in_season", lambda r: int((r <= 30).sum()))))
print(json.dumps(res, indent=1, default=float))
print(hits.to_string())
print(lb_players.sort_values("first_star").to_string())

# ---- refit on all labeled data, score current not-yet-stars
for m in models.values():
    m.fit(lab[FEATS], lab.y)
cur = df[elig & (df.season == SCORE_SEASON)].copy()
pl = models["logistic"].predict_proba(cur[FEATS])[:, 1]
pb = models["boosting"].predict_proba(cur[FEATS])[:, 1]
# calibrate: class_weight inflates probabilities; map ensemble rank to historical star rate
# calibrate on out-of-time test predictions (honest, not in-sample)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
cal = LogisticRegression().fit(np.c_[lg(preds["logistic"]), lg(preds["boosting"])],
                               mte.y.values)
# honest calibration check: refit the calibrator leaving each test season out, score that season
_X = np.c_[lg(preds["logistic"]), lg(preds["boosting"])]; _y = mte.y.values; _s = mte.season.values
_pc = np.zeros(len(_y))
for _ss in np.unique(_s):
    _m = _s == _ss
    _pc[_m] = LogisticRegression().fit(_X[~_m], _y[~_m]).predict_proba(_X[_m])[:, 1]
pd.DataFrame(dict(season=_s, experience=mte.experience.values, y=_y, p=_pc)).to_pickle(f"{OUT}/calib_rows.pkl")
pl, pb = np.clip(pl, 1e-6, 1 - 1e-6), np.clip(pb, 1e-6, 1 - 1e-6)
cur["star_prob"] = cal.predict_proba(np.c_[np.log(pl/(1-pl)), np.log(pb/(1-pb))])[:, 1]
cur["late_bloomer_watch"] = cur.experience >= 5
# history: what the model would have said at the end of each season S, trained only on
# seasons whose 4-year outcome was already known by then (season <= S-4); same calibration map
import copy as _copy
_parts = []
_all_lab = df[elig & (df.season >= FIRST_SEASON)]
for _S in range(2023, SCORE_SEASON + 1):
    _tr = _all_lab[_all_lab.season <= _S - 4]
    _ms = {k: _copy.deepcopy(v).fit(_tr[FEATS], _tr.y) for k, v in models.items()} if _S < LAST_LABELED + 4 else models
    _h = df[elig & (df.season == _S)].copy()
    _hl = np.clip(_ms["logistic"].predict_proba(_h[FEATS])[:, 1], 1e-6, 1 - 1e-6)
    _hb = np.clip(_ms["boosting"].predict_proba(_h[FEATS])[:, 1], 1e-6, 1 - 1e-6)
    _h["p"] = cal.predict_proba(np.c_[lg(_hl), lg(_hb)])[:, 1]
    _parts.append(_h[["player_id", "player", "season", "experience", "team", "overall_pick", "p"]])
pd.concat(_parts).to_pickle(f"{OUT}/history.pkl")
import pickle; pickle.dump(dict(logistic=models["logistic"], boosting=models["boosting"], cal=cal, feats=FEATS), open(f"{OUT}/model_live.pkl", "wb"))

# ---- 2026-27 rookies: early read on games so far (counting stats projected to a full season)
r27 = df[(df.season == 2027) & (df.experience == 1) & (df.mp >= 100)].copy()
import os as _os
_fr = set(pd.read_pickle("fresh/fresh.pkl").id) if _os.path.exists("fresh/fresh.pkl") and "fresh" in D.lower() else set()
_s27 = df.season == 2027
_isf = df.player_id.isin(_fr)
g_new = df.loc[_s27 & _isf, "g"].max() if _fr else np.nan
g_old = df.loc[_s27 & ~_isf, "g"].max()
maxg = g_new if _fr else g_old
SCALE = pd.Series(np.where(_isf, 82 / (g_new if _fr else g_old), 82 / g_old), index=df.index)
scale = SCALE[r27.index]
for c in ["mp", "cum_mp", "prev_mp"]:
    if c in r27: r27[c] = r27[c] * scale
r27["p_nba_early"] = cal.predict_proba(np.c_[lg(models["logistic"].predict_proba(r27[FEATS])[:, 1]),
                                             lg(models["boosting"].predict_proba(r27[FEATS])[:, 1])])[:, 1]
r27["mp_actual"] = r27.mp / scale
r27.to_pickle(f"{OUT}/rookies_2027.pkl")
print("rookies scored", len(r27), "games so far max", maxg)

# ---- mid-season refresh: every not-yet-star (years 2-11) on 2026-27 games so far
a27 = df[(df.season == 2027) & (df.experience.between(2, 12)) & (df.mp >= 100) &
         (df.first_star.isna() | (df.first_star > 2026))].copy()
mp27 = a27.mp.copy()
scale = SCALE[a27.index]
a27["mp"] = mp27 * scale
if "cum_mp" in a27: a27["cum_mp"] = a27.cum_mp - mp27 + mp27 * scale
if "prev_mp" in a27: pass
a27["p_2027"] = cal.predict_proba(np.c_[lg(models["logistic"].predict_proba(a27[FEATS])[:, 1]),
                                        lg(models["boosting"].predict_proba(a27[FEATS])[:, 1])])[:, 1]
a27["mp_actual"] = mp27
a27.to_pickle(f"{OUT}/all_2027.pkl")
print("mid-season scored", len(a27))
cur.to_pickle(f"{OUT}/cur_full.pkl"); lab.to_pickle(f"{OUT}/lab_full.pkl")
keep = ["player", "team", "pos", "age", "experience", "overall_pick", "g", "mpg", "bpm", "d_bpm",
        "usg_percent", "ts_percent", "ws_48", "star_prob", "late_bloomer_watch"]
cur = cur.sort_values("star_prob", ascending=False)[keep]
cur.to_csv(f"{OUT}/scores_2026.csv", index=False)
hits.to_csv(f"{OUT}/backtest_by_season.csv")
lb_players.to_csv(f"{OUT}/late_bloomers_backtest.csv")
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1, default=float)

# feature importance (logistic coefs)
coef = pd.Series(models["logistic"][-1].coef_[0], index=FEATS).sort_values()
coef.to_csv(f"{OUT}/logistic_coefs.csv")
print(cur.head(30).to_string())
print(cur[cur.late_bloomer_watch].head(15).to_string())
