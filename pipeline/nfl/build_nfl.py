"""NFL star model: chance a player makes his first AP All-Pro team (first or second team)
in the next three All-Pro votes, starting with the vote on the season just played.

Inputs (folder in NFL_RAW, all from nflverse except allpro.csv):
  players.csv, combine.csv, snap_counts_YYYY.csv (2013+), stats_player_reg_YYYY.csv
  data/nfl/allpro.csv (Pro-Football-Reference, AP first and second teams)
Outputs to the work folder: nfl_out/*.pkl, nfl_out/metrics.json
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW = os.environ["NFL_RAW"]
ALLPRO = os.environ.get("NFL_ALLPRO", "data/nfl/allpro.csv")
OUT = sys.argv[1] if len(sys.argv) > 1 else "nfl_out"
CUR = int(os.environ.get("NFL_SEASON", "2026"))     # season being played
FIRST = 2013                                       # first season with snap counts
START = int(os.environ.get("NFL_START", "2001"))   # earliest season used (box stats + depth charts before 2013)
AP_FIRST = int(pd.read_csv(ALLPRO).season.min()) if os.path.exists(ALLPRO) else 2003   # All-Pro history starts here (1991)
H = 3                                              # horizon in seasons
# In season, the window is this season's vote and the next two (S..S+2). Once this season's All-Pro teams are in
# the data (January), the site rolls over: the window becomes the next three votes (S+1..S+3), scored on last season's stats.
OFF = int(os.path.exists(ALLPRO) and CUR in set(pd.read_csv(ALLPRO).season))
LAST_LABELED = CUR - H - OFF                       # window fully voted on by the latest vote
os.makedirs(OUT, exist_ok=True)
GROUPS = ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB"]
CLIP = float(os.environ.get("NFL_CLIP", "8"))            # let historic seasons count fully
NO_TKL = os.environ.get("NFL_NO_TACKLES", "1") == "1"   # tackle counts mostly reflect bad defenses
RANKF = os.environ.get("NFL_RANKFEAT", "1") == "1"      # where he ranks at his position this season
FAST = os.environ.get("NFL_FAST") == "1"
ADV = os.environ.get("NFL_ADV") == "1"
PB = os.environ.get("NFL_PB", "1") == "1"
PB_THIS = os.environ.get("NFL_PB_THIS", "1") == "1"
WIN = os.environ.get("NFL_WIN", "1") == "1"
FADE = os.environ.get("NFL_FADE", "1") == "1"
INJ = True                                   # injured-reserve status is always read, for the site
INJF = os.environ.get("NFL_INJ", "0") == "1"  # as a model input: tested Dec 2026, no gain (season totals already show missed games)
CALM = os.environ.get("NFL_CAL", "test")   # "test" (kept): calibrate on test seasons; "oof" tested, calibrated worse
HGB_ITER = int(os.environ.get("NFL_HGB_ITER", "300")); HGB_LEAF = int(os.environ.get("NFL_HGB_LEAF", "40")); LR_C = float(os.environ.get("NFL_C", "0.3"))

# ---------------- players, draft, combine
pl = pd.read_csv(f"{RAW}/players.csv", low_memory=False)
pl = pl[pl.pfr_id.notna()].drop_duplicates("pfr_id")
pl["birth"] = pd.to_datetime(pl.birth_date, errors="coerce")
cb = pd.read_csv(f"{RAW}/combine.csv")
cb = cb[cb.pfr_id.notna()].drop_duplicates("pfr_id")
def inches(s):
    try:
        f, i = str(s).split("-"); return int(f) * 12 + int(i)
    except Exception:
        return np.nan
cb["ht_in"] = cb.ht.map(inches)

# ---------------- snaps (regular season)
sn = pd.concat([pd.read_csv(f"{RAW}/snap_counts_{y}.csv") for y in range(FIRST, CUR + 1)
                if os.path.exists(f"{RAW}/snap_counts_{y}.csv")])
sn = sn[sn.game_type == "REG"]
tg = sn.groupby(["season", "team"]).game_id.nunique().rename("team_games").reset_index()
sn["snaps"] = sn.offense_snaps + sn.defense_snaps
sn["main_pct"] = np.where(sn.offense_snaps >= sn.defense_snaps, sn.offense_pct, sn.defense_pct)
g = sn[sn.snaps > 0].sort_values("week").groupby(["pfr_player_id", "season"])
S = g.agg(player=("player", "last"), team=("team", "last"), snap_pos=("position", lambda x: x.mode().iat[0]),
          games=("game_id", "nunique"), off=("offense_snaps", "sum"), dfn=("defense_snaps", "sum"),
          st=("st_snaps", "sum"), share=("main_pct", "mean"), starts=("main_pct", lambda x: int((x >= .6).sum()))).reset_index()
S = S.rename(columns={"pfr_player_id": "pfr_id"}).merge(tg, on=["season", "team"], how="left")
S["team_games"] = S.team_games.fillna(S.groupby("season").team_games.transform("max"))
S["snaps"] = S.off + S.dfn
S["snaps_pg"] = S.snaps / S.team_games
S["games_frac"] = S.games / S.team_games
S["start_frac"] = S.starts / S.team_games
S["snap_era"] = 1

# ---------------- before 2013: no snap counts, so starts come from weekly depth charts
if START < FIRST:
    gs = pl[["gsis_id", "pfr_id"]].dropna().drop_duplicates("gsis_id").set_index("gsis_id").pfr_id
    pre = []
    for y in range(START, FIRST):
        p = f"{RAW}/depth_charts_{y}.csv"
        if not os.path.exists(p):
            continue
        dc = pd.read_csv(p, low_memory=False)
        dc = dc[(dc.game_type == "REG") & dc.formation.isin(["Offense", "Defense"])]
        tw = dc.groupby("club_code").week.nunique().rename("team_games")
        st1 = dc[dc.depth_team == 1].drop_duplicates(["gsis_id", "week"])
        g1 = st1.groupby("gsis_id").agg(team=("club_code", "last"), snap_pos=("position", lambda x: x.mode().iat[0]),
                                        starts=("week", "nunique"), player=("full_name", "last")).reset_index()
        g1["season"] = y
        g1["team_games"] = g1.team.map(tw).fillna(16)
        g1["pfr_id"] = g1.gsis_id.map(gs)
        pre.append(g1.dropna(subset=["pfr_id"]))
    if pre:
        P0 = pd.concat(pre).drop(columns="gsis_id")
        P0["start_frac"] = P0.starts / P0.team_games
        P0["share"] = (0.25 + 0.7 * P0.start_frac).clip(upper=1)      # proxy: starters play most snaps
        P0["snaps_pg"] = P0.share * 62
        P0["snap_era"] = 0
        S = pd.concat([S, P0], ignore_index=True)

# ---------------- box stats (regular season), keyed by gsis id
st = pd.concat([pd.read_csv(f"{RAW}/stats_player_reg_{y}.csv", low_memory=False) for y in range(START, CUR + 1)
                if os.path.exists(f"{RAW}/stats_player_reg_{y}.csv")])
st = st.merge(pl[["gsis_id", "pfr_id"]], left_on="player_id", right_on="gsis_id", how="inner")
num = st.select_dtypes("number").columns.difference(["season", "games"])
sg = st.groupby(["pfr_id", "season"]).agg(stat_games=("games", "max"), stat_team=("recent_team", "last"),
                                          stat_pos=("position", "last"), stat_name=("player_display_name", "last")).reset_index()
st = st.groupby(["pfr_id", "season"])[list(num)].sum(min_count=1).reset_index()
if START < FIRST:
    # rotational players before 2013 who never started but played real games
    have = set(zip(S.pfr_id, S.season))
    ex = sg[(sg.season < FIRST) & (sg.stat_games >= 8) & ~pd.Series(list(zip(sg.pfr_id, sg.season))).isin(have).values]
    ex = ex.assign(team=ex.stat_team, snap_pos=ex.stat_pos, player=ex.stat_name, starts=0, team_games=16.0,
                   start_frac=0.0, share=0.3, snaps_pg=0.3 * 62, snap_era=0)
    S = pd.concat([S, ex[["pfr_id", "season", "team", "snap_pos", "player", "starts", "team_games", "start_frac", "share", "snaps_pg", "snap_era"]]], ignore_index=True)
    S = S.merge(sg[["pfr_id", "season", "stat_games"]], on=["pfr_id", "season"], how="left")
    pre = S.snap_era == 0
    S.loc[pre, "games"] = np.maximum(S.loc[pre, "starts"], S.loc[pre, "stat_games"].fillna(0))
    S.loc[pre, "games_frac"] = S.loc[pre, "games"] / S.loc[pre, "team_games"]
    S.loc[pre, "snaps"] = S.loc[pre, "starts"] * 60 + (S.loc[pre, "games"] - S.loc[pre, "starts"]).clip(lower=0) * 15
    S = S.drop(columns="stat_games")
df = S.merge(st, on=["pfr_id", "season"], how="left")
df = df.merge(pl[["pfr_id", "display_name", "position_group", "position", "birth", "rookie_season", "draft_year",
                  "draft_round", "draft_pick", "height", "weight", "college_name"]], on="pfr_id", how="left")

# position group: nflverse group, else from the snap position
SNAPG = {"QB": "QB", "RB": "RB", "FB": None, "WR": "WR", "TE": "TE", "T": "OL", "G": "OL", "C": "OL", "OL": "OL", "C/G": "OL",
         "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
         "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB"}
df["grp"] = df.position_group.where(df.position_group.isin(GROUPS), df.snap_pos.map(SNAPG))
df.loc[df.snap_pos.isin(["FB", "K", "P", "LS"]), "grp"] = None
df = df[df.grp.isin(GROUPS)].copy()

# experience and age
first_seen = S.groupby("pfr_id").season.min()
df["rookie"] = df.rookie_season.fillna(df.draft_year).fillna(df.pfr_id.map(first_seen))
df.loc[df.rookie > df.season, "rookie"] = df.pfr_id.map(first_seen)
df["exp"] = (df.season - df.rookie + 1).clip(lower=1)
df["age"] = (pd.to_datetime(df.season.astype(str) + "-09-01") - df.birth).dt.days / 365.25
df["pick"] = np.where(df.draft_pick.notna(), df.draft_pick, 300.0)
df["log_pick"] = np.log(df.pick)
df["undrafted"] = df.draft_pick.isna().astype(int)
df = df.merge(cb[["pfr_id", "forty", "vertical", "broad_jump", "cone", "shuttle", "bench", "ht_in", "wt"]], on="pfr_id", how="left")
df["ht_in"] = df.ht_in.fillna(df.height); df["wt"] = df.wt.fillna(df.weight)

# per-game production (counting stats over games played)
G = df.games.clip(lower=1)
z = lambda c: df[c].fillna(0) if c in df else 0
dropbacks = z("attempts") + z("sacks_suffered")
df["qb_epa_db"] = z("passing_epa") / dropbacks.replace(0, np.nan)
df["qb_ypa"] = z("passing_yards") / z("attempts").replace(0, np.nan)
df["qb_td_rate"] = z("passing_tds") / z("attempts").replace(0, np.nan)
df["qb_int_rate"] = z("passing_interceptions") / z("attempts").replace(0, np.nan)
df["qb_sack_rate"] = z("sacks_suffered") / dropbacks.replace(0, np.nan)
df["qb_cpoe"] = df.get("passing_cpoe")
df["db_pg"] = dropbacks / G
df["rush_ypg"] = z("rushing_yards") / G
df["carries_pg"] = z("carries") / G
df["rush_epa_c"] = z("rushing_epa") / z("carries").replace(0, np.nan)
df["ypc"] = z("rushing_yards") / z("carries").replace(0, np.nan)
df["tgt_pg"] = z("targets") / G
df["rec_ypg"] = z("receiving_yards") / G
df["yds_tgt"] = z("receiving_yards") / z("targets").replace(0, np.nan)
df["rec_epa_t"] = z("receiving_epa") / z("targets").replace(0, np.nan)
df["td_pg"] = (z("rushing_tds") + z("receiving_tds")) / G
df["scrim_ypg"] = (z("rushing_yards") + z("receiving_yards")) / G
for c in ["target_share", "air_yards_share", "wopr"]:
    df[c] = df.get(c) / G if c in df else np.nan      # season sums of weekly shares -> per game
df["sacks_pg"] = z("def_sacks") / G
df["qbh_pg"] = z("def_qb_hits") / G
df["tfl_pg"] = z("def_tackles_for_loss") / G
df["tkl_pg"] = (z("def_tackles_solo") + 0.5 * z("def_tackle_assists")) / G
df["int_pg"] = z("def_interceptions") / G
df["pd_pg"] = z("def_pass_defended") / G
df["ff_pg"] = z("def_fumbles_forced") / G
df["pen_pg"] = z("penalties") / G
df["pass_rush"] = df.sacks_pg + 0.5 * df.qbh_pg

# PFR advanced stats (2018 on): pressures, coverage allowed, yards after contact/catch, accuracy
if ADV:
    def adv(name, cols):
        p = f"{RAW}/advstats_season_{name}.csv"
        if not os.path.exists(p):
            return None
        a = pd.read_csv(p).dropna(subset=["pfr_id"])
        gcol = "g" if "g" in a else None
        if gcol: a = a.sort_values(gcol).drop_duplicates(["pfr_id", "season"], keep="last")
        else: a = a.drop_duplicates(["pfr_id", "season"], keep="last")
        return a[["pfr_id", "season"] + cols + ([gcol] if gcol else [])].rename(columns={gcol: f"g_{name}"} if gcol else {})
    for nm, cols in (("def", ["prss", "hrry", "rat", "yds_tgt", "m_tkl_percent", "tgt"]), ("rec", ["yac_r", "brk_tkl", "drop_percent"]),
                     ("rush", ["yac_att", "brk_tkl", "att"]), ("pass", ["on_tgt_pct", "bad_throw_pct"])):
        a = adv(nm, cols)
        if a is not None:
            df = df.merge(a.rename(columns={c: f"{nm}_{c}" for c in cols}), on=["pfr_id", "season"], how="left")
    gd = df.get("g_def").clip(lower=1)
    df["prss_pg"] = df.def_prss / gd
    df["cov_rat_neg"] = -df.def_rat.where(df.def_tgt >= 20)
    df["cov_ydt_neg"] = -df.def_yds_tgt.where(df.def_tgt >= 20)
    df["mtkl_neg"] = -df.def_m_tkl_percent.astype(str).str.rstrip("%").replace("nan", np.nan).astype(float)
    df["yac_r"] = df.rec_yac_r; df["brk_rec_pg"] = df.rec_brk_tkl / df.get("g_rec").clip(lower=1)
    df["drop_neg"] = -df.rec_drop_percent.astype(str).str.rstrip("%").replace("nan", np.nan).astype(float)
    df["yaco_att"] = df.rush_yac_att; df["brk_att"] = df.rush_brk_tkl / df.rush_att.replace(0, np.nan)
    df["on_tgt"] = df.pass_on_tgt_pct; df["bad_neg"] = -df.pass_bad_throw_pct
PROD = {"QB": ["qb_epa_db", "qb_cpoe", "qb_ypa", "qb_td_rate", "qb_int_rate", "qb_sack_rate", "db_pg", "rush_ypg"],
        "RB": ["scrim_ypg", "carries_pg", "rush_epa_c", "ypc", "tgt_pg", "td_pg"],
        "WR": ["tgt_pg", "rec_ypg", "yds_tgt", "rec_epa_t", "td_pg", "target_share", "air_yards_share", "wopr"],
        "TE": ["tgt_pg", "rec_ypg", "yds_tgt", "rec_epa_t", "td_pg", "target_share"],
        "OL": ["pen_pg"],
        "DL": ["pass_rush", "sacks_pg", "qbh_pg", "tfl_pg", "tkl_pg", "ff_pg"],
        "LB": ["pass_rush", "tfl_pg", "tkl_pg", "pd_pg", "int_pg", "ff_pg"],
        "DB": ["int_pg", "pd_pg", "tkl_pg", "tfl_pg", "ff_pg"]}
if ADV:
    for g, extra in {"QB": ["on_tgt", "bad_neg"], "RB": ["yaco_att", "brk_att"], "WR": ["yac_r", "brk_rec_pg", "drop_neg"],
                     "TE": ["yac_r", "brk_rec_pg", "drop_neg"], "DL": ["prss_pg"], "LB": ["prss_pg", "mtkl_neg", "cov_rat_neg"],
                     "DB": ["cov_rat_neg", "cov_ydt_neg", "mtkl_neg"]}.items():
        PROD[g] = PROD[g] + extra
if NO_TKL:
    for g in ("LB", "DB"):
        PROD[g] = [c for c in PROD[g] if c != "tkl_pg"]
ATH = ["forty", "vertical", "broad_jump", "cone", "shuttle", "bench", "ht_in", "wt"]

# within position group and season: production as z-scores among players with real snaps;
# athletic testing as z within group (all years)
base = df.snaps_pg >= 15
for gname, cols in PROD.items():
    m = df.grp == gname
    for c in cols:
        ref = df[m & base].groupby("season")[c].agg(["mean", "std"])
        mu, sd = df.loc[m, "season"].map(ref["mean"]), df.loc[m, "season"].map(ref["std"]).replace(0, np.nan)
        df.loc[m, f"{gname}_{c}"] = ((df.loc[m, c] - mu) / sd).clip(-CLIP, CLIP)
df["db_prod"] = df.int_pg.fillna(0) * 2 + df.pd_pg.fillna(0)
df["qb_prod"] = df.qb_epa_db.fillna(-1) * df.db_pg.fillna(0)
MAIN = {"QB": "qb_prod", "RB": "scrim_ypg", "WR": "rec_ypg", "TE": "rec_ypg", "DL": "pass_rush", "LB": "pass_rush", "DB": "db_prod"}
reg = (df.snaps_pg >= 20) & (df.games_frac >= 0.5)
df["pos_rank"] = np.nan
for gname, c in MAIN.items():
    m = (df.grp == gname) & reg
    df.loc[m, "pos_rank"] = df[m].groupby("season")[c].rank(ascending=False, method="min")
df["pos_top1"] = (df.pos_rank == 1).astype(int)
df["pos_top3"] = (df.pos_rank <= 3).astype(int)
df["pos_top10"] = (df.pos_rank <= 10).astype(int)
df["pos_rank_log"] = -np.log(df.pos_rank.fillna(200))
for c in ATH:
    ref = df.groupby("grp")[c].agg(["mean", "std"])
    df[f"z_{c}"] = ((df[c] - df.grp.map(ref["mean"])) / df.grp.map(ref["std"])).clip(-4, 4)
for gname in GROUPS:
    df[f"is_{gname}"] = (df.grp == gname).astype(int)

# year-over-year change in role
df = df.sort_values(["pfr_id", "season"])
prev = df.groupby("pfr_id")[["season", "share", "snaps_pg"]].shift(1)
ok = prev.season == df.season - 1
df["prev_share"] = np.where(ok, prev.share, np.nan)
df["d_share"] = df.share - df.prev_share
df["prev_snaps_pg"] = np.where(ok, prev.snaps_pg, np.nan)
df["cum_seasons_start"] = df.groupby("pfr_id").start_frac.cumsum()

# ---------------- team results: voters reward winning teams, especially at quarterback
GF = f"{RAW}/games.csv"
if WIN and os.path.exists(GF):
    gm = pd.read_csv(GF)
    gm = gm[(gm.game_type == "REG") & gm.result.notna()]
    h = gm.assign(team=gm.home_team, pf=gm.home_score, pa=gm.away_score)
    a_ = gm.assign(team=gm.away_team, pf=gm.away_score, pa=gm.home_score)
    tg_ = pd.concat([h, a_])[["season", "team", "pf", "pa"]]
    tg_["w"] = np.where(tg_.pf > tg_.pa, 1.0, np.where(tg_.pf == tg_.pa, 0.5, 0.0))
    rec = tg_.groupby(["season", "team"]).agg(win_pct=("w", "mean"), pdiff_pg=("pf", "mean"), pa_pg=("pa", "mean")).reset_index()
    rec["pdiff_pg"] = rec.pdiff_pg - rec.pa_pg
    df = df.merge(rec[["season", "team", "win_pct", "pdiff_pg"]], on=["season", "team"], how="left")
    df["qb_win"] = np.where(df.grp == "QB", df.win_pct - 0.5, 0.0)
    df["qb_pdiff"] = np.where(df.grp == "QB", df.pdiff_pg, 0.0)
else:
    WIN = False
# draft slot matters for young players and fades out by year 4, once a player has proven himself
fade = ((4 - df.exp) / 3).clip(0, 1)
df["log_pick_fade"] = (df.log_pick - np.log(32)) * fade
df["undrafted_fade"] = df.undrafted * fade

# ---------------- injuries: weekly rosters (2002+) show who is on injured reserve / PUP ("RES") at the latest week
if INJ:
    rws = []
    for y in range(START, CUR + 1):
        f = f"{RAW}/roster_weekly_{y}.csv"
        if not os.path.exists(f): continue
        r = pd.read_csv(f, usecols=["season", "week", "game_type", "status", "pfr_id"], low_memory=False)
        r = r[(r.game_type == "REG") & r.pfr_id.notna()]
        last = r.week.max()
        r = r[r.week > last - 4]
        g = r.assign(res=(r.status == "RES").astype(float)).groupby("pfr_id")
        out = pd.DataFrame({"res_end": g.apply(lambda t: float(t.loc[t.week.idxmax(), "res"]), include_groups=False), "res_last4": g.res.mean()})
        out["season"] = y; rws.append(out.reset_index())
    if rws:
        inj = pd.concat(rws)
        df = df.merge(inj, on=["season", "pfr_id"], how="left")
        have_inj = set(inj.season)
        for c in ["res_end", "res_last4"]:
            df.loc[df.season.isin(have_inj) & df[c].isna(), c] = 0.0
    else:
        INJ = False

# ---------------- Pro Bowl history (Pro-Football-Reference): earlier selections, and this season's
# (named in December, before the All-Pro vote in January)
PBF = os.environ.get("NFL_PROBOWL", os.path.join(os.path.dirname(ALLPRO), "probowl.csv"))
if PB and os.path.exists(PBF):
    pb = pd.read_csv(PBF)
    if "replacement" in pb: pb = pb[pb.replacement == 0]   # original selections only: replacements are often named after the All-Pro vote
    pbs = pb.groupby("pfr_id").season.apply(sorted).to_dict()
    df["pb_prior"] = [sum(1 for y in pbs.get(p, []) if y < s) for p, s in zip(df.pfr_id, df.season)]
    have = set(pb.season)
    df["pb_this"] = [(1.0 if s in pbs.get(p, []) else 0.0) if s in have else np.nan for p, s in zip(df.pfr_id, df.season)]
    df.loc[df.rookie < pb.season.min(), "pb_prior"] = np.nan   # career starts before the Pro Bowl history
    # Tested: past Pro Bowls alone didn't help; past + this season's picks clearly did (top-100 hit rate 54.6% -> 57.8%).
    # So the Pro Bowl features switch on only once this season's roster (named in late December) is in probowl.csv.
    if CUR not in have and os.environ.get("NFL_PB_FORCE") != "1":
        print("Pro Bowl for", CUR, "not in probowl.csv yet: Pro Bowl features off", flush=True); PB = False
else:
    PB = False

# ---------------- labels
ap = pd.read_csv(ALLPRO)
first_ap = ap.groupby("pfr_id").season.min()
df["first_ap"] = df.pfr_id.map(first_ap)
df["not_yet"] = df.first_ap.isna() | (df.first_ap >= df.season + OFF)      # no All-Pro before the window starts
df["y"] = ((df.first_ap >= df.season + OFF) & (df.first_ap <= df.season + OFF + H - 1)).astype(int)   # the three votes in the window

prodcols = [f"{g}_{c}" for g, cs in PROD.items() for c in cs]
FEATS = (["age", "exp"] + (["log_pick_fade", "undrafted_fade"] if FADE else ["log_pick", "undrafted"]) + (["win_pct", "pdiff_pg", "qb_win", "qb_pdiff"] if WIN else []) + ["snap_era", "share", "snaps_pg", "games_frac", "start_frac", "prev_share", "d_share",
          "cum_seasons_start"] + (["res_end", "res_last4"] if (INJ and INJF) else []) + (["pos_top1", "pos_top3", "pos_top10", "pos_rank_log"] if RANKF else []) + ((["pb_prior"] + (["pb_this"] if PB_THIS else [])) if PB else []) + [f"z_{c}" for c in ATH] + [f"is_{g}" for g in GROUPS] + prodcols)
df["ap_known"] = (df.season >= max(AP_FIRST + 10, START)) | (df.rookie >= AP_FIRST)   # every All-Pro team of his career is in the data
elig = df.not_yet & df.exp.between(1, 11) & (df.snaps >= 150) & (df.season >= START) & df.ap_known
df.to_pickle(f"{OUT}/all.pkl")

def models():
    return {"logistic": make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler(),
                                      LogisticRegression(C=LR_C, max_iter=5000, class_weight="balanced")),
            "boosting": HistGradientBoostingClassifier(max_iter=HGB_ITER, learning_rate=0.04, max_leaf_nodes=12,
                                                       min_samples_leaf=HGB_LEAF, l2_regularization=1.0,
                                                       class_weight="balanced", random_state=0)}
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

lab = df[elig & (df.season <= LAST_LABELED)].copy()
SPLIT = LAST_LABELED - 5
tr, te = lab[lab.season <= SPLIT], lab[lab.season > SPLIT].copy()
FEATS = [f for f in FEATS if tr[f].notna().sum() >= 50]          # drop columns with almost no training data
print("features:", len(FEATS))
def oof_logits(frame, k=5):
    """Out-of-fold logits: each block of seasons scored by models trained on the other seasons."""
    seasons = np.array(sorted(frame.season.unique())); blocks = np.array_split(seasons, k)
    X_ = np.zeros((len(frame), 2))
    for bl in blocks:
        mk = frame.season.isin(bl).values
        ms = models()
        for m in ms.values(): m.fit(frame[~mk][FEATS], frame[~mk].y)
        X_[mk] = np.c_[lg(ms["logistic"].predict_proba(frame[mk][FEATS])[:, 1]), lg(ms["boosting"].predict_proba(frame[mk][FEATS])[:, 1])]
    return X_
M = models(); P = {}
for k, m in M.items():
    m.fit(tr[FEATS], tr.y); P[k] = m.predict_proba(te[FEATS])[:, 1]
X = np.c_[lg(P["logistic"]), lg(P["boosting"])]
if CALM == "oof":
    # calibrator learned from out-of-fold scores of the training seasons only (many more examples, test untouched)
    cal = LogisticRegression().fit(oof_logits(tr), tr.y)
    te["p"] = cal.predict_proba(X)[:, 1]
else:
    cal = LogisticRegression().fit(X, te.y)
    # honest calibration check: refit the calibrator leaving each test season out
    pc = np.zeros(len(te))
    for s in te.season.unique():
        mk = (te.season == s).values
        pc[mk] = LogisticRegression().fit(X[~mk], te.y.values[~mk]).predict_proba(X[mk])[:, 1]
    te["p"] = pc
te["rank"] = te.groupby("season").p.rank(ascending=False, method="min")
res = {"auc": roc_auc_score(te.y, te.p), "ap": average_precision_score(te.y, te.p),
       "auc_logistic": roc_auc_score(te.y, P["logistic"]), "auc_boosting": roc_auc_score(te.y, P["boosting"]),
       "auc_draft_pick": roc_auc_score(te.y, -te.pick), "auc_snap_share": roc_auc_score(te.y, te.share.fillna(0)),
       "top30": float((te[te.y == 1]["rank"] <= 30).mean()), "top50": float((te[te.y == 1]["rank"] <= 50).mean()), "top100": float((te[te.y == 1]["rank"] <= 100).mean()),
       "test_seasons": [int(SPLIT + 1), int(LAST_LABELED)], "train_through": int(SPLIT), "rows_test": int(len(te)),
       "stars_test": int(te.y.sum()), "per_season": int(te.groupby("season").size().mean())}
by_grp = te.groupby("grp").apply(lambda t: pd.Series({"n": len(t), "stars": int(t.y.sum()),
         "auc": roc_auc_score(t.y, t.p) if 0 < t.y.sum() < len(t) else np.nan}), include_groups=False)
res["by_group"] = {k: {kk: (None if pd.isna(vv) else float(vv)) for kk, vv in v.items()} for k, v in by_grp.to_dict("index").items()}
te[["pfr_id", "display_name", "grp", "season", "exp", "pick", "y", "p", "rank", "first_ap"]].to_pickle(f"{OUT}/backtest.pkl")
print(json.dumps(res, indent=1))

# ---------------- live model: all labeled seasons; score last full season and the current one
if CALM == "oof":                       # live calibrator: out-of-fold scores of every labeled season
    cal = LogisticRegression().fit(oof_logits(lab), lab.y)
for m in M.values():
    m.fit(lab[FEATS], lab.y)
def score(frame, ms=M):
    return cal.predict_proba(np.c_[lg(ms["logistic"].predict_proba(frame[FEATS])[:, 1]),
                                   lg(ms["boosting"].predict_proba(frame[FEATS])[:, 1])])[:, 1]
cur = df[elig & (df.season.isin([CUR - 1, CUR]))].copy()
cur["p"] = score(cur)
cur.to_pickle(f"{OUT}/current.pkl")
import pickle; pickle.dump(dict(models=M, cal=cal, feats=FEATS, prod=PROD), open(f"{OUT}/model.pkl", "wb"))

# history: what the model would have said at the end of each season, trained only on seasons whose
# outcome was known by then (season <= S - H)
import copy
hist = []
for s in ([] if FAST else range(LAST_LABELED, CUR + 1)):
    trs = df[elig & (df.season <= s - H)]
    ms = M if s - H >= LAST_LABELED else {k: copy.deepcopy(v).fit(trs[FEATS], trs.y) for k, v in models().items()}
    h = df[elig & (df.season == s)].copy(); h["p"] = score(h, ms)
    hist.append(h[["pfr_id", "display_name", "grp", "season", "exp", "pick", "p", "first_ap"]])
if hist: pd.concat(hist).to_pickle(f"{OUT}/history.pkl")
res["weeks"] = int(sn[sn.season == CUR].week.max())
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1)
# NFL first All-Pro timing (all players with a first All-Pro 2008+), for the young / late split
fa = df[df.season == df.first_ap][["pfr_id", "exp", "first_ap"]].drop_duplicates("pfr_id")
print("first All-Pro by career year:", fa.exp.value_counts().sort_index().to_dict())
