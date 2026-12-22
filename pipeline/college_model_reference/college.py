import re, unicodedata, glob, numpy as np, pandas as pd
D="Data_fresh"
H="hoopr/player_season_stats/parquet"
def norm(s):
    s=unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower()
    s=re.sub(r"\b(jr|sr|ii|iii|iv)\b","",s); return re.sub(r"[^a-z]","",s)
def load_season(f):
    d=pd.read_parquet(f, columns=["season","athlete_id","athlete_display_name","athlete_position_abbreviation","team_display_name","category","stat_name","display_value","value"])
    d=d.drop_duplicates(["athlete_id","team_display_name","stat_name","category"])
    tot=d[d.category=="totals"]; avg=d[d.category=="averages"]
    def piv(x): return x.pivot_table(index=["season","athlete_id","athlete_display_name","athlete_position_abbreviation","team_display_name"],columns="stat_name",values="value",aggfunc="first")
    t=piv(tot); a=piv(avg)
    disp=tot.pivot_table(index=["athlete_id","team_display_name"],columns="stat_name",values="display_value",aggfunc="first")
    out=t.join(a[[c for c in ["gamesPlayed","gamesStarted","avgMinutes","fieldGoalPct","threePointFieldGoalPct","freeThrowPct"] if c in a]],rsuffix="_a").reset_index()
    for k,col in [("fg","fieldGoalsMade-fieldGoalsAttempted"),("tp","threePointFieldGoalsMade-threePointFieldGoalsAttempted"),("ft","freeThrowsMade-freeThrowsAttempted")]:
        if col in disp:
            sp=disp[col].astype(str).str.split("-",expand=True)
            m=pd.DataFrame({k+"m":pd.to_numeric(sp[0],errors="coerce"),k+"a":pd.to_numeric(sp[1],errors="coerce")},index=disp.index).reset_index()
            out=out.merge(m,on=["athlete_id","team_display_name"],how="left")
    return out
frames=[load_season(f) for f in sorted(glob.glob(f"{H}/player_season_stats_20*.parquet"))]
c=pd.concat(frames,ignore_index=True)
c["min"]=c.avgMinutes*c.gamesPlayed
c=c[(c.gamesPlayed>=8)&(c["min"]>=150)]
p40=40/c["min"]
for s,n in [("points","pts40"),("totalRebounds","reb40"),("offensiveRebounds","orb40"),("assists","ast40"),("steals","stl40"),("blocks","blk40"),("turnovers","tov40"),("fouls","pf40")]:
    c[n]=c[s]*p40
c["fga40"]=c.fga*p40; c["tpa40"]=c.tpa*p40; c["fta40"]=c.fta*p40
c["ts"]=c.points/(2*(c.fga+0.44*c.fta)).replace(0,np.nan)
c["tpr"]=c.tpa/c.fga.replace(0,np.nan); c["ftr"]=c.fta/c.fga.replace(0,np.nan)
c["ft_pct"]=c.ftm/c.fta.replace(0,np.nan); c["tp_pct"]=c.tpm/c.tpa.replace(0,np.nan)
c["ast_tov"]=c.assists/c.turnovers.replace(0,np.nan)
c["stocks40"]=c.stl40+c.blk40
c["mpg"]=c.avgMinutes; c["start_share"]=c.gamesStarted/c.gamesPlayed
c["name"]=c.athlete_display_name.map(norm)
c=c.sort_values(["athlete_id","season"])
c["coll_year"]=c.groupby("athlete_id").cumcount()+1
for k in ["pts40","ts","ast40","stocks40"]:
    c["d_"+k]=c[k]-c.groupby("athlete_id")[k].shift(1)
c.to_pickle("out3/college_seasons.pkl")
print(c.shape, c.season.min(), c.season.max())
print(c[c.athlete_display_name.isin(["Darius Acuff Jr.","AJ Dybantsa","Cooper Flagg","Zion Williamson"])][["athlete_display_name","season","team_display_name","pts40","reb40","ast40","ts","coll_year"]])
