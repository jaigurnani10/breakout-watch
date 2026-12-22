import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
D="Data_fresh"
r=pd.read_pickle("out3/rookies_2027.pkl"); lab=pd.read_pickle("out3/lab_full.pkl")
cs=pd.read_pickle("out3/college_scores_2026.pkl")
dr=pd.read_csv(f"{D}/Draft Pick History.csv"); dr=dr[dr.lg=="NBA"]
car=pd.read_csv(f"{D}/Player Career Info.csv")[["player_id","birth_date"]]
dr=dr.merge(car,on="player_id",how="left"); dr["age_draft"]=dr.season-pd.to_datetime(dr.birth_date,errors="coerce").dt.year
asg=pd.read_csv(f"{D}/All-Star Selections.csv"); eos=pd.read_csv(f"{D}/End of Season Teams.csv")
fs=pd.concat([asg[asg.lg=="NBA"][["player_id","season"]],eos[(eos.lg=="NBA")&(eos.type=="All-NBA")][["player_id","season"]]]).groupby("player_id").season.min()
tr=dr[(dr.season>=2005)&(dr.season<=2018)].dropna(subset=["age_draft"]).copy()
tr["y"]=tr.player_id.map(fs).le(tr.season+8).astype(int)
X=lambda d: np.c_[np.log(d.overall_pick.clip(upper=61)),d.age_draft]
prior=LogisticRegression().fit(X(tr),tr.y)
# a star within 8 years -> convert to "within next 4 seasons" scale used elsewhere: use same 4-yr horizon instead
tr["y4"]=tr.player_id.map(fs).le(tr.season+4).astype(int)
prior4=LogisticRegression().fit(X(tr),tr.y4)
r=r.merge(dr[["player_id","age_draft"]],on="player_id",how="left")
r["age_draft"]=r.age_draft.fillna(r.age)
r["p_prior"]=prior4.predict_proba(X(r.assign(overall_pick=r.overall_pick.fillna(61))))[:,1]
lg=lambda p: np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
r["w_nba"]=r.mp_actual/(r.mp_actual+1000)
r["prob"]=1/(1+np.exp(-(r.w_nba*lg(r.p_nba_early)+(1-r.w_nba)*lg(r.p_prior))))
r=r.merge(cs[["player_id","team_display_name","pts40","reb40","ast40","ts"]].rename(columns={"team_display_name":"college"}),on="player_id",how="left")
# reasons vs past rookies
M=[("bpm_rel","overall impact (BPM)",1),("unast_fg_per100","self-created scoring",1),("wing_vs_pos","length for his position",1),
   ("age","youth for his experience",-1),("usg_percent","offensive load (usage)",1),("ts_percent","scoring efficiency (TS%)",1),
   ("dbpm","defensive impact",1),("ast_percent","playmaking",1),("stl_percent","steals/disruption",1),("blk_percent","rim protection",1)]
ref=lab[lab.experience==1]
rows=[]
for _,x in r.sort_values("prob",ascending=False).iterrows():
    ps=[]
    for c,l,d in M:
        if c not in x or pd.isna(x[c]): continue
        p=(ref[c].dropna()<x[c]).mean()*100; p=p if d==1 else 100-p; ps.append((p,l,c))
    ps.sort(reverse=True)
    good=[f"{l}: top {max(1,round(100-p))}%" for p,l,c in ps if p>=80][:3]
    bad=[f"{l}: bottom {max(1,round(p))}%" for p,l,c in ps[::-1] if p<=25 and c in("unast_fg_per100","bpm_rel","wing_vs_pos","ts_percent","usg_percent","dbpm")][:1]
    rows.append(dict(pid=x.player_id,player=x.player,team=x.team,pos=x.pos,age=int(x.age),exp=1,pick=None if pd.isna(x.overall_pick) or x.overall_pick>60 else int(x.overall_pick),
        g=int(x.g),mp=int(x.mp_actual),prob=round(float(x.prob),3),p_prior=round(float(x.p_prior),3),p_nba=round(float(x.p_nba_early),3),
        w_nba=round(float(x.w_nba),2),college=None if pd.isna(x.college) else x.college,
        coll=None if pd.isna(x.pts40) else dict(pts40=round(x.pts40,1),reb40=round(x.reb40,1),ast40=round(x.ast40,1),ts=round(x.ts,3)),
        strengths=good,concern=bad,rookie=True,season=2027))
d=json.load(open("out3/page_data.json")); d["rookies"]=rows
d["college_test"]=pd.read_csv("out3/college_backtest.csv").to_dict("records") if False else None
json.dump(d,open("out3/page_data.json","w"),default=lambda v:None)
print(pd.DataFrame(rows)[["player","pick","g","mp","p_prior","p_nba","w_nba","prob","college"]].head(15).to_string())
