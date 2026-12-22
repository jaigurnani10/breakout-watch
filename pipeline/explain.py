import json, numpy as np, pandas as pd
O="out3"
cur=pd.read_pickle(f"{O}/cur_full.pkl"); lab=pd.read_pickle(f"{O}/lab_full.pkl")
M=[("bpm_rel","overall impact (BPM)",1),("unast_fg_per100","self-created scoring",1),
   ("wing_vs_pos","length for his position",1),("age","youth for his experience",-1),("d_bpm","year-over-year improvement",1),
   ("usg_percent","offensive load (usage)",1),("ts_percent","scoring efficiency (TS%)",1),
   ("dbpm","defensive impact",1),("ast_percent","playmaking",1),("stl_percent","steals/disruption",1),
   ("blk_percent","rim protection",1),("mpg","minutes/role",1),("overall_pick","draft slot",-1)]
def bucket(e): return min(int(e),4)
lab=lab.assign(b=lab.experience.map(bucket)); cur=cur.assign(b=cur.experience.map(bucket))
def pct(col,val,b):
    ref=lab.loc[lab.b==b,col].dropna()
    return np.nan if pd.isna(val) or len(ref)==0 else (ref<val).mean()*100
ord_={1:"rookie",2:"2nd-year",3:"3rd-year",4:"veteran (yr 4+)"}
rows=[]
for _,r in cur.iterrows():
    ps={}
    for c,lbl,d in M:
        if c=="d_bpm" and r.experience==1: continue
        p=pct(c,r[c],r.b)
        if pd.isna(p): continue
        ps[c]=(p if d==1 else 100-p,lbl)
    s=sorted(ps.items(),key=lambda x:-x[1][0])
    good=[f"{l}: top {max(1,round(100-p))}%" for c,(p,l) in s if p>=80 and c not in("mpg","overall_pick")][:3]
    bad=[f"{l}: bottom {max(1,round(p))}%" for c,(p,l) in s[::-1] if p<=25 and c in("unast_fg_per100","bpm_rel","wing_vs_pos","ts_percent","d_bpm","usg_percent","dbpm")][:1]
    rows.append(dict(pid=r.player_id,player=r.player,team=r.team,pos=r.pos,age=int(r.age),exp=int(r.experience),
        pick=None if r.overall_pick>60 else int(r.overall_pick),prob=round(float(r.star_prob),3),
        bpm=None if pd.isna(r.bpm) else float(r.bpm),usg=None if pd.isna(r.usg_percent) else float(r.usg_percent),
        unast=None if pd.isna(r.unast_fg_per100) else round(float(r.unast_fg_per100),1),
        wing=None if pd.isna(r.wingspan) else float(r.wingspan),ht=None if pd.isna(r.ht_in_in) else float(r.ht_in_in),
        mpg=round(float(r.mpg),1),peer=ord_[r.b],strengths=good,concern=bad))
P=pd.DataFrame(rows).sort_values("prob",ascending=False).reset_index(drop=True); P["rank"]=P.index+1
# disagreement with draft slot: players in years 1-4, drafted
y=P[(P.exp<=4)&P.pick.notna()].copy()
y["model_rank"]=y.prob.rank(ascending=False); y["pick_rank"]=y.pick.rank()
y["gap"]=y.pick_rank-y.model_rank
higher=y[y.gap>0].sort_values("gap",ascending=False).head(6); lower=y[(y.gap<0)&(y.pick<=10)].sort_values("gap").head(6)
lb=pd.read_csv(f"{O}/late_bloomers_backtest.csv"); bt=pd.read_csv(f"{O}/backtest_by_season.csv")
m=json.load(open(f"{O}/metrics.json")); ab=pd.read_csv(f"{O}/ablation.csv").rename(columns={"Unnamed: 0":"v"})
out=dict(players=P.to_dict("records"),higher=higher[["player","pick","model_rank","prob"]].to_dict("records"),
  lower=lower[["player","pick","model_rank","prob"]].to_dict("records"),
  late_hist=lb.to_dict("records"),backtest=bt.to_dict("records"),metrics=m)
json.dump(out,open(f"{O}/page_data.json","w"),default=lambda x:None if pd.isna(x) else x)
print(P.head(12)[["rank","player","prob","strengths","concern"]].to_string())
print(higher[["player","pick","model_rank","prob"]]); print(lower[["player","pick","model_rank","prob"]])
print(lb.sort_values("best_rank").to_string()); print(len(P))
