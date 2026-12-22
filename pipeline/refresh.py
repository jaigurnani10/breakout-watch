import json, numpy as np, pandas as pd
d=json.load(open("out3/page_data.json"))
a=pd.read_pickle("out3/all_2027.pkl").set_index("player_id")
lg=lambda p: np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
for p in d["players"]:
    p["prob_prev"]=p["prob"]
    if p["pid"] in a.index:
        x=a.loc[p["pid"]]; w=x.mp_actual/(x.mp_actual+1500)
        p["prob"]=round(float(1/(1+np.exp(-(w*lg(x.p_2027)+(1-w)*lg(p["prob_prev"]))))),3)
        p.update(g27=int(x.g),mp27=int(x.mp_actual),bpm27=float(x.bpm),team=str(x.team) if str(x.team)!="nan" else p["team"])
    else:
        p.update(g27=0,mp27=0,note="little or no 2026–27 playing time yet")
    p["chg"]=round(p["prob"]-p["prob_prev"],3)
have={p["pid"] for p in d["players"]}
for pid,x in a[~a.index.isin(have)&(a.p_2027>=0.03)].iterrows():
    d["players"].append(dict(pid=pid,player=x.player,team=x.team,pos=x.pos,age=int(x.age),exp=int(x.experience)-1,pick=None if pd.isna(x.overall_pick) or x.overall_pick>60 else int(x.overall_pick),
        prob=round(float(x.p_2027),3),prob_prev=None,chg=None,g27=int(x.g),mp27=int(x.mp_actual),bpm27=float(x.bpm),strengths=[],concern=[],peer="",new=True,
        note="new to the list: scored on 2026–27 games only"))
d["players"].sort(key=lambda p:-p["prob"])
for i,p in enumerate(d["players"]): p["rank"]=i+1
m=[p for p in d["players"] if p.get("chg") is not None and p["mp27"]>=300]
d["risers"]=[dict(player=p["player"],team=p["team"],prev=p["prob_prev"],now=p["prob"],chg=p["chg"],g=p["g27"],mp=p["mp27"],bpm=p["bpm27"]) for p in sorted(m,key=lambda p:-p["chg"])[:10]]
d["fallers"]=[dict(player=p["player"],team=p["team"],prev=p["prob_prev"],now=p["prob"],chg=p["chg"],g=p["g27"],mp=p["mp27"],bpm=p["bpm27"]) for p in sorted(m,key=lambda p:p["chg"])[:10]]
# late picks the model caught (backtest 2013-2022)
b=pd.read_pickle("out3/backtest_rows.pkl"); s=b[b.y==1].sort_values("season")
g=s.groupby("player").agg(pick=("overall_pick","first"),first_star=("first_star","first"),best=("rank_in_season","min"),
    flagged=("rank_in_season",lambda r:int((r<=30).sum())))
lp=g[(g.pick>=15)&(g.flagged>0)].sort_values("best")
d["late_picks"]=[dict(player=n,pick=None if r.pick>60 else int(r.pick),first_star=int(r.first_star),best=int(r.best),flagged=int(r.flagged)) for n,r in lp.iterrows()]
import os
_m=json.load(open("fresh/meta.json")) if os.path.exists("fresh/meta.json") else {}
d["version"]=_m.get("version","2026-12-21"); d["data_through"]=_m.get("data_through","2026-12-20")
json.dump(d,open("out3/page_data.json","w"),default=lambda v:None)
print(len(d["players"]), [ (r["player"],r["chg"]) for r in d["risers"][:5]], [(r["player"],r["chg"]) for r in d["fallers"][:5]], len(d["late_picks"]))
