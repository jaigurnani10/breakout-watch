import os
import pandas as pd
import json,math,pandas as pd
d=json.load(open("out3/page_data.json"))
def clean(o):
    if isinstance(o,float) and (math.isnan(o) or math.isinf(o)): return None
    if isinstance(o,dict): return {k:clean(v) for k,v in o.items()}
    if isinstance(o,list): return [clean(v) for v in o]
    return o
d=clean(d)
ab=pd.read_csv("out3/ablation.csv").rename(columns={"Unnamed: 0":"v"}).set_index("v")
def delta(new,base): return float(round((ab.loc[new,"top30"]-ab.loc[base,"top30"])*100,1))
tests=[("Combine length (wingspan, reach)","combine-era: + combine","combine-era: stats only",True),
 ("Shot creation (unassisted scoring, shot mix)","modern: + shot creation","modern: current model",True),
 ("Height, weight, body type","+ physical","stats only",False),
 ("Team situation (strength, role, stars on roster)","+ situation","stats only",False),
 ("Offseason openings at his position","+ offseason opening","stats only",False),
 ("Play-by-play impact (on/off, fouls drawn)","modern: + play-by-play","modern: current model",False),
 ("Background (age at draft, path to NBA)","modern: + background","modern: current model",False),
 ("Games-missed history","modern: + health","modern: current model",False)]
d["tests"]=[dict(name=n,delta=delta(a,b),kept=k) for n,a,b,k in tests]
# star positions + "called it early" spotlight
a=pd.read_csv("Data_fresh/Advanced.csv"); a=a[(a.lg=="NBA")&a.mp.notna()]
a["p1"]=a.pos.astype(str).str.split("-").str[0]
pos=a.groupby(["player","p1"]).mp.sum().reset_index().sort_values("mp",ascending=False).drop_duplicates("player").set_index("player").p1.to_dict()
for st in d.get("stars",[]): st["pos"]=pos.get(st["player"])
b=pd.read_pickle("out3/backtest_rows.pkl"); s=b[b.y==1].sort_values("season")
A=pd.read_csv("Data_fresh/All-Star Selections.csv"); n_as=A[A.lg=="NBA"].groupby("player_id").size()
spot=[]
for pid,g in s.groupby("player_id"):
    if g.rank_in_season.min()>10: continue
    spot.append(dict(player=g.player.iloc[0],pick=None if g.overall_pick.iloc[0]>60 else int(g.overall_pick.iloc[0]),first_star=int(g.first_star.iloc[0]),
        allstar=int(n_as.get(pid,0)),best=int(g.rank_in_season.min()),tl=[dict(season=int(r.season),yr=int(r.experience),rank=int(r.rank_in_season)) for r in g.itertuples()]))
d["spot"]=spot
# draft year (or debut year for undrafted) for re-draft classes
DD="Data_fresh"
dh=pd.read_csv(f"{DD}/Draft Pick History.csv"); dh=dh[dh.lg=="NBA"].sort_values("season").drop_duplicates("player_id").set_index("player_id").season
ci=pd.read_csv(f"{DD}/Player Career Info.csv").set_index("player_id")["from"]
nm=pd.read_csv(f"{DD}/Player Career Info.csv").set_index("player")
for p in d["players"]+d.get("rookies",[]):
    pid=p.get("pid")
    p["dy"]=int(dh[pid]) if pid in dh.index else (int(ci[pid])-1 if pid in ci.index else None)
# already-stars by draft class 2022-2026 (not scored by the model)
fs_seas={}
for st in d.get("stars",[]):
    r1=[r for r in st["s"] if r[0]==1]
    name=st["player"]
    pid=nm.index.get_loc(name) if False else None
cid=pd.read_csv(f"{DD}/Player Career Info.csv")
starnames={st["player"] for st in d.get("stars",[])}
already=[]
for _,r in cid[cid.player.isin(starnames)].iterrows():
    y=int(dh[r.player_id]) if r.player_id in dh.index else int(r["from"])-1
    if 2022<=y<=2026:
        st=[x for x in d["stars"] if x["player"]==r.player][0]
        pk=pd.read_csv(f"{DD}/Draft Pick History.csv").query("player_id==@r.player_id and lg=='NBA'").overall_pick
        already.append(dict(player=r.player,dy=y,pick=int(pk.iloc[0]) if len(pk) else None,allstar=st["allstar"],allnba=st["allnba"]))
d["already"]=already
d=clean(d)
# chance-over-time: live-model scores for 2022-23..2025-26 (all out of sample) plus this season's blended score
_h=pd.read_pickle("out3/history.pkl")
_H={k:[[int(s),round(float(p),3)] for s,p in zip(g.season,g.p)] for k,g in _h.sort_values("season").groupby("player_id")}
for p in d["players"]:
    p["h"]=[x for x in _H.get(p.get("pid"),[])]+[[2027,p["prob"]]]
# receipts: first-time All-Star / All-NBA picks each season vs. what the model said a season earlier
_DD="Data_fresh"
_as=pd.read_csv(f"{_DD}/All-Star Selections.csv"); _as=_as[_as.lg=="NBA"]
_eo=pd.read_csv(f"{_DD}/End of Season Teams.csv"); _eo=_eo[(_eo.lg=="NBA")&(_eo.type=="All-NBA")]
_st=pd.concat([_as[["player_id","player","season"]].assign(k="All-Star"),_eo[["player_id","player","season"]].assign(k="All-NBA")])
_fs=_st.groupby("player_id").season.min()
_hh=_h.copy(); _hh["rank"]=_hh.groupby("season").p.rank(ascending=False,method="min"); _hh["n"]=_hh.groupby("season").p.transform("size")
_past=[]
for S in (2024,2025,2026):
    ft=_st[(_st.season==S)&(_st.player_id.map(_fs)==S)]
    kinds=ft.groupby("player_id").k.apply(lambda x:" and ".join(sorted(set(x),reverse=True)))
    ft=ft.drop_duplicates("player_id")
    rows=[]
    for _,r in ft.iterrows():
        q=_hh[(_hh.player_id==r.player_id)&(_hh.season==S-1)]
        rows.append(dict(player=r.player,kind=kinds[r.player_id],p=None if q.empty else round(float(q.p.iloc[0]),3),
                         rank=None if q.empty else int(q["rank"].iloc[0]),n=None if q.empty else int(q.n.iloc[0])))
    rows.sort(key=lambda x:(x["rank"] is None, x["rank"] or 0))
    _past.append(dict(season=S,rows=rows))
# the 2027 calls come from the locked version, never from this week's numbers
_LOCK="2026-12-21-v5"; _L=json.load(open(f"site/archive/{_LOCK}.json"))
_calls=[dict(player=p["player"],pid=p.get("pid"),prob=p["prob"],exp=p["exp"],rank=p.get("rank")) for p in _L["players"] if p["prob"]>=0.25]
_calls+=[dict(player=p["player"],pid=p.get("pid"),prob=p["prob"],rookie=True) for p in _L.get("rookies",[]) if p["prob"]>=0.25]
_calls.sort(key=lambda x:-x["prob"])
_ft=[]
_new=_as[(_as.season==2027)&(_as.player_id.map(_fs)==2027)].drop_duplicates("player_id")
_lp={p.get("pid"):p for p in _L["players"]}; _lr={p.get("pid"):p for p in _L.get("rookies",[])}
for _,r in _new.iterrows():
    q=_lp.get(r.player_id) or _lr.get(r.player_id)
    _ft.append(dict(player=r.player,prob=None if q is None else q["prob"],rank=None if q is None else q.get("rank"),rookie=r.player_id in _lr))
_ft.sort(key=lambda x:(x["rank"] is None, x["rank"] or 999))
d["receipts"]=dict(next=dict(season=2027,status="graded" if _ft else "pending",locked=_LOCK,calls=_calls,first_timers=_ft,
                   n_locked=len(_L["players"])),past=_past)
_meta=json.load(open("fresh/meta.json")) if os.path.exists("fresh/meta.json") else {}
d["data_through_label"]=_meta.get("data_through_label","December 20, 2026")
d["version_label"]=_meta.get("version_label","December 21, 2026")
d["games_max"]=int(_meta.get("games_max",30))
d["archives"]=json.load(open("site/archive/index.json")) if os.path.exists("site/archive/index.json") else []
# out-of-sample calibration by tier (test seasons 2013-2022, calibrator refit leaving each season out)
_c=pd.read_pickle("out3/calib_rows.pkl")
_tiers=[("Likely star",.70,1.01),("Strong candidate",.45,.70),("Real shot",.25,.45),("Long shot",.10,.25),("Unlikely",0,.10)]
d["calib"]=dict(tiers=[dict(name=n,lo=lo,hi=min(hi,1),n=int(((_c.p>=lo)&(_c.p<hi)).sum()),
    pred=float(_c.p[(_c.p>=lo)&(_c.p<hi)].mean()),stars=int(_c.y[(_c.p>=lo)&(_c.p<hi)].sum())) for n,lo,hi in _tiers],
    rows=int(len(_c)),brier=float(((_c.p-_c.y)**2).mean()),brier_base=float(((_c.y.mean()-_c.y)**2).mean()))
json.dump(d,open("site/data.json","w"),separators=(",",":"),allow_nan=False)
print(len(open("site/data.json").read()))
