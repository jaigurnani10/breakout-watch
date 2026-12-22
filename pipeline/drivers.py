import json, pickle, numpy as np, pandas as pd
M=pickle.load(open("out3/model_live.pkl","rb")); pipe=M["logistic"]; F=M["feats"]
imp,sc,lr=pipe[0],pipe[1],pipe[-1]
coef=lr.coef_[0]
def grp(f):
    if f.startswith("d_") or f.startswith("prev_"): return "improvement from last season"
    if f in ("overall_pick",): return "draft position"
    if f in ("age","experience","age_x_bpm"): return "age and career stage"
    if f in ("ht_in_in","wt","wingspan","reach","ape_index","reach_minus_ht","body_fat","hand_len","hand_wid","has_combine","wing_vs_pos"): return "size and length"
    if "unast" in f or "assisted" in f or "percent_fga" in f or "fg_percent_from" in f or "dunks" in f or "corner" in f or f in ("avg_dist_fga","midrange_fg"): return "shot creation and shot profile"
    if f in ("dbpm","d_rtg","stl_percent","blk_percent","drb_percent","stl_per_100_poss","blk_per_100_poss"): return "defense"
    if f in ("ast_percent","ast_per_100_poss","tov_percent"): return "playmaking"
    if f in ("orb_percent","trb_per_100_poss"): return "rebounding"
    if f in ("ts_percent","ft_percent","x3p_percent","f_tr","x3p_ar","fta_per_100_poss","x3pa_per_100_poss","pts_per_100_poss"): return "shooting profile (3-point reliance, free throws, TS%)"
    if f in ("mp","mpg","g_share","gs_share","cum_mp","usg_percent"): return "role, minutes and usage"
    return "overall impact (BPM, PER, win shares)"
G=pd.Series([grp(f) for f in F])
import shap
EXB=shap.TreeExplainer(M["boosting"]); A,B=M["cal"].coef_[0]
def contrib(rows):
    z=sc.transform(imp.transform(rows[F]))
    cl=pd.DataFrame(z*coef,columns=F,index=rows.index)
    sv=EXB.shap_values(rows[F]); sv=sv[1] if isinstance(sv,list) else sv
    cb=pd.DataFrame(sv,columns=F,index=rows.index)
    c=A*cl+B*cb   # both halves, weighted the way the final score combines them
    return c.T.groupby(G.values).sum().T
HX={"shot creation and shot profile":0,"shooting profile (3-point reliance, free throws, TS%)":1,"playmaking":2,"rebounding":3,"defense":4,"overall impact (BPM, PER, win shares)":5}
def pack(c,hexv=None):
    c=c.drop(labels=['draft position'],errors='ignore')
    if hexv:
        for g,i in HX.items():
            if g in c.index and hexv[i] is not None:
                if c[g]<0 and hexv[i]>=60: c=c.drop(g)
                elif c[g]>0 and hexv[i]<=40: c=c.drop(g)
    s=c.sort_values()
    up=[[k,round(float(v),2)] for k,v in s[::-1].items() if v>=0.12][:3]
    dn=[[k,round(float(-v),2)] for k,v in s.items() if v<=-0.12][:2]
    return dict(up=up,down=dn)
lab0=pd.read_pickle("out3/lab_full.pkl")
LC=contrib(lab0); LC["stage"]=lab0.experience.clip(upper=8).values
REF=LC.groupby("stage").mean()
def rel(c,exp): return c-REF.loc[min(int(exp),8)]
d=json.load(open("out3/page_data.json"))
cur=pd.read_pickle("out3/cur_full.pkl").set_index("player_id")
C=contrib(cur)
for p in d["players"]:
    if p.get("pid") in C.index:
        row=C.loc[p["pid"]]; row=row if row.ndim==1 else row.iloc[0]
        p["drivers"]=pack(rel(row,p["exp"]),p.get("hex"))
r=pd.read_pickle("out3/rookies_2027.pkl").set_index("player")
R=contrib(r)
for p in d.get("rookies",[]):
    if p["player"] in R.index:
        row=R.loc[p["player"]]; row=row if row.ndim==1 else row.iloc[0]
        x=pack(rel(row,1),p.get("hex")); 
        x["up"]=[["draft slot and age baseline",1.0 if p["p_prior"]>=.3 else .5 if p["p_prior"]>=.12 else .3]]+x["up"][:2] if p["p_prior"]>=.12 else x["up"]
        p["drivers"]=x
# baselines: historical star rate by career stage (at scoring) and draft range
lab=pd.read_pickle("out3/lab_full.pkl")
bins=[0,5,14,30,61]; labs=["top-5 picks","lottery picks (6–14)","late first-rounders","second-rounders and undrafted players"]
lab["tier"]=pd.cut(lab.overall_pick.fillna(61),bins,labels=labs)
lab["stage"]=lab.experience.clip(upper=7)
rate=lab.groupby(["stage","tier"],observed=True).y.mean()
ordn=lambda n:{1:"1st",2:"2nd",3:"3rd"}.get(n,f"{n}th")
def bl(exp,pick):
    pk=pick if (pick is not None and pick==pick and pick<=60) else 61
    t=str(pd.cut([pk],bins,labels=labs)[0]); st=min(int(exp),7)
    v=rate.get((st,t)) if (st,t) in rate.index else None
    return None if v is None or pd.isna(v) else dict(rate=round(float(v),3),label=f"{t} after their {ordn(st)} season" if st<7 else f"{t} after 7+ seasons")
for p in d["players"]: p["baseline"]=bl(p["exp"],p.get("pick"))
for p in d.get("rookies",[]): p["baseline"]=bl(1,p.get("pick"))
json.dump(d,open("out3/page_data.json","w"),default=lambda v:None)
for n in ["Kon Knueppel","Cooper Flagg","Austin Reaves","Stephon Castle"]:
    p=[x for x in d["players"] if x["player"]==n][0]; print(n,p["prob"],p["drivers"],p["baseline"])
print(d["rookies"][0]["player"],d["rookies"][0]["drivers"],d["rookies"][0]["baseline"])
