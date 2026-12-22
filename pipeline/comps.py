import json, numpy as np, pandas as pd
D="Data_fresh"
import os
_fr=set(pd.read_pickle("fresh/fresh.pkl").id)
def one(f):
    d=pd.read_csv(f"{D}/{f}"); d=d[d.lg=="NBA"]
    return d.sort_values("mp",ascending=False).drop_duplicates(["player_id","season"])
adv=one("Advanced.csv"); sh=one("Player Shooting.csv"); p100=one("Per 100 Poss.csv")
info=pd.read_csv(f"{D}/Player Season Info.csv"); info=info[info.lg=="NBA"].drop_duplicates(["player_id","season"])
df=adv.merge(info[["player_id","season","experience"]],on=["player_id","season"])
df=df.merge(sh[["player_id","season","percent_assisted_x2p_fg","percent_assisted_x3p_fg"]],on=["player_id","season"],how="left")
df=df.merge(p100[["player_id","season","x2p_per_100_poss","x3p_per_100_poss"]],on=["player_id","season"],how="left")
df=df[df.season>=1997]
df["creation"]=df.x2p_per_100_poss*(1-df.percent_assisted_x2p_fg)+df.x3p_per_100_poss*(1-df.percent_assisted_x3p_fg.fillna(1))
_g_new=df.loc[(df.season==2027)&df.player_id.isin(_fr),"g"].max(); _g_old=df.loc[(df.season==2027)&~df.player_id.isin(_fr),"g"].max()
df["mp_eff"]=np.where(df.season==2027, df.mp*82/np.where(df.player_id.isin(_fr),_g_new,_g_old), df.mp)
df["impact"]=(df.bpm*df.mp_eff-2*500)/(df.mp_eff+500)
df["defense"]=df.dbpm
AX=[("creation","Shot creation"),("ts_percent","Efficiency"),("ast_percent","Playmaking"),
    ("trb_percent","Rebounding"),("defense","Defense"),("impact","Overall impact")]
df["b"]=df.experience.clip(upper=6)
df["pg"]=df.pos.astype(str).str.split("-").str[0].map({"PG":"G","SG":"G","SF":"F","PF":"F","C":"C"})
ref=df[(df.mp>=500)&(df.season<=2026)]
for c,_ in AX:
    def p(g):
        r=ref.loc[ref.b==g.name,c].dropna().sort_values().values
        return g[c].apply(lambda v: np.nan if pd.isna(v) else 100*np.searchsorted(r,v)/max(len(r),1))
    df["p_"+c]=df.groupby("b",group_keys=False).apply(p)
for c,_ in AX:
    r_all=ref[c].dropna().sort_values().values
    df["g_"+c]=df[c].apply(lambda v: np.nan if pd.isna(v) else 100*np.searchsorted(r_all,v)/len(r_all))
G=["g_"+c for c,_ in AX]
asg=pd.read_csv(f"{D}/All-Star Selections.csv"); asg=asg[asg.lg=="NBA"]
eos=pd.read_csv(f"{D}/End of Season Teams.csv"); eos=eos[(eos.lg=="NBA")&(eos.type=="All-NBA")]
star=pd.concat([asg[["player_id","season"]],eos[["player_id","season"]]]).drop_duplicates()
fs=star.groupby("player_id").season.min(); nas=asg.groupby("player_id").size(); nan_=eos.groupby("player_id").size()
first_exp=df.merge(fs.rename("fs"),left_on="player_id",right_index=True); first_exp=first_exp[first_exp.season==first_exp.fs].set_index("player_id").experience
P=["p_"+c for c,_ in AX]
pool=df[df.player_id.isin(fs.index)&(df.mp>=500)&(df.season<=2025)].dropna(subset=P)
npool=df[~df.player_id.isin(fs.index)&(df.mp>=500)&(df.season<=2021)].dropna(subset=P)
lastsea=df.groupby("player_id").season.max()
d=json.load(open("out3/page_data.json"))
def fill(lst, season):
    cur=df[df.season==season].set_index("player"); miss=0
    for pl in lst:
        name=pl["player"]
        if name not in cur.index: pl["hex"]=None; pl["comps"]=[]; miss+=1; continue
        r=cur.loc[name]
        if isinstance(r,pd.DataFrame): r=r.iloc[0]
        v=r[P].astype(float)
        pl["hex"]=[None if pd.isna(x) else round(x) for x in v]
        pl["hexAll"]=[None if pd.isna(x) else round(float(x)) for x in r[G]]
        if v.isna().any(): pl["comps"]=[]; continue
        c=pool[(pool.experience==r.experience)&(pool.player_id!=r.player_id)].copy()
        c["dist"]=np.sqrt(((c[P].values-v.values)**2).sum(1))+6*abs(c.age-r.age)+np.where(c.pg==r.pg,0,25)
        c=c.sort_values("dist").drop_duplicates("player_id").head(3)
        pl["comps"]=[dict(player=x.player,season=int(x.season),age=int(x.age),team=x.team,
            hex=[round(float(t)) for t in x[P]],sim=int(max(0,round(100-x.dist/2))),
            star_year=int(first_exp.get(x.player_id,0)),allstar=int(nas.get(x.player_id,0)),allnba=int(nan_.get(x.player_id,0)),
            already=bool(fs[x.player_id]<=x.season)) for _,x in c.iterrows()]
        n=npool[(npool.experience==r.experience)].copy()
        n["dist"]=np.sqrt(((n[P].values-v.values)**2).sum(1))+6*abs(n.age-r.age)+np.where(n.pg==r.pg,0,25)
        x=n.sort_values("dist").iloc[0]
        pl["nonstar"]=dict(player=x.player,season=int(x.season),age=int(x.age),team=x.team,hex=[round(float(t)) for t in x[P]],
            sim=int(max(0,round(100-x.dist/2))),last=int(lastsea[x.player_id]))
    return miss
print("missing", fill(d["players"],2026), fill(d.get("rookies",[]),2027))
d["axes"]=[l for _,l in AX]
ss=df[df.player_id.isin(fs[fs<=2026].index)&(((df.mp>=500)&(df.season<=2026))|((df.season==2027)&(df.mp>=300)))|(df.player_id.isin(fs.index)&(df.mp>=500)&(df.season<=2026))].dropna(subset=P+G).sort_values(["player","season"])
stars=[]
for pid,g in ss.groupby("player_id"):
    stars.append(dict(player=g.player.iloc[0],allstar=int(nas.get(pid,0)),allnba=int(nan_.get(pid,0)),first=int(first_exp.get(pid,0)),
        s=[[int(r.experience),int(r.season),int(r.age),str(r.team)]+[round(float(t)) for t in r[P]]+[round(float(t)) for t in r[G]] for _,r in g.iterrows()]))
d["stars"]=sorted(stars,key=lambda z:z["player"])
print("stars exported",len(stars),sum(len(z["s"]) for z in stars))
json.dump(d,open("out3/page_data.json","w"),default=lambda x:None)
for n in ["Cooper Flagg","Austin Reaves","Kon Knueppel","Amen Thompson","Josh Giddey"]:
    p=[x for x in d["players"] if x["player"]==n][0]; print(n,p["hex"],[(c["player"],c["season"],c["sim"],c["allstar"]) for c in p["comps"]])
