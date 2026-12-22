import json, numpy as np, pandas as pd, combine
from college import norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
D="Data_fresh"
c=pd.read_pickle("out3/college_seasons.pkl")
dr=pd.read_csv(f"{D}/Draft Pick History.csv"); dr=dr[(dr.lg=="NBA")&(dr.season>=2004)]
car=pd.read_csv(f"{D}/Player Career Info.csv")[["player_id","birth_date","ht_in_in","wt"]]
dr=dr.merge(car,on="player_id",how="left")
dr["name"]=dr.player.map(norm)
dr["age_draft"]=dr.season-pd.to_datetime(dr.birth_date,errors="coerce").dt.year
asg=pd.read_csv(f"{D}/All-Star Selections.csv"); eos=pd.read_csv(f"{D}/End of Season Teams.csv")
star=pd.concat([asg[asg.lg=="NBA"][["player_id","season"]],eos[(eos.lg=="NBA")&(eos.type=="All-NBA")][["player_id","season"]]])
fs=star.groupby("player_id").season.min()
dr["first_star"]=dr.player_id.map(fs)
dr["y"]=((dr.first_star.notna())&(dr.first_star<=dr.season+8)).astype(int)
# match final college season (season == draft year, else draft year-1)
m=dr.merge(c,on="name",how="inner",suffixes=("","_c"))
m=m[(m.season_c<=m.season)&(m.season_c>=m.season-1)].sort_values("season_c").drop_duplicates("player_id",keep="last")
cm=combine.load("/home/claude/ext/sdhutchins_nba-draft-combine-anthro/data/anthro_data.csv",D)
m=m.merge(cm[["player_id","wingspan","ape_index","reach_minus_ht"]],on="player_id",how="left")
m["log_pick"]=np.log(m.overall_pick)
F=["log_pick","age_draft","coll_year","ht_in_in","wt","wingspan","ape_index","mpg","start_share","pts40","reb40","orb40","ast40",
   "stl40","blk40","tov40","pf40","fga40","tpa40","fta40","ts","tpr","ftr","ft_pct","tp_pct","ast_tov","stocks40",
   "d_pts40","d_ts","d_ast40","d_stocks40"]
print("drafted",len(dr[dr.season<=2026]),"matched to college",len(m), "by year:", m.groupby("season").size().to_dict())
def models():
    return [make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=0.3,max_iter=3000,class_weight="balanced")),
            HistGradientBoostingClassifier(max_iter=300,learning_rate=0.04,max_leaf_nodes=10,min_samples_leaf=25,l2_regularization=1.0,class_weight="balanced",random_state=0)]
def ev(tr,te,f):
    ps=[]
    for mm in models():
        mm.fit(tr[f],tr.y); ps.append(pd.Series(mm.predict_proba(te[f])[:,1]).rank(pct=True).values)
    p=sum(ps)/2
    top=te.assign(p=p).sort_values("p",ascending=False)
    return dict(auc=round(roc_auc_score(te.y,p),3),ap=round(average_precision_score(te.y,p),3),
                stars=int(te.y.sum()),in_top15=int(top.head(15*len(te.season.unique())//1).y.sum()) if False else None), p
L=m[m.season<=2018]; tr,te=L[L.season<=2012],L[L.season>2012]
res={}
for name,f in {"draft pick + age only":["log_pick","age_draft"],"college stats only":[x for x in F if x not in("log_pick",)],
               "pick + college stats":F}.items():
    r,p=ev(tr,te,f); res[name]=r
    t=te.assign(p=p); t["r"]=t.groupby("season").p.rank(ascending=False)
    r["stars_in_class_top5"]=f"{int(t[(t.y==1)&(t.r<=5)].shape[0])} of {int(t.y.sum())}"
print(pd.DataFrame(res).T)
# fit on all labeled, score 2026 class
final=[mm for mm in models()]
for mm in final: mm.fit(L[F],L.y)
# calibrate on test via refit-on-train predictions
tp=[mm.fit(tr[F],tr.y).predict_proba(te[F])[:,1] for mm in models()]
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
cal=LogisticRegression().fit(np.c_[lg(tp[0]),lg(tp[1])],te.y)
for mm in final: mm.fit(L[F],L.y)
cur=m[m.season==2026].copy()
pp=[mm.predict_proba(cur[F])[:,1] for mm in final]
cur["p_college"]=cal.predict_proba(np.c_[lg(pp[0]),lg(pp[1])])[:,1]
# fallback for 2026 draftees with no college match: pick+age model
fb=[mm for mm in models()]; FB=["log_pick","age_draft","ht_in_in","wt"]
dd=dr[(dr.season<=2018)].assign(log_pick=lambda x:np.log(x.overall_pick))
for mm in fb: mm.fit(dd[FB],dd.y)
rest=dr[(dr.season==2026)&~dr.player_id.isin(cur.player_id)].assign(log_pick=lambda x:np.log(x.overall_pick))
if len(rest):
    rp=sum(mm.predict_proba(rest[FB])[:,1] for mm in fb)/2
    base=dd.y.mean(); rest["p_college"]=rp*base/rp.mean()*0+ np.clip(rp*0.25,0,0.9)
out=pd.concat([cur[["player_id","player","overall_pick","age_draft","team_display_name","pts40","reb40","ast40","ts","coll_year","p_college"]],
               rest[["player_id","player","overall_pick","age_draft","p_college"]] if len(rest) else None])
out["has_college"]=out.player_id.isin(cur.player_id)
out.to_pickle("out3/college_scores_2026.pkl")
pd.DataFrame(res).T.to_csv("out3/college_backtest.csv")
print(out.sort_values("p_college",ascending=False).head(20).to_string())
print("2026 draftees:",len(dr[dr.season==2026]),"with college match",len(cur))
