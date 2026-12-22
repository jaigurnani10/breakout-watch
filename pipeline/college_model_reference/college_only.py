import json, numpy as np, pandas as pd
exec(open("college_model.py").read().split('print("drafted"')[0])
FC=[x for x in F if x!="log_pick"]
L=m[(m.season>=2005)&(m.season<=2018)]
tr,te=L[L.season<=2012],L[L.season>2012]
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
def mk(): return [make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=0.3,max_iter=3000,class_weight="balanced")),
                  HistGradientBoostingClassifier(max_iter=300,learning_rate=0.04,max_leaf_nodes=10,min_samples_leaf=25,l2_regularization=1.0,class_weight="balanced",random_state=0)]
tp=[mm.fit(tr[FC],tr.y).predict_proba(te[FC])[:,1] for mm in mk()]
cal=LogisticRegression().fit(np.c_[lg(tp[0]),lg(tp[1])],te.y)
fin=mk(); [mm.fit(L[FC],L.y) for mm in fin]
cur=m[m.season==2026].copy()
pp=[mm.predict_proba(cur[FC])[:,1] for mm in fin]
cur["p_college_only"]=cal.predict_proba(np.c_[lg(pp[0]),lg(pp[1])])[:,1]
cur["college_rank"]=cur.p_college_only.rank(ascending=False)
cur["pick_rank"]=cur.overall_pick.rank()
d=json.load(open("out3/page_data.json"))
cmap=cur.set_index("player_id")
pid={}
r=pd.read_pickle("out3/rookies_2027.pkl")[["player","player_id"]].set_index("player").player_id.to_dict()
for x in d["rookies"]:
    p=r.get(x["player"])
    if p in cmap.index:
        x["p_college"]=round(float(cmap.loc[p,"p_college_only"]),3); x["college_rank"]=int(cmap.loc[p,"college_rank"])
# disagreement among all 2026 draftees with college stats (first round)
c1=cur[cur.overall_pick<=30].copy(); c1["gap"]=c1.pick_rank-c1.college_rank
fmt=lambda t:[dict(player=a.player,pick=int(a.overall_pick),college_rank=int(a.college_rank),p_college=round(float(a.p_college_only),3),
                   college=a.team_display_name,pts40=round(a.pts40,1),ts=round(a.ts,3)) for a in t.itertuples()]
d["college_higher"]=fmt(c1.sort_values("gap",ascending=False).head(5))
d["college_lower"]=fmt(c1.sort_values("gap").head(5))
d["college_test"]=[dict(label="Draft slot + age",auc=0.833),dict(label="+ key college stats",auc=0.823),dict(label="+ all college stats",auc=0.793),dict(label="College stats alone (no draft slot)",auc=0.679)]
json.dump(d,open("out3/page_data.json","w"),default=lambda v:None)
print(pd.DataFrame(d["rookies"])[["player","pick","prob","p_college","college_rank"]].head(12).to_string())
print(pd.DataFrame(d["college_higher"])[["player","pick","college_rank","p_college"]]); print(pd.DataFrame(d["college_lower"])[["player","pick","college_rank","p_college"]])
