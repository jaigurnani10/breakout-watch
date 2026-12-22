import numpy as np, pandas as pd
exec(open("college_model.py").read().split("print(\"drafted\"")[0])
from sklearn.model_selection import LeaveOneGroupOut
L=m[(m.season>=2005)&(m.season<=2018)].reset_index(drop=True)
sets={"pick + age":["log_pick","age_draft"],
 "pick + age + key college (TS%, FT%, assists, steals+blocks, free-throw rate)":["log_pick","age_draft","ts","ft_pct","ast40","stocks40","ftr"],
 "pick + age + key college + size":["log_pick","age_draft","ts","ft_pct","ast40","stocks40","ftr","ht_in_in","wingspan"],
 "pick + age + all college":F}
def lr(): return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=0.2,max_iter=3000))
out={}
for n,f in sets.items():
    p=np.zeros(len(L))
    for tr,te in LeaveOneGroupOut().split(L,L.y,L.season):
        mm=lr().fit(L.loc[tr,f],L.loc[tr,"y"]); p[te]=mm.predict_proba(L.loc[te,f])[:,1]
    t=L.assign(p=p); t["r"]=t.groupby("season").p.rank(ascending=False)
    out[n]=dict(auc=round(roc_auc_score(t.y,p),3),avg_precision=round(average_precision_score(t.y,p),3),stars_top5=f"{int(((t.y==1)&(t.r<=5)).sum())} of {int(t.y.sum())}",stars_top10=int(((t.y==1)&(t.r<=10)).sum()))
print(pd.DataFrame(out).T.to_string())
