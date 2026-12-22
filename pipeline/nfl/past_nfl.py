"""Past NFL predictions, time-honest.

For each season S, the model is trained only on seasons whose three-vote window had closed by the end of S
(seasons <= S-3). Its calibration step is also fitted on those seasons: base models trained on seasons <= S-6
score seasons S-5..S-3, and the calibrator is fitted on those scores. Then the base models are refit on every
season <= S-3 and score season S.

Runs in the weekly update after build_nfl.py (about two minutes). Writes <OUT>/past.csv
(season, pfr_id, player, grp, exp, pick, p, rank).
"""
import os, sys, pickle, copy
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = sys.argv[1] if len(sys.argv) > 1 else "nfl_out"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CUR = int(os.environ.get("NFL_SEASON", "2026")); H = 3
FIRST = int(os.environ.get("NFL_PAST_FIRST", "2013"))
HGB_ITER = int(os.environ.get("NFL_HGB_ITER", "300")); HGB_LEAF = int(os.environ.get("NFL_HGB_LEAF", "40")); LR_C = float(os.environ.get("NFL_C", "0.3"))

df = pd.read_pickle(f"{OUT}/all.pkl")
FEATS = pickle.load(open(f"{OUT}/model.pkl", "rb"))["feats"]
elig = df.not_yet & df.exp.between(1, 11) & (df.snaps >= 150) & df.ap_known
pool = df[elig]

def models():
    return {"logistic": make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler(),
                                      LogisticRegression(C=LR_C, max_iter=5000, class_weight="balanced")),
            "boosting": HistGradientBoostingClassifier(max_iter=HGB_ITER, learning_rate=0.04, max_leaf_nodes=12,
                                                       min_samples_leaf=HGB_LEAF, l2_regularization=1.0,
                                                       class_weight="balanced", random_state=0)}
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def fit(frame):
    fs = [f for f in FEATS if frame[f].notna().sum() >= 50]      # same rule as the main model
    ms = models()
    for m in ms.values(): m.fit(frame[fs], frame.y)
    ms["feats"] = fs
    return ms
def logits(ms, frame):
    fs = ms["feats"]
    return np.c_[lg(ms["logistic"].predict_proba(frame[fs])[:, 1]), lg(ms["boosting"].predict_proba(frame[fs])[:, 1])]

rows = []
for S in range(FIRST, CUR):
    known = pool[pool.season <= S - H]
    base, calset = known[known.season <= S - 6], known[known.season > S - 6]
    cal = LogisticRegression().fit(logits(fit(base), calset), calset.y)
    ms = fit(known)
    h = pool[pool.season == S].copy()
    h["p"] = cal.predict_proba(logits(ms, h))[:, 1]
    h["rank"] = h.p.rank(ascending=False, method="min").astype(int)
    rows.append(h)
    print(S, "trained on", int(known.season.min()), "-", int(known.season.max()), "| top 5:",
          [(r.display_name, round(r.p, 2)) for r in h.nsmallest(5, "rank").itertuples()], flush=True)
out = pd.concat(rows)[["season", "pfr_id", "display_name", "grp", "exp", "pick", "p", "rank"]].rename(columns={"display_name": "player"})
out["p"] = out.p.round(4)
out.to_csv(f"{OUT}/past.csv", index=False)
print("wrote", len(out), "rows")
