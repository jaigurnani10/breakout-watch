"""College second opinion for the 2026 draft class. The college-only model was fit once
(see college_model_reference/); its results don't change during the season, so they are stored
in static/college_2026.json and merged here."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
st = json.load(open(os.path.join(HERE, "static", "college_2026.json")))
d = json.load(open("out3/page_data.json"))
for x in d.get("rookies", []):
    c = st["rookies"].get(x.get("pid"))
    if c:
        x.update(c)
for k in ("college_higher", "college_lower", "college_test"):
    d[k] = st[k]
json.dump(d, open("out3/page_data.json", "w"), default=lambda v: None)
print("college context merged for", sum(1 for x in d.get("rookies", []) if "p_college" in x), "rookies")
