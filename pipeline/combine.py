import re, unicodedata, numpy as np, pandas as pd
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"[^a-z]", "", s)
def ftin(x):
    m = re.match(r"(\d+)' ?([\d.]+)", str(x))
    return float(m.group(1)) * 12 + float(m.group(2)) if m else np.nan
def load(path, D):
    c = pd.read_csv(path)
    c["name"] = (c.FIRST_NAME.fillna("") + " " + c.LAST_NAME.fillna("")).map(norm)
    out = pd.DataFrame({"name": c.name, "cyear": c.SEASON_YEAR,
        "c_height": c.HEIGHT_WO_SHOES_FT_IN.map(ftin), "c_weight": pd.to_numeric(c.WEIGHT, errors="coerce"),
        "wingspan": c.WINGSPAN_FT_IN.map(ftin), "reach": c.STANDING_REACH_FT_IN.map(ftin),
        "body_fat": pd.to_numeric(c.BODY_FAT_PCT, errors="coerce"),
        "hand_len": pd.to_numeric(c.HAND_LENGTH, errors="coerce"), "hand_wid": pd.to_numeric(c.HAND_WIDTH, errors="coerce")})
    out["ape_index"] = out.wingspan - out.c_height
    out["reach_minus_ht"] = out.reach - out.c_height
    out = out.sort_values("cyear").drop_duplicates("name", keep="last")
    car = pd.read_csv(f"{D}/Player Career Info.csv")
    car["name"] = car.player.map(norm)
    m = car.merge(out, on="name")
    m = m[(m["from"] >= m.cyear) & (m["from"] <= m.cyear + 3)]   # debut within 3 yrs of combine
    m = m.drop_duplicates("player_id")
    return m[["player_id", "wingspan", "reach", "ape_index", "reach_minus_ht", "body_fat", "hand_len", "hand_wid"]]
