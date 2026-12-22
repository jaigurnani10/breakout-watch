"""AP All-Pro teams (first and second team) by season from Pro-Football-Reference.
Writes data/nfl/allpro.csv: season, pfr_id, player, pos, team (1 or 2). Polite: one page every 6 s."""
import os, re, sys, time
import pandas as pd, requests

HEAD = {"User-Agent": "BreakoutWatch/1.0 (student project; one visit per page)"}
ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
TAG = re.compile(r"<[^>]+>")


def season_rows(y):
    for attempt in range(3):
        r = requests.get(f"https://www.pro-football-reference.com/years/{y}/allpro.htm", headers=HEAD, timeout=60)
        if r.status_code == 200:
            break
        time.sleep(30 * (attempt + 1))
    else:
        raise SystemExit(f"{y}: HTTP {r.status_code}")
    html = re.sub(r"<!--|-->", "", r.text)
    i = html.find('id="all_pro"')
    out = []
    for row in ROW.findall(html[i:] if i >= 0 else html):
        pid = re.search(r'data-append-csv="([^"]+)"', row)
        s = re.search(r'data-stat="all_pro_string"[^>]*>(.*?)</td>', row, re.S)
        if not pid or not s:
            continue
        text = TAG.sub("", s.group(1))
        m = re.search(r"\bAP:\s*(1st|2nd)\s*Tm", text)
        if not m:
            continue
        pos = re.search(r'data-stat="pos"[^>]*>([^<]*)<', row)
        name = re.search(r'data-stat="player"[^>]*>(.*?)</td>', row, re.S)
        out.append(dict(season=y, pfr_id=pid.group(1), player=TAG.sub("", name.group(1)).strip() if name else "",
                        pos=pos.group(1).strip() if pos else "", team=1 if m.group(1) == "1st" else 2))
    return out


if __name__ == "__main__":
    first, last = int(sys.argv[1]), int(sys.argv[2])
    path = "data/nfl/allpro.csv"
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    rows = []
    for y in range(first, last + 1):
        got = season_rows(y)
        print(y, len(got), sum(r["team"] == 1 for r in got))
        if len(got) < 20:
            raise SystemExit(f"{y}: only {len(got)} AP rows; page layout may have changed")
        rows += got
        time.sleep(6)
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.season.between(first, last)]
    pd.concat([old, new]).sort_values(["season", "team", "pos"]).to_csv(path, index=False)
    print("saved", path)
