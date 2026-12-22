"""Open every page of the site in a real (headless) browser and fail if anything is broken.

Run:  python tests/site_check.py            (checks docs/)
      python tests/site_check.py some/dir   (checks another copy)

It fails (exit code 1) if any page throws a JavaScript error, logs a console error from the site itself,
shows a "Couldn't load" message, or comes up nearly empty, on a desktop-size and a phone-size screen.
It runs on every push to GitHub and before the weekly update is saved, so a broken page never goes live.
"""
import functools, http.server, json, os, socketserver, sys, threading

from playwright.sync_api import sync_playwright

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "docs"))

# page -> least amount of visible text that counts as "loaded" (well below what each page normally shows)
START = {"start": 600}
NBA = {"awards": 1500, "home": 400, "teams": 1500, "watch": 100, "young": 3000, "late": 1000, "risers": 800, "rank": 3000, "draft": 2000,
       "lookup": 800, "compare": 1000, "record": 2000, "receipts": 1000, "methods": 2000}
NFL = {"nfl": 1500, "nfl/young": 1500, "nfl/late": 1500, "nfl/rank": 3000, "nfl/lookup": 800, "nfl/teams": 1500, "nfl/watch": 100, "nfl/draft": 1500,
       "nfl/receipts": 2000, "nfl/record": 3000, "nfl/risers": 1500, "nfl/compare": 800, "nfl/methods": 1500}
# parts that must be filled in: CSS selector -> least number of child elements
MUST = {"awards": {".awt tbody": 5}, "start": {"#l-nba-b": 5, "#l-nfl-b": 5}, "teams": {"#t-list": 20}, "nfl/teams": {"#nt-list": 20}, "nfl/draft": {"#nd-list": 20},
        "home": {"#board": 5}, "rank": {"[data-v=rank] tbody": 10}, "compare": {"#slots": 1},
        "receipts": {"#rx-status": 1}, "nfl": {"#n-board": 5}, "nfl/rank": {"[data-v=nfl-rank] tbody": 10},
        "nfl/record": {"#n-past-list": 5}, "nfl/risers": {"#nr-sup": 5, "#nr-new": 3}, "nfl/compare": {"#n-ctab tbody": 10}, "nfl/methods": {"#n-s-how .notes": 5}}


def serve(root):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    handler = functools.partial(Quiet, directory=root)
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def main():
    nba = json.load(open(os.path.join(ROOT, "data.json")))
    nfl = json.load(open(os.path.join(ROOT, "nfl.json")))
    players = {"p/" + nba["players"][0]["pid"]: 1500, "nfl/p/" + nfl["players"][0]["id"]: 1000}
    pages = {**START, **NBA, **NFL, **players}
    srv, base = serve(ROOT)
    problems = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width, height in ((1440, 900), (390, 844)):
            page = browser.new_page(viewport={"width": width, "height": height})
            where = {"view": "start"}
            def on_error(e, w=width):
                problems.append(f"[{w}px #{where['view']}] JavaScript error: {e}")
            def on_console(m, w=width):
                url = (m.location or {}).get("url") or ""
                # a font or library from another site that this machine can't reach is not the site's fault
                if m.type == "error" and (url.startswith(base) or not url) and "net::" not in m.text:
                    problems.append(f"[{w}px #{where['view']}] console error: {m.text[:300]}")
            page.on("pageerror", on_error)
            page.on("console", on_console)
            page.goto(base + "#home")
            try:
                page.wait_for_function("() => window.__ready === true", timeout=20000)
            except Exception:
                problems.append(f"[{width}px] the NBA side never finished loading (window.__ready not set)")
            for view, least in pages.items():
                where["view"] = view
                page.evaluate(f"location.hash = '#{view}'")
                page.wait_for_timeout(900)
                shown = page.evaluate("[...document.querySelectorAll('.view')].filter(v => !v.hidden).map(v => v.innerText).join('\\n')")
                if "Couldn't load" in shown or "Couldn\u2019t load" in shown:
                    problems.append(f"[{width}px #{view}] shows a 'Couldn't load' message")
                if len(shown) < least:
                    problems.append(f"[{width}px #{view}] nearly empty: {len(shown)} characters of text (expected at least {least})")
                for sel, n in MUST.get(view, {}).items():
                    count = page.evaluate(f"(document.querySelector({json.dumps(sel)})?.children.length) ?? -1")
                    if count < n:
                        problems.append(f"[{width}px #{view}] {sel} has {count} items (expected at least {n})")
            page.close()
        browser.close()
    srv.shutdown()
    if problems:
        print(f"SITE CHECK FAILED: {len(problems)} problem(s)")
        for p in dict.fromkeys(problems):
            print(" -", p)
        sys.exit(1)
    print(f"site check passed: {len(pages)} pages x 2 screen sizes, no errors")


if __name__ == "__main__":
    main()
