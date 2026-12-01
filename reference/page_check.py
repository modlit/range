"""Checks the range page in headless Chromium against a local server of public/.

Run: nice uv run --with playwright python reference/page_check.py
"""
import http.server
import socketserver
import sys
import threading
from functools import partial
from pathlib import Path

from playwright.sync_api import sync_playwright

PUBLIC = Path(__file__).resolve().parents[3] / "public"
PORT = 4191
FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def serve():
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(PUBLIC))
    handler.log_message = lambda *a: None
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main():
    httpd = serve()
    url = f"http://127.0.0.1:{PORT}/range/?test=1"
    with sync_playwright() as p:
        b = p.chromium.launch()
        for width in (1400, 390):
            pg = b.new_page(viewport={"width": width, "height": 900})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(url)
            pg.wait_for_function("document.getElementById('status').textContent.startsWith('Fitted')", timeout=90_000)
            pg.wait_for_function("/^0\\.\\d+$/.test(document.getElementById('auc').textContent)", timeout=90_000)
            check(True, f"[{width}] imicola fitted, AUC {pg.inner_text('#auc')}")
            if width == 1400:
                seville = pg.evaluate("__range.value(0, -5.98, 37.39)")
                edin = pg.evaluate("__range.value(0, -3.2, 55.95)")
                check(seville > 0.5, f"Seville today {seville:.3f} > 0.5")
                check(edin < 0.1, f"Edinburgh today {edin:.3f} < 0.1")
                london_now = pg.evaluate("__range.value(0, -0.12, 51.5)")
                pg.evaluate("__range.show(4)")
                pg.wait_for_function("__range.shown === 4", timeout=60_000)
                london_fut = pg.evaluate("__range.value(4, -0.12, 51.5)")
                check(london_fut > london_now, f"London 2071-2100 SSP3-7.0 {london_fut:.3f} > today {london_now:.3f}")
                # A search with no match.
                pg.fill("#q", "Xyzzy imaginary")
                pg.wait_for_function("document.getElementById('suggest').textContent.includes('No species found')", timeout=30_000)
                check(True, "no-match search says 'No species found'")
                # A species with too few records in the region.
                pg.fill("#q", "Okapia johnstoni")
                pg.wait_for_selector("#suggest button", timeout=30_000)
                pg.click("#suggest button")
                pg.wait_for_function("document.getElementById('status').textContent.includes('at least 20 are needed')", timeout=60_000)
                check(True, "too-few species says 'at least 20 are needed'")
                check(pg.evaluate("__range.hasMap") is False, "and shows no map")
                # Search resolves to GBIF's accepted species, not a subspecies or a synonym's key.
                pg.fill("#q", "Quercus robur")
                pg.wait_for_selector("#suggest button", timeout=30_000)
                btn = pg.locator("#suggest button", has_text="species").filter(has_text="Quercus robur").first
                prev = pg.evaluate("__range.key")
                btn.click()
                pg.wait_for_function(f"__range.key !== {prev}", timeout=30_000)
                check(pg.evaluate("__range.key") == 2878688, f"'Quercus robur' species row fits taxon 2878688 (got {pg.evaluate('__range.key')})")
                pg.fill("#q", "Curruca communis")
                pg.wait_for_selector("#suggest button", timeout=30_000)
                prev = pg.evaluate("__range.key")
                pg.locator("#suggest button", has_text="Curruca communis").first.click()
                pg.wait_for_function(f"__range.key !== {prev}", timeout=30_000)
                check(pg.evaluate("__range.key") == 2492943, f"synonym Curruca communis fits the accepted taxon 2492943 (got {pg.evaluate('__range.key')})")
                # A slow AUC from the previous species must not appear under the next one.
                pg.click("#examples button:has-text('Quercus ilex')")
                pg.wait_for_function("document.getElementById('status').textContent.startsWith('Fitted') && document.getElementById('title').textContent.includes('Quercus ilex')", timeout=120_000)
                pg.route("**/api.gbif.org/v2/**", lambda r: r.abort())
                pg.click("#examples button:has-text('Culicoides imicola')")
                pg.wait_for_function("document.getElementById('status').textContent.includes('GBIF')", timeout=60_000)
                pg.wait_for_timeout(8000)
                check(pg.inner_text("#auc") == "–", f"after a failed pick, no stale AUC from the previous species (shows {pg.inner_text('#auc')})")
                pg.unroute("**/api.gbif.org/v2/**")
                docs = pg.text_content("#help")  # How it works lives in the closed help drawer
                check("anything the species is found in today" not in docs and "today's climate across the map" in docs, "docs describe hatching as outside today's climate across the map")
            sw = pg.evaluate("document.documentElement.scrollWidth")
            check(sw <= width, f"[{width}] no horizontal scroll ({sw})")
            check(not errors, f"[{width}] no page errors {errors[:2]}")
            pg.close()
        # GBIF unreachable.
        pg = b.new_page(viewport={"width": 1400, "height": 900})
        pg.route("**/api.gbif.org/**", lambda r: r.abort())
        pg.goto(url)
        pg.wait_for_function("document.getElementById('status').textContent.includes('GBIF')", timeout=60_000)
        check(pg.is_visible("#retry"), "GBIF blocked: message mentions GBIF and a Retry button shows")
        b.close()
    httpd.shutdown()
    print(f"{len(FAILS)} failed" if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
