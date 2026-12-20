"""Capture the README screenshots (docs/*.png) from a generated viewer.html and the local web UI.

usage: python scripts/capture_docs.py <viewer.html> [--docs docs] [--chrome /usr/bin/google-chrome]
Requires: pip install playwright && playwright install chromium (or a local Chrome).
Use it only on synthetic data (scripts/generate_synthetic_demo.py), never on a real scan.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl", "--no-sandbox"]


def _click(pg, sel):
    pg.evaluate("document.querySelector(%r).click()" % sel)


def _layer(pg, lid, on):
    pg.evaluate("(function(){var r=document.querySelector('#layers .layer[data-id=%s] input[type=checkbox]');"
                " if(r && r.checked!==%s) r.click();})()" % (lid, "true" if on else "false"))


def _settle(pg, zoom=None, pan=None):
    if zoom is not None:
        pg.evaluate("window.__viewer.state.zoom=%f" % zoom)
    if pan is not None:
        pg.evaluate("(function(){var S=window.__viewer.state; if('pan' in S){S.pan=[%f,%f];}})()" % tuple(pan))
    pg.evaluate("window.__viewer.render()")
    pg.wait_for_timeout(500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("html")
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=860)
    ap.add_argument("--select", default="L4")
    ap.add_argument("--sbs-zoom", type=float, default=1.25)
    ap.add_argument("--overlay-zoom", type=float, default=1.05)
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--skip-web", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.docs, exist_ok=True)
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as p:
        kw = dict(headless=True, args=ARGS)
        if a.chrome and os.path.exists(a.chrome):
            kw["executable_path"] = a.chrome
        b = p.chromium.launch(**kw)
        pg = b.new_page(viewport={"width": a.width, "height": a.height})
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto("file://" + os.path.abspath(a.html))
        pg.wait_for_function("window.__rendered && window.__rendered > 0", timeout=60000)
        # 1) side by side, side camera, one level selected
        _click(pg, "#view button[data-v=sbs]")
        _click(pg, "#cams button[data-c=side]")
        for lid, on in (("discs", True), ("cord", True), ("muscles", False), ("__tb", True)):
            _layer(pg, lid, on)
        pg.evaluate("window.__viewer.select(%r)" % a.select)
        _settle(pg, zoom=a.sbs_zoom)
        pg.screenshot(path=os.path.join(a.docs, "viewer-side-by-side.png"))
        # 2) overlay, 3/4 camera
        pg.evaluate("window.__viewer.select(null)")
        _click(pg, "#view button[data-v=overlay]")
        _click(pg, "#cams button[data-c=q34]")
        _layer(pg, "muscles", True)
        _settle(pg, zoom=a.overlay_zoom)
        pg.screenshot(path=os.path.join(a.docs, "viewer-overlay.png"))
        # 3) the local web UI (fresh, empty job dir)
        if not a.skip_web:
            work = tempfile.mkdtemp(prefix="mri2spine_docs_")
            srv = subprocess.Popen([sys.executable, "-m", "mri_spine_pipeline", "serve", "--port", str(a.port),
                                    "--work-dir", work], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                url = "http://127.0.0.1:%d/" % a.port
                for _ in range(50):
                    try:
                        urllib.request.urlopen(url, timeout=1)
                        break
                    except Exception:
                        time.sleep(0.2)
                pg2 = b.new_page(viewport={"width": 1100, "height": 360})
                pg2.goto(url)
                pg2.wait_for_timeout(600)
                pg2.screenshot(path=os.path.join(a.docs, "web-ui.png"))
            finally:
                srv.terminate()
                srv.wait()
        b.close()
    print("errors:", errors)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
