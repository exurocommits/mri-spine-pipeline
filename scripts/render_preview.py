"""Render viewer.html headlessly (Playwright + Chrome) and report console errors.

usage: python scripts/render_preview.py <viewer.html> <out.png> [--view sbs|overlay|patient] [--cam side|front|back|q34]
       [--align best|region|anchor] [--layers id=1,id=0] [--select L4] [--width 1600 --height 1000]
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("html")
    ap.add_argument("png")
    ap.add_argument("--view", default=None)
    ap.add_argument("--cam", default=None)
    ap.add_argument("--align", default=None)
    ap.add_argument("--norm", default=None)
    ap.add_argument("--layers", default="")
    ap.add_argument("--select", default=None)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as p:
        kw = dict(headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                                       "--enable-webgl", "--no-sandbox"])
        if a.chrome and os.path.exists(a.chrome):
            kw["executable_path"] = a.chrome
        b = p.chromium.launch(**kw)
        pg = b.new_page(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale)
        pg.on("console", lambda m: errors.append("console.%s: %s" % (m.type, m.text)) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: errors.append("pageerror: %s" % e))
        pg.goto("file://" + os.path.abspath(a.html))
        pg.wait_for_function("window.__rendered && window.__rendered > 0", timeout=60000)
        js = []
        if a.view:
            js.append("document.querySelector('#view button[data-v=%s]').click()" % a.view)
        if a.align:
            js.append("document.querySelector('#align button[data-v=%s]').click()" % a.align)
        if a.norm:
            js.append("document.querySelector('#norm button[data-v=%s]').click()" % a.norm)
        if a.cam:
            js.append("document.querySelector('#cams button[data-c=%s]').click()" % a.cam)
        for kv in filter(None, a.layers.split(",")):
            k, v = kv.split("=")
            k = "__tb" if k == "textbook" else k
            js.append("(function(){var r=document.querySelector('#layers .layer[data-id=%s] input[type=checkbox]'); if(r && r.checked!==%s) r.click();})()" % (k, "true" if v == "1" else "false"))
        if a.select:
            js.append("window.__viewer.select(%r)" % a.select)
        for j in js:
            pg.evaluate(j)
        pg.evaluate("window.__viewer.render()")
        pg.wait_for_timeout(400)
        pg.screenshot(path=a.png)
        info = pg.evaluate("({errors: window.__viewer.errors, rendered: window.__rendered, gl: !!document.getElementById('gl').getContext('webgl2') || !!document.getElementById('gl').getContext('webgl')})")
        b.close()
    print(json.dumps({"png": a.png, "console_errors": errors, "viewer_errors": info["errors"], "renders": info["rendered"]}))
    return 1 if errors or info["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
