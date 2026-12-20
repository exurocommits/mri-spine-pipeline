"""Tiny local web UI (stdlib only): upload a DICOM .zip or NIfTI, pick layers, run, open the viewer."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

MAX_UPLOAD = 4 * 1024 ** 3
SERVE_FILES = {"viewer.html": "text/html; charset=utf-8", "spine_data.json": "application/json",
               "report.json": "application/json", "run_log.json": "application/json"}

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>mri2spine</title><style>
body{margin:0;font:14px/1.45 system-ui,sans-serif;background:#0f1216;color:#e7eaee}
main{max-width:720px;margin:40px auto;padding:0 18px}h1{font-size:22px;margin:0 0 4px}.muted{color:#9aa4b1}
#drop{margin:18px 0;border:2px dashed #3a4350;border-radius:12px;padding:38px;text-align:center;cursor:pointer}
#drop.over{border-color:#4aa3ff;background:rgba(74,163,255,.06)}
label{margin-right:14px}button{background:#4aa3ff;color:#fff;border:0;border-radius:8px;padding:9px 18px;font-size:14px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}pre{background:#171b21;border:1px solid #2a313b;border-radius:8px;padding:10px;max-height:260px;overflow:auto;font-size:12px;white-space:pre-wrap}
a{color:#4aa3ff}.row{margin:10px 0}
</style></head><body><main>
<h1>MRI → 3D spine</h1><div class="muted">Drop a DICOM <b>.zip</b> or a <b>.nii/.nii.gz</b> spine MRI. Everything runs on this machine.</div>
<div id="drop">Drop file here or click to choose<br><span class="muted" id="fname"></span><input type="file" id="file" accept=".zip,.nii,.gz" hidden></div>
<div class="row">Layers:
<label><input type="checkbox" value="bones" checked disabled> bones</label>
<label><input type="checkbox" value="discs" checked> discs</label>
<label><input type="checkbox" value="cord" checked> cord</label>
<label><input type="checkbox" value="muscles" checked> muscles</label>
<label><input type="checkbox" value="organs"> organs</label></div>
<div class="row"><label><input type="checkbox" id="fast"> fast (lower-res models)</label>
<label>device <select id="device"><option>auto</option><option>cpu</option><option>gpu</option></select></label></div>
<button id="go" disabled>Run</button> <span id="state" class="muted"></span>
<div id="links" class="row"></div><pre id="log" hidden></pre>
</main><script>
var f=null,drop=document.getElementById('drop'),inp=document.getElementById('file'),go=document.getElementById('go');
function pick(x){f=x;document.getElementById('fname').textContent=x.name+' ('+(x.size/1048576).toFixed(1)+' MB)';go.disabled=false;}
drop.onclick=function(){inp.click();};inp.onchange=function(){if(inp.files[0])pick(inp.files[0]);};
drop.ondragover=function(e){e.preventDefault();drop.classList.add('over');};drop.ondragleave=function(){drop.classList.remove('over');};
drop.ondrop=function(e){e.preventDefault();drop.classList.remove('over');if(e.dataTransfer.files[0])pick(e.dataTransfer.files[0]);};
go.onclick=function(){
 var layers=[].slice.call(document.querySelectorAll('input[type=checkbox][value]')).filter(function(c){return c.checked;}).map(function(c){return c.value;}).join(',');
 var q='?filename='+encodeURIComponent(f.name)+'&layers='+layers+'&fast='+(document.getElementById('fast').checked?1:0)+'&device='+document.getElementById('device').value;
 go.disabled=true;document.getElementById('state').textContent='uploading…';
 fetch('/api/jobs'+q,{method:'POST',body:f}).then(function(r){return r.json();}).then(function(j){if(j.error)throw new Error(j.error);poll(j.job);}).catch(function(e){document.getElementById('state').textContent='error: '+e.message;go.disabled=false;});
};
function poll(id){
 fetch('/api/jobs/'+id).then(function(r){return r.json();}).then(function(j){
  var lg=document.getElementById('log');lg.hidden=false;lg.textContent=(j.log||[]).join('\n');lg.scrollTop=1e9;
  document.getElementById('state').textContent=j.state+(j.qc?' · QC '+j.qc:'');
  if(j.state==='done'){document.getElementById('links').innerHTML='<a href="/jobs/'+id+'/viewer.html" target="_blank"><b>Open 3D viewer</b></a> · <a href="/jobs/'+id+'/report.json" target="_blank">report.json</a> · <a href="/jobs/'+id+'/spine_data.json" target="_blank">spine_data.json</a>';window.open('/jobs/'+id+'/viewer.html','_blank');go.disabled=false;}
  else if(j.state==='error'){go.disabled=false;}
  else setTimeout(function(){poll(id);},1500);
 });
}
</script></body></html>"""


class JobStore:
    def __init__(self, work_dir: str, threads: int):
        self.work_dir = os.path.abspath(work_dir)
        self.threads = threads
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()  # one CPU-heavy pipeline at a time
        os.makedirs(self.work_dir, exist_ok=True)

    def submit(self, filename: str, body_path: str, digest: str, layers: str, fast: bool, device: str) -> str:
        job = digest[:16] + "-" + hashlib.sha256(("%s|%s|%s" % (layers, fast, device)).encode()).hexdigest()[:6]
        with self.lock:
            if job in self.jobs and self.jobs[job]["state"] in ("queued", "running", "done"):
                return job
            self.jobs[job] = {"state": "queued", "log": [], "qc": None}
        jdir = os.path.join(self.work_dir, job)
        os.makedirs(os.path.join(jdir, "input"), exist_ok=True)
        dst = os.path.join(jdir, "input", filename)
        os.replace(body_path, dst)
        threading.Thread(target=self._run, args=(job, dst, os.path.join(jdir, "out"), layers, fast, device), daemon=True).start()
        return job

    def _run(self, job, inp, out, layers, fast, device):
        from .pipeline import run_extract
        st = self.jobs[job]
        with self.run_lock:
            st["state"] = "running"
            try:
                res = run_extract([inp], out, layers=layers, fast=fast, device=device, threads=self.threads,
                                  log=lambda m: st["log"].append(str(m)))
                st["qc"] = res["qc"]["status"]
                st["state"] = "done"
            except Exception as e:
                st["log"].append("ERROR: %s" % e)
                st["log"].append(traceback.format_exc()[-2000:])
                st["state"] = "error"


def make_handler(store: JobStore):
    class H(BaseHTTPRequestHandler):
        server_version = "mri2spine"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            m = re.fullmatch(r"/api/jobs/([A-Za-z0-9\-]+)", u.path)
            if m:
                st = store.jobs.get(m.group(1))
                return self._json(200 if st else 404, st or {"error": "unknown job"})
            m = re.fullmatch(r"/jobs/([A-Za-z0-9\-]+)/([A-Za-z_\.]+)", u.path)
            if m and m.group(2) in SERVE_FILES:
                p = os.path.join(store.work_dir, m.group(1), "out", m.group(2))
                if os.path.isfile(p):
                    with open(p, "rb") as fh:
                        return self._send(200, fh.read(), SERVE_FILES[m.group(2)])
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/api/jobs":
                return self._json(404, {"error": "not found"})
            q = parse_qs(u.query)
            name = os.path.basename(q.get("filename", ["upload.zip"])[0]) or "upload.zip"
            name = re.sub(r"[^A-Za-z0-9._\-]", "_", name)
            low = name.lower()
            if not (low.endswith(".zip") or low.endswith(".nii") or low.endswith(".nii.gz")):
                return self._json(400, {"error": "upload a .zip of DICOMs or a .nii/.nii.gz file"})
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(400, {"error": "bad upload size"})
            tmp = os.path.join(store.work_dir, ".upload-%d" % threading.get_ident())
            h = hashlib.sha256()
            with open(tmp, "wb") as fh:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    h.update(chunk)
                    fh.write(chunk)
                    left -= len(chunk)
            layers = q.get("layers", ["all"])[0]
            fast = q.get("fast", ["0"])[0] == "1"
            device = q.get("device", ["auto"])[0]
            if device not in ("auto", "cpu", "gpu", "mps"):
                device = "auto"
            job = store.submit(name, tmp, h.hexdigest(), layers, fast, device)
            return self._json(200, {"job": job})

    return H


def serve(host: str = "127.0.0.1", port: int = 8765, work_dir: str = "mri2spine_jobs", threads: int = 4):
    store = JobStore(work_dir, threads)
    httpd = ThreadingHTTPServer((host, port), make_handler(store))
    print("mri2spine web UI on http://%s:%d  (jobs in %s)" % (host, port, store.work_dir), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
