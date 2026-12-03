#!/usr/bin/env python3
"""app.py — local web interface for the defect predictor (no extra packages).

    python app.py                 # opens http://127.0.0.1:8765 in your browser
    python app.py --port 9000 --no_browser

Three tabs:
  Predict  pick a model, upload a metrics CSV/ARFF or give a source folder, see
           every module ranked by risk; move the cut-off (model default, catch X%
           of defects, review budget, manual) and watch expected recall/precision
  Train    mine your git history into a labelled CSV (mine_git.py) and train a
           model on it or on any labelled CSV/ARFF (train.py, optional 10-fold CV)
  Models   what each saved model was trained on and how well it is expected to do

The server only listens on 127.0.0.1, and every API call must carry a random
per-session token embedded in the page, so other websites cannot drive it.
"""

import os
import sys
import json
import time
import uuid
import base64
import shutil
import secrets
import argparse
import tempfile
import threading
import subprocess
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from data.loader import load_for_prediction, read_table  # noqa: E402
from models.bundle import read_manifest  # noqa: E402

MAX_BODY = 200 * 1024 * 1024
TOKEN = secrets.token_urlsafe(24)
STATE = {"models_dir": os.path.join(HERE, "saved_models"), "device": "cpu"}
_MODEL_CACHE = {}
_JOBS = {}
_LOCK = threading.Lock()


# ── models ───────────────────────────────────────────────────────────────────

def list_models():
    d = STATE["models_dir"]
    out = []
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if not f.endswith(".afsgan.zip"):
            continue
        path = os.path.join(d, f)
        try:
            man = read_manifest(path)
        except Exception as e:  # unreadable bundle: show it, flagged
            out.append({"file": f, "error": str(e)})
            continue
        info = man.get("info", {})
        out.append({
            "file": f, "dataset": info.get("dataset", f.split(".")[0].upper()),
            "trained_at": info.get("trained_at"), "n_modules": info.get("n_modules"),
            "n_defective": info.get("n_defective"), "k_star": info.get("k_star"),
            "selected_features": info.get("selected_features", []),
            "meta_weights": info.get("meta_weights", {}), "threshold": man.get("threshold"),
            "threshold_metric": man.get("threshold_metric"),
            "thresholds": man.get("thresholds", {}), "cv_estimate": info.get("cv_estimate"),
            "data_source": info.get("data_source"), "label_name": info.get("label_name"),
            "feature_names": man.get("feature_names_in", []),
            "size_mb": round(os.path.getsize(path) / 1e6, 1),
        })
    return out


def get_model(fname):
    from models.predictor import HybridDefectPredictor

    path = os.path.join(STATE["models_dir"], os.path.basename(fname))
    if not os.path.exists(path):
        raise ValueError(f"model {fname} not found")
    mtime = os.path.getmtime(path)
    with _LOCK:
        hit = _MODEL_CACHE.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        m = HybridDefectPredictor.load(path, device=STATE["device"])
        _MODEL_CACHE[path] = (mtime, m)
        return m


# ── prediction ───────────────────────────────────────────────────────────────

def predict_request(req):
    from codemetrics import extract_paths, language_of, write_csv
    from extract_metrics import loc_convention
    from predict import score

    model_file = req.get("model")
    model = get_model(model_file)
    model_path = os.path.join(STATE["models_dir"], os.path.basename(model_file))
    tmp = tempfile.mkdtemp(prefix="afsgan_")
    notes = []
    try:
        if req.get("upload"):
            name = os.path.basename(req["upload"]["name"]) or "input.csv"
            path = os.path.join(tmp, name)
            with open(path, "wb") as fh:
                fh.write(base64.b64decode(req["upload"]["data"]))
        else:
            path = os.path.expanduser((req.get("path") or "").strip().strip('"'))
            if not path or not os.path.exists(path):
                raise ValueError(f"path not found: {path or '(empty)'}")
        if os.path.isdir(path) or language_of(path):
            errors = []
            rows = extract_paths([path], loc_convention(model_path), errors=errors)
            if not rows:
                raise ValueError("no functions found (supported: C, C++, Java, C#, JS/TS, Go, "
                                 "Python; tests are skipped)")
            notes.append(f"Measured {len(rows)} functions in "
                         f"{len({r['file'] for r in rows})} files"
                         + (f"; {len(errors)} files could not be parsed" if errors else ""))
            from codemetrics.history import HISTORY_COLUMNS, history_for_folder, needs_history

            extra = []
            if needs_history(model.feature_names_in_):
                try:
                    history_for_folder(path, rows)
                    extra = HISTORY_COLUMNS
                    notes.append("Added git history metrics (last 365 days)")
                except Exception:
                    notes.append("This model uses git history metrics, but the folder is not "
                                 "in a git repository: they are missing")
            path = write_csv(rows, os.path.join(tmp, "metrics.csv"), extra_columns=extra)
        cols = [c.strip().lower() for c in read_table(path)[0]]
        id_col = req.get("id_column") or ("module" if "module" in cols else None)
        X, y, ids, missing = load_for_prediction(
            path, model.feature_names_in_, label_name=model.info_.get("label_name"),
            id_column=id_col, allow_missing=bool(req.get("allow_missing")))
        if not len(X):
            raise ValueError("no rows in the input")
        if missing:
            notes.append(f"{len(missing)} metric columns were missing and filled with the "
                         f"training median: {', '.join(missing[:6])}"
                         f"{'...' if len(missing) > 6 else ''}")
        P, probs, rank = score(model, X)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    order = np.argsort(rank)
    mods = [{"id": ids[i], "p": round(float(probs[i]), 4), "rank": int(rank[i]),
             "base": [round(float(v), 4) for v in P[i]],
             **({"actual": int(y[i])} if y is not None else {})} for i in order]
    return {
        "modules": mods,
        "has_labels": y is not None and len(set(y.tolist())) == 2,
        "threshold": model.threshold_, "threshold_metric": model.threshold_metric_,
        "thresholds": model.thresholds_,
        "calibration": {"p": [round(float(v), 4) for v in model.meta_oof_],
                        "y": [int(v) for v in model.calib_y_]},
        # [t_lo, t_hi, coverage]; an infinite cut-off ("never") becomes 2.0, above any probability
        "confident": {f"{t:.2f}": [None if v is None else (2.0 if v == float("inf") else v)
                                   for v in model.confident_cutoffs(t)]
                      for t in np.round(np.arange(0.85, 0.995, 0.01), 2)},
        "cv_estimate": model.info_.get("cv_estimate"),
        "dataset": model.info_.get("dataset"), "notes": notes,
    }


# ── background jobs (mine / train) ───────────────────────────────────────────

def start_job(kind, commands):
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "kind": kind, "status": "running", "log": [], "started": time.time(),
           "returncode": None, "proc": None}
    _JOBS[jid] = job

    def run():
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        for cmd in commands:
            job["log"].append("$ " + " ".join(cmd[1:]))
            try:
                p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env=env)
            except OSError as e:
                job["log"].append(str(e))
                job["status"], job["returncode"] = "failed", -1
                return
            job["proc"] = p
            for raw in iter(p.stdout.readline, b""):
                job["log"].append(raw.decode("utf-8", "replace").rstrip())
                del job["log"][:-2000]
            p.wait()
            job["returncode"] = p.returncode
            if p.returncode != 0:
                job["status"] = "cancelled" if job.get("cancel") else "failed"
                return
        job["status"] = "done"

    threading.Thread(target=run, daemon=True).start()
    return jid


def _safe_name(s, default):
    s = "".join(ch for ch in (s or "") if ch.isalnum() or ch in "-_").strip("-_")
    return s or default


def mine_request(req):
    repo = os.path.expanduser((req.get("repo") or "").strip().strip('"'))
    if not os.path.isdir(os.path.join(repo, ".git")) and not os.path.isfile(os.path.join(repo, ".git")):
        raise ValueError(f"{repo or '(empty)'} is not a git repository")
    name = _safe_name(req.get("name"), os.path.basename(os.path.normpath(repo)))
    out = os.path.join(HERE, "data", f"{name.lower()}_train.csv")
    cmd = [sys.executable, "-u", "mine_git.py", "--repo", repo, "--out", out]
    if (req.get("releases") or "").strip():
        cmd += ["--releases", req["releases"].strip()]
    else:
        cmd += ["--window_days", str(int(req.get("window_days") or 180))]
    if (req.get("until") or "").strip():
        cmd += ["--until", req["until"].strip()]
    for g in (req.get("exclude") or "").split(","):
        if g.strip():
            cmd += ["--exclude", g.strip()]
    return {"job": start_job("mine", [cmd]), "output": out, "name": name.upper()}


def train_request(req):
    if req.get("upload"):
        name = os.path.basename(req["upload"]["name"])
        path = os.path.join(HERE, "data", "uploads", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(base64.b64decode(req["upload"]["data"]))
    else:
        path = os.path.expanduser((req.get("data_path") or "").strip().strip('"'))
    if not os.path.isfile(path):
        raise ValueError(f"training file not found: {path or '(empty)'}")
    ds = _safe_name(req.get("dataset"), os.path.splitext(os.path.basename(path))[0]).upper()
    common = ["--dataset", ds, "--data_path", path, "--device", req.get("device") or "auto"]
    if (req.get("label_column") or "").strip():
        common += ["--label_column", req["label_column"].strip()]
    cmds = []
    if req.get("cv"):
        cmds.append([sys.executable, "-u", "run_experiment.py", *common, "--no_baseline"])
    out = os.path.join(STATE["models_dir"], f"{ds.lower()}.afsgan.zip")
    cmds.append([sys.executable, "-u", "train.py", *common, "--model_out", out])
    return {"job": start_job("train", cmds), "model": os.path.basename(out)}


def job_status(jid, since=0):
    j = _JOBS.get(jid)
    if not j:
        raise ValueError("unknown job")
    return {"id": jid, "kind": j["kind"], "status": j["status"], "returncode": j["returncode"],
            "log": j["log"][since:], "next": len(j["log"]),
            "elapsed": round(time.time() - j["started"])}


def cancel_job(jid):
    j = _JOBS.get(jid)
    if j and j["status"] == "running" and j["proc"] is not None:
        j["cancel"] = True
        j["proc"].terminate()
    return {"ok": True}


# ── HTTP ─────────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    server_version = "AFSGAN/1.0"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")

    def _authorised(self):
        return self._host_ok() and secrets.compare_digest(
            self.headers.get("X-Token", ""), TOKEN)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "forbidden host"})
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "webapp", "index.html"), "rb") as fh:
                page = fh.read().replace(b"__TOKEN__", TOKEN.encode())
            return self._send(200, page, "text/html; charset=utf-8")
        if not self._authorised():
            return self._send(403, {"error": "missing token"})
        try:
            if url.path == "/api/models":
                return self._send(200, {"models": list_models(),
                                        "models_dir": STATE["models_dir"]})
            if url.path.startswith("/api/jobs/"):
                parts = url.path.split("/")
                since = int(dict(q.split("=") for q in url.query.split("&") if "=" in q)
                            .get("since", 0))
                return self._send(200, job_status(parts[3], since))
        except Exception as e:
            return self._send(400, {"error": str(e)})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorised():
            return self._send(403, {"error": "missing token"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self._send(413, {"error": "upload too large"})
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
            path = urlparse(self.path).path
            if path == "/api/predict":
                return self._send(200, predict_request(req))
            if path == "/api/mine":
                return self._send(200, mine_request(req))
            if path == "/api/train":
                return self._send(200, train_request(req))
            if path == "/api/cancel":
                return self._send(200, cancel_job(req.get("job")))
        except Exception as e:
            return self._send(400, {"error": f"{type(e).__name__}: {e}"})
        return self._send(404, {"error": "not found"})


class _Server(ThreadingHTTPServer):
    # Never share a port with another program: SO_REUSEADDR on Windows would let
    # this server bind a port another app already uses (and lose its requests).
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True

    def server_bind(self):
        import socket

        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(port=8765, models_dir=None, device="cpu"):
    if models_dir:
        STATE["models_dir"] = os.path.abspath(models_dir)
    STATE["device"] = device
    return _Server(("127.0.0.1", port), Handler)


def main(argv=None):
    p = argparse.ArgumentParser(description="Local web interface for the defect predictor")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--models_dir", default=None, help="default: saved_models/")
    p.add_argument("--device", default="cpu", help="device for prediction (training uses auto)")
    p.add_argument("--no_browser", action="store_true")
    a = p.parse_args(argv)
    from utils.config import resolve_device

    srv = None
    for port in range(a.port, a.port + 20):  # the default port may be taken by another app
        try:
            srv = make_server(port, a.models_dir, resolve_device(a.device))
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f"No free port in {a.port}-{a.port + 19}; pass --port")
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Defect predictor running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
