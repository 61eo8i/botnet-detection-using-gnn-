"""
server.py - web backend for Botnet Watch.

Serves the page (static/index.html) plus two API endpoints:
    GET  /             the web page
    POST /api/analyze  upload a CSV -> scores and flagged hosts (JSON)
    POST /api/block    block a list of IPs (dry-run unless enforce=true)

Two kinds of CSV are accepted, and the type is detected automatically:
    * host files  (CTU / NCC style, have "Address" and "SequenceId" columns)  -> HostGNN model
    * flow logs   (have source / destination IP columns)                      -> flow GNN model

To use a different host model without editing code (PowerShell):
    $env:HOST_MODEL = "models/host_gnn_both.pt"
    python server.py
"""
import io
import os
import tempfile

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from data import clean_cols
from mitigation import block
from train_hosts import to_bin  # label text -> 0 (normal) or 1 (botnet)

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FLOW_MODEL_PATH = "models/botnet_gnn.pt"
HOST_MODEL_PATH = os.environ.get("HOST_MODEL", "models/host_gnn.pt")

# A "window" (one row of a host file) counts as suspicious if its score >= threshold.
THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 0.99)
# A host is flagged after this many suspicious windows (the page lets you choose one)...
MIN_WINDOWS_OPTIONS = (1, 3, 5, 10)
# ...and only if that is also at least this share of all its windows.
MIN_WINDOW_FRACTION = 0.2

HISTOGRAM_BINS = np.linspace(0, 1, 21)   # 20 bars for the score chart
TOP_HOSTS_SHOWN = 300                    # rows sent to the host table

# Uploaded files are spooled to a temp file first. Keep that folder inside the project (not on C:),
# so a full system drive does not break uploads.
UPLOAD_TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp")
os.makedirs(UPLOAD_TMP, exist_ok=True)
tempfile.tempdir = UPLOAD_TMP

app = Flask(__name__, static_folder="static")
_detectors = {}  # loaded models are cached here, so each is loaded only once


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
def get_detector(kind):
    """Return the detector for kind = "host" or "flow", loading it on first use."""
    if kind in _detectors:
        return _detectors[kind]

    path = HOST_MODEL_PATH if kind == "host" else FLOW_MODEL_PATH
    if not os.path.exists(path):
        raise ValueError(f"No trained model at {path}. Run the matching training script first.")

    if kind == "host":
        from detect_hosts import HostDetector
        _detectors[kind] = HostDetector(path)
    else:
        from detect import Detector
        _detectors[kind] = Detector(path)
    return _detectors[kind]


# ----------------------------------------------------------------------------
# Host files (CTU / NCC style)
# ----------------------------------------------------------------------------
def suspicious_column(threshold):
    """Column name that counts suspicious windows at a threshold: 0.95 -> "c95"."""
    return "c%d" % round(threshold * 100)


def analyze_hosts(df):
    """Score every row, then summarise per host. Returns the JSON for the page."""
    # 1. One probability of "botnet" per row (= per host and time window)
    scores = get_detector("host").score(df)
    rows = pd.DataFrame({"ip": df["Address"].astype(str).values, "p": scores})

    has_labels = "Label" in df.columns
    if has_labels:
        rows["y"] = df["Label"].map(to_bin).values  # 1 = real bot, used only for accuracy figures

    # 2. For each threshold, mark which windows are suspicious
    for t in THRESHOLDS:
        rows[suspicious_column(t)] = rows.p >= t

    # 3. Per host: number of windows, mean score, and suspicious-window counts
    aggregations = {"windows": ("p", "size"), "score": ("p", "mean")}
    for t in THRESHOLDS:
        col = suspicious_column(t)
        aggregations[col] = (col, "sum")
    if has_labels:
        aggregations["bot"] = ("y", "max")  # host is a bot if any of its windows is
    hosts = rows.groupby("ip").agg(**aggregations)

    result = {
        "mode": "hosts",
        "rows": len(df),
        "hosts_total": len(hosts),
        "has_labels": has_labels,
        "thresholds": [],
    }

    # 4. Score distribution for the chart (and the bot windows within it)
    result["hist"] = np.histogram(rows.p, HISTOGRAM_BINS)[0].tolist()
    if has_labels:
        result["bot_hosts"] = int((hosts.bot == 1).sum())
        result["bot_hist"] = np.histogram(rows.p[rows.y == 1], HISTOGRAM_BINS)[0].tolist()

    # 5. Results for every (threshold, min windows) choice the page offers
    for t in THRESHOLDS:
        col = suspicious_column(t)
        for min_windows in MIN_WINDOWS_OPTIONS:
            flagged = (hosts[col] >= min_windows) & (hosts[col] >= MIN_WINDOW_FRACTION * hosts.windows)
            entry = {"thr": t, "min": min_windows, "flagged": int(flagged.sum())}
            if has_labels:
                true_positives = int((flagged & (hosts.bot == 1)).sum())
                entry["tp"] = true_positives
                entry["precision"] = true_positives / max(int(flagged.sum()), 1)
                entry["recall"] = true_positives / max(result["bot_hosts"], 1)
            result["thresholds"].append(entry)

    # 6. The riskiest hosts for the table
    riskiest = hosts.sort_values(["c50", "score"], ascending=False).head(TOP_HOSTS_SHOWN)
    result["hosts"] = riskiest.reset_index().round(3).to_dict("records")
    return result


# ----------------------------------------------------------------------------
# Flow logs (source IP / destination IP per connection)
# ----------------------------------------------------------------------------
def analyze_flows(df, threshold):
    """Score every connection, summarise per source IP, and build a small graph to draw."""
    flows, hosts = get_detector("flow").analyze(df, threshold)

    top_hosts = hosts.head(40).reset_index().rename(columns={"src": "ip"})

    # Graph: edges leaving the flagged and the highest-scoring sources
    shown_sources = set(hosts[hosts.flagged].head(25).index) | set(hosts.head(25).index)
    edges = (flows[flows.src.isin(shown_sources)]
             .groupby(["src", "dst"])
             .agg(n=("p", "size"), bad=("bad", "mean"))
             .reset_index()
             .sort_values("n", ascending=False)
             .head(250))
    node_ips = set(edges.src) | set(edges.dst)

    return {
        "mode": "flows",
        "total_flows": len(flows),
        "malicious_flows": int(flows.bad.sum()),
        "flagged_hosts": int(hosts.flagged.sum()),
        "hosts": top_hosts.round(3).to_dict("records"),
        "nodes": [{"ip": ip, "flagged": bool(hosts.flagged.get(ip, False))} for ip in node_ips],
        "edges": [{"s": r.src, "t": r.dst, "bad": r.bad > 0.5} for r in edges.itertuples()],
    }


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.errorhandler(Exception)
def handle_any_error(error):
    """Always answer with JSON, so the page can show a readable message instead of an HTML error page."""
    if isinstance(error, HTTPException):
        return jsonify(error=f"{error.name}: {error.description}"), error.code
    app.logger.exception("Unhandled error")  # full traceback goes to the terminal
    return jsonify(error=f"Server error: {error}"), 500


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.post("/api/analyze")
def analyze():
    uploaded = request.files.get("file")
    if not uploaded:
        return jsonify(error="Upload a CSV file."), 400

    try:
        df = pd.read_csv(io.BytesIO(uploaded.read()), low_memory=False)
        df.columns = [c.strip() for c in df.columns]

        # Host files have these two columns; flow logs do not
        if "Address" in df.columns and "SequenceId" in df.columns:
            return jsonify(analyze_hosts(df))

        threshold = float(request.form.get("threshold", 0.5))
        return jsonify(analyze_flows(clean_cols(df), threshold))
    except Exception as error:  # shown in red on the page
        return jsonify(error=str(error)), 400


@app.post("/api/block")
def do_block():
    body = request.get_json(force=True)
    results = block(body.get("ips", []), enforce=bool(body.get("enforce", False)))
    return jsonify(results)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
