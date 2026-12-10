"""GNN for per-host feature datasets (CTU-13 / NCC style: one row = one host in one time window).
Node = row. Edges = (a) same host, consecutive windows  (b) k most similar rows (feature space).
Usage:  python train_hosts.py --data data/ctu-scenario5-in.csv
        python train_hosts.py --data data/ctu-scenario5-in.csv data/ctu-scenario6-in.csv --test_data data/ctu-scenario11-in.csv"""
import argparse, random, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

BENIGN = {"0", "normal", "benign", "background", "none", "nan", ""}
to_bin = lambda v: 0 if str(v).strip().lower() in BENIGN or "background" in str(v).lower() else 1

def load(paths, max_rows=None, normal_frac=1.0):
    """normal_frac<1 keeps ALL botnet rows but only that fraction of normal rows (use for training only)."""
    dfs = []
    for p in paths:
        d = pd.read_csv(p, nrows=max_rows, low_memory=False); d.columns = [c.strip() for c in d.columns]
        if normal_frac < 1.0:
            keep = (d["Label"].map(to_bin) == 1) | (np.random.rand(len(d)) < normal_frac)
            d = d[keep]
        print(f"  loaded {p}: {len(d)} rows"); dfs.append(d)
    return pd.concat(dfs, ignore_index=True)

def time_col(df):
    return next((c for c in df.columns if "starttime" in c.lower()), None)

def feature_cols(df):
    skip = {"address", "label", "sequenceid", "dst-id", "src-id"}
    return [c for c in df.select_dtypes(include=[np.number]).columns
            if c.lower() not in skip and "time" not in c.lower()]

def raw_features(df, cols):
    X = df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).values
    return np.sign(X) * np.log1p(np.abs(X))

def make_graphs(df, X, y, window, k):
    tc = time_col(df)
    order = np.argsort(pd.to_numeric(df[tc], errors="coerce").fillna(0).values, kind="stable") if tc else np.arange(len(df))
    graphs = []
    for a in range(0, len(order), window):
        idx = order[a:a + window]
        if len(idx) < 3: continue
        xw = torch.tensor(X[idx]); n = len(idx)
        D = torch.cdist(xw, xw); D.fill_diagonal_(float("inf"))
        nn_idx = D.topk(min(k, n - 1), largest=False).indices
        e_knn = torch.stack([torch.arange(n).repeat_interleave(nn_idx.size(1)), nn_idx.reshape(-1)])
        codes = pd.factorize(df["Address"].values[idx])[0]
        t = pd.to_numeric(df[tc], errors="coerce").fillna(0).values[idx] if tc else np.arange(n)
        o = np.lexsort((t, codes)); same = codes[o][1:] == codes[o][:-1]
        e_tmp = torch.tensor(np.stack([o[:-1][same], o[1:][same]]), dtype=torch.long).reshape(2, -1)
        graphs.append({"idx": idx, "x": xw, "ei": torch.cat([e_knn, e_tmp], 1),
                       "y": torch.tensor(y[idx]) if y is not None else None})
    return graphs

class HostGNN(nn.Module):
    def __init__(self, d, h=64, layers=2, drop=0.2):
        super().__init__()
        dims = [d] + [h] * layers
        self.s = nn.ModuleList(nn.Linear(dims[i], h) for i in range(layers))
        self.nb = nn.ModuleList(nn.Linear(dims[i], h) for i in range(layers))
        self.drop = nn.Dropout(drop); self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
    def forward(self, x, ei):
        src, dst = torch.cat([ei[0], ei[1]]), torch.cat([ei[1], ei[0]])
        deg = torch.zeros(x.size(0)).index_add_(0, dst, torch.ones(dst.size(0))).clamp(min=1).unsqueeze(1)
        for s, nb in zip(self.s, self.nb):
            agg = torch.zeros(x.size(0), x.size(1)).index_add_(0, dst, x[src]) / deg   # mean of neighbours
            x = self.drop(F.relu(s(x) + nb(agg)))
        return self.head(x)

def collect(model, graphs):
    model.eval(); rows = []
    with torch.no_grad():
        for g in graphs:
            p = torch.softmax(model(g["x"], g["ei"]), 1)[:, 1].numpy()
            rows.append(pd.DataFrame({"row": g["idx"], "p": p, "y": g["y"].numpy()}))
    return pd.concat(rows)

def report(model, graphs, dft, min_windows=5):
    r = collect(model, graphs); r["addr"] = dft["Address"].values[r.row.values]
    hy = r.groupby("addr")["y"].max()
    print(f"\nTEST: {len(r)} rows ({r.y.sum()} bot rows), {len(hy)} hosts ({hy.sum()} bot hosts)")
    print(f"thr   | ROW   precision recall F1    | HOST (flagged if >= {min_windows} suspicious windows)")
    for thr in (0.5, 0.7, 0.9, 0.95, 0.99):
        a1 = precision_recall_fscore_support(r.y, r.p >= thr, average="binary", zero_division=0)[:3]
        cnt = (r.p >= thr).groupby(r.addr).sum(); pred = cnt >= min_windows
        tp = int((pred & (hy == 1)).sum()); fp = int((pred & (hy == 0)).sum())
        print(f"{thr:<5} |       {a1[0]:.3f}     {a1[1]:.3f}  {a1[2]:.3f}  |  caught {tp}/{int(hy.sum())} bot hosts, {fp} false alarms")

def evaluate(model, graphs):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for g in graphs: ps.append(model(g["x"], g["ei"]).argmax(1)); ys.append(g["y"])
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return pr, rc, f1, confusion_matrix(y, p, labels=[0, 1]), y.mean()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--test_data", nargs="*")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--window", type=int, default=4000)
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--max_rows", type=int, default=None); ap.add_argument("--normal_frac", type=float, default=1.0); ap.add_argument("--pos_weight", type=float, default=1.0); ap.add_argument("--out", default="models/host_gnn.pt")
    ap.add_argument("--final", action="store_true", help="train on ALL data (10%% of windows only used to pick the best epoch); no test report")
    a = ap.parse_args(); random.seed(0); torch.manual_seed(0)

    np.random.seed(0); df = load(a.data, a.max_rows, a.normal_frac)
    print("label values:\n", df["Label"].value_counts().head(10).to_string())
    cols = feature_cols(df); y = df["Label"].map(to_bin).values.astype(np.int64)
    Xr = raw_features(df, cols); mean, std = Xr.mean(0), Xr.std(0) + 1e-6
    scale = lambda Z: ((Z - mean) / std).astype(np.float32)
    print(f"{len(df)} rows, {len(cols)} features, {y.mean()*100:.2f}% malicious")
    graphs = make_graphs(df, scale(Xr), y, a.window, a.k)
    if a.final:
        random.shuffle(graphs); n_val = max(1, int(.1 * len(graphs)))
        va, tr, te = graphs[:n_val], graphs[n_val:], []
    elif a.test_data:
        dt = load(a.test_data, a.max_rows)
        te = make_graphs(dt, scale(raw_features(dt, cols)), dt["Label"].map(to_bin).values.astype(np.int64), a.window, a.k)
        random.shuffle(graphs)
        tr, va = graphs[:int(.85 * len(graphs))] or graphs, graphs[int(.85 * len(graphs)):] or graphs
    else:
        random.shuffle(graphs); n = len(graphs)
        tr, va, te = graphs[:int(.7*n)] or graphs, graphs[int(.7*n):int(.85*n)] or graphs, graphs[int(.85*n):] or graphs
    print(f"graphs: train {len(tr)}  val {len(va)}  test {len(te)}")

    model = HostGNN(len(cols), a.hidden); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    w = torch.tensor([1.0, a.pos_weight]).float(); best = -1
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0
        for g in tr:
            opt.zero_grad(); loss = F.cross_entropy(model(g["x"], g["ei"]), g["y"], weight=w); loss.backward(); opt.step(); tot += loss.item()
        pr, rc, f1, _, _ = evaluate(model, va)
        print(f"epoch {ep:02d} loss {tot/len(tr):.4f} | val P {pr:.3f} R {rc:.3f} F1 {f1:.3f}")
        if f1 >= best:
            best = f1; torch.save({"state": model.state_dict(), "cols": cols, "mean": mean, "std": std, "hidden": a.hidden, "k": a.k}, a.out)
    model.load_state_dict(torch.load(a.out, weights_only=False)["state"])
    if a.final:
        print(f"\nFINAL model trained on all data -> saved {a.out}")
        print("Its accuracy is NOT measured here (it has seen every scenario). Use the held-out result from the earlier test run.")
    else:
        pr, rc, f1, cm, frac = evaluate(model, te)
        report(model, te, dt if a.test_data else df)
        if frac == 0: print("WARNING: test set has no botnet rows, metrics are meaningless. Pick other test files.")
        print(f"\nTEST ({frac*100:.2f}% malicious)  precision {pr:.3f}  recall {rc:.3f}  F1 {f1:.3f}\nconfusion [[TN FP],[FN TP]]:\n{cm}\nsaved -> {a.out}")
