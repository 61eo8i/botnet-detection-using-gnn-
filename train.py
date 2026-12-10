import argparse, random, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from data import load_csv, prepare, build_graphs
from model import BotnetGNN

def run_eval(model, graphs, dev):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for g in graphs:
            out = model(g["x"].to(dev), g["ei"].to(dev), g["ea"].to(dev))
            ps.append(out.argmax(1).cpu()); ys.append(g["y"])
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return pr, rc, f1, confusion_matrix(y, p, labels=[0, 1])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--window", type=int, default=5000); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--out", default="models/botnet_gnn.pt")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    df, X, y, scaler = prepare(load_csv(a.data, a.max_rows))
    assert y is not None, "No label column found - cannot train."
    print(f"{len(df)} flows, {X.shape[1]} features, {y.mean()*100:.1f}% malicious")
    graphs = build_graphs(df, X, y, a.window); random.shuffle(graphs)
    n = len(graphs); tr, va, te = graphs[:int(.7*n)] or graphs, graphs[int(.7*n):int(.85*n)] or graphs, graphs[int(.85*n):] or graphs

    model = BotnetGNN(X.shape[1], a.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-5)
    pos = max(y.mean(), 1e-4); w = torch.tensor([1.0, min((1 - pos) / pos, 20.0)]).float().to(dev)  # handle imbalance
    best = -1
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0
        for g in tr:
            opt.zero_grad()
            loss = F.cross_entropy(model(g["x"].to(dev), g["ei"].to(dev), g["ea"].to(dev)), g["y"].to(dev), weight=w)
            loss.backward(); opt.step(); tot += loss.item()
        pr, rc, f1, _ = run_eval(model, va, dev)
        print(f"epoch {ep:02d} loss {tot/len(tr):.4f} | val P {pr:.3f} R {rc:.3f} F1 {f1:.3f}")
        if f1 >= best:
            best = f1
            torch.save({"state": model.state_dict(), "scaler": scaler, "feat_dim": X.shape[1], "hidden": a.hidden}, a.out)
    ck = torch.load(a.out, weights_only=False); model.load_state_dict(ck["state"])
    pr, rc, f1, cm = run_eval(model, te, dev)
    print(f"\nTEST  precision {pr:.3f}  recall {rc:.3f}  F1 {f1:.3f}\nconfusion matrix [[TN FP],[FN TP]]:\n{cm}\nsaved -> {a.out}")
