"""
make_test_sample.py - cut a smaller test file out of a big per-host CSV.

Keeps ALL rows of every host that has at least one botnet row, plus ALL rows of a random share of the
other hosts. Whole hosts are kept, so each host's windows stay in order (the model uses that).

Usage:
  python make_test_sample.py data/ncc2-scenario1-out.csv --frac 0.05
Output: data/sample-<name>.csv   (upload this file in the web page)

Note: because normal hosts are sampled, the bot share is higher than in real traffic, so precision looks
better than it would on the full file. Recall is the reliable number here.
"""
import argparse
import os

import numpy as np
import pandas as pd

BENIGN_LABELS = {"0", "normal", "benign", "background", "none", "nan", ""}


def is_bot(labels):
    text = labels.astype(str).str.strip().str.lower()
    return ~(text.isin(BENIGN_LABELS) | text.str.contains("background"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--frac", type=float, default=0.05, help="share of non-bot hosts to keep")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_path = args.out or os.path.join("data", "sample-" + os.path.basename(args.path))

    # Pass 1: which hosts have at least one botnet row?
    bot_hosts = set()
    wanted = lambda col: col.strip() in ("Address", "Label")
    for chunk in pd.read_csv(args.path, usecols=wanted, chunksize=1_000_000):
        chunk.columns = [c.strip() for c in chunk.columns]
        bot_hosts |= set(chunk.loc[is_bot(chunk["Label"]), "Address"])
    print(f"hosts with botnet rows: {len(bot_hosts)}")

    # Pass 2: write the rows of bot hosts + a random share of the other hosts
    rows_kept = bot_rows = 0
    first = True
    for chunk in pd.read_csv(args.path, chunksize=500_000, low_memory=False):
        chunk.columns = [c.strip() for c in chunk.columns]
        hashes = pd.util.hash_pandas_object(chunk["Address"].astype(str), index=False).values
        picked = (hashes % 1000) < int(args.frac * 1000)
        keep = picked | chunk["Address"].isin(bot_hosts).values
        part = chunk[keep]
        part.to_csv(out_path, mode="w" if first else "a", header=first, index=False)
        first = False
        rows_kept += len(part)
        bot_rows += int(is_bot(part["Label"]).sum())

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"saved {out_path}: {rows_kept} rows, {bot_rows} botnet rows ({bot_rows / max(rows_kept, 1):.1%}), {size_mb:.0f} MB")


if __name__ == "__main__":
    main()
