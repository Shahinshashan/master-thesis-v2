"""
h1_build_hust_tables.py  -  Thesis V2: HUST capacity tables with SEALED test cells

WHY (engineering meaning)
    The models need HUST data in three different roles (pre-registration, page 08):
      * L2 training data : full capacity curves of the 55 "Train" cells (k = 1, 2, 5, 10 cells)
      * L1 input         : only the FIRST N cycles (N = 25 / 50 / 100) of each of the 22 "Test" cells
      * ground truth     : the full curves of the 22 Test cells - needed only to SCORE the
                           predictions at the very end, never as model input
    In a real early-design project the rest of a test cell's life lies in the future.  This script
    makes that physical: each Test cell is cut into an OPEN part (cycles 1..100) and a SEALED part
    (cycles > 100).  The sealed part goes into its own folder; the loader refuses to open it unless
    the caller passes the explicit word FINAL_EVALUATION.  The cut is made on the raw values BEFORE
    any smoothing, so no later cycle can leak into the open part.

    Nothing about HUST lifetimes is printed: only counts, units and file fingerprints.

STORED PER CYCLE (long table, one row per cell and cycle)
    channel, protocol, data_attribute, cycle, q_ah   (raw discharge capacity, Ah)
    The throughput axis Ah(N) is NOT stored; it is computed by throughput_axis() below with exactly
    the TW1 definition (cumulative sum of the 5-cycle running median of discharge capacity), so that
    the HUST axis and the Severson Q_ref axis are the same quantity (R-3 note).

DATA   same HUST pickles and protocol table as g1_hust_eol_gate.py (field dq only)
RUN    python code/h1_build_hust_tables.py            (self-test: --selftest)
OUT    outputs/h1_hust/hust_train_full.csv            55 Train cells, all cycles
       outputs/h1_hust/hust_test_open.csv             22 Test cells, cycles 1..100
       outputs/h1_hust/sealed/hust_test_sealed.csv    22 Test cells, cycles > 100   (do not open)
       outputs/h1_hust/h1_report.txt, h1_manifest.json (row counts + SHA-256 fingerprints)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_hust_eol_gate as g1  # noqa: E402  (safe loader, unit check)
import tw1_collapse_test as tw1  # noqa: E402  (same smoothing as the source)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "h1_hust"
SEALED = OUT / "sealed"
N_OPEN = 100                      # largest L1 budget (D3: N = 25 / 50 / 100)
KEY = "FINAL_EVALUATION"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def throughput_axis(q_ah):
    """Ah throughput per cycle, identical to TW1: cumulative sum of the 5-cycle running median."""
    return np.cumsum(tw1.running_median(np.asarray(q_ah, float), 5))


def split_test(cyc, n_open=N_OPEN):
    """Cut a Test cell at cycle n_open on the RAW values. Returns (open, sealed) index masks."""
    cyc = np.asarray(cyc)
    return cyc <= n_open, cyc > n_open


def load_test_sealed(confirm=None, path=None):
    """The only way to read the sealed test curves.  Use it once, for the final scoring."""
    if confirm != KEY:
        raise PermissionError(f"sealed test data: pass confirm='{KEY}' only for the final evaluation")
    return pd.read_csv(path or SEALED / "hust_test_sealed.csv")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def selftest():
    # split happens on raw cycles; open part ends exactly at N_OPEN
    cyc = np.arange(1, 301)
    o, s = split_test(cyc)
    assert o.sum() == 100 and s.sum() == 200 and not (o & s).any() and (o | s).all()
    # the HUST axis is the same as TW1's internal axis
    n = np.arange(1, 801)
    q = 1.08 - 0.30 * (n / 700) ** 3
    res = tw1.prepare(n, q)
    ax = throughput_axis(q)
    assert res["eol_how"] == "crossing" and np.allclose(ax[: len(res["ah"])], res["ah"])
    # smoothing the open part alone must not use sealed cycles
    ax_open = throughput_axis(q[:100])
    assert np.isclose(ax_open[-1], np.cumsum(tw1.running_median(q[:100], 5))[-1])
    # the seal
    try:
        load_test_sealed()
        raise AssertionError("seal failed")
    except PermissionError:
        pass
    print("SELF-TEST PASSED (raw split, TW1-identical throughput axis, seal)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=g1.DEFAULT_DATA)
    ap.add_argument("--protocols", type=Path, default=g1.DEFAULT_PROTO)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if not args.protocols.exists() or not args.data_dir.exists():
        sys.exit(f"ERROR: need {args.protocols} and {args.data_dir}")
    proto = pd.read_csv(args.protocols)
    if len(proto) != g1.N_CELLS or set(proto.data_attribute_Ma2022) != {"Train", "Test"}:
        sys.exit("ERROR: protocol table must have 77 rows with data attribute Train / Test")
    train, t_open, t_sealed, short = [], [], [], []
    for i, r in proto.iterrows():
        cyc, q = g1.load_dq(args.data_dir / f"{r.channel_file}.pkl")
        q_ah, _ = g1.to_ah(q, r.channel_file)
        if np.any(np.diff(cyc) != 1) or cyc[0] != 1:
            sys.exit(f"ERROR: {r.channel_file}: cycles are not 1, 2, 3, ... without gaps")
        df = pd.DataFrame(dict(channel=r.channel_file, protocol=r.protocol,
                               data_attribute=r.data_attribute_Ma2022, cycle=cyc.astype(int), q_ah=q_ah))
        if r.data_attribute_Ma2022 == "Train":
            train.append(df)
        else:
            o, s = split_test(cyc)
            if s.sum() < 10:              # open part would contain (almost) the whole life
                short.append(r.channel_file)
            t_open.append(df[o])
            t_sealed.append(df[s])
        print(f"  {i + 1:2d}/{g1.N_CELLS} {r.channel_file:5s} done")
    if short:
        sys.exit(f"ERROR: {len(short)} Test cell(s) have fewer than {N_OPEN + 10} cycles; the L1 window "
                 f"N = {N_OPEN} would reveal end of life. Stop and discuss before going on (no values shown).")
    OUT.mkdir(parents=True, exist_ok=True)
    SEALED.mkdir(parents=True, exist_ok=True)
    files = {"hust_train_full.csv": pd.concat(train), "hust_test_open.csv": pd.concat(t_open),
             "sealed/hust_test_sealed.csv": pd.concat(t_sealed)}
    manifest = {}
    for name, d in files.items():
        p = OUT / name
        d.to_csv(p, index=False)
        manifest[name] = dict(cells=int(d.channel.nunique()), sha256=sha256(p))
        if not name.startswith("sealed"):         # the sealed row count would reveal summed test lives
            manifest[name]["rows"] = int(len(d))
    (SEALED / "README.txt").write_text(
        "SEALED: full-life capacity of the 22 HUST test cells after cycle 100.\n"
        "Do not open, plot or load this file before the final evaluation.\n"
        f"The only permitted loader: h1_build_hust_tables.load_test_sealed(confirm='{KEY}').\n"
        "Its SHA-256 fingerprint is stored in ../h1_manifest.json.\n", encoding="utf-8")
    (OUT / "h1_manifest.json").write_text(json.dumps(dict(n_open=N_OPEN, files=manifest), indent=2))
    log("HUST tables built (raw discharge capacity per cycle, Ah)")
    log(f"  Train cells, full life : {manifest['hust_train_full.csv']['cells']} cells")
    log(f"  Test cells, open part  : {manifest['hust_test_open.csv']['cells']} cells, cycles 1..{N_OPEN} "
        f"({manifest['hust_test_open.csv']['rows']} rows = {manifest['hust_test_open.csv']['cells']} x {N_OPEN}: "
        f"{'OK' if manifest['hust_test_open.csv']['rows'] == 22 * N_OPEN else 'CHECK'})")
    log(f"  Test cells, SEALED     : {manifest['sealed/hust_test_sealed.csv']['cells']} cells (row count not shown)")
    log("  every Test cell has more than 110 cycles: the L1 window never reaches end of life")
    log("  SHA-256 fingerprints stored in h1_manifest.json")
    (OUT / "h1_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
