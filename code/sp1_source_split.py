"""
sp1_source_split.py  -  Thesis V2: train / validation split of the 78 Severson source cells
                          (approved by the user 18 Dec 2026, 19:57 CET)

WHY (engineering meaning)
    Every model is fitted on Severson "training" cells; its settings (e.g. number of training epochs,
    learning rate) are chosen on Severson "validation" cells it has never been fitted on.  The split is
    made per CELL: all cycles of one cell are on the same side, otherwise the model would see parts
    of a validation cell's curve during training (leakage).

RULE (fixed before running)
    * 80 % training / 20 % validation  ->  16 of 78 cells for validation
    * stratified by batch: each batch keeps its share on both sides; the 16 validation places are
      shared out by the largest-remainder method (2017-05-12: 36 x 0.2 = 7.2 -> 7;
      2017-06-30: 42 x 0.2 = 8.4 -> 8, plus the one remaining place for the larger remainder -> 9)
    * random draw inside each batch with a fixed seed (20261218), so the split is exactly reproducible
    * the result is saved with a SHA-256 fingerprint
    HUST is not split here: its Train / Test attribute is Ma et al.'s (D5, pre-registered).

DATA   outputs/n0_inputs/static_inputs.csv
RUN    python code/sp1_source_split.py            (self-test: --selftest)
OUT    outputs/sp1_split/source_split.csv, sp1_report.txt, sp1_manifest.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "outputs" / "n0_inputs" / "static_inputs.csv"
OUT = ROOT / "outputs" / "sp1_split"
SEED, VAL_SHARE, N_SEV = 20261218, 0.20, 78
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def allocate(counts, share):
    """Largest-remainder allocation of round(share * total) validation places over the groups."""
    total = int(round(share * sum(counts.values())))
    raw = {g: share * n for g, n in counts.items()}
    alloc = {g: int(np.floor(v)) for g, v in raw.items()}
    for g in sorted(raw, key=lambda g: raw[g] - alloc[g], reverse=True)[: total - sum(alloc.values())]:
        alloc[g] += 1
    return alloc


def split(cells, seed=SEED, share=VAL_SHARE):
    """cells: DataFrame with columns cell, batch. Returns the same rows with role train / validation."""
    rng = np.random.default_rng(seed)
    alloc = allocate(cells.groupby("batch").size().to_dict(), share)
    roles = {}
    for b in sorted(alloc):
        ids = sorted(cells.loc[cells.batch == b, "cell"])          # sorted first -> order-independent
        val = set(rng.choice(ids, size=alloc[b], replace=False))
        roles.update({c: ("validation" if c in val else "train") for c in ids})
    out = cells.assign(role=cells.cell.map(roles))
    return out, alloc


def selftest():
    assert allocate({"A": 36, "B": 42}, 0.2) == {"A": 7, "B": 9}
    cells = pd.DataFrame(dict(cell=[f"a{i}" for i in range(36)] + [f"b{i}" for i in range(42)],
                              batch=["A"] * 36 + ["B"] * 42))
    s1, _ = split(cells)
    s2, _ = split(cells.sample(frac=1, random_state=3))            # input order must not matter
    assert (s1.set_index("cell").role == s2.set_index("cell").role.reindex(s1.cell)).all()
    assert (s1.role == "validation").sum() == 16 and s1.cell.is_unique
    assert s1.groupby("batch").role.apply(lambda r: (r == "validation").sum()).to_dict() == {"A": 7, "B": 9}
    s3, _ = split(cells, seed=1)
    assert not (s1.role.values == s3.role.values).all()            # the seed really matters
    print("SELF-TEST PASSED (largest-remainder allocation, stratification, reproducibility)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if not STATIC.exists():
        sys.exit(f"ERROR: missing {STATIC} (run n0_build_inputs.py first)")
    st = pd.read_csv(STATIC)
    sev = st[st.domain == "Severson"][["cell", "batch", "policy"]].reset_index(drop=True)
    if len(sev) != N_SEV or not sev.cell.is_unique:
        sys.exit(f"ERROR: expected {N_SEV} unique Severson cells, found {len(sev)}")
    out, alloc = split(sev)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "source_split.csv"
    out.sort_values(["role", "batch", "cell"]).to_csv(p, index=False)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "sp1_manifest.json").write_text(json.dumps(dict(seed=SEED, val_share=VAL_SHARE, allocation=alloc,
                                                           source_split_sha256=digest), indent=2))
    log(f"source split (seed {SEED}, {VAL_SHARE:.0%} validation, stratified by batch, largest remainder)")
    tab = out.groupby(["batch", "role"]).size().unstack(fill_value=0)
    log(tab.to_string())
    log(f"total: train {int((out.role == 'train').sum())}, validation {int((out.role == 'validation').sum())}")
    log("validation cells:")
    for _, r in out[out.role == "validation"].sort_values(["batch", "cell"]).iterrows():
        log(f"  {r.cell}  {r.batch}  {r.policy}")
    log(f"SHA-256 of source_split.csv: {digest}")
    (OUT / "sp1_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
