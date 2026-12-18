"""
g1_hust_eol_gate.py  -  Thesis V2: gate check on the target data (HUST), first step after the
                         pre-registration became final (18 Dec 2026, 17:43 CET)

WHY (engineering meaning)
    The pre-registration (page 08, section 5) fixes end of life (EOL) at 80 % of nominal capacity,
    0.88 Ah, for source AND target, with the same rule.  Before any model is trained we must know,
    for every HUST cell, one thing only: does the recorded test reach end of life?
        yes -> the cell can serve as test truth (if it is one of Ma et al.'s 22 test cells) or as a
               full-life training cell (L2)
        no  -> the cell is used as input only, never as test truth
    This is the FIRST time HUST capacity data is opened.  To keep the test cells untouched, the
    script stores and prints only yes / no and data-quality flags - no capacities, no cycle
    numbers, no lifetimes.

RULE (identical to the source, TW1 function prepare(), imported unchanged)
    discharge capacity per cycle -> 5-cycle running median ->
      "crossing"      : the smoothed capacity falls below 0.88 Ah (at cycle index >= 10), or
      "end_of_record" : no value below 0.88 Ah, but one of the last 5 values is within 5 mAh of it
                        and the last 20 cycles slope downwards (test stopped AT end of life)
      otherwise       : end of life not reached

DATA   HUST pickles (Ma et al. 2022, Mendeley 10.17632/nsc7hnsg4s.2): one file per cell, e.g. 1-1.pkl,
       layout {'1-1': {'rul':{cycle:int}, 'dq':{cycle:float}, 'data':{cycle:DataFrame}}} (KB 142/143).
       Only 'dq' (discharge capacity per cycle) is read; 'rul' (authors' label) and 'data' are ignored.
       hust_cell_protocols.csv: protocol, channel_file, data_attribute_Ma2022, C1..C4 (no outcomes).
SAFETY Pickle files can run code when opened.  The loader accepts only the exact object types found
       in the structure check s0 (KB 142) and stops with the name of anything else.
RUN    python code/g1_hust_eol_gate.py                (self-test: --selftest)
OUT    outputs/g1_gate/g1_gate.csv, g1_report.txt
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tw1_collapse_test as tw1  # noqa: E402  (same end-of-life rule as the source)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = Path(r"D:\Master's Thesis\Thesis_V2\target_hust\our_data")
DEFAULT_PROTO = Path(r"D:\Master's Thesis\Thesis_V2\target_hust\hust_cell_protocols.csv")
OUT = ROOT / "outputs" / "g1_gate"
N_CELLS = 77
ALLOWED = {  # exact names from the s0 safe scan (KB 142)
    ("builtins", "slice"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
}
report = []


def log(s=""):
    print(s)
    report.append(str(s))


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked object type {module}.{name} - not in the s0 allow-list; "
                                         f"report this name before anything else is done")
        return super().find_class(module, name)


def load_dq(path):
    """Discharge capacity per cycle from one HUST file, as (cycle array, capacity array) in the
    file's own unit."""
    with open(path, "rb") as f:
        obj = SafeUnpickler(f).load()
    key = path.stem
    if key not in obj or "dq" not in obj[key]:
        raise ValueError(f"{path.name}: expected top-level key '{key}' with field 'dq'")
    dq = obj[key]["dq"]
    cyc = np.array(sorted(dq), dtype=float)
    q = np.array([dq[c] for c in sorted(dq)], dtype=float)
    return cyc, q


def to_ah(q, name):
    """Unit check without printing values: Ah (about 1.1) or mAh (about 1100)."""
    m = float(np.nanmedian(q[:10]))
    if 0.5 < m < 1.5:
        return q, "Ah"
    if 500 < m < 1500:
        return q / 1000.0, "mAh"
    raise ValueError(f"{name}: start capacity is neither in Ah nor in mAh range - stop and check")


def gate(cyc, q_ah):
    """Yes / no end of life with the TW1 rule, plus quality flags. Returns no capacities."""
    flags = []
    if np.any(~np.isfinite(q_ah)) or np.any(q_ah <= 0):
        flags.append("nonpositive_or_missing_values")
    if np.nanmedian(q_ah[:10]) < tw1.EOL_AH:
        flags.append("starts_below_eol")
    if len(q_ah) < 30:
        flags.append("fewer_than_30_cycles")
    qs = tw1.running_median(q_ah, 5)
    if np.any(qs[:10] < tw1.EOL_AH):
        flags.append("smoothed_below_eol_in_first_10_cycles")   # would hide a later crossing
    res = tw1.prepare(cyc, q_ah)
    # diagnostics that say HOW the record ends, without any capacity value or cycle number
    raw_below = q_ah < tw1.EOL_AH
    diag = dict(n_raw_below_eol=int(raw_below.sum()),
                raw_below_only_in_last_3=bool(raw_below.any() and not raw_below[:-3].any()),
                last_raw_within_5mAh=bool(abs(q_ah[-1] - tw1.EOL_AH) <= tw1.END_TOL))
    if res is None:
        return False, "not_reached", flags, diag
    return True, res["eol_how"], flags, diag


def selftest():
    n = np.arange(1, 801)
    fade = 1.08 - 0.30 * (n / 700) ** 3                      # crosses 0.88 Ah near cycle 620
    assert gate(n, fade)[:2] == (True, "crossing")
    k = int(np.argmax(fade < 0.88)) + 1                      # test stopped at the first value below 0.88
    d = gate(n[:k], fade[:k])
    assert d[0] and d[3]["raw_below_only_in_last_3"] and d[3]["n_raw_below_eol"] == 1, d
    stop = n[:600]                                           # stopped at 0.882 Ah, still falling
    q = 1.08 - 0.198 * (stop / 600) ** 3
    assert gate(stop, q)[:2] == (True, "end_of_record"), gate(stop, q)
    short = 1.08 - 0.05 * (n[:400] / 400)                    # still at 1.03 Ah
    assert gate(n[:400], short)[:2] == (False, "not_reached")
    assert to_ah(np.full(10, 1080.0), "x")[1] == "mAh" and to_ah(np.full(10, 1.08), "x")[1] == "Ah"

    class Evil:                                              # a pickle that would run code
        def __reduce__(self):
            return (print, ("this must never run",))
    import io
    try:
        SafeUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()
        raise AssertionError("allow-list failed")
    except pickle.UnpicklingError:
        pass
    print("SELF-TEST PASSED (crossing, end of record, not reached, unit check, pickle allow-list)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--protocols", type=Path, default=DEFAULT_PROTO)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if not args.protocols.exists() or not args.data_dir.exists():
        sys.exit(f"ERROR: need {args.protocols} and {args.data_dir}")
    proto = pd.read_csv(args.protocols)
    need = {"protocol", "channel_file", "data_attribute_Ma2022"}
    if not need <= set(proto.columns):
        sys.exit(f"ERROR: {args.protocols} lacks {sorted(need - set(proto.columns))}")
    if len(proto) != N_CELLS:
        sys.exit(f"ERROR: expected {N_CELLS} protocols, found {len(proto)}")
    rows, units = [], set()
    for i, r in proto.iterrows():
        path = args.data_dir / f"{r.channel_file}.pkl"
        if not path.exists():
            sys.exit(f"ERROR: missing file {path}")
        cyc, q = load_dq(path)
        q_ah, unit = to_ah(q, path.name)
        units.add(unit)
        ok, how, flags, diag = gate(cyc, q_ah)
        rows.append(dict(protocol=r.protocol, channel=r.channel_file, data_attribute=r.data_attribute_Ma2022,
                         reaches_eol=ok, eol_how=how, quality_flags=";".join(flags), **diag))
        print(f"  {i + 1:2d}/{N_CELLS} {r.channel_file:5s} done")       # progress only, no values
    g = pd.DataFrame(rows)
    log(f"HUST end-of-life gate (EOL = {tw1.EOL_AH} Ah, rule = TW1 prepare(), same as source)")
    log(f"files read: {len(g)}; capacity unit detected: {sorted(units)}")
    log("")
    log("reaches end of life, by Ma et al.'s data attribute:")
    tab = g.groupby(["data_attribute", "eol_how"]).size().unstack(fill_value=0)
    log(tab.to_string())
    log("")
    for attr in sorted(g.data_attribute.unique()):
        d = g[g.data_attribute == attr]
        log(f"{attr}: {int(d.reaches_eol.sum())} of {len(d)} reach end of life")
        miss = d[~d.reaches_eol].channel.tolist()
        if miss:
            log(f"  not reached (input only, never test truth): {', '.join(miss)}")
    # note: the column must not be called "flags" - that name is a built-in pandas attribute
    fl = g[g["quality_flags"] != ""]
    log("")
    log(f"cells with quality flags: {len(fl)}" + ("" if fl.empty else "\n" + fl[["channel", "data_attribute",
                                                   "quality_flags"]].to_string(index=False)))
    log("")
    log("how the records end (no values, only counts of cells):")
    log(f"  cells with at least one raw value below 0.88 Ah: {int((g.n_raw_below_eol > 0).sum())} of {len(g)}")
    log(f"  cells whose raw values below 0.88 Ah lie only in the last 3 cycles: "
        f"{int(g.raw_below_only_in_last_3.sum())} of {len(g)}")
    log(f"  cells whose last raw value is within 5 mAh of 0.88 Ah: {int(g.last_raw_within_5mAh.sum())} of {len(g)}")
    log(f"  number of raw values below 0.88 Ah per cell (value: number of cells): "
        f"{g.n_raw_below_eol.value_counts().sort_index().to_dict()}")
    OUT.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT / "g1_gate.csv", index=False)
    (OUT / "g1_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
