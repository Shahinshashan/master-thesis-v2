"""
d1_l1_influence.py  -  Thesis V2: diagnostic - does the basic network USE the observed early cycles (L1)?

WHY
    In the nn1 l0l1 summary the predicted end of life of every test cell is the same at N = 0, 25, 50
    and 100 observed cycles, in every arm.  Two explanations are possible:
      (a) a bug: the observed cycles never reach the network;
      (b) the network receives them but has learned to (almost) ignore them, or their influence fades
          over the hundreds of cycles between the observation window and end of life.
    This script compares the network's PREDICTIONS with and without observed cycles - for the test cells
    (predictions only; nothing sealed is opened) and for the 16 Severson validation cells (source data).
    No HUST outcome is read or printed.

OUTPUT per arm and seed (all numbers are differences between two predictions, in Q/Q_nom):
    inside the window   : max |Q(N=100) - Q(N=0)| over cycles 1..100
    after the window    : max |Q(N=100) - Q(N=0)| over cycles 101..300 and over the rest
    end of life         : predicted end of life with N=100 minus with N=0 (cycles)
RUN    python code/d1_l1_influence.py
OUT    outputs/nn1_basic/d1_report.txt
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_common as nc  # noqa: E402
import nn0_mlp_test as nn0  # noqa: E402
import nn1_basic_physics as n1  # noqa: E402

report = []


def log(s=""):
    print(s, flush=True)
    report.append(str(s))


def load_model(run_id, device):
    ck = torch.load(n1.OUT / "models" / f"{run_id}.pt", map_location=device, weights_only=False)
    m = nn0.SeqNet("plain", 3).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    sc = nc.Scaler()
    sc.mean, sc.std = np.asarray(ck["scaler_mean"]), np.asarray(ck["scaler_std"])
    return m, sc


def diff_stats(p0, p1, n=100):
    a = np.abs(p1 - p0)
    return a[:, :n].max(), a[:, n:300].max(), a[:, 300:].max() if a.shape[1] > 300 else np.nan


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = n1.setup(device)
    sev, ht, open_y, test_ids, qref, ah_ref, s_of_f = ctx
    val = sorted(c for c, d in sev.items() if d["role"] == "validation")
    log("d1 - does the basic network use the observed early cycles? (differences between PREDICTIONS)")
    log("     columns: max |Q(N=100) - Q(N=0)| inside cycles 1-100 | cycles 101-300 | after 300 | "
        "shift of predicted end of life (cycles)")
    for arm in n1.ARMS:
        s_of = s_of_f(arm)
        cells = n1.attach_clock(sev, arm, s_of, qref, ah_ref)
        for seed in n1.SEEDS:
            m, sc = load_model(f"L0_{arm}_s{seed}", device)
            # test cells (predictions only)
            cyc, p0 = n1.predict_test(m, sc, arm, test_ids, s_of, qref, ah_ref, open_y, 0, device, horizon=3000)
            _, p1 = n1.predict_test(m, sc, arm, test_ids, s_of, qref, ah_ref, open_y, 100, device, horizon=3000)
            d_in, d_mid, d_late = diff_stats(p0, p1)
            e0 = np.array([nc.predicted_eol(cyc, r) for r in p0])
            e1 = np.array([nc.predicted_eol(cyc, r) for r in p1])
            # Severson validation cells (source data)
            outs = []
            for n in (0, 100):
                st, seq, tg, scm = nc.make_batch(cells, val, [n] * len(val), sc)
                with torch.no_grad():
                    outs.append(m(torch.tensor(st, device=device), torch.tensor(seq, device=device)).cpu().numpy())
            v_in, v_mid, v_late = diff_stats(outs[0], outs[1])
            log(f"  {arm:10s} seed {seed}  HUST test: {d_in:.4f} | {d_mid:.4f} | {d_late:.4f} | "
                f"EOL shift max {np.nanmax(np.abs(e1 - e0)):6.1f}   ||  Severson val: {v_in:.4f} | {v_mid:.4f} | "
                f"{v_late:.4f}")
    log("")
    log("reading: values near 0 inside cycles 1-100 = the observations do not reach the output (bug); "
        "large inside but near 0 later = the network uses them only locally and the effect fades")
    (n1.OUT / "d1_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {n1.OUT / 'd1_report.txt'}")


if __name__ == "__main__":
    main()
