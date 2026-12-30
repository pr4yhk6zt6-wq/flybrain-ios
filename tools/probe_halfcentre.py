#!/usr/bin/env python3
"""
Item 17 probe: search for reciprocal-inhibitory half-centre pairs across
tripod A (T1_L, T2_R, T3_L) vs tripod B (T1_R, T2_L, T3_R) premotor neurons.

Implements the exact next measurement named in docs/STATUS_TH.md §4:
  "(1) ค้นหา half-centre ใน 7,033 เซลล์ (การยับยั้งซึ่งกันและกันที่ไปคนละ tripod)"

Usage:
  # Self-test in sandbox (no external data required):
  python3 tools/probe_halfcentre.py --synthetic

  # Real BANC edge table (columns: pre, post, weight, nt_sign):
  python3 tools/probe_halfcentre.py --edges data/banc/edges.parquet --out reports/halfcentre.json
"""

import argparse
import json
import numpy as np


def find_half_centres(pre: np.ndarray, post: np.ndarray, signed_w: np.ndarray,
                      tripod_a: set, tripod_b: set, min_abs_w: float = 3.0):
    """Return reciprocal inhibitory pairs (u in A, v in B) with u -> v < 0 and v -> u < 0."""
    inh_ab = {}
    inh_ba = {}
    for u, v, w in zip(pre, post, signed_w):
        if w >= -min_abs_w:
            continue
        u, v = int(u), int(v)
        if u in tripod_a and v in tripod_b:
            inh_ab[(u, v)] = float(w)
        elif u in tripod_b and v in tripod_a:
            inh_ba[(u, v)] = float(w)

    pairs = []
    for (u, v), w_uv in inh_ab.items():
        if (v, u) in inh_ba:
            w_vu = inh_ba[(v, u)]
            pairs.append({
                "neuron_a": u,
                "neuron_b": v,
                "w_a_to_b": w_uv,
                "w_b_to_a": w_vu,
                "strength": round(abs(w_uv * w_vu) ** 0.5, 4),
            })
    pairs.sort(key=lambda p: p["strength"], reverse=True)
    return {
        "inh_a_to_b": len(inh_ab),
        "inh_b_to_a": len(inh_ba),
        "reciprocal_pairs": len(pairs),
        "top_pairs": pairs[:25],
    }


def run_synthetic(seed: int = 7, min_abs_w: float = 3.0):
    rng = np.random.default_rng(seed)
    n_a, n_b = 40, 40
    tripod_a = set(range(n_a))
    tripod_b = set(range(n_a, n_a + n_b))

    pre, post, w = [], [], []
    # Inject 3 known reciprocal inhibitory half-centre pairs
    for k in range(3):
        a, b = k, n_a + k
        pre.extend([a, b])
        post.extend([b, a])
        w.extend([-(6.0 + k * 2.0), -(5.5 + k * 1.5)])

    # Add random background connections
    for _ in range(400):
        u = int(rng.integers(0, n_a + n_b))
        v = int(rng.integers(0, n_a + n_b))
        if u == v:
            continue
        sign = -1.0 if rng.random() < 0.2 else 1.0
        mag = float(rng.uniform(1.0, 7.0))
        pre.append(u)
        post.append(v)
        w.append(sign * mag)

    res = find_half_centres(
        np.array(pre), np.array(post), np.array(w),
        tripod_a, tripod_b, min_abs_w=min_abs_w
    )
    assert res["reciprocal_pairs"] >= 3, "Synthetic check failed to find injected half-centres"
    return res


def main():
    ap = argparse.ArgumentParser(description="Find reciprocal-inhibitory half-centre pairs across tripod A/B.")
    ap.add_argument("--synthetic", action="store_true", help="Run deterministic self-test.")
    ap.add_argument("--edges", type=str, help="Path to edge table (.parquet or .csv) with pre, post, weight, nt_sign.")
    ap.add_argument("--tripod-a", type=str, help="JSON file listing integer neuron IDs biased to tripod A.")
    ap.add_argument("--tripod-b", type=str, help="JSON file listing integer neuron IDs biased to tripod B.")
    ap.add_argument("--min-abs-w", type=float, default=3.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.synthetic:
        res = run_synthetic(min_abs_w=args.min_abs_w)
    elif args.edges and args.tripod_a and args.tripod_b:
        import pandas as pd
        df = pd.read_parquet(args.edges) if args.edges.endswith(".parquet") else pd.read_csv(args.edges)
        sign = df["nt_sign"].to_numpy() if "nt_sign" in df.columns else 1.0
        signed_w = df["weight"].to_numpy(dtype=np.float64) * sign
        tripod_a = set(json.load(open(args.tripod_a)))
        tripod_b = set(json.load(open(args.tripod_b)))
        res = find_half_centres(df["pre"].to_numpy(), df["post"].to_numpy(), signed_w, tripod_a, tripod_b, args.min_abs_w)
    else:
        ap.error("Provide --synthetic OR (--edges, --tripod-a, --tripod-b).")

    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
