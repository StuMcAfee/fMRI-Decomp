"""Rest versus task (user, 2026-12-17): does evoked activity make neural BOLD-like signal and cortical networks more
reliably identifiable? Compares parcel pipeline outputs.

Per output: k, removed non-neural components, reliable coverage, dominance, node count, integration measures.
Per pair of outputs of equal length and independent data (rest first half vs second half; task run 1 vs run 2):
  - map reproducibility: stage-3 component maps on the parcels both share, matched by |correlation| (Hungarian);
    median matched |r| and the share of components with a match of at least 0.5;
  - partition agreement: adjusted Rand index of the two strongest-component partitions (label-free), and of each
    with Yeo-7;
  - connectivity reproducibility: correlation of the edges beyond the brain-wide pattern (main parcel sets).
The pair for the state comparison (rest whole run vs the two task runs joined) is reported the same way.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def _single(d) -> dict:
    d = Path(d)
    pj = json.loads((d / "pipeline.json").read_text())
    m, s3 = pj["metrics"], pj["stage3"]
    main = pj.get("integration", {}).get("main: reliable parcels", {})
    comps = s3.get("components", [])
    return {"dir": str(d), "n_frames": pj["n_frames"], "k": s3["k"], "k_thermal": s3["k_mp"], "removed": pj["stage2"]["n_removed"],
            "coverage_pct": m["reliable_coverage_pct"], "node_count": m["node_count"],
            "dominated_pct": m.get("dominated_pct"), "shared_pct": m.get("undominated_pct"), "weak_pct": m.get("weak_pct"),
            "pr": main.get("pr"), "pr_resid": main.get("pr_resid"), "global_share": main.get("global_share"),
            "edge_density": main.get("edge_density"), "pc_yeo7": (main.get("pc") or {}).get("Yeo-7"),
            "seg_yeo7": (main.get("seg") or {}).get("Yeo-7"),
            "components_yeo7_r_over_0_3": int(sum(1 for c in comps if (c.get("yeo7_r") or 0) >= 0.3)),
            "coherence_median": float(np.median([c["coherence"] for c in comps if c.get("coherence") is not None])) if comps else None,
            "signal_sd_band_median": m.get("signal_sd_band_median"), "noise_sd_band_median": m.get("noise_sd_band_median")}


def _parcels(d):
    with open(Path(d) / "parcels.tsv") as fh:
        return {int(r["parcel"]): r for r in csv.DictReader(fh, delimiter="\t")}


def pair(dir_a, dir_b) -> dict:
    from sklearn.metrics import adjusted_rand_score

    from .decompose import hungarian_abs_corr
    A, B = np.load(Path(dir_a) / "stage3.npz"), np.load(Path(dir_b) / "stage3.npz")
    ia, ib = list(A["ids"]), list(B["ids"])
    common = sorted(set(int(x) for x in ia) & set(int(x) for x in ib))
    pa, pb = {int(p): i for i, p in enumerate(ia)}, {int(p): i for i, p in enumerate(ib)}
    xa, xb = [pa[p] for p in common], [pb[p] for p in common]
    out = {"n_common_parcels": len(common)}
    Ma, Mb = A["maps"][xa], B["maps"][xb]
    if Ma.shape[1] and Mb.shape[1]:
        small, big = (Ma, Mb) if Ma.shape[1] <= Mb.shape[1] else (Mb, Ma)
        _, r = hungarian_abs_corr(small, big)
        out.update({"k_a": int(Ma.shape[1]), "k_b": int(Mb.shape[1]), "map_r_median": round(float(np.median(r)), 3),
                    "map_matched_over_0_5": round(float((r >= 0.5).mean()), 3), "map_r": [round(float(x), 3) for x in sorted(r, reverse=True)]})
    sa, sb = A["strongest"][xa], B["strongest"][xb]
    out["partition_ari"] = round(float(adjusted_rand_score(sa, sb)), 3)
    ya = _parcels(dir_a)
    yeo = np.array([ya.get(p, {}).get("yeo7", "") for p in common], dtype=object)
    okn = yeo != ""
    out["partition_ari_yeo7_a"] = round(float(adjusted_rand_score(sa[okn], yeo[okn])), 3)
    out["partition_ari_yeo7_b"] = round(float(adjusted_rand_score(sb[okn], yeo[okn])), 3)
    ca, cb = Path(dir_a) / "connectivity.npz", Path(dir_b) / "connectivity.npz"
    if ca.exists() and cb.exists():
        Ca, Cb = np.load(ca), np.load(cb)
        qa, qb = {int(p): i for i, p in enumerate(Ca["ids"])}, {int(p): i for i, p in enumerate(Cb["ids"])}
        cc = sorted(set(qa) & set(qb))
        ua, ub = [qa[p] for p in cc], [qb[p] for p in cc]
        Ea, Eb = Ca["corr_beyond_first"][np.ix_(ua, ua)], Cb["corr_beyond_first"][np.ix_(ub, ub)]
        iu = np.triu_indices(len(cc), 1)
        va, vb = Ea[iu].astype(float), Eb[iu].astype(float)
        ok = np.isfinite(va) & np.isfinite(vb)
        out["edges_common_parcels"] = len(cc)
        out["edge_r"] = round(float(np.corrcoef(va[ok], vb[ok])[0, 1]), 3) if ok.sum() > 10 else None
    return out


def compare(singles: dict, pairs: dict, out_dir) -> dict:
    from . import io
    res = {"outputs": {k: _single(v) for k, v in singles.items()},
           "pairs": {k: {"a": a, "b": b, **pair(a, b)} for k, (a, b) in pairs.items()}}
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    io.write_json(o / "rest_task_comparison.json", res)
    io.write_text(o / "rest_task_comparison.md", render(res))
    return res


def render(res: dict) -> str:
    f = lambda v, n=3: "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
    keys = [("n_frames", "frames"), ("k", "k (map fidelity)"), ("k_thermal", "k (thermal)"), ("removed", "non-neural removed"),
            ("coverage_pct", "reliable coverage %"), ("signal_sd_band_median", "in-band signal SD (1/s)"),
            ("noise_sd_band_median", "in-band noise SD (1/s)"), ("dominated_pct", "dominated %"), ("shared_pct", "shared %"),
            ("weak_pct", "weak %"), ("node_count", "node count"), ("components_yeo7_r_over_0_3", "components with Yeo-7 r >= 0.3"),
            ("coherence_median", "spatial coherence (median)"), ("pr_resid", "PR without first"), ("global_share", "global share"),
            ("edge_density", "edge density"), ("pc_yeo7", "PC Yeo-7"), ("seg_yeo7", "segregation Yeo-7")]
    names = list(res["outputs"])
    L = ["# Rest versus task: parcel pipeline comparison", "", "| measure | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for k, lab in keys:
        L.append(f"| {lab} | " + " | ".join(f(res["outputs"][n].get(k)) for n in names) + " |")
    L += ["", "## Reproducibility between independent data of equal length", "",
          "| pair | parcels | k (a, b) | matched map r (median) | maps matched >= 0.5 | partition ARI | ARI with Yeo-7 (a, b) | edge r |",
          "|---|---|---|---|---|---|---|---|"]
    for n, p in res["pairs"].items():
        L.append(f"| {n} | {p['n_common_parcels']} | {p.get('k_a')}, {p.get('k_b')} | {f(p.get('map_r_median'))} | {f(p.get('map_matched_over_0_5'))} | "
                 f"{f(p.get('partition_ari'))} | {f(p.get('partition_ari_yeo7_a'))}, {f(p.get('partition_ari_yeo7_b'))} | {f(p.get('edge_r'))} |")
    L += ["", "Pairs of equal length compare like with like: rest first half vs second half, task run 1 vs run 2 (separate runs, "
          "each motion-corrected and registered on its own). Higher map r, partition ARI and edge r mean the networks found are more "
          "reproducible. The state pair (whole rest vs the two task runs joined) shows how similar the two states' organisation is."]
    return "\n".join(L) + "\n"
