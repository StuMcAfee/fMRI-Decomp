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

State contrast of reliability (user, 2026-12-17: does evoked activity raise the signal share of slow BOLD-like
variance?): on parcels with voxels in all four equal-length pieces (rest halves h1, h2; task runs t1, t2), per parcel
the reliability (after and before stage 2), in-band signal SD and thermal noise SD; task - rest as the mean of the
two task runs minus the mean of the two rest halves; its reproducibility as the correlation across parcels between
two independent estimates (t1 - h1 and t2 - h2); per Yeo-7 network the median difference and the share of parcels
where both estimates agree in sign. The noise ratio (task / rest) checks that the acquisition was comparable: a
reliability difference with equal noise comes from signal amplitude.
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


_STATE_COLS = (("reliability", "reliability (after stage 2)"), ("reliability_before_stage2", "reliability (before stage 2)"),
               ("signal_sd_band", "in-band signal SD (1/s)"), ("noise_sd_band", "in-band noise SD (1/s)"))


def _vals(rows: dict, ids, col) -> np.ndarray:
    def g(p):
        try:
            return float(rows[p][col])
        except (KeyError, TypeError, ValueError):
            return np.nan
    return np.array([g(p) for p in ids])


def state_contrast(rest_dirs, task_dirs) -> dict:
    """Reliability, signal and noise per parcel: task minus rest, with its reproducibility (module docstring)."""
    if len(rest_dirs) != 2 or len(task_dirs) != 2:
        raise ValueError("state contrast needs two rest pieces and two task pieces of equal length")
    P = [_parcels(d) for d in (*rest_dirs, *task_dirs)]
    ids = sorted(set.intersection(*[set(x) for x in P]))
    nets = np.array([P[0][p].get("yeo7", "") for p in ids], dtype=object)
    out = {"rest": [str(d) for d in rest_dirs], "task": [str(d) for d in task_dirs], "n_parcels": len(ids), "ids": ids, "measures": {}}
    for col, lab in _STATE_COLS:
        h1, h2, t1, t2 = (_vals(x, ids, col) for x in P)
        if not np.isfinite(h1).any():
            continue
        rest, task = (h1 + h2) / 2, (t1 + t2) / 2
        d, d1, d2 = task - rest, t1 - h1, t2 - h2
        ok = np.isfinite(d1) & np.isfinite(d2)
        m = {"label": lab, "rest_median": float(np.nanmedian(rest)), "task_median": float(np.nanmedian(task)),
             "diff_median": float(np.nanmedian(d)), "diff_reproducibility_r": float(np.corrcoef(d1[ok], d2[ok])[0, 1]) if ok.sum() > 10 else None,
             "within_rest_r": float(np.corrcoef(h1[ok], h2[ok])[0, 1]) if ok.sum() > 10 else None,
             "within_task_r": float(np.corrcoef(t1[ok], t2[ok])[0, 1]) if ok.sum() > 10 else None,
             "rest": rest, "task": task, "diff": d, "networks": {}}
        if col == "noise_sd_band":
            with np.errstate(divide="ignore", invalid="ignore"):
                m["task_over_rest_median"] = float(np.nanmedian(task / rest))
        for n in sorted(set(nets) - {""}):
            sel = (nets == n) & ok
            if sel.sum():
                m["networks"][n] = {"n": int(sel.sum()), "rest": float(np.median(rest[sel])), "task": float(np.median(task[sel])),
                                    "diff": float(np.median(d[sel])), "sign_agree_up": float(np.mean((d1[sel] > 0) & (d2[sel] > 0))),
                                    "sign_agree_down": float(np.mean((d1[sel] < 0) & (d2[sel] < 0)))}
        out["measures"][col] = m
    return out


def state_figure(sc: dict, resources, path) -> None:
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    from . import surface_plot as sp
    R = sp.load_resources(resources, "ico1002_7")
    ids = sc["ids"]
    seq, div = colormaps["Blues"], sp.diverging_cmap()
    vc = lambda vals, cmap, norm: {h: sp.vertex_colours({p: v for p, v in zip(ids, vals) if np.isfinite(v)}, R["labels"][h], cmap, norm) for h in ("L", "R")}
    M = sc["measures"]
    rel, rel0 = M["reliability"], M.get("reliability_before_stage2")
    rows = [("rest\n(mean of halves)", vc(rel["rest"], seq, Normalize(0, 1))), ("task\n(mean of runs)", vc(rel["task"], seq, Normalize(0, 1)))]
    sp.rows_figure(R, rows, Path(path).with_name("state_reliability.png"), cbar=(seq, Normalize(0, 1), "reliability (after stage 2)"), row_height=1.5)
    rows = [(f"reliability, after stage 2\n(r = {rel['diff_reproducibility_r']:.2f})", vc(rel["diff"], div, Normalize(-0.3, 0.3)))]
    if rel0:
        rows.append((f"reliability, before stage 2\n(r = {rel0['diff_reproducibility_r']:.2f})", vc(rel0["diff"], div, Normalize(-0.3, 0.3))))
    sp.rows_figure(R, rows, Path(path).with_name("state_reliability_diff.png"), cbar=(div, Normalize(-0.3, 0.3), "task - rest"), row_height=1.5)
    rows = []
    for col, lab in (("signal_sd_band", "signal SD"), ("noise_sd_band", "noise SD")):
        if col in M:
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log2(M[col]["task"] / M[col]["rest"])
            rows.append((f"{lab}, log2 task / rest\n(r = {M[col]['diff_reproducibility_r']:.2f})", vc(lr, div, Normalize(-1, 1))))
    if rows:
        sp.rows_figure(R, rows, Path(path).with_name("state_amplitude_ratio.png"), cbar=(div, Normalize(-1, 1), "log2 task / rest"), row_height=1.5)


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


def compare(singles: dict, pairs: dict, out_dir, state=None, resources=None) -> dict:
    """state = (rest pieces, task pieces) for the reliability contrast; resources = fs32k folder for its figures."""
    from . import io
    res = {"outputs": {k: _single(v) for k, v in singles.items()},
           "pairs": {k: {"a": a, "b": b, **pair(a, b)} for k, (a, b) in pairs.items()}}
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    if state:
        sc = state_contrast(*state)
        if resources is not None:
            try:
                state_figure(sc, resources, o / "state.png")
            except Exception as exc:
                print(f"state figures failed: {exc}")
        io.write_tsv(o / "state_parcels.tsv", {"parcel": sc["ids"], **{f"{c}_{w}": [None if not np.isfinite(v) else round(float(v), 5) for v in m[w]]
                                                                       for c, m in sc["measures"].items() for w in ("rest", "task", "diff")}})
        res["state_contrast"] = {k: v for k, v in sc.items() if k != "ids"}
        for m in res["state_contrast"]["measures"].values():
            for w in ("rest", "task", "diff"):
                m.pop(w, None)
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
          "reproducible. The state pair (whole rest vs the two task runs joined) shows how similar the two states' organisation is. "
          "The rest halves share one run's motion correction, registration and noise estimate, the task runs do not: agreement "
          "between the rest halves is favoured by shared processing."]
    sc = res.get("state_contrast")
    if sc:
        L += ["", "## Reliability: task versus rest (equal-length pieces)", "",
              f"{sc['n_parcels']} parcels with voxels in every piece. Rest = mean of the two halves, task = mean of the two runs. "
              "Reproducibility r = correlation across parcels between t1 - h1 and t2 - h2 (two independent estimates of the "
              "task - rest map); within-state r = correlation of the two rest halves, of the two task runs.", "",
              "| measure | rest (median) | task (median) | task - rest (median) | task - rest reproducibility r | within rest r | within task r |",
              "|---|---|---|---|---|---|---|"]
        for c, m in sc["measures"].items():
            L.append(f"| {m['label']} | {m['rest_median']:.3f} | {m['task_median']:.3f} | {m['diff_median']:+.3f} | {f(m['diff_reproducibility_r'])} | "
                     f"{f(m['within_rest_r'])} | {f(m['within_task_r'])} |")
        nr = sc["measures"].get("noise_sd_band", {}).get("task_over_rest_median")
        if nr is not None:
            L += ["", f"Thermal noise, task / rest (median over parcels): {nr:.3f}. Near 1: a reliability difference comes from signal amplitude."]
        rel = sc["measures"].get("reliability")
        if rel:
            L += ["", "Per Yeo-7 network (reliability after stage 2): median rest, task, difference, and the share of parcels where both "
                  "independent estimates go up (or both down).", "", "| network | parcels | rest | task | task - rest | both up | both down |", "|---|---|---|---|---|---|---|"]
            for n, v in rel["networks"].items():
                L.append(f"| {n} | {v['n']} | {v['rest']:.3f} | {v['task']:.3f} | {v['diff']:+.3f} | {v['sign_agree_up']:.2f} | {v['sign_agree_down']:.2f} |")
            L += ["", "Figures: state_reliability.png, state_reliability_diff.png, state_amplitude_ratio.png; per parcel: state_parcels.tsv."]
    return "\n".join(L) + "\n"
