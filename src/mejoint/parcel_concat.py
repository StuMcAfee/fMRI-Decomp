"""Joining and splitting icosahedral parcel exports (rest-versus-task study, user 2026-12-17).

concat(): runs of one session (e.g. two 5-minute task runs) joined at the parcel level, so that no voxel data from
different runs are ever combined: each run is motion-corrected, front-ended, registered and parcellated on its own;
each parcel's channels are scaled to unit thermal noise with that run's own noise estimate (the channels and R are
scaled together, so the BOLD-like and S0-like signals are unchanged) and demeaned per run, then the runs are placed
end to end. The run lengths are kept as `segments`, and the parcel pipeline then filters, takes spectra and
circularly shifts within each run, never across a join. Parcels must have voxels in every run.

subset(): a part of one run (e.g. the two halves of a 10-minute rest run), for comparisons at equal length.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def concat(export_dirs, out_dir) -> dict:
    from . import io
    dirs = [Path(d) for d in export_dirs]
    runs = [np.load(d / "parcel_channels.npz") for d in dirs]
    exps = [json.loads((d / "export.json").read_text()) for d in dirs]
    n = runs[0]["c0"].shape[0]
    keep = np.ones(n, bool)
    for z in runs:
        nv = np.asarray(z["noise_var"], float)
        keep &= np.isfinite(nv) & (nv > 0) & (np.asarray(z["n_voxels"]) > 0)
    C0, C1, Rl, A_, B_, Rs, segs = [], [], [], [], [], [], []
    for z in runs:
        fr = np.asarray(z["frames"], int) if "frames" in z.files else np.arange(z["c0"].shape[1])
        s = np.sqrt(np.where(keep, np.asarray(z["noise_var"], float), 1.0))
        dm = lambda x: x - x.mean(-1, keepdims=True)
        C0.append(np.where(keep[:, None], dm(z["c0"][:, fr] / s[:, None]), 0.0))
        C1.append(np.where(keep[:, None], dm(z["c1"][:, fr] / s[:, None]), 0.0))
        Rl.append(np.where(keep[:, None, None], dm(z["r"][:, :, fr] / s[:, None, None]), 0.0))
        A_.append(dm(np.nan_to_num(z["a"][:, fr])))
        B_.append(dm(np.nan_to_num(z["b"][:, fr])))
        Rs.append(np.asarray(z["R"], float) / s[:, None, None])
        segs.append(len(fr))
    Rst = np.stack(Rs)                                                 # (runs, parcels, 2, 2)
    R = Rst.mean(0)
    rho = Rst[:, :, 0, 1] / Rst[:, :, 1, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_dev = np.nanmax(np.abs(rho - rho.mean(0)) / np.abs(rho.mean(0)), axis=0)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nv = np.where(keep, 1.0, np.nan)
    np.savez_compressed(out / "parcel_channels.npz", c0=np.hstack(C0).astype(np.float32), c1=np.hstack(C1).astype(np.float32),
                        r=np.concatenate(Rl, axis=2).astype(np.float32), R=np.where(keep[:, None, None], R, np.nan), noise_var=nv,
                        n_voxels=np.where(keep, np.min([np.asarray(z["n_voxels"]) for z in runs], axis=0), 0),
                        nuisance_rank=int(sum(int(z["nuisance_rank"]) for z in runs) + len(runs) - 1),
                        frames=np.arange(sum(segs)), segments=np.array(segs), a=np.hstack(A_).astype(np.float32),
                        b=np.hstack(B_).astype(np.float32))
    if (dirs[0] / "bold.ptseries.nii").exists():
        import nibabel as nib

        from .surface import write_ptseries
        pax = nib.load(str(dirs[0] / "bold.ptseries.nii")).header.get_axis(1)
        write_ptseries(np.where(keep[:, None], np.hstack(B_), np.nan), pax, float(exps[0].get("tr_s", 0.75)), out / "bold.ptseries.nii")
    summ = {**exps[0], "concatenated_from": [str(d) for d in dirs], "segments": segs, "n_parcels_in_all_runs": int(keep.sum()),
            "rho_max_relative_difference_median": round(float(np.nanmedian(rho_dev[keep])), 4),
            "note": "channels scaled to unit thermal noise per run and demeaned per run; R averaged over runs; "
                    "filters, spectra and circular shifts act within runs (segments)", **io.provenance({}, {})}
    io.write_json(out / "export.json", summ)
    return summ


def subset(export_dir, out_dir, start: int, stop: int, label: str = "") -> dict:
    """A part of one run: the same export with frames[start:stop] (positions within the frames route B uses)."""
    from . import io
    d = Path(export_dir)
    z = dict(np.load(d / "parcel_channels.npz"))
    fr = np.asarray(z.get("frames", np.arange(z["c0"].shape[1])), int)
    z["frames"] = fr[int(start):int(stop)]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "parcel_channels.npz", **z)
    e = json.loads((d / "export.json").read_text())
    e.update({"subset_of": str(d), "subset_frames": [int(start), int(stop)], "subset_label": label})
    io.write_json(out / "export.json", e)
    if (d / "bold.ptseries.nii").exists():
        import shutil
        shutil.copy(d / "bold.ptseries.nii", out / "bold.ptseries.nii")
    return e
