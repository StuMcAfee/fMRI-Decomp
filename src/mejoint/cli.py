"""Command-line entry point: `mejoint <command> ...`.

Commands: inventory, inventory-all, inventory-summary, frontend, frontend-all, echo-ratios-mppca, mppca-recheck, nuisance-compare,
rank, tissue, decompose (optionally --waves), waves, mask-qc. `mejoint <command> --help` lists the options.
"""
from __future__ import annotations

import argparse
import sys

from . import io


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mejoint")
    sub = ap.add_subparsers(dest="cmd", required=True)

    inv = sub.add_parser("inventory", help="Phase 0 audit of one subject")
    inv.add_argument("--nifti-dir", help="folder with the raw echo NIfTIs + JSON sidecars "
                     "(default: the folder of input_echo1 in the run's result.json)")
    inv.add_argument("--run-dir", help="mbme_tedana output folder for this run (the folder holding result.json)")
    inv.add_argument("--physio-dir", action="append", default=[], help="extra folder to search for physio logs")
    inv.add_argument("--pipeline-script", help="path to mbme_tedana.py (its settings are reported)")
    inv.add_argument("--subject", help="subject label for the report")
    inv.add_argument("--out", required=True, help="output folder for the audit")
    inv.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    inv.add_argument("--no-data", action="store_true", help="skip loading voxel data (no noise-frame/NSS check)")

    alls = sub.add_parser("inventory-all", help="Phase 0 audit of every run folder in the mbme_tedana output")
    alls.add_argument("--pipeline-out", required=True, help="mbme_tedana --out folder (holds one folder per run)")
    alls.add_argument("--pipeline-script", help="path to mbme_tedana.py (its settings are reported)")
    alls.add_argument("--out", required=True, help="output folder (one subfolder per run + phase0_summary.*)")
    alls.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    alls.add_argument("--no-data", action="store_true", help="skip loading voxel data")

    summ = sub.add_parser("inventory-summary", help="rebuild the cross-run Phase 0 summary from existing audits")
    summ.add_argument("--out", required=True, help="folder holding <run>/inventory.json")
    summ.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    fr = sub.add_parser("frontend", help="Phase 2 front end on one mbme_tedana run (maps, channels, summary)")
    g = fr.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", help="mbme_tedana run folder (holds result.json, volumes_used.tsv, motion)")
    g.add_argument("--echo1", help="raw echo-1 NIfTI alone (no pipeline outputs; equal echo volume counts)")
    fr.add_argument("--source", choices=["raw", "mc"], default="raw", help="raw dcm2niix echoes or motion-corrected")
    fr.add_argument("--out", required=True, help="output folder")
    fr.add_argument("--no-mppca", action="store_true", help="skip the MP-PCA sigma cross-check")
    fr.add_argument("--no-nuisance", action="store_true", help="no-regression variant (skip the Phase 2b projector)")
    fr.add_argument("--mask", choices=["auto", "pipeline", "pipeline_filled"], default=None,
                    help="analysis mask: auto = built from the echoes (default); pipeline(_filled) = mbme_tedana's, for comparison")
    fr.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    fa = sub.add_parser("frontend-all", help="front end on every run + per-echo noise survey table")
    fa.add_argument("--pipeline-out", required=True, help="mbme_tedana --out folder")
    fa.add_argument("--out", required=True, help="output folder (one subfolder per run)")
    fa.add_argument("--source", choices=["raw", "mc"], default="raw")
    fa.add_argument("--mppca", action="store_true", help="also run the (slow) MP-PCA cross-check")
    fa.add_argument("--force", action="store_true", help="rerun runs already done with the same config (after a code change)")
    fa.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    sp_ = sub.add_parser("surface-prep", help="surface pipeline: fs_LR 32k label files (Schaefer 200/7, Icosahedron1002) and the icosahedral region table")
    sp_.add_argument("--resources", default="outputs/atlases_fs32k", help="files from scripts/fetch_fs32k_resources.sh")
    sp_.add_argument("--out", required=True)
    sp_.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    sc_ = sub.add_parser("surface-combine", help="surface pipeline: combine the hemispheres' ribbon-mapped label volumes")
    sc_.add_argument("--left", required=True)
    sc_.add_argument("--right", required=True)
    sc_.add_argument("--out", required=True)
    sc_.add_argument("--compare", help="volumetric labels on the same grid: report per-region Dice")
    sc_.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    ex_ = sub.add_parser("export-parcels", help="BOLD-like / S0-like parcel time courses in a connectivity model's parcel order (CIFTI ptseries)")
    ex_.add_argument("--frontend-dir", required=True)
    ex_.add_argument("--anat-dir", required=True, help="anatomy folder with labels_<atlas>.nii.gz (outputs/anatomy_surf/<run>)")
    ex_.add_argument("--pdconn", required=True, help="connectivity model (.pdconn.nii): its parcel definitions are used")
    ex_.add_argument("--atlas", default="ico1002_7")
    ex_.add_argument("--out", required=True)
    ex_.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    dc_ = sub.add_parser("disconnection", help="design A: cortical disconnection from a cerebellar lesion (or dose) map in SUIT space")
    dc_.add_argument("--lesion", required=True, help="lesion (0-1) or dose map in SUIT space (NIfTI)")
    dc_.add_argument("--out", required=True, help="output folder (under outputs/, e.g. outputs/design_a/<run>)")
    dc_.add_argument("--pdconn", default="outputs/atlases_fs32k/Nettekoven_2024_Fusion_L2.pdconn.nii")
    dc_.add_argument("--resources", default="outputs/atlases_fs32k")
    dc_.add_argument("--scale", type=float, default=None, help="dose maps: divide by this (e.g. the prescribed dose) before clipping to 0-1")
    dc_.add_argument("--label", default="lesion", help="file prefix, e.g. lesion or dose")
    dc_.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    er = sub.add_parser("echo-ratios-mppca", help="per-echo noise ratios from a front end's MP-PCA maps (3-echo protocols)")
    er.add_argument("--frontend-dir", required=True, help="front-end folder with mppca_sigma.nii.gz (run with MP-PCA on raw echoes)")
    er.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    rc = sub.add_parser("mppca-recheck", help="re-evaluate the MP-PCA verdict of existing front-end outputs (level/shape rule)")
    rc.add_argument("summaries", nargs="+", help="summary.json file(s) of front-end runs on raw echoes")
    rc.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    nc = sub.add_parser("nuisance-compare", help="compare regressor sets (6/12/18/24) on a no-regression front-end output")
    nc.add_argument("--frontend-dir", required=True, help="front-end output made WITHOUT regression (e.g. .../mc_noreg)")
    nc.add_argument("--run-dir", required=True, help="mbme_tedana run folder (motion/mcflirt.par, volumes_used.tsv)")
    nc.add_argument("--out", required=True, help="output folder")
    nc.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    dc = sub.add_parser("decompose", help="Phase 4 joint ICA on a front-end output: one k, or the fixed sweep")
    dc.add_argument("--frontend-dir", required=True, help="front-end output folder (channel cache)")
    dc.add_argument("--out", required=True, help="output folder (one subfolder per k)")
    dc.add_argument("--k", type=int, action="append", help="k (repeatable); default: MAPCA estimates from --rank-dir + decompose.k_sweep_fixed")
    dc.add_argument("--rank-dir", help="Phase 3 rank output (rank.json with the MAPCA estimates)")
    dc.add_argument("--tissue-dir", help="tissue classes (mejoint tissue output) for eta by class and the partial-volume diagnostic")

    dc.add_argument("--waves", action="store_true", help="also run the individual traveling-wave stage (writes <out>/waves/)")
    dc.add_argument("--wave-figures", action="store_true", help="with --waves: also write the two wave figures per plotted mode")
    dc.add_argument("--waves-frontend-dir", help="with --waves: front-end folder for the wave stage (default --frontend-dir; "
                    "waves.channels_primary is noreg, so pass the no-regression front end here)")
    _wave_args(dc, standalone=False)

    wv = sub.add_parser("waves", help="individual traveling-wave stage on a front-end output (docs/WAVES_BRIEF.md 6.1)")
    wv.add_argument("--frontend-dir", required=True, help="front-end output folder (channel cache)")
    wv.add_argument("--out", required=True, help="output folder (modes, maps, figures, summary)")
    wv.add_argument("--tissue-dir", help="tissue classes: the 'tissue' class becomes the reference voxels")
    wv.add_argument("--no-figures", action="store_true")
    wv.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    _wave_args(wv, standalone=True)

    wsum = sub.add_parser("waves-summary", help="cross-participant summary of a wave batch (outputs/waves/<run>/<commit>/)")
    wsum.add_argument("--root", default="outputs/waves", help="folder with one subfolder per run")
    wsum.add_argument("--commit", required=True, help="git commit of the batch (the subfolder name under each run)")
    wsum.add_argument("--out", required=True, help="output folder")
    wsum.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    swsum = sub.add_parser("sweep-summary", help="cross-participant summary of the joint-ICA sweep (outputs/phase5/<run>/phase4_sweep_mc/)")
    swsum.add_argument("--root", default="outputs/phase5", help="folder with one subfolder per run")
    swsum.add_argument("--out", required=True, help="output folder")
    swsum.add_argument("--k", type=int, default=50, help="common k for the per-component table (default 50)")
    swsum.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    er = sub.add_parser("eta-recheck", help="eta with empirical noise (level and autocorrelation) for every sweep folder")
    er.add_argument("--phase5-root", default="outputs/phase5", help="folder with one subfolder per run (sweeps)")
    er.add_argument("--phase2-root", default="outputs/phase2", help="folder with the front ends (<run>/mc)")
    er.add_argument("--k", type=int, action="append", help="only these k (repeatable; default every k folder)")
    er.add_argument("--max-lag", type=int, default=40, help="autocovariance lags in frames (default 40 = 30 s)")
    er.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    tk = sub.add_parser("te-check", help="what is the dS0 in the sweep components: sign and ratio, curvature, echo profiles")
    tk.add_argument("--phase5-root", default="outputs/phase5", help="folder with one subfolder per run (sweeps)")
    tk.add_argument("--phase2-root", default="outputs/phase2", help="folder with the front ends (<run>/mc)")
    tk.add_argument("--k", type=int, action="append", help="k (repeatable; default 50)")
    tk.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    ts = sub.add_parser("tissue", help="Phase 5 data-only tissue classes and partial-volume coupling from a front-end output")
    ts.add_argument("--frontend-dir", required=True)
    ts.add_argument("--out", required=True)
    ts.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    dc.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    rk = sub.add_parser("rank", help="Phase 3 rank of the stacked channels of one front-end output folder")
    rk.add_argument("--frontend-dir", required=True, help="front-end output folder (channel cache c0/c1/r0/r1.npy)")
    rk.add_argument("--out", required=True, help="output folder")
    rk.add_argument("--mapca-only", action="store_true", help="spectrum and MAPCA estimates only (fast; batches)")
    rk.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    mq = sub.add_parser("mask-qc", help="build the analysis mask for every run and tabulate it (raw echoes 1 and 4)")
    mq.add_argument("--pipeline-out", required=True, help="mbme_tedana --out folder")
    mq.add_argument("--out", required=True, help="output folder")
    mq.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    im = sub.add_parser("inject-make", help="Phase 5 injection: known sources added to the raw echoes of one run")
    im.add_argument("--run-dir", required=True, help="mbme_tedana run folder of the original run (result.json, volumes_used.tsv)")
    im.add_argument("--level", required=True, help="amplitude level (inject.levels in the config, e.g. strong, weak)")
    im.add_argument("--seed", type=int, default=1, help="placement and time-course seed (default 1)")
    im.add_argument("--out", required=True, help="injection folder (echoes/, truth.json, list.txt)")
    im.add_argument("--baseline-frontend", required=True, help="front end of the original run (analysis_mask.nii.gz)")
    im.add_argument("--tissue-dir", help="tissue classes of the original run (sources kept out of CSF and dropout)")
    im.add_argument("--layout", choices=["focal", "network", "regions", "parcels"], help="one sphere per source, networks of spheres, or networks of the run's own parcels (R3) (default: inject.layout)")
    im.add_argument("--anat-dir", help="layout regions: the run's anatomy folder (region labels); layout parcels: outputs/anatomy_surf/<run>")
    im.add_argument("--condition", choices=["independent", "shared"], default="independent", help="layout regions: own or shared time courses")
    im.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    ir = sub.add_parser("inject-recover", help="Phase 5 injection: find the injected sources in a decomposition")
    ir.add_argument("--inject-dir", required=True, help="injection folder (truth.json)")
    ir.add_argument("--frontend-dir", required=True, help="front end of the injected echoes")
    ir.add_argument("--k-dir", required=True, help="decomposition folder of the injected echoes (one k)")
    ir.add_argument("--mbme-run", help="mbme_tedana run folder of the injected echoes (tedana comparison, pairing check)")
    ir.add_argument("--baseline-k-dir", help="the same k of the original run (do the other components survive?)")
    ir.add_argument("--no-te-check", action="store_true", help="skip the te-check profile and curvature")
    ir.add_argument("--out-name", default="recovery", help="output file stem in the injection folder (default recovery; e.g. recovery_k150)")
    ir.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    isu = sub.add_parser("inject-summary", help="Phase 5 injection: pool every recovery.json under a folder")
    isu.add_argument("--root", default="outputs/inject", help="folder searched for recovery.json")
    isu.add_argument("--out", help="output folder (default: --root)")
    isu.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    ebg = sub.add_parser("eta-background", help="background-corrected eta per component (circular-shift and phase surrogates)")
    ebg.add_argument("--frontend-dir", required=True, help="front end the decomposition was run on")
    ebg.add_argument("--k-dir", required=True, help="decomposition folder (time_courses.tsv)")
    ebg.add_argument("--n", type=int, help="surrogates per component and method (default metrics.background.n)")
    ebg.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    ebs = sub.add_parser("eta-background-summary", help="native components across runs: background-corrected eta by k")
    ebs.add_argument("--phase5-root", default="outputs/phase5")
    ebs.add_argument("--out", default="outputs/eta_background")
    ebs.add_argument("--k", type=int, action="append", help="k (repeatable; default 50, 90, 150)")
    ebs.add_argument("--runs", nargs="*", help="only runs whose folder name contains one of these (subject numbers)")
    ebs.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    an = sub.add_parser("anatomy", help="route B: region labels in EPI space from the FSL outputs of scripts/anatomy_run.lsf")
    an.add_argument("--anat-dir", required=True, help="outputs/anatomy/<run> (FSL outputs)")
    an.add_argument("--frontend-dir", required=True, help="front end of the run (analysis_mask.nii.gz)")
    an.add_argument("--atlas", default=None, help="Schaefer parcels_networks, e.g. 200_7 or 400_17 (default regions.atlas)")
    an.add_argument("--tissue-dir", help="data-only tissue classes (CSF-dominated and dropout voxels left out)")
    an.add_argument("--out-dir", default=None, help="write the labels here instead of --anat-dir (sensitivity variants)")
    an.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    ar = sub.add_parser("anatomy-refs", help="route B: candidate EPI reference images for epi_reg (echo 1-3 means, T2*-weighted)")
    ar.add_argument("--frontend-dir", required=True)
    ar.add_argument("--out", required=True, help="folder for ref_<name>.nii.gz (the anatomy folder)")
    ar.add_argument("--refs", nargs="*", help="subset of echo1 echo2 echo3 t2sw (default all)")
    ar.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    arc = sub.add_parser("anatomy-regcheck", help="route B: residual shift of the T1 white-matter boundary on the EPI, per EPI reference")
    arc.add_argument("--anat-dir", required=True)
    arc.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    pf = sub.add_parser("r5-preflight", help="R5: one table of every run's inputs (front end, echoes, volumes and gaps, T1, anatomy, coil)")
    pf.add_argument("--phase2-root", default="outputs/phase2")
    pf.add_argument("--anat-root", default="outputs/anatomy")
    pf.add_argument("--t1-list", default=None)
    pf.add_argument("--out", default="outputs/route_b/summary")
    pf.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    cr = sub.add_parser("common-regions", help="R5: cortical parcels usable in every participant (writes the ids file route B reads)")
    cr.add_argument("--anat-root", default="outputs/anatomy")
    cr.add_argument("--phase2-root", default="outputs/phase2")
    cr.add_argument("--atlas", default="200_7")
    cr.add_argument("--out", default=None, help="default outputs/route_b/common_ids_<atlas>.txt")
    cr.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    rs = sub.add_parser("route-b-summary", help="R5: participant, region and deep-region tables, pooled deep coupling, cohort checks")
    rs.add_argument("--route-b-root", default="outputs/route_b")
    rs.add_argument("--phase2-root", default="outputs/phase2")
    rs.add_argument("--inject-root", default="outputs/inject")
    rs.add_argument("--atlas", default="200_7")
    rs.add_argument("--out", default="outputs/route_b/summary")
    rs.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    ss = sub.add_parser("sensitivity-summary", help="second-pass sensitivity analyses: each variant against the main analysis")
    ss.add_argument("--route-b-root", default="outputs/route_b")
    ss.add_argument("--sens-root", default="outputs/sensitivity")
    ss.add_argument("--out", default="outputs/sensitivity")
    ss.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    cc = sub.add_parser("clinical-compare", help="exploratory: route B measures by a clinical label (table kept outside the repository)")
    cc.add_argument("--table", required=True, help="clinical table (.xlsx, .csv or .tsv) OUTSIDE the repository")
    cc.add_argument("--subject-col", default="subject")
    cc.add_argument("--label-col", default="DX")
    cc.add_argument("--contrast", action="append", default=[], help="e.g. 'severe:1,2,3,4 vs 0' or 'mutism:1 vs rest' (repeatable)")
    cc.add_argument("--participants", default="outputs/route_b/summary/participants.tsv")
    cc.add_argument("--sensitivity", default="outputs/sensitivity/sensitivity_participants.tsv")
    cc.add_argument("--out", default="outputs/clinical")
    cc.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    pq = sub.add_parser("parcel-ica", help="exploratory parcel ICA on one route B output (docs/PARCEL_ICA_PLAN.md, gate P2)")
    pq.add_argument("--route-b-dir", required=True, help="route B output folder (region_timecourses.npz, route_b.json)")
    pq.add_argument("--out", required=True)
    pq.add_argument("--k", default=None, help="number of components, or 'null' for the leftover-channel count (default: dimensions above the MP edge, capped)")
    pq.add_argument("--input", choices=["b", "c0"], default="b", help="ICA input: BOLD-like b (default) or the OC-like c0 channel")
    pq.add_argument("--n-seeds", type=int, default=30)
    pq.add_argument("--config", default=None)
    ps_ = sub.add_parser("parcel-ica-surface", help="surface weight maps and winner-take-all map for a parcel ICA output folder")
    ps_.add_argument("--dir", required=True, help="parcel ICA output folder (maps.npy, parcel_ica.json)")
    ps_.add_argument("--resources", default="outputs/atlases_fs32k")
    ps_.add_argument("--z-min", type=float, default=1.0, help="winner shown only where its z-scored loading is at least this")
    ps_.add_argument("--config", default=None)
    pcm = sub.add_parser("parcel-ica-compare", help="overlap of the removed (flagged) signal between parcel ICA runs of one participant")
    pcm.add_argument("--dirs", nargs="+", required=True)
    pcm.add_argument("--out", required=True, help="JSON file (a .md summary is written next to it)")
    pcm.add_argument("--config", default=None)
    pp = sub.add_parser("parcel-pipeline", help="two-stage parcel denoising, networks, integration measures and HTML report (icosahedral export)")
    pp.add_argument("--input", required=True, help="icosahedral export folder (parcel_channels.npz, export.json)")
    pp.add_argument("--out", required=True)
    pp.add_argument("--resources", default=None, help="fs_LR 32k resources (default: outputs/atlases_fs32k)")
    pp.add_argument("--removal", choices=["whole", "high_only"], default=None, help="stage 2 removal (default: parcel_pipeline.stage2_removal)")
    pp.add_argument("--config", default=None)
    ipr = sub.add_parser("inject-parcels-recover", help="parcel pipeline injection: share of each injected signal removed / kept")
    ipr.add_argument("--inject-dir", required=True)
    ipr.add_argument("--run", action="append", required=True, help="mode=folder of a parcel pipeline output on the injected run (repeatable)")
    ipr.add_argument("--config", default=None)
    ips = sub.add_parser("inject-parcels-summary", help="pool parcel pipeline injection recoveries")
    ips.add_argument("--root", default="outputs/inject")
    ips.add_argument("--out", default="outputs/inject/parcels_summary")
    ips.add_argument("--config", default=None)
    pc_ = sub.add_parser("parcel-concat", help="join icosahedral exports of several runs at the parcel level (task runs)")
    pc_.add_argument("--exports", nargs="+", required=True)
    pc_.add_argument("--out", required=True)
    pc_.add_argument("--config", default=None)
    psub = sub.add_parser("parcel-subset", help="a part of one icosahedral export (e.g. a half of a rest run)")
    psub.add_argument("--export", required=True)
    psub.add_argument("--out", required=True)
    psub.add_argument("--start", type=int, required=True)
    psub.add_argument("--stop", type=int, required=True)
    psub.add_argument("--config", default=None)
    pcmp = sub.add_parser("rest-task-compare", help="compare parcel pipeline outputs (rest vs task)")
    pcmp.add_argument("--output", action="append", default=[], help="name=folder of a parcel pipeline output (repeatable)")
    pcmp.add_argument("--pair", action="append", default=[], help="name=folderA,folderB (repeatable)")
    pcmp.add_argument("--out", required=True)
    pcmp.add_argument("--config", default=None)
    pcmp.add_argument("--state-rest", action="append", default=[], help="rest piece for the reliability contrast (twice: the two halves)")
    pcmp.add_argument("--state-task", action="append", default=[], help="task piece for the reliability contrast (twice: the two runs)")
    pcmp.add_argument("--resources", default=None, help="fs32k resources for the figures (default outputs/atlases_fs32k)")
    rb = sub.add_parser("route-b", help="route B on one run: region shares, BOLD-like connectivity, integration with circular-shift nulls")
    rb.add_argument("--frontend-dir", required=True, help="front end of the run (maps, nuisance basis, echo paths in done.json)")
    rb.add_argument("--anat-dir", required=True, help="anatomy folder (labels_<atlas>.nii.gz, regions_<atlas>.json)")
    rb.add_argument("--out", required=True)
    rb.add_argument("--atlas", help="200_7 or 400_17 (default regions.atlas)")
    rb.add_argument("--common-ids", help="file with the region ids usable in every participant (common set)")
    rb.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    irr = sub.add_parser("inject-regions-recover", help="R3: injected networks of parcels against the truth and the run without injection")
    irr.add_argument("--inject-dir", required=True)
    irr.add_argument("--route-b-dir", required=True, help="route B on the injected run")
    irr.add_argument("--baseline-dir", required=True, help="route B on the same run without injection")
    irr.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    irs = sub.add_parser("inject-regions-summary", help="R3: pool every recovery_regions.json")
    irs.add_argument("--root", default="outputs/inject")
    irs.add_argument("--out")
    irs.add_argument("--config", help="config YAML (default: configs/default.yaml)")

    args = ap.parse_args(argv)
    if args.cmd == "inventory" and not (args.nifti_dir or args.run_dir):
        ap.error("give --run-dir (preferred) or --nifti-dir")
    cfg = io.load_config(args.config)

    if args.cmd == "inventory":
        from . import inventory
        res = inventory.inventory_subject(args.nifti_dir, cfg, run_dir=args.run_dir,
                                          physio_dirs=args.physio_dir, subject=args.subject,
                                          load_data=not args.no_data,
                                          pipeline_script=args.pipeline_script)
        inventory.write_outputs(res, cfg, args.out)
        print(inventory.render_markdown(res, cfg))
        print(f"\nWritten to {args.out}")
    elif args.cmd == "inventory-all":
        from . import inventory
        status = inventory.inventory_all(args.pipeline_out, cfg, args.out, pipeline_script=args.pipeline_script,
                                         load_data=not args.no_data)
        n_fail = sum(s["status"].startswith("FAILED") for s in status)
        print(f"\nSummary: {args.out}/phase0_summary.md ({n_fail} failed)")
        return 1 if n_fail else 0
    elif args.cmd == "frontend":
        from . import frontend
        summ = frontend.run_subject(args.run_dir, cfg, args.out, source=args.source,
                                    mppca=False if args.no_mppca else None, mask_source=args.mask, echo1=args.echo1,
                                    nuisance=False if args.no_nuisance else None)
        print(frontend.render_summary(summ))
        if "mppca_check" in summ and summ["mppca_check"]["verdict"] != "OK":
            return 3
    elif args.cmd == "frontend-all":
        from . import frontend
        rows = frontend.run_all(args.pipeline_out, cfg, args.out, source=args.source, mppca=args.mppca,
                               force=args.force)
        print(f"Survey: {args.out}/noise_survey.md")
        return 1 if any("error" in r for r in rows) else 0
    elif args.cmd == "surface-prep":
        from . import surface
        r = surface.prepare(args.resources, args.out)
        print(f"Schaefer parcels {r['n_schaefer']}, icosahedral parcels {r['n_ico']} ({r['ico_without_network']} without a Yeo network); by network {r['ico_by_network']}")
    elif args.cmd == "surface-combine":
        import nibabel as nib
        import numpy as np

        from . import surface
        r = surface.combine_hemis(args.left, args.right, args.out)
        print(f"labels {r['n_labels']}; voxels left {r['voxels_left']}, right {r['voxels_right']}, both (dropped) {r['voxels_both_dropped']}")
        if args.compare:
            a = np.rint(np.asarray(nib.load(args.compare).dataobj)).astype(int)
            b = np.rint(np.asarray(nib.load(args.out).dataobj)).astype(int)
            ids = sorted(set(np.unique(b[b > 0])) & set(np.unique(a[a > 0])))
            print("overlap with the volumetric labels:", surface.label_overlap(a, b, ids))
    elif args.cmd == "export-parcels":
        from . import surface
        r = surface.export_for_models(args.frontend_dir, args.anat_dir, cfg, args.pdconn, args.out, atlas=args.atlas)
        print(f"{r['n_with_voxels']} of {r['n_parcels']} parcels with voxels (median {r['voxels_per_parcel_median']}), "
              f"{r['frames']} frames -> {args.out}/bold.ptseries.nii, s0.ptseries.nii")
    elif args.cmd == "disconnection":
        from pathlib import Path

        from . import disconnect
        repo = Path(__file__).resolve().parents[2]
        if repo in Path(args.out).resolve().parents and "outputs" not in Path(args.out).resolve().parts:
            raise SystemExit("refusing to write participant maps inside the repository (use outputs/...)")
        s = disconnect.run(args.lesion, args.pdconn, args.resources, args.out, scale=args.scale, label=args.label)
        print(f"{s['label']}: {s['damaged_model_voxels']} model voxels damaged ({s['damaged_volume_ml_on_model_grid']} ml); "
              f"mean cortical D {s['D_positive_cortex_mean']}; outputs in {args.out}")
    elif args.cmd == "echo-ratios-mppca":
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        from . import frontend
        d = Path(args.frontend_dir)
        m3 = np.asarray(nib.load(str(d / "analysis_mask.nii.gz")).dataobj) > 0
        mp = np.asarray(nib.load(str(d / "mppca_sigma.nii.gz")).dataobj, float)[m3]
        us = np.asarray(nib.load(str(d / "usable.nii.gz")).dataobj, float)[m3] > 0.5 if (d / "usable.nii.gz").exists() else None
        res = frontend.mppca_echo_ratios(mp, np.ones(mp.shape[0], bool), us)
        io.write_json(d / "echo_ratios_mppca.json", res)
        print(f"per-echo noise ratios (MP-PCA, {res['n_voxels']} voxels): {res['ratio']}")
        print(f"  split halves: {res['ratio_half_a']} / {res['ratio_half_b']}")
        print(f"for the config:  frontend: {{echo_noise_ratios: {res['ratio']}}}")
    elif args.cmd == "mppca-recheck":
        from . import frontend
        status = 0
        for f in args.summaries:
            m = frontend.recheck_mppca(f, cfg)["mppca_check"]
            print(f"{f}\n  level {m['level']}, shape {m['shape']}, implied c0-c1 noise corr "
                  f"{m.get('implied_c0_c1_noise_correlation')}\n  verdict: {m['verdict']}")
            status = status or (0 if m["verdict"] == "OK" else 3)
        return status
    elif args.cmd == "nuisance-compare":
        from . import nuisance
        nuisance.compare_expansions(args.frontend_dir, args.run_dir, cfg, args.out)
        print(open(f"{args.out}/nuisance_compare.md").read())
    elif args.cmd == "decompose":
        from . import decompose
        rows = decompose.run_sweep(args.frontend_dir, cfg, args.out, rank_dir=args.rank_dir, ks=args.k, tissue_dir=args.tissue_dir)
        print(open(f"{args.out}/sweep.md").read())
        if args.waves:
            from pathlib import Path

            from . import waves
            waves.run_dir(args.waves_frontend_dir or args.frontend_dir, _wave_cfg(cfg, args), Path(args.out) / "waves",
                          tissue_dir=args.tissue_dir, figures=args.wave_figures)
            print(open(Path(args.out) / "waves" / "waves_summary.md").read())
    elif args.cmd == "waves":
        from pathlib import Path

        from . import waves
        waves.run_dir(args.frontend_dir, _wave_cfg(cfg, args), args.out, tissue_dir=args.tissue_dir,
                      figures=not args.no_figures)
        print(open(Path(args.out) / "waves_summary.md").read())
    elif args.cmd == "waves-summary":
        from pathlib import Path

        from . import waves_batch
        waves_batch.run(args.root, args.commit, args.out)
        print(open(Path(args.out) / "waves_batch.md").read())
    elif args.cmd == "sweep-summary":
        from pathlib import Path

        from . import sweep_batch
        sweep_batch.run(args.root, args.out, k_main=args.k)
        print(open(Path(args.out) / "sweep_batch.md").read())
    elif args.cmd == "eta-recheck":
        from . import eta_recheck
        rows = eta_recheck.run(args.phase5_root, args.phase2_root, ks=args.k, max_lag=args.max_lag)
        print(f"{len(rows)} sweep folders rechecked; eta_recheck.json written in each; run sweep-summary to tabulate")
    elif args.cmd == "te-check":
        from . import te_check
        rows = te_check.run(args.phase5_root, args.phase2_root, ks=tuple(args.k or [50]))
        print(f"{len(rows)} sweep folders checked; te_check.json and te_profiles.png in each; run sweep-summary to tabulate")
    elif args.cmd == "tissue":
        from . import tissue
        tissue.run_dir(args.frontend_dir, cfg, args.out)
        print(open(f"{args.out}/tissue.md").read())
    elif args.cmd == "rank":
        from . import rank
        if args.mapca_only:
            rank.run_dir_mapca(args.frontend_dir, cfg, args.out)
            print(open(f"{args.out}/rank.md").read())
        else:
            res = rank.run_dir(args.frontend_dir, cfg, args.out)
            print(rank.render(res))
    elif args.cmd == "mask-qc":
        from . import mask
        rows = mask.qc_all(args.pipeline_out, cfg, args.out)
        return 1 if any("error" in r for r in rows) else 0
    elif args.cmd == "inject-make":
        from . import inject
        tr = inject.make_dir(args.run_dir, cfg, args.level, args.seed, args.out, args.baseline_frontend, args.tissue_dir,
                             layout=args.layout, anat_dir=args.anat_dir, condition=args.condition)
        print(f"{len(tr['sources'])} sources; injected echo 1: {tr['echo1_injected']}; list for mbme_tedana: {args.out}/list.txt")
    elif args.cmd == "inject-recover":
        from . import inject
        inject.recover_dir(args.inject_dir, args.frontend_dir, args.k_dir, mbme_run=args.mbme_run,
                           baseline_k_dir=args.baseline_k_dir, te_check=not args.no_te_check, out_name=args.out_name)
        print(open(f"{args.inject_dir}/{args.out_name}.md").read())
    elif args.cmd == "inject-summary":
        from pathlib import Path

        from . import inject
        inject.summary(args.root, args.out)
        print(open(Path(args.out or args.root) / "inject_summary.md").read())
    elif args.cmd == "eta-background":
        from . import eta_background
        eta_background.run_dir(args.frontend_dir, args.k_dir, cfg, n=args.n)
        print(open(f"{args.k_dir}/eta_background.md").read().split("\n| comp")[0])
    elif args.cmd == "eta-background-summary":
        from pathlib import Path

        from . import eta_background
        eta_background.summary(args.phase5_root, args.out, ks=tuple(args.k or [50, 90, 150]), runs=args.runs)
        print(open(Path(args.out) / "eta_background_summary.md").read())
    elif args.cmd == "anatomy":
        from . import anatomy
        r = anatomy.run_dir(args.anat_dir, args.frontend_dir, cfg, tissue_dir=args.tissue_dir,
                            atlas=args.atlas or cfg.get("regions", {}).get("atlas", "200_7"), out_dir=args.out_dir)
        print(f"{r['atlas']}: {r['n_usable']} of {r['n_regions']} regions usable; {r['cortex_voxels']} cortical voxels "
              f"(median {r['median_cortex_region_voxels']:.0f} per region); secondary: "
              + ", ".join(f"{x['name']} {x['n_voxels']}" for x in r["secondary"]))
    elif args.cmd == "anatomy-refs":
        from . import anatomy
        print("written:", ", ".join(anatomy.reference_images(args.frontend_dir, args.out, tuple(args.refs or anatomy.EPI_REFS))))
    elif args.cmd == "anatomy-regcheck":
        from . import anatomy
        anatomy.regcheck(args.anat_dir)
        print(open(f"{args.anat_dir}/regcheck.md").read())
    elif args.cmd == "r5-preflight":
        from . import route_b_batch
        route_b_batch.preflight(args.phase2_root, args.anat_root, cfg, t1_list=args.t1_list, out_dir=args.out)
        print(open(f"{args.out}/preflight.md").read())
    elif args.cmd == "common-regions":
        from . import route_b_batch
        out = args.out or f"outputs/route_b/common_ids_{args.atlas}.txt"
        r = route_b_batch.common_regions(args.anat_root, route_b_batch.list_runs(args.phase2_root, cfg), args.atlas, out)
        print(open(str(__import__("pathlib").Path(out).with_suffix(".md"))).read())
    elif args.cmd == "route-b-summary":
        from . import route_b_batch
        route_b_batch.summary(args.route_b_root, args.phase2_root, args.inject_root, cfg, args.out, atlas=args.atlas)
        print(open(f"{args.out}/summary.md").read())
    elif args.cmd == "sensitivity-summary":
        from . import route_b_batch
        route_b_batch.sensitivity_summary(args.route_b_root, args.sens_root, cfg, args.out)
        print(open(f"{args.out}/sensitivity.md").read())
    elif args.cmd == "clinical-compare":
        from . import clinical
        clinical.compare(args.participants, args.table, args.out, args.contrast, args.subject_col, args.label_col, args.sensitivity)
        print(open(f"{args.out}/clinical_compare.md").read())
    elif args.cmd == "parcel-ica":
        from pathlib import Path

        from . import parcel_ica
        o = Path(args.out).resolve()
        repo = Path(__file__).resolve().parents[2]
        if repo in o.parents and (repo / "outputs") not in [o, *o.parents]:
            raise SystemExit("refusing to write participant results inside the repository (use outputs/...)")
        kk = args.k if args.k in (None, "null") else int(args.k)
        parcel_ica.run_dir(args.route_b_dir, cfg, args.out, k=kk, n_seeds=args.n_seeds, input_channel=args.input)
        print(open(f"{args.out}/parcel_ica.md").read())
    elif args.cmd == "parcel-ica-surface":
        from . import parcel_ica
        print(parcel_ica.surface_figures(args.dir, args.resources, args.z_min))
    elif args.cmd == "parcel-ica-compare":
        from . import parcel_ica
        parcel_ica.compare_removed(args.dirs, args.out, float(cfg["acquisition"]["tr_s"]))
        print(open(args.out[:-5] + ".md" if args.out.endswith(".json") else args.out + ".md").read())
    elif args.cmd == "parcel-pipeline":
        from pathlib import Path

        from . import parcel_pipeline
        o = Path(args.out).resolve()
        repo = Path(__file__).resolve().parents[2]
        if repo in o.parents and (repo / "outputs") not in [o, *o.parents]:
            raise SystemExit("refusing to write participant results inside the repository (use outputs/...)")
        if args.removal:
            cfg = io.merge(cfg, {"parcel_pipeline": {"stage2_removal": args.removal}})
        parcel_pipeline.run(args.input, cfg, args.out, resources=args.resources)
        print(open(f"{args.out}/pipeline.md").read())
    elif args.cmd == "inject-parcels-recover":
        from . import inject_parcels
        runs = dict(r.split("=", 1) for r in args.run)
        inject_parcels.recover(args.inject_dir, runs)
        print(open(f"{args.inject_dir}/recovery_parcels.md").read())
    elif args.cmd == "inject-parcels-summary":
        from pathlib import Path

        from . import inject_parcels
        paths = sorted(Path(args.root).glob("*/parcels_*/recovery_parcels.json"))
        inject_parcels.summary(paths, args.out)
        print(open(f"{args.out}/injection_parcels_summary.md").read())
    elif args.cmd == "parcel-concat":
        from . import parcel_concat
        print(parcel_concat.concat(args.exports, args.out)["segments"])
    elif args.cmd == "parcel-subset":
        from . import parcel_concat
        parcel_concat.subset(args.export, args.out, args.start, args.stop)
    elif args.cmd == "rest-task-compare":
        from . import parcel_compare
        singles = dict(o.split("=", 1) for o in args.output)
        pairs = {n: tuple(v.split(",", 1)) for n, v in (p_.split("=", 1) for p_ in args.pair)}
        st = (args.state_rest, args.state_task) if args.state_rest or args.state_task else None
        from pathlib import Path as _P
        res_dir = args.resources or str(_P(__file__).resolve().parents[2] / "outputs" / "atlases_fs32k")
        parcel_compare.compare(singles, pairs, args.out, state=st, resources=res_dir)
        print(open(f"{args.out}/rest_task_comparison.md").read())
    elif args.cmd == "route-b":
        from . import regions
        regions.run_dir(args.frontend_dir, args.anat_dir, cfg, args.out, atlas=args.atlas, common_ids_file=args.common_ids)
        print(open(f"{args.out}/route_b.md").read())
    elif args.cmd == "inject-regions-recover":
        from . import inject_regions
        inject_regions.recover_dir(args.inject_dir, args.route_b_dir, args.baseline_dir)
        print(open(f"{args.inject_dir}/recovery_regions.md").read())
    elif args.cmd == "inject-regions-summary":
        from pathlib import Path

        from . import inject_regions
        inject_regions.summary(args.root, args.out)
        print(open(Path(args.out or args.root) / "inject_regions_summary.md").read())
    elif args.cmd == "inventory-summary":
        from . import inventory
        inventory.write_summary(args.out, cfg)
        print(f"Summary: {args.out}/phase0_summary.md")
    return 0


def _wave_args(p, standalone: bool) -> None:
    """Wave-stage overrides shared by `mejoint waves` and `mejoint decompose --waves` (one code path)."""
    pre = "" if standalone else "wave-"
    p.add_argument(f"--{pre}band", type=float, nargs=2, metavar=("LOW", "HIGH"), dest="w_band", help="band (Hz)")
    p.add_argument(f"--{pre}n-modes", type=int, dest="w_n_modes")
    p.add_argument(f"--{pre}plot-modes", type=int, dest="w_plot_modes")
    p.add_argument(f"--{pre}voxel-scaling", choices=["whitened", "zscore_c0"], dest="w_voxel_scaling")
    p.add_argument(f"--{pre}channels", choices=["both", "c0"], dest="w_channels")
    p.add_argument(f"--{pre}bootstrap", type=int, dest="w_bootstrap")
    p.add_argument(f"--{pre}surrogates", type=int, dest="w_surrogates")
    p.add_argument(f"--{pre}motion-orthogonal", action=argparse.BooleanOptionalAction, default=None, dest="w_motion_orth",
                   help="remove the band-passed motion parameters from the band-passed channels first (default: "
                        "waves.motion_orthogonal, true; --no-...motion-orthogonal for the comparison run)")
    p.add_argument("--no-slice-timing", action="store_true", dest="w_no_stc",
                   help="wave stage without slice-timing correction (a sensitivity check; the artifact is inferior-superior)")


def _wave_cfg(cfg: dict, args) -> dict:
    over = {"band_hz": args.w_band, "n_modes": args.w_n_modes, "plot_modes": args.w_plot_modes,
            "voxel_scaling": args.w_voxel_scaling, "channels": args.w_channels, "bootstrap": args.w_bootstrap,
            "surrogates": args.w_surrogates}
    over = {k: (list(v) if isinstance(v, tuple) else v) for k, v in over.items() if v is not None}
    if args.w_no_stc:
        over["slice_timing_correction"] = False
    if args.w_motion_orth is not None:
        over["motion_orthogonal"] = bool(args.w_motion_orth)
    if "plot_modes" in over:
        over.setdefault("bootstrap_modes", over["plot_modes"])
    return io.merge(cfg, {"waves": over})


if __name__ == "__main__":
    sys.exit(main())
