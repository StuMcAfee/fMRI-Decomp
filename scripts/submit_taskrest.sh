#!/bin/bash
# Rest versus task (healthy volunteer, user 2026-12-17): submits the whole chain from the raw echoes, as LSF jobs
# that wait for each other:
#   recon-all on the session T1 (once, shared by the three runs)
#   per run (rest, task run 1, task run 2): scripts/session_run.lsf (preprocessing, front end, anatomy, route B)
#     -> scripts/surface_labels.lsf (surfaces, icosahedral parcels) -> scripts/parcel_pipeline.lsf (report.html)
#   then scripts/taskrest_compare.lsf (task runs joined, rest halves, comparison).
# Files are found by pattern inside the data folder (names carry the acquisition date and are not written here):
#   T1 *SAG_3D_T1_MPRAGE*.nii[.gz], rest *RESTING_STATE*_e1.nii[.gz], task *TRAN_TASK*_e1.nii[.gz] (two, in series order).
# Run from inside the repository, on the login node:
#   bash scripts/submit_taskrest.sh [data folder] [label]
# label (default taskrest) prefixes every output name: <label>_rest, <label>_task1, <label>_task2, <label>_t1 (FreeSurfer).
# Steps already finished are not resubmitted (recon-all.done, the session's route B output, the parcel export); steps
# still pending or running are not resubmitted either: the later jobs wait for them.
set -euo pipefail
DATA="${1:-/research_jude/rgs01_jude/dept/DI/tir/vision_lab/stu/CSIMemphis/Data/Tests/TaskAndRest}"
LABEL="${2:-taskrest}"
CFG="configs/taskrest.yaml"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -d "$DATA" ] || { echo "STOP: data folder not found: $DATA" >&2; exit 1; }
[ -d outputs/atlases_fs32k ] || { echo "STOP: outputs/atlases_fs32k missing (bash scripts/fetch_fs32k_resources.sh)" >&2; exit 1; }
pick() {   # pick <pattern> <expected count>: files matching the pattern (data folder and two levels below), in series order
    local found
    mapfile -t found < <(find "$DATA" -maxdepth 3 -type f \( -name "$1.nii" -o -name "$1.nii.gz" \) | sort -V)
    if [ "${#found[@]}" -ne "$2" ]; then
        echo "STOP: expected $2 file(s) matching $1 in $DATA, found ${#found[@]}:" >&2
        printf '  %s\n' "${found[@]}" >&2
        exit 1
    fi
    printf '%s\n' "${found[@]}"
}
T1="$(pick '*SAG_3D_T1_MPRAGE*' 1)"
REST="$(pick '*RESTING_STATE*_e1' 1)"
TASKS="$(pick '*TRAN_TASK*_e1' 2)"; mapfile -t TASK <<< "$TASKS"
echo "T1:     $T1"
echo "rest:   $REST"
echo "task 1: ${TASK[0]}"
echo "task 2: ${TASK[1]}"
mkdir -p logs
active() {   # a job of this name is pending or running (then wait for it instead of submitting it again)
    bjobs -J "$1" 2>/dev/null | awk 'NR > 1 {print $3}' | grep -q -E '^(PEND|RUN|PSUSP|USUSP|SSUSP)$'
}
FS="${LABEL}_t1"
DEP_FS=""
if [ -f "outputs/freesurfer/$FS/scripts/recon-all.done" ] && [ ! -f "outputs/freesurfer/$FS/scripts/recon-all.error" ]; then
    echo "recon-all already finished ($FS)"
elif active "fs_$FS"; then
    echo "recon-all still running ($FS): later jobs wait for it"
    DEP_FS="done(fs_$FS)"
else
    bsub -q standard -n 4 -R "rusage[mem=4000] span[hosts=1]" -env "all" -J "fs_$FS" -o "logs/freesurfer_${FS}_%J.log" \
         "bash scripts/freesurfer_run.lsf $FS '$T1'"
    DEP_FS="done(fs_$FS)"
fi
PPJOBS=()
for pair in "rest=$REST" "task1=${TASK[0]}" "task2=${TASK[1]}"; do
    r="${LABEL}_${pair%%=*}"; e1="${pair#*=}"
    DEP=""; [ -n "$DEP_FS" ] && DEP="$DEP_FS"
    if [ -f "outputs/sessions/$r/route_b/200_7/route_b.json" ]; then
        echo "session already finished ($r)"
    elif active "ses_$r"; then
        echo "session still running ($r): later jobs wait for it"
        DEP="${DEP:+$DEP && }done(ses_$r)"
    else
        bsub -q standard -n 8 -R "rusage[mem=4000] span[hosts=1]" -env "all" -J "ses_$r" -o "logs/session_${r}_%J.log" \
             "bash scripts/session_run.lsf $r '$e1' '$T1' $CFG"
        DEP="${DEP:+$DEP && }done(ses_$r)"
    fi
    if [ -f "outputs/route_b_surf/$r/ico1002_7/parcel_channels.npz" ]; then
        echo "surface export already finished ($r)"
    else
        bsub -q standard -n 4 -R "rusage[mem=8000] span[hosts=1]" -env "all" ${DEP:+-w "$DEP"} -J "surf_$r" \
             -o "logs/surface_${r}_%J.log" "bash scripts/surface_labels.lsf $r $CFG $FS"
        DEP="done(surf_$r)"
    fi
    bsub -q standard -n 4 -R "rusage[mem=6000] span[hosts=1]" -env "all" ${DEP:+-w "$DEP"} -J "pp_$r" \
         -o "logs/parcel_pipeline_${r}_%J.log" "bash scripts/parcel_pipeline.lsf $r $CFG"
    PPJOBS+=("done(pp_$r)")
done
W="$(printf ' && %s' "${PPJOBS[@]}")"; W="${W# && }"
bsub -q standard -n 4 -R "rusage[mem=6000] span[hosts=1]" -env "all" -w "$W" -J "cmp_$LABEL" \
     -o "logs/taskrest_compare_${LABEL}_%J.log" \
     "bash scripts/taskrest_compare.lsf ${LABEL}_rest ${LABEL}_task1 ${LABEL}_task2 $CFG $LABEL"
echo "submitted; follow with: bjobs -w | grep -E '${LABEL}'"
