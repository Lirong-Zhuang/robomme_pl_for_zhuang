#!/usr/bin/env bash
# bash scripts/test_agentic_views.sh --dry-run 0 d1
# TASKS=BinFill bash scripts/test_agentic_views.sh 0 d1 d2 d3
# Without IDs, run all rows. All non-camera settings come from eval_agentic.sh.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

fail() { echo "ERROR: $*" >&2; exit 2; }
EXPERIMENT="${EXPERIMENT:-view_test_4}"
[[ $EXPERIMENT =~ ^[a-zA-Z0-9_-]+$ ]] || fail "Invalid experiment name"
export SAVE_DIR="${SAVE_DIR:-runs/evaluation/agentic_v1.1}/$EXPERIMENT"
export SHARED_INIT_DIR="$SAVE_DIR"

# A dash inherits Eval's default. Group 0 passes no camera overrides.
# k includes current. k=0 disables both process and current for that camera.
# c3 needs a separate overall image for grasp localization after the decision.
EXPERIMENT_ROWS=(
    # ID  k_overall k_wrist init_overall init_wrist
    "0    -         -       -            -"
    "d1   -         -       -            1"
    "d2   -         -       0            1"
    "d3   -         -       0            0"
    "a1   2         2       -            -"
    "a2   1         1       -            -"
    "a3   4         4       -            -"
    "b1   3         2       -            -"
    "b2   3         1       -            -"
    "b3   3         0       -            -"
    "c1   2         3       -            -"
    "c2   1         3       -            -"
    "c3   0         3       -            -"
)

launcher_args=()
if [[ ${1:-} == --dry-run ]]; then launcher_args=(--dry-run); shift; fi
declare -A rows=() selected=()
order=()
for row in "${EXPERIMENT_ROWS[@]}"; do
    read -r id ko kw io iw extra <<< "$row"
    [[ $id =~ ^[a-z0-9_-]+$ && $ko =~ ^(-|[0-9]+)$ && $kw =~ ^(-|[0-9]+)$ &&
       $io =~ ^[-01]$ && $iw =~ ^[-01]$ && -z $extra ]] || fail "Invalid row: $row"
    [[ -z ${rows[$id]+x} ]] || fail "Duplicate group: $id"
    rows[$id]="$ko $kw $io $iw"
    order+=("$id")
done
if (( $# )); then order=("${@,,}"); fi
for id in "${order[@]}"; do
    [[ $id =~ ^[a-z0-9_-]+$ && -n ${rows[$id]+x} ]] || fail "Unknown group: $id"
    [[ -z ${selected[$id]+x} ]] || fail "Repeated group: $id (use NUM_REPEATS)"
    selected[$id]=1
done

failed=()
for id in "${order[@]}"; do
    read -r ko kw io iw <<< "${rows[$id]}"
    echo "[$id] $EXPERIMENT/$id | k=($ko,$kw) init=($io,$iw) | - = Eval default"
    if ! RUN_NAME="$id" K_OVERALL="${ko#-}" K_WRIST="${kw#-}" \
        INIT_OVERALL="${io#-}" INIT_WRIST="${iw#-}" \
        bash scripts/eval_agentic.sh "${launcher_args[@]}"; then
        # Continue only for a completed run with recorded episode errors.
        summary="$SAVE_DIR/$id/summary.json"
        [[ -f $summary ]] && python3 -c '
import json, sys
with open(sys.argv[1]) as f:
    summary = json.load(f)
sys.exit(0 if not summary["init_failures"] and summary["status_counts"].get("error") else 1)
' "$summary" || exit 1
        failed+=("$id")
    fi
done
if (( ${#failed[@]} )); then
    echo "Recorded episode errors in groups: ${failed[*]}" >&2
    exit 1
fi
