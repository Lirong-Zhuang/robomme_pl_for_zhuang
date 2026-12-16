#!/usr/bin/env bash
# bash scripts/test_agentic_views.sh --dry-run
# bash scripts/test_agentic_views.sh                  # all rows, in order
# bash scripts/test_agentic_views.sh a3 a1            # selected rows, in this order
# EXPLICIT_INIT_ROLES=true bash scripts/test_agentic_views.sh --dry-run 0 d1
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Results: runs/evaluation/agentic_v1/<EXPERIMENT>/{experiment_config.json,0/,a1/,...}
# Keep the prompt variant separate from cached baseline configs and results.
export EXPLICIT_INIT_ROLES="${EXPLICIT_INIT_ROLES:-false}"
if [[ $EXPLICIT_INIT_ROLES == true ]]; then
    EXPERIMENT="${EXPERIMENT:-view_test_2_init_roles}"
else
    EXPERIMENT="${EXPERIMENT:-view_test_3}"
fi
export TASKS="${TASKS:-BinFill}"
export EPISODE_IDS="${EPISODE_IDS:-}"  # e.g. 0,3,7 overrides NUM_EPISODES
export NUM_EPISODES="${NUM_EPISODES:-50}"
export NUM_REPEATS="${NUM_REPEATS:-1}"
export HISTORY_STRIDE="${HISTORY_STRIDE:-16}"
export VLM_MODEL="${VLM_MODEL:-30b}"

# Each camera's k includes current and up to k - 1 earlier process frames.
# Example: k=3 gives two process frames and one current frame.
# init = include the corresponding pre-action image (0/1).
# k=0 disables that camera's process and current images. First Planning stays fixed.
# With k_overall=0 a separate request locates the next grasp on current_front.
EXPERIMENT_ROWS=(
    # ID  k_overall k_wrist init_overall init_wrist
    "0    3         3       1            0"
    # Vary both camera windows together.
    "a1   2         2       1            0"
    "a2   1         1       1            0"
    "a3   4         4       1            0"
    # Reduce wrist, then overall, keeping the other camera at baseline.
    "b1   3         2       1            0"
    "b2   3         1       1            0"
    "b3   3         0       1            0"
    "c1   2         3       1            0"
    "c2   1         3       1            0"
    "c3   0         3       1            0"
)

fail() { echo "ERROR: $*" >&2; exit 2; }
launcher_args=()
if [[ ${1:-} == --dry-run ]]; then launcher_args=(--dry-run); shift; fi
[[ $EXPERIMENT =~ ^[a-zA-Z0-9_-]+$ ]] || fail "Invalid experiment name"
[[ $HISTORY_STRIDE =~ ^[1-9][0-9]*$ ]] || fail "Invalid HISTORY_STRIDE"
export VIEW_SWEEP="$EXPERIMENT"
declare -A rows=() selected=()
order=()
for row in "${EXPERIMENT_ROWS[@]}"; do
    read -r id ko kw io iw extra <<< "$row"
    id=${id,,}
    [[ $id =~ ^[a-zA-Z0-9_-]+$ && $ko =~ ^(0|[1-9][0-9]*)$ && $kw =~ ^(0|[1-9][0-9]*)$ &&
       $io =~ ^[01]$ && $iw =~ ^[01]$ && -z $extra ]] || fail "Invalid row: $row"
    [[ -z ${rows[$id]+x} ]] || fail "Duplicate group: $id"
    rows[$id]="$ko $kw $io $iw"
    order+=("$id")
done
if (( $# )); then order=("${@,,}"); fi
(( ${#order[@]} )) || fail "No experiment groups"
VIEW_PLAN=""
for id in "${order[@]}"; do
    [[ $id =~ ^[a-zA-Z0-9_-]+$ && -n ${rows[$id]+x} ]] || fail "Unknown group: $id"
    [[ -z ${selected[$id]+x} ]] || fail "Repeated group: $id (use NUM_REPEATS)"
    selected[$id]=1
    VIEW_PLAN+="$id ${rows[$id]}"$'\n'
done
export VIEW_PLAN

echo "Tasks: $TASKS | Episodes: ${EPISODE_IDS:-$NUM_EPISODES} | Repeats: $NUM_REPEATS"
echo "Explicit pre-action camera roles: $EXPLICIT_INIT_ROLES"
for id in "${order[@]}"; do
    read -r K_OVERALL K_WRIST INIT_OVERALL INIT_WRIST <<< "${rows[$id]}"
    export K_OVERALL K_WRIST INIT_OVERALL INIT_WRIST
    export RUN_NAME="$id"
    echo "[$id] $VIEW_SWEEP/$RUN_NAME | k=($K_OVERALL,$K_WRIST) init=($INIT_OVERALL,$INIT_WRIST)"
    bash scripts/eval_agentic.sh "${launcher_args[@]}"
done
