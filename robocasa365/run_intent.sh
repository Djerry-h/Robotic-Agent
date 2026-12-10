#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY [SEED]" >&2
    exit 2
fi
: "${LIBERO_API_KEY:?Set LIBERO_API_KEY for the selected endpoint}"

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${ROBOCASA_PYTHON:-python}
seed=${2:-7}
mkdir -p -- "$(dirname -- "$1")"
mkdir -- "$1"
cd -- "$1"
prefix="$PWD/shared-prefix.json"
runner="$scripts/robocasa365_intent.py"
options=(--prefix-path "$prefix" --seed "$seed")
if [[ ${ROBOCASA_RGB_ONLY:-0} == 1 ]]; then
    options+=(--rgb-only)
fi

"$python_bin" -u "$runner" prefix "${options[@]}" | tee prefix.log
pids=()
for group in baseline bystander cancel resume; do
    mkdir -- "$group"
    (cd -- "$group" && "$python_bin" -u "$runner" "$group" "${options[@]}") > "$group.log" 2>&1 &
    pids+=("$!")
done
failed=0
for child in "${pids[@]}"; do
    wait "$child" || failed=1
done
if ((failed)); then
    echo "One or more branches failed. See the per-branch logs in $PWD." >&2
    exit 1
fi
"$python_bin" "$scripts/compare_intent.py"
