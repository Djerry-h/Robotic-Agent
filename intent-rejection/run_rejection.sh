#!/usr/bin/env bash
export CALVIN_PYTHON="${CALVIN_PYTHON:-python}"
mkdir -p logs
set -e
"$CALVIN_PYTHON" calvin_rejection_eval.py check > logs/check.log 2>&1
run_case() {
    local id="$1-$2-$3" status=0
    if [[ -s "runs/$id/result.json" ]]; then return 0; fi
    for attempt in 1 2 3; do
        "$CALVIN_PYTHON" calvin_rejection_eval.py run "$@" >> "logs/$id.log" 2>&1 && return 0
        status=$?
        sleep 5
    done
    return "$status"
}
export -f run_case
"$CALVIN_PYTHON" calvin_rejection_eval.py list-cases > logs/cases.txt
xargs -r -P "${CALVIN_PARALLEL_JOBS:-8}" -n 3 bash -c 'run_case "$@"' case < logs/cases.txt
"$CALVIN_PYTHON" calvin_rejection_eval.py report > logs/report.log 2>&1
sha256sum calvin-intent-rejection-results.json > results.sha256
