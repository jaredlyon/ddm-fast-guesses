#!/usr/bin/env bash
# Run verified stages under the shared interpreter; safe to restart with the same source and plan.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/m43/.matplotlib"
m43_python=/srv/project/.venv/bin/python
m43_log=m43/logs
exec 8>"$m43_log/stages.lock"
flock -n 8
trap 'm43_rc=$?; printf "%s exit=%s\n" "$(date -u +%FT%TZ)" "$m43_rc" > "$m43_log/stages.exit"' EXIT
rm -f "$m43_log/stages.exit"

choose_workers() {
    "$m43_python" -B - <<'PY'
import os
from pathlib import Path
from statistics import median
from time import sleep

cpus = os.sched_getaffinity(0)
limit = len(cpus)
entry = Path("/sys/fs/cgroup/cpu.max")
if entry.exists():
    quota, period = entry.read_text().split()
    if quota != "max":
        limit = min(limit, max(1, int(quota) // int(period)))


def counters():
    records = [line.split() for line in Path("/proc/stat").read_text().splitlines()]
    times = [[int(v) for v in row[1:9]] for row in records
             if row[0].startswith("cpu") and row[0][3:].isdigit() and int(row[0][3:]) in cpus]
    return sum(sum(row) for row in times), sum(row[3] for row in times)


samples = []
for _ in range(3):
    total, idle = counters()
    sleep(1)
    after_total, after_idle = counters()
    samples.append((after_idle - idle) / max(1, after_total - total))
print(max(1, min(8, int(median(samples) * limit))))
PY
}

printf '%s verifying preflight\n' "$(date -u +%FT%TZ)"
"$m43_python" -B -m m43.verify preflight > "$m43_log/preflight-verification.json"
for m43_n in 100 400; do
    m43_workers=$(choose_workers)
    printf '%s n=%s start with %s workers (%s)\n' "$(date -u +%FT%TZ)" \
        "$m43_n" "$m43_workers" "$(cat /proc/loadavg)"
    "$m43_python" -B -m m43.runner stage --n "$m43_n" --workers "$m43_workers" \
        >> "$m43_log/n$m43_n-run.jsonl" 2>> "$m43_log/n$m43_n-stderr.log"
    printf '%s n=%s verifying checkpoints\n' "$(date -u +%FT%TZ)" "$m43_n"
    m43_verify_rc=0
    "$m43_python" -B -m m43.verify stage --n "$m43_n" > "$m43_log/n$m43_n-verification.json" || m43_verify_rc=$?
    if [[ ! -s "$m43_log/n$m43_n-verification.json" ]]; then
        exit "${m43_verify_rc:-1}"
    fi
    "$m43_python" -B -m m43.report --n "$m43_n"
    "$m43_python" -B -m m43.findings --n "$m43_n"
    printf '%s n=%s summaries written and checkpoint audit exit %s\n' "$(date -u +%FT%TZ)" \
        "$m43_n" "$m43_verify_rc"
    if (( m43_verify_rc != 0 )); then
        exit "$m43_verify_rc"
    fi
done
"$m43_python" -B -m m43.report
"$m43_python" -B -m m43.findings
printf '%s experiment complete\n' "$(date -u +%FT%TZ)"
