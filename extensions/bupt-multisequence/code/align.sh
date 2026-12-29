#!/usr/bin/env bash
# Run in work/. The pre-existing KCL inputs stay read-only.
set -euo pipefail
umask 077
e="$(cd "$(dirname "$0")/.." && pwd)"
r="$(cd "$e/../.." && pwd)"
u="$r/extensions/subject-fidelity/code"
py="${REG_PYTHON:-$PWD/reg_env/bin/python}"
export PYTHONPATH="$e/code:$u:$r/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" "$e/code/prepare_team.py" "$1"
"$py" "$u/geometry_qc.py"
pids=()
for subj in BUPT006 BUPT005 BUPT002; do
  "$py" "$u/refine.py" "$subj" > "logs/refine_$subj.log" 2>&1 &
  pids+=("$!")
done
for job in "${pids[@]}"; do wait "$job"; done
"$py" -c 'import data; data.link()'
"$py" "$u/geometry_r2.py"
"$py" "$u/verify_overlay.py"
"$py" -c 'import data; data.qc()'
