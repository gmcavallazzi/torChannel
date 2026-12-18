#!/bin/bash
#SBATCH --job-name=bench-scaling
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=slurm-bench-%j.out
#
# GB10 size-scaling benchmark: machine ceilings, the full test matrix, memory
# traffic per stage, then the report. Needs the GPU to itself (--exclusive).
#
#   BENCH_CODE=<code dir> BENCH_OUT=<data dir> sbatch slurm/bench_scaling_gb10.sh
#
# BENCH_CODE is the code measured (default: the submit dir); point it at a frozen
# copy so later edits cannot change what is being timed. Rerunning with the same
# BENCH_OUT resumes the matrix where it stopped. SIZES limits the grids
# (e.g. SIZES="32 64 128"), QUICK=1 is a smoke test.
# the site profile references unset variables: load modules before `set -u`
source /etc/profile 2>/dev/null || true
module load texlive 2>/dev/null || echo "WARNING: no texlive module: figures without LaTeX"
set -u
CODE=${BENCH_CODE:-$SLURM_SUBMIT_DIR}
OUT=${BENCH_OUT:-$CODE/results_bench/$(date +%Y%m%d_%H%M)}
LOCAL=$SLURM_SUBMIT_DIR/slurm/local.env       # this machine's paths, see local.env.example
[ -f "$LOCAL" ] && . "$LOCAL"
PY=${PYTHON:-python}
export PYTORCH_JIT=0                       # no NVRTC fuser on the GB10
export CC=gcc CXX=g++                      # Inductor and Triton cannot use nvc
export TORCHINDUCTOR_CACHE_DIR=$OUT/cache/inductor TRITON_CACHE_DIR=$OUT/cache/triton
export BENCH_TMP=$OUT/tmp
mkdir -p "$OUT" "$BENCH_TMP"
cd "$CODE"
echo "code $CODE ($(cat FROZEN_COMMIT 2>/dev/null || git rev-parse HEAD 2>/dev/null)), data $OUT"

$PY scripts/bench/telemetry.py start "$OUT"
trap '$PY scripts/bench/telemetry.py stop "$OUT"' EXIT

ARGS=()
[ -n "${SIZES:-}" ] && ARGS+=(--sizes $SIZES)
[ -n "${QUICK:-}" ] && ARGS+=(--quick)

echo "=== ceilings";  $PY scripts/bench/ceilings.py "$OUT"
echo "=== scaling";   $PY scripts/bench/scaling.py run "$OUT" "${ARGS[@]}"
echo "=== report";    $PY scripts/bench/report.py "$OUT"
rm -rf "$BENCH_TMP"
echo "done: $OUT/report/report.md"
