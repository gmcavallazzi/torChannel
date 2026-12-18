#!/bin/bash
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=bench-tasks
#SBATCH --output=slurm-bench-tasks-%j.out
#
# Cost of the periodic tasks of the time loop (scripts/bench/tasks.py): about 20 min.
#
#   BENCH_CODE=<code dir> BENCH_OUT=<data dir> sbatch slurm/bench_tasks_gb10.sh
#
source /etc/profile 2>/dev/null || true
set -u
CODE=${BENCH_CODE:-$SLURM_SUBMIT_DIR}
OUT=${BENCH_OUT:-$CODE/results_bench/$(date +%Y%m%d_%H%M)}
LOCAL=$SLURM_SUBMIT_DIR/slurm/local.env       # this machine's paths, see local.env.example
[ -f "$LOCAL" ] && . "$LOCAL"
PY=${PYTHON:-python}
export PYTORCH_JIT=0 CC=gcc CXX=g++ TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1
export TORCHINDUCTOR_CACHE_DIR=$OUT/cache/inductor TRITON_CACHE_DIR=$OUT/cache/triton
export BENCH_TMP=$OUT/tmp
mkdir -p "$OUT" "$BENCH_TMP"
cd "$CODE"
echo "code $CODE, data $OUT"
$PY scripts/bench/tasks.py "$OUT" ${SIZES:-64 128}
