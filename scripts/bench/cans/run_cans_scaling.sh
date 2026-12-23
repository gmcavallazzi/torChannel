#!/bin/bash
#SBATCH --job-name=cans-scaling
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=slurm-cans-scaling-%j.out
#
# CaNS on the same GPU, same grids and time steps as TorChannel's channel-dns (fp64).
# NOT run by the benchmark job: launch it yourself after it, pointing at its folder:
#
#   BENCH_DIR=results_bench/<tag>/data sbatch scripts/bench/cans/run_cans_scaling.sh
#   python scripts/bench/report.py $BENCH_DIR       # the report then gains section 9
#
# Needs a CaNS GPU build (fp64) in $CANS (default ~/CaNS, run/cans) and
# the TorChannel results, for the time steps. SIZES defaults to the grids TorChannel ran.
set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f slurm/local.env ] && . slurm/local.env     # optional: this machine's paths
: "${BENCH_DIR:?set BENCH_DIR to the benchmark data folder}"
CANS=${CANS:-$HOME/CaNS}
PY=${PYTHON:-python}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SIZES=${SIZES:-"32 48 64 96 128 192 256 384 512"}

source /etc/profile 2>/dev/null || true
module load ${NVHPC:-nvhpc/26.1}                # NVHPC=nvhpc/26.11 for another version
export LD_LIBRARY_PATH=$CANS/dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH

for n in $SIZES; do
    dir=$BENCH_DIR/cans/n$n
    $PY "$HERE/make_case.py" "$n" "$dir" --results "$BENCH_DIR" --cans "$CANS" || continue
    log=$dir/cans.log
    # peak GPU memory, sampled while CaNS runs
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$dir/mem.txt" &
    smi=$!
    ( cd "$dir" && mpirun -n 1 ./cans > cans.log 2>&1 ) || echo "CaNS failed at $n^3, see $log"
    kill $smi 2>/dev/null || true
    peak=$(grep -E "^[0-9]+" "$dir/mem.txt" | sort -n | tail -1)   # [N/A] on unified-memory GPUs
    $PY "$HERE/parse_cans.py" "$dir" "$log" "$BENCH_DIR" \
        ${peak:+--peak-gb $(awk -v m="$peak" 'BEGIN{print m/1024}')} || true
done
