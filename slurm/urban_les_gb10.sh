#!/bin/bash
#SBATCH --job-name=urban
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --output=slurm-urban-%j.out

# Run one or more configs in sequence, from the directory sbatch was called in:
#   sbatch slurm/urban_les_gb10.sh examples/urban_cubes/config.yaml \
#                                  examples/urban_cubes/config_dns.yaml
# Stops at the first failure, since later cases may start from earlier ones.
set -e
cd "$SLURM_SUBMIT_DIR"
[ -f slurm/local.env ] && . slurm/local.env     # this machine's paths, see slurm/local.env.example

export PYTORCH_JIT=0                    # no NVRTC fuser on GB10
export CC=gcc CXX=g++                   # Inductor cannot use nvc / nvc++
export TORCHANNEL_COMPILE=1
export TORCHANNEL_POISSON_CUDAGRAPH=1

# PYTHON selects the interpreter (default: slurm/local.env, else the one on PATH).
# RUN_ARGS is passed to every case, e.g. RUN_ARGS="--no-stats --t-max 60" sbatch ...
for cfg in "$@"; do
    echo "=== $cfg"
    "${PYTHON:-python}" main.py "$cfg" $RUN_ARGS
done
