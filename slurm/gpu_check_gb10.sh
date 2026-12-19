#!/bin/bash
#SBATCH --job-name=gpu-check
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --output=slurm-gpu-check-%j.out

# Before a long run: the GPU tests, then a few steps of the two real cases, written to
# results_gpu_check/. Fails if any of them does, so long jobs can depend on it (afterok).
set -e
cd "$SLURM_SUBMIT_DIR"
[ -f slurm/local.env ] && . slurm/local.env
PYTHON=${PYTHON:-python}
export PYTORCH_JIT=0 CC=gcc CXX=g++

"$PYTHON" -m pytest -m gpu -q -rs

export TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1
"$PYTHON" scripts/gpu_check.py prepare
"$PYTHON" main.py results_gpu_check/cubes.yaml
"$PYTHON" main.py results_gpu_check/canopy.yaml
"$PYTHON" scripts/gpu_check.py verify
