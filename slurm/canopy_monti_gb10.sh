#!/bin/bash
#SBATCH --job-name=canopy_monti
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --output=slurm-canopy-%j.out

# Monti et al. (2022) theta=0 rigid canopy, lambda=0.35, Re_b=6000
#   sbatch slurm/canopy_monti_gb10.sh [config ...]
# Configs run in sequence and stop at the first failure. RUN_ARGS goes to every one.
set -e
cd "$SLURM_SUBMIT_DIR"     # submit from the repository root
[ -f slurm/local.env ] && . slurm/local.env     # this machine's paths, see slurm/local.env.example

export PYTORCH_JIT=0                    # no NVRTC fuser on GB10
export CC=gcc CXX=g++                   # Triton and Inductor cannot use nvc / nvc++
export TORCHANNEL_COMPILE=1
export TORCHANNEL_POISSON_CUDAGRAPH=1

[ $# -gt 0 ] || set -- examples/canopy_monti/config_stats.yaml
for cfg in "$@"; do
    echo "=== $cfg"
    args=$RUN_ARGS
    if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then      # requeued, e.g. after a reboot
        cfg=$("${PYTHON:-python}" scripts/resume_config.py "$cfg")
        args=
        echo "=== resuming with $cfg"
    fi
    "${PYTHON:-python}" main.py "$cfg" $args
done
