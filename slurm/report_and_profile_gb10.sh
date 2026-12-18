#!/bin/bash
#SBATCH --job-name=cubes-report
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=slurm-report-%j.out

# After a cubes run: final figures, then the GPU profile. Needs an idle GPU.
#   sbatch --dependency=afterany:<jobid> slurm/report_and_profile_gb10.sh
cd "$SLURM_SUBMIT_DIR"
[ -f slurm/local.env ] && . slurm/local.env     # this machine's paths, see slurm/local.env.example
PY="${PYTHON:-python}"
OUT=figures_local/report; mkdir -p $OUT

echo "=== final figures"
[ -x figures_local/tools/figs.sh ] && figures_local/tools/figs.sh | tee $OUT/cubes_final.txt

export PYTORCH_JIT=0 CC=gcc CXX=g++ TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1
echo "=== GPU profile: cubes"
"$PY" scripts/profile_gpu.py examples/urban_cubes/config.yaml \
    --field results_urban_les32/fields.npz --sizes 64 96 128 192 256 --out $OUT/profile_cubes.txt
echo "=== GPU profile: smooth channel, LES"
"$PY" scripts/profile_gpu.py examples/les_re395/config.yaml --sizes 64 128 256 --out $OUT/profile_channel.txt
