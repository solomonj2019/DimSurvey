#!/bin/bash
#SBATCH --job-name=idbench_syn_smoke
#SBATCH --output=logs/idbench_syn_smoke_%A_%a.out
#SBATCH --error=logs/idbench_syn_smoke_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-9

export BASE_SEED=${SLURM_ARRAY_TASK_ID}

# Ensure logs directory exists so Slurm can write output files
mkdir -p ${PWD}/logs

set -x
echo "Starting smoke worker on $(hostname) at $(date); workdir=$(pwd); user=$(whoami); task=${SLURM_ARRAY_TASK_ID}"
# Source conda initialization explicitly to ensure `conda activate` works
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "/local/scratch/cfikes/miniconda3/etc/profile.d/conda.sh" ]; then
    source "/local/scratch/cfikes/miniconda3/etc/profile.d/conda.sh"
fi
conda activate cs_534_gpu
# ensure we run from the repository root so `python -m src...` works
cd /local/scratch/cfikes/CS_534_ML_project || exit 1

# Run the experiment driver in smoke mode (worker only — no deletion/finalize here)
python -m src.experiments.run_experiments --mode smoke --workers ${SLURM_CPUS_PER_TASK:-1} --base-seed ${BASE_SEED:-0}

