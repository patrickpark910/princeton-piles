#!/bin/bash
#SBATCH --job-name=c06-du9a-coll2
#SBATCH --array=0-17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/%x-%A-%a.out

# Submit from piles/ with sbatch batch_pileC06.sh
set -eo pipefail
module purge
module load anaconda3/2025.6
conda activate openmc-env
export OPENMC_CROSS_SECTIONS="${OPENMC_CROSS_SECTIONS:-/scratch/gpfs/RJG/data/endf-b8.1-hdf5/cross_sections.xml}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
export OPENMC_CHAIN_FILE="${OPENMC_CHAIN_FILE:-/scratch/gpfs/RJG/data/chain_endfb81_fast.xml}"
time_s=$(python -c "from python.c_gamma import DECAY_TIMES; print(DECAY_TIMES[$SLURM_ARRAY_TASK_ID])")
python -u pileC06.py --time-s "$time_s" "$@"
