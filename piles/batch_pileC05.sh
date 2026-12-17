#!/bin/bash
#SBATCH --job-name=c05-du9a-coll2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/%x-%j.out

# Submit from piles/ with sbatch batch_pileC05.sh
set -eo pipefail
module purge
module load anaconda3/2025.6
conda activate openmc-env
export OPENMC_CROSS_SECTIONS="${OPENMC_CROSS_SECTIONS:-/scratch/gpfs/RJG/data/endf-b8.1-hdf5/cross_sections.xml}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
python -u pileC05.py "$@"
