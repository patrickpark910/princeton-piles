#!/bin/bash
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
log_dir="$repo_dir/piles/slurm"
mkdir -p -- "$log_dir"

du_counts=(1 2 3 4 5 6 8 9)
for du_count in "${du_counts[@]}"; do
    sbatch --job-name="b03-du${du_count}" --chdir="$repo_dir" \
        --output="$log_dir/%x-%j.out" /dev/stdin "$du_count" <<'SBATCH'
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --mail-type=BEGIN,END,TIME_LIMIT,FAIL
#SBATCH --mail-user=pp0191@princeton.edu

set -eo pipefail

module purge
module load anaconda3/2025.6
conda activate openmc-env

export OPENMC_CROSS_SECTIONS=/scratch/gpfs/RJG/data/endf-b8.1-hdf5/cross_sections.xml
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

du_count="$1"
# All border values are in cm per face.
widths=(0.0 1.0 1.5 2.0)
heights=(0.0 1.0 1.5 2.0)
depths=(0.0 1.0 1.5 2.0)
for width in "${widths[@]}"; do
    for height in "${heights[@]}"; do
        for depth in "${depths[@]}"; do
            python -u piles/pile_b03.py --du-count "$du_count" --border-width-cm "$width" \
                --border-height-cm "$height" --border-depth-cm "$depth"
        done
    done
done
SBATCH
done
