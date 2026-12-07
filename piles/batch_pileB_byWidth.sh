#!/bin/bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
log_dir="$repo_dir/piles/slurm"
mkdir -p -- "$log_dir"

widths=(20 22 24 26 28 30 32 34 36 38 40 42 44 46)
if (( $# > 0 )); then
    widths=("$@")
fi

for width in "${widths[@]}"; do
    sbatch --job-name="pile-b-w${width}-sweep" \
        --chdir="$repo_dir" \
        --output="$log_dir/%x-%j.out" \
        /dev/stdin "$width" <<'SBATCH'
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=2G
#SBATCH --time=02:30:00
#SBATCH --mail-type=TIME_LIMIT,FAIL
#SBATCH --mail-user=pp0191@princeton.edu

set -eo pipefail

module purge
module load anaconda3/2025.6
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate openmc-env

export OPENMC_CROSS_SECTIONS=/scratch/gpfs/RJG/data/endf-b8.1-hdf5/cross_sections.xml
if [[ ! -r "$OPENMC_CROSS_SECTIONS" ]]; then
    printf 'Cannot read cross sections: %s\n' "$OPENMC_CROSS_SECTIONS" >&2
    exit 1
fi
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

width="$1"
standoffs=(2 4 6 8 10 12)
heights=(10 12 14 16 18 20 22 24 26 28 30 32 34 36)
loadings=(1 1000)
ptfe_liters=20
neutrons=100000
cycles=100

for standoff in "${standoffs[@]}"; do
    for height in "${heights[@]}"; do
        for loading in "${loadings[@]}"; do
            printf '\n=== width=%s standoff=%s height=%s loading=%s ===\n' \
                "$width" "$standoff" "$height" "$loading"
            python -u piles/pile_b.py \
                -s "$standoff" -w "$width" -h "$height" -f "$loading" \
                -v "$ptfe_liters" -np "$neutrons" -nc "$cycles"
        done
    done
done
SBATCH
done
