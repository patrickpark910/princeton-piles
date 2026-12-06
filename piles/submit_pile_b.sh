#!/bin/bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
log_dir="$repo_dir/piles/slurm"
mkdir -p -- "$log_dir"

standoffs=(2 6 10 14)
widths=(16 20 22 24 26 28) # (16 20 24)
heights=(10 12 14 16)
loadings=(1 1000)
ptfe_liters=20
neutrons=100000
cycles=100

for standoff in "${standoffs[@]}"; do
    for width in "${widths[@]}"; do
        for height in "${heights[@]}"; do
            for loading in "${loadings[@]}"; do
                job_name="pile-b-s${standoff}-w${width}-h${height}-f${loading}"
                sbatch --job-name="$job_name" --chdir="$repo_dir" \
                    --output="$log_dir/%x-%j.out" \
                    /dev/stdin "$standoff" "$width" "$height" "$loading" \
                    "$ptfe_liters" "$neutrons" "$cycles" <<'SBATCH'
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --mail-type=time_limit,fail,end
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
python -u piles/pile_b.py -s "$1" -w "$2" -h "$3" -f "$4" \
    -v "$5" -np "$6" -nc "$7"
SBATCH
            done
        done
    done
done
