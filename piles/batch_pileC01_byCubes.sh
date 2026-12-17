#!/bin/bash
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
log_dir="$repo_dir/piles/slurm"
mkdir -p -- "$log_dir"

du_codes=(9a 9b)
for du_code in "${du_codes[@]}"; do
    for mode in coll1 coll2; do
        sbatch --job-name="c01-du${du_code}-${mode}" --chdir="$repo_dir" \
            --output="$log_dir/%x-%j.out" /dev/stdin "$du_code" "$mode" <<'SBATCH'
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

du_code="$1"
mode="$2"
standoffs=(0 2 4 6 8 10 15 20 30 40 50)
python -u piles/pileC01.py --du-code "$du_code" --excalibur-mode "$mode" --standoff-cm "${standoffs[@]}"
SBATCH
    done
done
