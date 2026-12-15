#!/bin/bash
#SBATCH --account=share-iv-ept
#SBATCH --mail-user=odinvi@stud.ntnu.no
#SBATCH --mail-type=ALL
#SBATCH --job-name=NPSH_sweep
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH -t 0-12:00:00
#SBATCH -p CPUQ
#SBATCH --mem=32G

#SBATCH --output=%x_%j.out

module purge
module load Miniconda3/24.7.1-0 FLUENT/26.1
export AWP_ROOT261=/cluster/apps/eb/software/FLUENT/26.1/v261
export ANSYSLMD_LICENSE_FILE=1055@ansys.lisens.ntnu.no
eval "$(conda shell.bash hook)"
conda activate ~/envs/fluentenv

echo "Node: $(hostname)  tasks: $SLURM_NTASKS  AWP_ROOT261: $AWP_ROOT261"

cd ~/code/Project-Thesis
python -u NPSH_sweep.py "$@"