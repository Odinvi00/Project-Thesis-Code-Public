#!/bin/bash
#SBATCH --account=share-iv-ept
#SBATCH --mail-user=odinvi@stud.ntnu.no
#SBATCH --mail-type=ALL
#SBATCH --job-name=NPSH_sweep
#SBATCH --constraint="pec6520&[sw2|sw5]"
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=56
#SBATCH --mem=200G
#SBATCH --exclusive
#SBATCH -t 1-12:00:00
#SBATCH -p CPUQ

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