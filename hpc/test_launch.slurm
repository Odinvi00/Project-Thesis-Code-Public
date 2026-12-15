#!/bin/bash
#SBATCH --account=share-iv-ept
#SBATCH --mail-user=odinvi@stud.ntnu.no
#SBATCH --mail-type=ALL
#SBATCH --job-name=pyfluent_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH -t 0-0:15:00
#SBATCH -p CPUQ
#SBATCH --mem=16G

#SBATCH --output=%x_%j.out

module purge
module load Miniconda3/24.7.1-0 FLUENT/26.1
export AWP_ROOT261=/cluster/apps/eb/software/FLUENT/26.1/v261
export ANSYSLMD_LICENSE_FILE=1055@ansys.lisens.ntnu.no
eval "$(conda shell.bash hook)"
conda activate ~/envs/fluentenv

echo "Node: $(hostname)  tasks: $SLURM_NTASKS  AWP_ROOT261: $AWP_ROOT261"

python - <<'EOF'
import os
import ansys.fluent.core as pf
s = pf.launch_fluent(
    precision="double", dimension=3, mode="solver", ui_mode="no_gui",
    processor_count=int(os.environ["SLURM_NTASKS"]),
    additional_arguments="-pinfiniband -ssh",
    start_timeout=300,
)
print("Fluent version:", s.get_fluent_version())
s.exit()
EOF