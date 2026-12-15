#!/bin/bash
# Run the Parsl instanton example inside one Slurm job.
# Submit from examples/parsl (or a copy of it):  sbatch submit_slurm.sh
#
# The script itself runs on the first node. Parsl starts one worker pool on
# every node of the job with srun, and each pool runs
# (cores per node) / (cores per worker) workers.
# Here: 2 nodes x 64 cores, 8 cores per bead -> 16 workers, one for each
# of the 16 half-ring beads, so a whole optimization step runs at once.

#SBATCH --job-name=instanton
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64            # EDIT: all the cores of one node
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --partition=compute           # EDIT
#SBATCH --account=my_allocation       # EDIT
#SBATCH --output=instanton_%j.out

module load anaconda                  # EDIT: your modules
conda activate psi4_env               # EDIT: environment with psi4, parsl, mrtunneling

# Node-local scratch for Psi4. The workers inherit this environment.
export PSI_SCRATCH=${TMPDIR:-/tmp}

python run_instanton.py slurm-allocation --cores-per-worker 8
