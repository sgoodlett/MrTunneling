#!/bin/bash
# Run the Parsl instanton example inside one PBS job.
# Submit from examples/parsl (or a copy of it):  qsub submit_pbs.sh
#
# The script itself runs on the first node. Parsl starts one worker pool on
# every node in $PBS_NODEFILE with mpiexec, and each pool runs
# (cores per node) / (cores per worker) workers.
# Here: 2 nodes x 64 cores, 8 cores per bead -> 16 workers, one for each
# of the 16 half-ring beads, so a whole optimization step runs at once.
# Check the mpiexec flags in configs.pbs_allocation for your MPI.

#PBS -N instanton
#PBS -l select=2:ncpus=64             # EDIT: nodes and cores per node for your site
#PBS -l walltime=04:00:00
#PBS -A my_allocation                 # EDIT
#PBS -q workq                         # EDIT
#PBS -j oe

cd "$PBS_O_WORKDIR"

module load conda                     # EDIT: your modules
conda activate psi4_env               # EDIT: environment with psi4, parsl, mrtunneling

# Node-local scratch for Psi4. The workers inherit this environment.
export PSI_SCRATCH=${TMPDIR:-/tmp}

python run_instanton.py pbs-allocation --cores-per-worker 8
