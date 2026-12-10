#!/bin/bash --login
#SBATCH --job-name=multivariate_regression
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64gb
#SBATCH --time=0-06:00:00
#SBATCH --partition=Long
#SBATCH --mail-type=START,END,FAIL
#SBATCH --mail-user=katcutain@hotmail.com
#SBATCH --output=/soge-home/users/jesu4127/southern_african_warming/src/logs/multivariate_regression_%j.out
#SBATCH --error=/soge-home/users/jesu4127/southern_african_warming/src/logs/multivariate_regression_%j.err

set -euo pipefail

echo "============================================"
echo "Multivariate regression job"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Started: $(date)"
echo "============================================"

WORKDIR="/soge-home/users/jesu4127/southern_african_warming/src"
/hn01-home/jesu4127/micromamba/envs/myenv/bin/python "$WORKDIR/multivariate_regression.py" 

echo
echo "Python version:"
python --version

echo
echo "Starting analysis..."
echo "============================================"

python "$WORKDIR/multivariate_regression.py" 

echo
echo "============================================"
echo "Finished: $(date)"
echo "============================================"