#!/bin/bash
#SBATCH --job-name=bf-fit
#SBATCH --account=open
#SBATCH --partition=standard
#SBATCH --output=conv/logs/%j.out
#SBATCH --error=conv/logs/%j.err

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=36:00:00

# Activate your environment
module load anaconda
source activate tf

# Run your script
python bf-SN-noComp-2param.py test_stars.txt \
        out20260112_FGK_sample_stack.fits.gz \
        out20260312 0 64 16 64 16 16 500 512