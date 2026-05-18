#!/bin/bash
#SBATCH --job-name=crab_mistral
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=/umbc/scratch/k384/CRAB/logs/train_%j.out
#SBATCH --error=/umbc/scratch/k384/CRAB/logs/train_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=krish.mehta.3822@gmail.com
#SBATCH --account=pi_laramar

mkdir -p /umbc/scratch/k384/CRAB/logs

# ── load cluster modules (adjust versions after running: module avail cuda) ──
module load cuda/12.1
module load anaconda

conda activate crab

export CRAB_DIR=/umbc/scratch/k384/CRAB
export HF_HOME=/umbc/scratch/k384/.cache/huggingface
export TOKENIZERS_PARALLELISM=false

cd /umbc/scratch/k384/CRAB

python CRAB_Training.py
