#!/bin/bash
#SBATCH --job-name=nlp_exps
#SBATCH --output=/scratch/ndom2748/logs/experiments_%j.out
#SBATCH --error=/scratch/ndom2748/logs/experiments_%j.err
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

set -euo pipefail

SCRATCH="/scratch/ndom2748"
PROJECT_DIR="$SCRATCH/Project/language-identification-project"

mkdir -p "$SCRATCH/logs"
cd "$PROJECT_DIR"
echo "[INFO] PROJECT_DIR = $PROJECT_DIR"

mkdir -p outputs/experiments

export HF_HOME="$SCRATCH/.cache/huggingface"
mkdir -p "$HF_HOME"
echo "[INFO] HF_HOME = $HF_HOME"

# ── Environnement Python ─────────────────────────────────────────────────────
source /scratch/ndom2748/tpenv/bin/activate

echo "[INFO] Python : $(which python)"
echo "[INFO] Expériences : ${EXP_ARGS:---exp 1 2 3 4 5}"
echo "[INFO] Démarrage : $(date)"

PYTHONPATH="$PROJECT_DIR/src" python src/experiments/run_all.py ${EXP_ARGS:---exp 1 2 3 4 5}

echo "[INFO] Terminé : $(date)"
