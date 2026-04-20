#!/bin/bash
#SBATCH --job-name=mbert_wili
#SBATCH --output=/scratch/ndom2748/logs/train_mbert_%j.out
#SBATCH --error=/scratch/ndom2748/logs/train_mbert_%j.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

set -euo pipefail

SCRATCH="/scratch/ndom2748"
PROJECT_DIR="$SCRATCH/Project/language-identification-project"

mkdir -p "$SCRATCH/logs"
cd "$PROJECT_DIR"
echo "[INFO] PROJECT_DIR = $PROJECT_DIR"

mkdir -p models outputs/training

export HF_HOME="$SCRATCH/.cache/huggingface"
mkdir -p "$HF_HOME"
echo "[INFO] HF_HOME = $HF_HOME"

# ── Environnement Python ─────────────────────────────────────────────────────
source /scratch/ndom2748/tpenv/bin/activate

echo "[INFO] Python : $(which python)"
echo "[INFO] PyTorch GPU : $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "[INFO] CUDA device : $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")')"

echo "[INFO] Démarrage de l'entraînement : $(date)"

PYTHONPATH="$PROJECT_DIR/src" python src/train_cluster.py \
    --epochs     3           \
    --batch_size 32          \
    --lr         2e-5        \
    --max_length 128         \
    --n_per_lang 500         \
    --max_chars  100         \
    --val_split  0.1         \
    --save_dir   models/mbert_wili_common \
    --output_dir outputs/training

echo "[INFO] Entraînement terminé : $(date)"
echo "[INFO] Modèle : $PROJECT_DIR/models/mbert_wili_common"
