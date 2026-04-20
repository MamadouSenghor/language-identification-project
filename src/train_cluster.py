"""
Script d'entraînement mBERT sur la grappe de calcul.

Entraîne mBERT sur WiLI-2018 (langues communes WiLI ∩ AfriSenti)
et sauvegarde le modèle dans models/mbert_wili_common/.

Ce script remplace le notebook train_mbert_colab.ipynb pour la grappe.

Utilisation :
    cd language-identification-project
    python src/train_cluster.py

    # Options :
    python src/train_cluster.py --epochs 5 --batch_size 16 --n_per_lang 400
    python src/train_cluster.py --langs hau yor swa amh ibo kin por tir

Variables d'environnement utiles :
    HF_HOME   : répertoire cache HuggingFace (auto-détecté si absent)
    CUDA_VISIBLE_DEVICES : GPU à utiliser (ex. "0")
"""

from __future__ import annotations

import os
import sys
import json
import time
import argparse

# ── Ajout du répertoire src/ au path ────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# ── Configuration du cache HuggingFace (grappe de calcul) ───────────────────
# Priorité : HF_HOME déjà défini > scratch > home
if not os.environ.get("HF_HOME"):
    _user    = os.environ.get("USER", "user")
    _scratch = f"/scratch/{_user}"
    _default = (
        os.path.join(_scratch, ".cache", "huggingface")
        if os.path.isdir(_scratch)
        else os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    )
    os.environ["HF_HOME"] = _default
    print(f"[INFO] HF_HOME = {os.environ['HF_HOME']}")


# ── Imports projet ───────────────────────────────────────────────────────────
from experiments.wili_loader import WILI_20_LANGS, load_wili_train_test, describe
from models.transformer_mbert import MBertLanguageIdentifier
from experiments.runner import compute_metrics, plot_curve, save_json


# ── Constantes ───────────────────────────────────────────────────────────────

DEFAULT_SAVE_DIR  = os.path.join("models", "mbert_wili_common")
DEFAULT_OUTPUT    = os.path.join("outputs", "training")
DEFAULT_EPOCHS    = 3
DEFAULT_LR        = 2e-5
DEFAULT_BATCH     = 32
DEFAULT_MAX_LEN   = 128
DEFAULT_N_LANG    = 500    # 500 exemples par langue (équilibré)
DEFAULT_MAX_CHARS = 100    # textes tronqués à 100 caractères


# ── Fonctions ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Entraîne mBERT sur WiLI-2018 (langues communes) pour la grappe."
    )
    p.add_argument("--langs",       nargs="+", default=WILI_20_LANGS,
                   help="Codes de langue à inclure (défaut : 20 langues WiLI)")
    p.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS)
    p.add_argument("--lr",          type=float, default=DEFAULT_LR)
    p.add_argument("--batch_size",  type=int,   default=DEFAULT_BATCH)
    p.add_argument("--max_length",  type=int,   default=DEFAULT_MAX_LEN)
    p.add_argument("--n_per_lang",  type=int,   default=DEFAULT_N_LANG,
                   help="Nombre max d'exemples par langue (défaut : 500)")
    p.add_argument("--max_chars",   type=int,   default=DEFAULT_MAX_CHARS,
                   help="Troncature des textes en caractères (défaut : 100)")
    p.add_argument("--save_dir",    default=DEFAULT_SAVE_DIR,
                   help="Répertoire de sauvegarde du modèle")
    p.add_argument("--output_dir",  default=DEFAULT_OUTPUT,
                   help="Répertoire pour les courbes et métriques")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--val_split",   type=float, default=0.1,
                   help="Fraction des données d'entraînement utilisée pour la validation")
    return p.parse_args()


def split_train_val(train_df, val_frac, seed):
    """Découpe train_df en train + validation."""
    import pandas as pd
    val_df   = train_df.groupby("label", group_keys=False).apply(
        lambda g: g.sample(max(1, int(len(g) * val_frac)), random_state=seed)
    )
    train_df = train_df.drop(val_df.index).reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    return train_df, val_df


def main():
    args = parse_args()
    os.makedirs(args.save_dir,   exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  Entraînement mBERT — Grappe de calcul")
    print("=" * 60)
    print(f"  Langues ({len(args.langs)}) : {sorted(args.langs)}")
    print(f"  Époques         : {args.epochs}")
    print(f"  Learning rate   : {args.lr}")
    print(f"  Batch size      : {args.batch_size}")
    print(f"  Max length      : {args.max_length}")
    print(f"  N par langue    : {args.n_per_lang}")
    print(f"  Max chars       : {args.max_chars}")
    print(f"  Val split       : {args.val_split:.0%}")
    print(f"  Save dir        : {args.save_dir}")
    print(f"  HF cache        : {os.environ['HF_HOME']}")
    print("=" * 60)

    # ── Chargement des données ───────────────────────────────────────────────
    print("\n[1/4] Chargement WiLI-2018...")
    t0 = time.time()
    full_train, test_df = load_wili_train_test(
        languages=args.langs,
        n_per_lang=args.n_per_lang,
        max_chars=args.max_chars,
        seed=args.seed,
    )

    train_df, val_df = split_train_val(full_train, args.val_split, args.seed)

    print("\nTrain :")
    describe(train_df, "Train")
    print("\nValidation :")
    describe(val_df, "Val")
    print("\nTest :")
    describe(test_df, "Test")
    print(f"\n  Chargement terminé en {time.time() - t0:.1f}s")

    # ── Entraînement ────────────────────────────────────────────────────────
    print("\n[2/4] Fine-tuning mBERT...")
    t1 = time.time()

    model = MBertLanguageIdentifier(
        num_labels=len(set(train_df["label"].tolist())),
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    history = model.fit(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        epochs=args.epochs,
        lr=args.lr,
        X_val=val_df["text"].tolist(),
        y_val=val_df["label"].tolist(),
    )

    print(f"\n  Entraînement terminé en {(time.time() - t1)/60:.1f} min")

    # ── Sauvegarde du modèle ─────────────────────────────────────────────────
    print(f"\n[3/4] Sauvegarde du modèle dans '{args.save_dir}'...")
    model.save(args.save_dir)

    # ── Évaluation ───────────────────────────────────────────────────────────
    print("\n[4/4] Évaluation sur le test WiLI...")
    languages = sorted(model.label2id.keys())

    y_pred = list(model.predict(test_df["text"].tolist()))
    y_test = test_df["label"].tolist()
    m      = compute_metrics(y_test, y_pred, labels=languages)

    print(f"\n  Accuracy  : {m['accuracy']:.4f}")
    print(f"  Macro-F1  : {m['macro_f1']:.4f}")
    print("\n" + m["report"])

    # ── Courbes d'entraînement ───────────────────────────────────────────────
    epochs_x = list(range(1, len(history["train_loss"]) + 1))

    plot_curve(
        x_vals=epochs_x,
        y_dict={"Train Loss": history["train_loss"]},
        xlabel="Époque", ylabel="Loss",
        title="Entraînement mBERT WiLI — Loss",
        save_path=os.path.join(args.output_dir, "training_loss.png"),
        pct_yaxis=False,
    )

    acc_dict = {"Train Acc": history["train_accuracy"]}
    if history.get("val_accuracy"):
        acc_dict["Val Acc"] = history["val_accuracy"]

    plot_curve(
        x_vals=epochs_x,
        y_dict=acc_dict,
        xlabel="Époque", ylabel="Accuracy",
        title="Entraînement mBERT WiLI — Accuracy",
        save_path=os.path.join(args.output_dir, "training_accuracy.png"),
    )

    # ── Sauvegarde résultats ─────────────────────────────────────────────────
    results = {
        "model_dir":    args.save_dir,
        "languages":    languages,
        "n_langs":      len(languages),
        "n_train":      len(train_df),
        "n_val":        len(val_df),
        "n_test":       len(test_df),
        "epochs":       args.epochs,
        "lr":           args.lr,
        "batch_size":   args.batch_size,
        "max_length":   args.max_length,
        "n_per_lang":   args.n_per_lang,
        "max_chars":    args.max_chars,
        "accuracy":     m["accuracy"],
        "macro_f1":     m["macro_f1"],
        "per_class":    m["per_class"],
        "history": {
            "train_loss":     history["train_loss"],
            "train_accuracy": history["train_accuracy"],
            "val_accuracy":   history.get("val_accuracy", []),
        },
        "total_time_min": (time.time() - t0) / 60,
    }
    save_json(results, os.path.join(args.output_dir, "train_results.json"))

    total = (time.time() - t0) / 60
    print(f"\nTerminé en {total:.1f} min")
    print(f"Modèle sauvegardé : {args.save_dir}")
    print(f"Résultats         : {args.output_dir}/train_results.json")


if __name__ == "__main__":
    main()
