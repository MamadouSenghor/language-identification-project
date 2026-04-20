"""
Expérience 5 — In-Domain Social (AfriSenti, langues communes)

But  : Mesurer la performance réelle sur données sociales.
Train: AfriSenti train + validation (fusionnés), langues communes
Test : AfriSenti test (séparé)

Ce modèle est entraîné et évalué sur le même domaine (tweets),
contrairement à Exp 4 (cross-domain Wikipedia→tweets).

Comparaison Exp 4 vs Exp 5 :
  Exp 4 : mBERT WiLI → AfriSenti  (mesure le décalage de domaine)
  Exp 5 : mBERT AfriSenti → AfriSenti  (performance in-domain réelle)
  Gain = Exp5 - Exp4  (apport de l'adaptation au domaine social)

Sorties : outputs/experiments/exp5_in_domain/
"""

from __future__ import annotations

import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from experiments.runner import (
    compute_metrics,
    plot_confusion_matrix,
    plot_curve,
    save_json,
    train_mbert,
)
from experiments.afrisenti_loader import (
    load_afrisenti_train_test,
    COMMON_LANGS,
    describe,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EXP_NAME   = "exp5_in_domain"
OUTPUT_DIR = os.path.join("outputs", "experiments", EXP_NAME)
MODEL_DIR  = os.path.join("models", "mbert_afrisenti")  # sauvegarde du modèle
SEED       = 42
EPOCHS     = 3
LR         = 2e-5
BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Expérience
# ---------------------------------------------------------------------------

def run():
    """
    Lance l'expérience 5 : entraînement et évaluation in-domain sur AfriSenti.

    Returns:
        dict avec accuracy, macro_f1, per_class, comparaison avec Exp 4
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR,  exist_ok=True)

    print("=" * 60)
    print("  Expérience 5 — In-Domain Social (AfriSenti)")
    print(f"  Langues communes ({len(COMMON_LANGS)}) : {COMMON_LANGS}")
    print("=" * 60)

    # --- Données ---
    print("\n[1/3] Chargement AfriSenti (train+val → entraînement, test → éval)...")
    train_df, test_df = load_afrisenti_train_test(
        languages=COMMON_LANGS,
        n_per_lang=None,          # tout le train disponible
        max_chars=None,           # textes complets
        merge_val_in_train=True,  # fusion train + validation
        seed=SEED,
    )

    print("\nTrain :")
    describe(train_df)
    print("\nTest :")
    describe(test_df)

    languages = sorted(train_df["label"].unique())

    # --- Entraînement ---
    print("\n[2/3] Fine-tuning mBERT sur AfriSenti...")
    model, history = train_mbert(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        epochs=EPOCHS,
        lr=LR,
        batch_size=BATCH_SIZE,
        max_length=128,
    )

    # Sauvegarde du modèle AfriSenti
    model.save(MODEL_DIR)
    print(f"  Modèle sauvegardé dans : {MODEL_DIR}")

    # --- Évaluation ---
    print("\n[3/3] Évaluation sur le test AfriSenti...")
    y_pred = list(model.predict(test_df["text"].tolist()))
    y_test = test_df["label"].tolist()
    m      = compute_metrics(y_test, y_pred, labels=languages)

    print(f"\n  Accuracy  : {m['accuracy']:.4f}")
    print(f"  Macro-F1  : {m['macro_f1']:.4f}")
    print("\n" + m["report"])

    # --- Matrice de confusion ---
    plot_confusion_matrix(
        y_test, y_pred, labels=languages,
        title="Exp 5 — Matrice de confusion (mBERT in-domain AfriSenti)",
        save_path=os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    )

    # --- Courbes d'entraînement ---
    _plot_history(history)

    # --- Comparaison avec Exp 4 ---
    comparison = _compare_with_exp4(m)

    # --- Sauvegarde ---
    results = {
        "experiment":     EXP_NAME,
        "model_saved":    MODEL_DIR,
        "n_train":        len(train_df),
        "n_test":         len(test_df),
        "n_languages":    len(languages),
        "languages":      languages,
        "common_langs":   COMMON_LANGS,
        "accuracy":       m["accuracy"],
        "macro_f1":       m["macro_f1"],
        "per_class":      m["per_class"],
        "vs_exp4":        comparison,
    }
    save_json(results, os.path.join(OUTPUT_DIR, "results.json"))

    print(f"\nRésultats sauvegardés dans : {OUTPUT_DIR}")
    return results


# ---------------------------------------------------------------------------
# Fonctions auxiliaires
# ---------------------------------------------------------------------------

def _plot_history(history):
    """Courbes loss et accuracy de l'entraînement."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plot_curve(
        x_vals=epochs,
        y_dict={"Train Loss": history["train_loss"]},
        xlabel="Époque",
        ylabel="Loss",
        title="Exp 5 — Loss d'entraînement (AfriSenti)",
        save_path=os.path.join(OUTPUT_DIR, "training_loss.png"),
        pct_yaxis=False,
    )

    acc_dict = {"Train Acc": history["train_accuracy"]}
    if history.get("val_accuracy"):
        acc_dict["Val Acc"] = history["val_accuracy"]

    plot_curve(
        x_vals=epochs,
        y_dict=acc_dict,
        xlabel="Époque",
        ylabel="Accuracy",
        title="Exp 5 — Accuracy d'entraînement (AfriSenti)",
        save_path=os.path.join(OUTPUT_DIR, "training_accuracy.png"),
    )


def _compare_with_exp4(exp5_metrics):
    """Compare Exp 5 (in-domain) avec Exp 4 (cross-domain) si disponible."""
    import json
    exp4_path = os.path.join("outputs", "experiments",
                             "exp4_cross_domain", "results.json")

    if not os.path.exists(exp4_path):
        return {"note": "Résultats Exp 4 non disponibles. Lancer Exp 4 d'abord."}

    with open(exp4_path) as f:
        exp4 = json.load(f)

    exp4_afri = exp4.get("eval_B_afrisenti_test", {})
    exp4_acc  = exp4_afri.get("accuracy")
    exp4_f1   = exp4_afri.get("macro_f1")

    comparison = {
        "exp5_accuracy": exp5_metrics["accuracy"],
        "exp5_macro_f1": exp5_metrics["macro_f1"],
    }

    if exp4_acc is not None:
        comparison["exp4_accuracy"]     = exp4_acc
        comparison["exp4_macro_f1"]     = exp4_f1
        comparison["accuracy_gain"]     = exp5_metrics["accuracy"] - exp4_acc
        comparison["macro_f1_gain"]     = exp5_metrics["macro_f1"] - exp4_f1

        print("\n  Comparaison Exp 4 vs Exp 5 (AfriSenti test) :")
        print(f"    Exp 4 (cross-domain)  → Accuracy: {exp4_acc:.4f} | Macro-F1: {exp4_f1:.4f}")
        print(f"    Exp 5 (in-domain)     → Accuracy: {exp5_metrics['accuracy']:.4f} "
              f"| Macro-F1: {exp5_metrics['macro_f1']:.4f}")
        print(f"    Gain de l'adaptation  → Accuracy: {comparison['accuracy_gain']:+.4f} "
              f"| Macro-F1: {comparison['macro_f1_gain']:+.4f}")

    return comparison


if __name__ == "__main__":
    run()
