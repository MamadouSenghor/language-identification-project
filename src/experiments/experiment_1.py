"""
Expérience 1 — Baseline propre (WiLI, textes courts)

But  : Établir une référence sur données propres.
Train: WiLI-2018 complet (langues communes WiLI ∩ AfriSenti)
Test : WiLI-2018 tronqué à 100 caractères

Le modèle est chargé depuis models/mbert_wili_common/ s'il existe,
sinon il est chargé depuis models/mbert_finetuned/ (ancien modèle).

Sorties : outputs/experiments/exp1_clean_baseline/
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from experiments.runner import (
    compute_metrics,
    truncate_texts,
    plot_confusion_matrix,
    save_json,
    load_mbert,
)
from experiments.wili_loader import WILI_20_LANGS, load_wili_for_langs, describe

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EXP_NAME   = "exp1_clean_baseline"
OUTPUT_DIR = os.path.join("outputs", "experiments", EXP_NAME)
MAX_CHARS  = 100   # test tronqué à 100 caractères

_MBERT_DIRS = ["models/mbert_wili_common", "models/mbert_finetuned"]
MBERT_DIR   = next((d for d in _MBERT_DIRS if os.path.isdir(d)), _MBERT_DIRS[0])


# ---------------------------------------------------------------------------
# Expérience
# ---------------------------------------------------------------------------

def run():
    """
    Lance l'expérience 1 et retourne les métriques.

    Returns:
        dict avec accuracy, macro_f1, per_class
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Expérience 1 — Baseline propre (WiLI 20 langues, test@100 chars)")
    print(f"  20 langues : {WILI_20_LANGS}")
    print("=" * 60)

    # --- Chargement du modèle ---
    print(f"\n[1/3] Chargement de mBERT depuis '{MBERT_DIR}'...")
    model = load_mbert(MBERT_DIR)

    model_langs = sorted(model.label2id.keys())
    print(f"  Langues du modèle ({len(model_langs)}) : {model_langs}")

    # --- Données de test (WiLI-2018, 20 langues, tronqué à MAX_CHARS) ---
    print(f"\n[2/3] Chargement et troncature du test WiLI ({MAX_CHARS} chars)...")
    # n_per_lang=None sur le test : on évalue sur tous les exemples disponibles
    test_df = load_wili_for_langs(
        model_langs, split="test", n_per_lang=None, max_chars=MAX_CHARS
    )
    describe(test_df, "Test")

    X_test = test_df["text"].tolist()
    y_test = test_df["label"].tolist()

    # --- Évaluation ---
    print("\n[3/3] Évaluation...")
    y_pred  = list(model.predict(X_test))
    metrics = compute_metrics(y_test, y_pred, labels=model_langs)

    print(f"\n  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Macro-F1  : {metrics['macro_f1']:.4f}")
    print("\n" + metrics["report"])

    # --- Matrice de confusion ---
    plot_confusion_matrix(
        y_test, y_pred, labels=model_langs,
        title=f"Exp 1 — Matrice de confusion (mBERT WiLI 20 langues, test@{MAX_CHARS} chars)",
        save_path=os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    )

    # --- Sauvegarde JSON ---
    results = {
        "experiment":  EXP_NAME,
        "model":       MBERT_DIR,
        "max_chars":   MAX_CHARS,
        "n_test":      len(X_test),
        "n_languages": len(model_langs),
        "languages":   model_langs,
        "accuracy":    metrics["accuracy"],
        "macro_f1":    metrics["macro_f1"],
        "per_class":   metrics["per_class"],
    }
    save_json(results, os.path.join(OUTPUT_DIR, "results.json"))

    print(f"\nRésultats sauvegardés dans : {OUTPUT_DIR}")
    return results


if __name__ == "__main__":
    run()
