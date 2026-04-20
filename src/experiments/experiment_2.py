"""
Expérience 2 — Robustesse au bruit (WiLI, langues communes)

But  : Mesurer la sensibilité au bruit artificiel.
Train: WiLI-2018 (modèle pré-entraîné, aucun réentraînement)
Test : WiLI-2018 bruité à 5 %, 10 %, 20 %, 30 %

Perturbations au niveau caractère :
  - insertion    : insertion aléatoire de lettres
  - suppression  : suppression aléatoire de caractères
  - permutation  : échange de deux caractères adjacents

Sorties : outputs/experiments/exp2_noise/
"""

from __future__ import annotations

import os
import sys
import random

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from experiments.runner import (
    compute_metrics,
    plot_confusion_matrix,
    plot_curve,
    save_json,
    load_mbert,
)
from experiments.wili_loader import WILI_20_LANGS, load_wili_for_langs, describe

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EXP_NAME    = "exp2_noise"
OUTPUT_DIR  = os.path.join("outputs", "experiments", EXP_NAME)
NOISE_RATES = [0.0, 0.05, 0.10, 0.20, 0.30]
SEED        = 42

_MBERT_DIRS = ["models/mbert_wili_common", "models/mbert_finetuned"]
MBERT_DIR   = next((d for d in _MBERT_DIRS if os.path.isdir(d)), _MBERT_DIRS[0])


# ---------------------------------------------------------------------------
# Fonctions de bruit
# ---------------------------------------------------------------------------

def _insertion(text, rate):
    """Insère une lettre aléatoire après chaque caractère non-espace."""
    import string
    chars = []
    for c in text:
        chars.append(c)
        if c != " " and random.random() < rate:
            chars.append(random.choice(string.ascii_lowercase))
    return "".join(chars)


def _suppression(text, rate):
    """Supprime aléatoirement des caractères non-espace."""
    kept   = [c for c in text if c == " " or random.random() >= rate]
    result = "".join(kept).strip()
    return result if result else text


def _permutation(text, rate):
    """Échange deux caractères adjacents non-espace (transposition)."""
    chars = list(text)
    i = 0
    while i < len(chars) - 1:
        if chars[i] != " " and chars[i + 1] != " " and random.random() < rate:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2
        else:
            i += 1
    return "".join(chars)


NOISE_FNS = {
    "insertion":   _insertion,
    "suppression": _suppression,
    "permutation": _permutation,
}


def apply_noise(texts, noise_type, rate, seed=SEED):
    """Applique un type de bruit sur une liste de textes."""
    random.seed(seed)
    fn = NOISE_FNS[noise_type]
    return [fn(str(t), rate) for t in texts]


# ---------------------------------------------------------------------------
# Expérience
# ---------------------------------------------------------------------------

def run():
    """
    Lance l'expérience 2 : évaluation à différents niveaux de bruit.

    Returns:
        dict {noise_type: [{noise_rate, accuracy, macro_f1}]}
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Expérience 2 — Robustesse au bruit (WiLI 20 langues)")
    print(f"  Taux : {NOISE_RATES}  |  Types : {list(NOISE_FNS)}")
    print("=" * 60)

    # --- Modèle ---
    print(f"\nChargement de mBERT depuis '{MBERT_DIR}'...")
    model = load_mbert(MBERT_DIR)

    model_langs = sorted(model.label2id.keys())

    # --- Données de test (WiLI-2018, 20 langues, tronqué à 100 chars) ---
    print("\nChargement du test WiLI-2018...")
    test_df = load_wili_for_langs(model_langs, split="test", n_per_lang=None, max_chars=100)
    describe(test_df, "Test")

    X_test = test_df["text"].tolist()
    y_test = test_df["label"].tolist()

    all_results = {}

    for noise_type in NOISE_FNS:
        print(f"\n--- Type : {noise_type} ---")
        type_results = []

        for rate in NOISE_RATES:
            X_noisy = apply_noise(X_test, noise_type, rate)
            y_pred  = list(model.predict(X_noisy))
            m       = compute_metrics(y_test, y_pred, labels=model_langs)

            print(f"  rate={rate:.0%}  acc={m['accuracy']:.4f}  f1={m['macro_f1']:.4f}")
            type_results.append({
                "noise_rate": rate,
                "accuracy":   m["accuracy"],
                "macro_f1":   m["macro_f1"],
                "per_class":  m["per_class"],
            })

        all_results[noise_type] = type_results

        # Matrice de confusion au taux max (30 %)
        X_noisy_max = apply_noise(X_test, noise_type, NOISE_RATES[-1])
        y_pred_max  = list(model.predict(X_noisy_max))
        plot_confusion_matrix(
            y_test, y_pred_max, labels=model_langs,
            title=f"Exp 2 — Confusion ({noise_type}, {int(NOISE_RATES[-1]*100)}% bruit)",
            save_path=os.path.join(OUTPUT_DIR, f"confusion_{noise_type}_max.png"),
        )

    # --- Courbes de dégradation ---
    _plot_degradation(all_results)

    # --- Sauvegarde JSON ---
    output = {
        "experiment":  EXP_NAME,
        "model":       MBERT_DIR,
        "n_languages": len(model_langs),
        "languages":   model_langs,
        "noise_rates": NOISE_RATES,
        "results":     all_results,
    }
    save_json(output, os.path.join(OUTPUT_DIR, "results.json"))

    print(f"\nRésultats sauvegardés dans : {OUTPUT_DIR}")
    return all_results


def _plot_degradation(all_results):
    """Courbe accuracy et macro-F1 par type de bruit."""
    from experiments.runner import plot_curve
    x_labels = [f"{int(r*100)}%" for r in NOISE_RATES]

    for metric in ("accuracy", "macro_f1"):
        y_dict = {
            noise_type: [step[metric] for step in steps]
            for noise_type, steps in all_results.items()
        }
        plot_curve(
            x_vals=x_labels,
            y_dict=y_dict,
            xlabel="Taux de bruit",
            ylabel=metric.replace("_", " ").title(),
            title=f"Exp 2 — Dégradation par type de bruit ({metric})",
            save_path=os.path.join(OUTPUT_DIR, f"degradation_{metric}.png"),
        )


if __name__ == "__main__":
    run()
