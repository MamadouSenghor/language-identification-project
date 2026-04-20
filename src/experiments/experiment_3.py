"""
Expérience 3 — Low-Resource (AfriSenti, multi-axes)

But  : Évaluer l'impact du manque de ressources sur la performance.
Train: AfriSenti (langues communes)  |  Test : AfriSenti (langues communes)

Trois axes étudiés indépendamment (les deux autres sont fixés à leur valeur max) :

  Axe 1 — Nombre de langues    : [4, 8, 12 (toutes communes)]
           (exemples=500, longueur=100)

  Axe 2 — Exemples par langue  : [50, 100, 200, 500]
           (12 langues communes, longueur=100)

  Axe 3 — Longueur des textes  : [10, 50, 100]
           (12 langues communes, exemples=500)

Sorties : outputs/experiments/exp3_low_resource/
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from experiments.runner import (
    compute_metrics,
    plot_curve,
    save_json,
    train_mbert,
)
from experiments.afrisenti_loader import (
    get_all_languages,
    load_afrisenti_train_test,
    LANGS_5,
    LANGS_10,
    describe,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EXP_NAME   = "exp3_low_resource"
OUTPUT_DIR = os.path.join("outputs", "experiments", EXP_NAME)
SEED       = 42
EPOCHS     = 3
LR         = 2e-5
BATCH_SIZE = 32

# Valeurs de référence (fixes quand un autre axe varie)
REF_N_EXAMPLES = 500
REF_MAX_CHARS  = 100

N_EXAMPLES_LIST = [50, 100, 200, 500]
TEXT_LENGTHS    = [10, 50, 100]


# ---------------------------------------------------------------------------
# Fonction d'entraînement + évaluation
# ---------------------------------------------------------------------------

def _run_config(train_df, test_df, config_label):
    """Entraîne mBERT sur train_df et évalue sur test_df."""
    import pandas as pd
    X_train = train_df["text"].tolist()
    y_train = train_df["label"].tolist()
    X_test  = test_df["text"].tolist()
    y_test  = test_df["label"].tolist()

    languages = sorted(set(y_train))

    print(f"\n  Config : {config_label}")
    print(f"  Train  : {len(X_train)} | Test : {len(X_test)} | Langues : {len(languages)}")

    model, _ = train_mbert(
        X_train, y_train,
        epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE,
        max_length=128,
    )

    y_pred = list(model.predict(X_test))
    m      = compute_metrics(y_test, y_pred, labels=languages)

    print(f"  → Accuracy: {m['accuracy']:.4f}  |  Macro-F1: {m['macro_f1']:.4f}")
    return {
        "accuracy":  m["accuracy"],
        "macro_f1":  m["macro_f1"],
        "per_class": m["per_class"],
        "n_train":   len(X_train),
        "n_test":    len(X_test),
        "n_langs":   len(languages),
    }


# ---------------------------------------------------------------------------
# Axe 1 — Nombre de langues
# ---------------------------------------------------------------------------

def _axis_languages(all_langs):
    print("\n" + "─" * 50)
    print("  Axe 1 : Nombre de langues AfriSenti")
    print("─" * 50)

    configs = {
        "5 langues":    LANGS_5,
        "10 langues":   LANGS_10,
        "Toutes":       all_langs,   # toutes les langues disponibles dans AfriSenti
    }
    results = {}

    for label, langs in configs.items():
        train_df, test_df = load_afrisenti_train_test(
            languages=langs,
            n_per_lang=REF_N_EXAMPLES,
            max_chars=REF_MAX_CHARS,
            seed=SEED,
        )
        results[label] = _run_config(train_df, test_df, label)

    return results


# ---------------------------------------------------------------------------
# Axe 2 — Exemples par langue
# ---------------------------------------------------------------------------

def _axis_examples(all_langs):
    print("\n" + "─" * 50)
    print("  Axe 2 : Exemples par langue (toutes les langues AfriSenti)")
    print("─" * 50)

    results = {}

    for n in N_EXAMPLES_LIST:
        label = f"{n} ex."
        train_df, test_df = load_afrisenti_train_test(
            languages=all_langs,
            n_per_lang=n,
            max_chars=REF_MAX_CHARS,
            seed=SEED,
        )
        results[label] = _run_config(train_df, test_df, label)

    return results


# ---------------------------------------------------------------------------
# Axe 3 — Longueur des textes
# ---------------------------------------------------------------------------

def _axis_lengths(all_langs):
    print("\n" + "─" * 50)
    print("  Axe 3 : Longueur des textes (toutes les langues AfriSenti)")
    print("─" * 50)

    results = {}

    for length in TEXT_LENGTHS:
        label = f"{length} chars"
        train_df, test_df = load_afrisenti_train_test(
            languages=all_langs,
            n_per_lang=REF_N_EXAMPLES,
            max_chars=length,
            seed=SEED,
        )
        results[label] = _run_config(train_df, test_df, label)

    return results


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def _plot_axis(axis_results, axis_name, xlabel):
    """Trace accuracy et macro-F1 pour un axe donné."""
    x_vals = list(axis_results.keys())

    for metric in ("accuracy", "macro_f1"):
        vals = [axis_results[k][metric] for k in x_vals]
        plot_curve(
            x_vals=x_vals,
            y_dict={"mBERT": vals},
            xlabel=xlabel,
            ylabel=metric.replace("_", " ").title(),
            title=f"Exp 3 — {axis_name} ({metric})",
            save_path=os.path.join(OUTPUT_DIR, f"{axis_name}_{metric}.png"),
        )


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def run():
    """
    Lance l'expérience 3 sur les trois axes.

    Returns:
        dict {"axis_languages": {...}, "axis_examples": {...}, "axis_lengths": {...}}
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Expérience 3 — Low-Resource (AfriSenti)")
    print("  Train et test sur AfriSenti uniquement")
    print(f"  Axe 1 : 5 langues / 10 langues / toutes")
    print(f"  Axe 2 : {N_EXAMPLES_LIST} exemples/langue  (toutes les langues)")
    print(f"  Axe 3 : {TEXT_LENGTHS} chars max  (toutes les langues, 500 ex.)")
    print("=" * 60)

    all_langs = get_all_languages()
    print(f"\n  Langues AfriSenti disponibles ({len(all_langs)}) : {all_langs}")

    # --- Axe 1 : nombre de langues ---
    res_langs = _axis_languages(all_langs)
    _plot_axis(res_langs, "axis_languages", "Nombre de langues")

    # --- Axe 2 : exemples par langue ---
    res_examples = _axis_examples(all_langs)
    _plot_axis(res_examples, "axis_examples", "Exemples par langue")

    # --- Axe 3 : longueur des textes ---
    res_lengths = _axis_lengths(all_langs)
    _plot_axis(res_lengths, "axis_lengths", "Longueur max (chars)")

    # --- Sauvegarde ---
    output = {
        "experiment":      EXP_NAME,
        "dataset":         "AfriSenti (masakhane/afrisenti)",
        "all_langs":       all_langs,
        "langs_5":         LANGS_5,
        "langs_10":        LANGS_10,
        "axis_languages":  res_langs,
        "axis_examples":   res_examples,
        "axis_lengths":    res_lengths,
    }
    save_json(output, os.path.join(OUTPUT_DIR, "results.json"))

    print(f"\nRésultats sauvegardés dans : {OUTPUT_DIR}")
    return output


if __name__ == "__main__":
    run()
