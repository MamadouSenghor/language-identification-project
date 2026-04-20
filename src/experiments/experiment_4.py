"""
Expérience 4 — Cross-Domain (WiLI → AfriSenti)

But  : Tester la généralisation hors domaine sur les langues communes.
Train: WiLI-2018 (modèle pré-entraîné, aucun réentraînement)
Test : AfriSenti tweets (mêmes codes de langue)

Le modèle a été entraîné sur WiLI (textes Wikipedia).
On l'évalue sur AfriSenti (tweets) dans les mêmes langues.
Le décalage de performance mesure l'effet du domaine (Wikipedia→tweets).

Langues étudiées : COMMON_LANGS (WiLI ∩ AfriSenti)
Labels identiques dans les deux datasets → comparaison directe possible.

Sorties : outputs/experiments/exp4_cross_domain/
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
    load_mbert,
)
from experiments.afrisenti_loader import (
    load_afrisenti,
    COMMON_LANGS,
    describe,
)
from experiments.wili_loader import WILI_20_LANGS, load_wili_for_langs, describe as describe_wili

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EXP_NAME   = "exp4_cross_domain"
OUTPUT_DIR = os.path.join("outputs", "experiments", EXP_NAME)
SEED       = 42

_MBERT_DIRS = ["models/mbert_wili_common", "models/mbert_finetuned"]
MBERT_DIR   = next((d for d in _MBERT_DIRS if os.path.isdir(d)), _MBERT_DIRS[0])


# ---------------------------------------------------------------------------
# Expérience
# ---------------------------------------------------------------------------

def run():
    """
    Lance l'expérience 4 : évaluation cross-domain WiLI → AfriSenti.

    Returns:
        dict avec métriques in-domain (WiLI test) et out-of-domain (AfriSenti)
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Expérience 4 — Cross-Domain (WiLI 20 langues → AfriSenti)")
    print(f"  Modèle entraîné sur : {WILI_20_LANGS}")
    print(f"  Évaluation AfriSenti sur les langues communes : {COMMON_LANGS}")
    print("=" * 60)

    # --- Modèle WiLI (20 langues) ---
    print(f"\n[1/4] Chargement de mBERT WiLI depuis '{MBERT_DIR}'...")
    model = load_mbert(MBERT_DIR)

    model_langs = sorted(model.label2id.keys())
    # Évaluation cross-domain uniquement sur les langues présentes dans AfriSenti
    eval_langs  = sorted(set(COMMON_LANGS) & set(model_langs))
    print(f"  Langues du modèle ({len(model_langs)})   : {model_langs}")
    print(f"  Langues évaluables ({len(eval_langs)}) : {eval_langs}")

    results = {
        "experiment":          EXP_NAME,
        "model":               MBERT_DIR,
        "model_train_langs":   model_langs,
        "afrisenti_eval_langs": eval_langs,
        "wili_20_langs":       WILI_20_LANGS,
    }

    # ------------------------------------------------------------------
    # Évaluation A — In-domain : WiLI test (20 langues, référence)
    # ------------------------------------------------------------------
    print("\n[2/4] Évaluation A — In-domain : WiLI test (20 langues, 100 chars)...")
    wili_test = load_wili_for_langs(model_langs, split="test",
                                    n_per_lang=None, max_chars=100, seed=SEED)
    describe_wili(wili_test, "WiLI test")

    y_pred_wili = list(model.predict(wili_test["text"].tolist()))
    m_wili      = compute_metrics(wili_test["label"].tolist(), y_pred_wili,
                                  labels=model_langs)

    print(f"  Accuracy  : {m_wili['accuracy']:.4f}")
    print(f"  Macro-F1  : {m_wili['macro_f1']:.4f}")

    plot_confusion_matrix(
        wili_test["label"].tolist(), y_pred_wili, labels=model_langs,
        title="Exp 4A — In-domain WiLI test (20 langues)",
        save_path=os.path.join(OUTPUT_DIR, "confusion_wili_test.png"),
    )

    results["eval_A_wili_test"] = {
        "n_langs":  len(model_langs),
        "n_test":   len(wili_test),
        "accuracy": m_wili["accuracy"],
        "macro_f1": m_wili["macro_f1"],
        "per_class": m_wili["per_class"],
    }

    # ------------------------------------------------------------------
    # Évaluation B — Out-of-domain : AfriSenti test (langues communes uniquement)
    # Le modèle prédit parmi ses 20 langues ; on évalue sur les 12 langues communes
    # dont les labels correspondent exactement entre WiLI et AfriSenti.
    # ------------------------------------------------------------------
    print(f"\n[3/4] Évaluation B — Out-of-domain : AfriSenti test ({len(eval_langs)} langues communes)...")
    afri_test = load_afrisenti(eval_langs, split="test", seed=SEED)
    describe(afri_test, "AfriSenti test")

    y_pred_afri = list(model.predict(afri_test["text"].tolist()))
    m_afri      = compute_metrics(afri_test["label"].tolist(), y_pred_afri,
                                  labels=eval_langs)

    print(f"  Accuracy  : {m_afri['accuracy']:.4f}")
    print(f"  Macro-F1  : {m_afri['macro_f1']:.4f}")

    plot_confusion_matrix(
        afri_test["label"].tolist(), y_pred_afri, labels=eval_langs,
        title=f"Exp 4B — Out-of-domain AfriSenti ({len(eval_langs)} langues communes)",
        save_path=os.path.join(OUTPUT_DIR, "confusion_afrisenti_test.png"),
    )

    results["eval_B_afrisenti_test"] = {
        "n_langs":   len(eval_langs),
        "n_test":    len(afri_test),
        "accuracy":  m_afri["accuracy"],
        "macro_f1":  m_afri["macro_f1"],
        "per_class": m_afri["per_class"],
        "note": ("Le modèle est entraîné sur 20 langues WiLI. "
                 "L'évaluation porte sur les 12 langues communes WiLI∩AfriSenti."),
    }

    # ------------------------------------------------------------------
    # Comparaison in-domain (WiLI langues communes) vs out-of-domain (AfriSenti)
    # On recalcule le score WiLI sur les langues communes seulement
    # ------------------------------------------------------------------
    print("\n[4/4] Comparaison in-domain vs out-of-domain (langues communes)...")
    wili_common = wili_test[wili_test["label"].isin(eval_langs)]
    y_pred_wili_common = list(model.predict(wili_common["text"].tolist()))
    m_wili_common = compute_metrics(wili_common["label"].tolist(),
                                    y_pred_wili_common, labels=eval_langs)
    drop_acc = m_wili_common["accuracy"] - m_afri["accuracy"]
    drop_f1  = m_wili_common["macro_f1"] - m_afri["macro_f1"]

    print(f"  WiLI test  → Accuracy: {m_wili_common['accuracy']:.4f} | Macro-F1: {m_wili_common['macro_f1']:.4f}")
    print(f"  AfriSenti  → Accuracy: {m_afri['accuracy']:.4f} | Macro-F1: {m_afri['macro_f1']:.4f}")
    print(f"  Chute      → Accuracy: {drop_acc:+.4f} | Macro-F1: {drop_f1:+.4f}")

    # Courbe par langue : performance WiLI vs AfriSenti (langues communes)
    _plot_per_lang_comparison(m_wili_common["per_class"], m_afri["per_class"], eval_langs)

    results["domain_gap"] = {
        "wili_common_accuracy": m_wili_common["accuracy"],
        "wili_common_macro_f1": m_wili_common["macro_f1"],
        "afri_accuracy":        m_afri["accuracy"],
        "afri_macro_f1":        m_afri["macro_f1"],
        "accuracy_drop":        drop_acc,
        "macro_f1_drop":        drop_f1,
    }

    save_json(results, os.path.join(OUTPUT_DIR, "results.json"))
    print(f"\nRésultats sauvegardés dans : {OUTPUT_DIR}")

    # --- Résumé final ---
    print("\n" + "=" * 60)
    print("  RÉSUMÉ — Expérience 4")
    print("=" * 60)
    print(f"  Éval A — WiLI test (in-domain, {len(model_langs)} langues)")
    print(f"    Accuracy : {m_wili['accuracy']:.4f}")
    print(f"    Macro-F1 : {m_wili['macro_f1']:.4f}")
    print(f"  Éval B — AfriSenti test (out-of-domain, {len(eval_langs)} langues)")
    print(f"    Accuracy : {m_afri['accuracy']:.4f}")
    print(f"    Macro-F1 : {m_afri['macro_f1']:.4f}")
    print(f"  Chute (langues communes)")
    print(f"    Accuracy : {drop_acc:+.4f}")
    print(f"    Macro-F1 : {drop_f1:+.4f}")
    print("=" * 60)

    return results


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def _plot_per_lang_comparison(per_class_wili, per_class_afri, eval_langs):
    """Barres groupées : F1 par langue WiLI vs AfriSenti."""
    import matplotlib.pyplot as plt
    import numpy as np

    f1_wili = [per_class_wili.get(l, {}).get("f1", 0) for l in eval_langs]
    f1_afri = [per_class_afri.get(l, {}).get("f1", 0) for l in eval_langs]

    x   = np.arange(len(eval_langs))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(eval_langs) * 0.7), 5))

    ax.bar(x - w / 2, f1_wili, w, label="WiLI test (in-domain)",   color="#2196F3")
    ax.bar(x + w / 2, f1_afri, w, label="AfriSenti (out-of-domain)", color="#FF5722")

    ax.set_xticks(x)
    ax.set_xticklabels(eval_langs, rotation=45, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Exp 4 — F1 par langue : WiLI vs AfriSenti")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "f1_per_lang_comparison.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    run()
