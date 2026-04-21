# src/experiments/exp1_clean.py

import os
import sys
import pandas as pd

# permettre l'exécution directe du script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from config import (
    WILI_LANGUAGES,
    MAX_CHARS,
    N_TRAIN_PER_LABEL,
    N_TEST_PER_LABEL,
    TFIDF_PARAMS,
    LR_PARAMS,
)
from load_data import load_wili, save_subset
from train_baseline import train_model
from evaluate import evaluate_model
from utils.logging import save_json, ensure_dir, timestamp


RESULTS_DIR = os.path.join("results", "baseline")


def run() -> dict:
    ensure_dir(RESULTS_DIR)

    # 1) Charger et préparer WiLI
    dataset = load_wili()

    train_subset, test_subset = save_subset(
        dataset=dataset,
        output_dir="data/processed",
        languages_to_keep=WILI_LANGUAGES,
        prefix="wili_clean_exp1",
        max_chars=MAX_CHARS,
        n_train_per_label=N_TRAIN_PER_LABEL,
        n_test_per_label=N_TEST_PER_LABEL,
        random_state=LR_PARAMS["random_state"],
    )

    # 2) Entraîner
    model = train_model(
        X_train=train_subset["text"],
        y_train=train_subset["label"],
        ngram_range=TFIDF_PARAMS["ngram_range"],
        max_iter=LR_PARAMS["max_iter"],
        max_features=TFIDF_PARAMS["max_features"],
    )

    # 3) Évaluer
    results = evaluate_model(
        model=model,
        X_test=test_subset["text"],
        y_test=test_subset["label"],
        show_confusion_matrix=False,
        show_report=True,
    )

    # 4) Sauvegarder résultats numériques
    run_id = f"exp1_clean_{timestamp()}"

    summary = {
        "experiment": "exp1_clean",
        "train_dataset": "WiLI",
        "test_dataset": "WiLI",
        "languages": WILI_LANGUAGES,
        "n_languages": len(WILI_LANGUAGES),
        "max_chars": MAX_CHARS,
        "n_train_per_label": N_TRAIN_PER_LABEL,
        "n_test_per_label": N_TEST_PER_LABEL,
        "tfidf_params": TFIDF_PARAMS,
        "lr_params": LR_PARAMS,
        "train_size": len(train_subset),
        "test_size": len(test_subset),
        "accuracy": results["accuracy"],
        "macro_precision": results["macro_precision"],
        "macro_recall": results["macro_recall"],
        "macro_f1": results["macro_f1"],
    }

    save_json(summary, os.path.join(RESULTS_DIR, f"{run_id}_summary.json"))

    # 5) Sauvegarder matrice de confusion
    results["confusion_matrix"].to_csv(
        os.path.join(RESULTS_DIR, f"{run_id}_confusion_matrix.csv"),
        encoding="utf-8"
    )

    # 6) Sauvegarder top confusions
    results["top_confusions"].to_csv(
        os.path.join(RESULTS_DIR, f"{run_id}_top_confusions.csv"),
        index=False,
        encoding="utf-8"
    )

    print("\n=== Résumé Expérience 1 ===")
    print(f"Accuracy   : {results['accuracy']:.4f}")
    print(f"Macro-F1   : {results['macro_f1']:.4f}")
    print("\nTop confusions:")
    print(results["top_confusions"])

    return {
        "summary": summary,
        "results": results,
        "train_subset": train_subset,
        "test_subset": test_subset,
    }


if __name__ == "__main__":
    run()