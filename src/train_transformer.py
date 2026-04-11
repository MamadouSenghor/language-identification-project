"""
Script d'entraînement mBERT pour l'identification de la langue.
Miroir de train_baseline.py — mêmes conventions, interface identique.

Utilisation :
    cd language-identification-project
    python src/train_transformer.py

Options via les constantes en tête de fichier :
    EPOCHS, LR, BATCH_SIZE, MAX_LENGTH, VAL_SIZE, MODEL_SAVE_DIR
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Permettre l'import depuis src/ ou la racine du projet
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from models.transformer_mbert import MBertLanguageIdentifier


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRAIN_PATH = "data/processed/wili_train_subset.csv"
TEST_PATH = "data/processed/wili_test_subset.csv"
MODEL_SAVE_DIR = "models/mbert_finetuned"
OUTPUT_DIR = "outputs"

EPOCHS = 3
LR = 2e-5
BATCH_SIZE = 32
MAX_LENGTH = 128
VAL_SIZE = 0.2


# ---------------------------------------------------------------------------
# Fonctions utilitaires (parallèles à train_baseline.py)
# ---------------------------------------------------------------------------


def load_train_data(train_path=TRAIN_PATH):
    """Charge le jeu d'entraînement depuis le CSV."""
    df = pd.read_csv(train_path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Le fichier doit contenir les colonnes {required}.")
    return df["text"].astype(str), df["label"].astype(str)


def load_test_data(test_path=TEST_PATH):
    """Charge le jeu de test depuis le CSV."""
    df = pd.read_csv(test_path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Le fichier doit contenir les colonnes {required}.")
    return df["text"].astype(str), df["label"].astype(str)


def split_train_validation(X, y, test_size=VAL_SIZE, random_state=42):
    """Split stratifié train / validation."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def train_model(X_train, y_train, X_val=None, y_val=None):
    """
    Instancie et fine-tune mBERT.

    Returns:
        (MBertLanguageIdentifier, history_dict)
    """
    model = MBertLanguageIdentifier(
        num_labels=len(y_train.unique()),
        max_length=MAX_LENGTH,
        batch_size=BATCH_SIZE,
    )
    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        lr=LR,
        X_val=X_val,
        y_val=y_val,
    )
    return model, history


def evaluate_train_validation(model, X_train, y_train, X_val, y_val):
    """Évalue le modèle sur train et validation (compatibilité train_baseline)."""
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)

    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc = accuracy_score(y_val, y_val_pred)

    print(f"\nTrain accuracy      : {train_acc:.4f}")
    print(f"Validation accuracy : {val_acc:.4f}")
    print("\nValidation classification report:")
    print(classification_report(y_val, y_val_pred, zero_division=0))

    return {
        "train_accuracy": train_acc,
        "validation_accuracy": val_acc,
        "y_train_pred": y_train_pred,
        "y_val_pred": y_val_pred,
    }


def evaluate_test(model, X_test, y_test, show_confusion_matrix=True):
    """Évalue le modèle sur le jeu de test."""
    y_pred = model.predict(X_test)

    test_acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print(f"\nTest accuracy : {test_acc:.4f}")
    print("\nClassification report (test) :")
    print(report)

    if show_confusion_matrix:
        labels = sorted(y_test.unique())
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        print("\nConfusion matrix :")
        print(cm_df)

    return {"test_accuracy": test_acc, "report": report, "y_pred": y_pred}


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def plot_training_history(history, save_path=None, show_plot=True):
    """
    Génère les courbes de loss et d'accuracy d'entraînement.

    Args:
        history   : dict retourné par model.fit()
        save_path : chemin de sauvegarde de la figure (optionnel)
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # --- Loss ---
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].set_title("Loss d'entraînement — mBERT")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    # --- Accuracy ---
    axes[1].plot(epochs, history["train_accuracy"], marker="o", label="Train Acc")
    if history.get("val_accuracy"):
        axes[1].plot(epochs, history["val_accuracy"], marker="s", label="Val Acc")
    axes[1].set_title("Accuracy — mBERT")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.suptitle("Courbes d'entraînement — bert-base-multilingual-cased", fontsize=13)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Courbes sauvegardées : {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()


# ---------------------------------------------------------------------------
# Point d'entrée principal
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("  Fine-tuning mBERT — Identification de la langue (WiLI)")
    print("=" * 60)

    # 1. Chargement
    print("\n[1/5] Chargement des données...")
    X, y = load_train_data()
    print(f"  Total : {len(X)} exemples  |  Langues : {sorted(y.unique())}")

    # 2. Split
    print(f"\n[2/5] Split {int((1-VAL_SIZE)*100)}/{int(VAL_SIZE*100)} (stratifié)...")
    X_train, X_val, y_train, y_val = split_train_validation(X, y)
    print(f"  Train : {len(X_train)}  |  Validation : {len(X_val)}")

    # 3. Entraînement
    print("\n[3/5] Fine-tuning de mBERT...")
    model, history = train_model(X_train, y_train, X_val=X_val, y_val=y_val)

    # 4. Évaluation sur validation
    print("\n[4/5] Évaluation sur la validation...")
    evaluate_train_validation(model, X_train, y_train, X_val, y_val)

    # 4b. Évaluation sur le test (optionnel — décommentez pour l'activer)
    # print("\n[4b] Évaluation sur le jeu de test...")
    # X_test, y_test = load_test_data()
    # evaluate_test(model, X_test, y_test)

    # 5. Sauvegarde
    print(f"\n[5/5] Sauvegarde du modèle dans '{MODEL_SAVE_DIR}'...")
    model.save(MODEL_SAVE_DIR)

    # Courbes d'apprentissage
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_training_history(
        history,
        save_path=os.path.join(OUTPUT_DIR, "mbert_training_curves.png"),
    )

    print("\nTerminé.")
    return model, history


if __name__ == "__main__":
    main()
