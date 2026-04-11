import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score, classification_report

from models.baseline_ngram import NgramLanguageIdentifier


TRAIN_PATH = "data/processed/wili_train_subset.csv"


def load_train_data(train_path=TRAIN_PATH):
    train_df = pd.read_csv(train_path)

    required_cols = {"text", "label"}
    if not required_cols.issubset(train_df.columns):
        raise ValueError(
            "Le fichier train doit contenir les colonnes 'text' et 'label'."
        )

    X = train_df["text"].astype(str)
    y = train_df["label"].astype(str)

    return X, y


def split_train_validation(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def train_model(X_train, y_train, ngram_range=(3, 5), max_iter=1000):
    model = NgramLanguageIdentifier(ngram_range=ngram_range, max_iter=max_iter)
    model.train(X_train, y_train)
    return model


def evaluate_train_validation(model, X_train, y_train, X_val, y_val):
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)

    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc = accuracy_score(y_val, y_val_pred)

    print(f"Train accuracy      : {train_acc:.4f}")
    print(f"Validation accuracy : {val_acc:.4f}")

    print("\nValidation classification report:")
    print(classification_report(y_val, y_val_pred, zero_division=0))

    return {
        "train_accuracy": train_acc,
        "validation_accuracy": val_acc,
        "y_train_pred": y_train_pred,
        "y_val_pred": y_val_pred,
    }


def plot_learning_curve(
    X,
    y,
    ngram_range=(3, 5),
    max_iter=1000,
    cv=5,
    train_sizes=np.linspace(0.1, 1.0, 5),
    show_plot=True,
):
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=ngram_range,
                    lowercase=True,
                    max_features=50000,
                ),
            ),
            ("clf", LogisticRegression(max_iter=max_iter, random_state=42)),
        ]
    )

    train_sizes, train_scores, val_scores = learning_curve(
        pipeline, X, y, cv=cv, scoring="accuracy", train_sizes=train_sizes, n_jobs=None
    )

    train_scores_mean = train_scores.mean(axis=1)
    train_scores_std = train_scores.std(axis=1)

    val_scores_mean = val_scores.mean(axis=1)
    val_scores_std = val_scores.std(axis=1)

    if show_plot:
        plt.figure(figsize=(8, 5))
        plt.plot(train_sizes, train_scores_mean, marker="o", label="Train")
        plt.plot(train_sizes, val_scores_mean, marker="o", label="Validation")

        plt.fill_between(
            train_sizes,
            train_scores_mean - train_scores_std,
            train_scores_mean + train_scores_std,
            alpha=0.2,
        )
        plt.fill_between(
            train_sizes,
            val_scores_mean - val_scores_std,
            val_scores_mean + val_scores_std,
            alpha=0.2,
        )

        plt.title("Learning Curve - N-gram TF-IDF + Logistic Regression")
        plt.xlabel("Training set size")
        plt.ylabel("Accuracy")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    return {
        "train_sizes": train_sizes,
        "train_scores_mean": train_scores_mean,
        "train_scores_std": train_scores_std,
        "val_scores_mean": val_scores_mean,
        "val_scores_std": val_scores_std,
    }


def main():
    print("Chargement des données...")
    X, y = load_train_data()

    print("Split train / validation...")
    X_train, X_val, y_train, y_val = split_train_validation(X, y)

    print("Entraînement du baseline...")
    model = train_model(X_train, y_train)

    print("Évaluation...")
    metrics = evaluate_train_validation(model, X_train, y_train, X_val, y_val)

    print("Courbe d'apprentissage...")
    curve_data = plot_learning_curve(X, y)

    return model, metrics, curve_data


if __name__ == "__main__":
    main()
