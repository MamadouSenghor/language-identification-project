import os
import pandas as pd
import fasttext
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from data_utils import load_csv, apply_truncation, save_csv, save_fasttext_format


TRAIN_PATH = "data/processed/wili_train_subset.csv"
TEST_PATH = "data/processed/wili_test_subset.csv"

MAX_CHARS = 100
OUTPUT_DIR = "artifacts/experiment_1"


def predict_label(model, text):
    """
    Prédit un label fastText et enlève le préfixe '__label__'.
    """
    labels, probs = model.predict(str(text))
    pred = labels[0].replace("__label__", "")
    prob = probs[0]
    return pred, prob


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=== Expérience 1 : Baseline FastText ===")

    # 1. Charger les données complètes
    train_df = load_csv(TRAIN_PATH)
    test_df = load_csv(TEST_PATH)

    print("Train shape initial :", train_df.shape)
    print("Test shape initial  :", test_df.shape)

    # 2. Vérifier les langues présentes
    train_languages = sorted(train_df["label"].unique())
    test_languages = sorted(test_df["label"].unique())

    print("Nombre de langues train :", len(train_languages))
    print("Nombre de langues test  :", len(test_languages))

    print("\nExemples de langues train :")
    print(train_languages[:20])

    # 3. Vérifier la répartition
    print("\nRépartition train :")
    print(train_df["label"].value_counts().sort_index())

    print("\nRépartition test :")
    print(test_df["label"].value_counts().sort_index())

    # 4. Tronquer à 100 caractères
    train_df = apply_truncation(train_df, MAX_CHARS)
    test_df = apply_truncation(test_df, MAX_CHARS)

    print("\nTrain shape après troncature :", train_df.shape)
    print("Test shape après troncature  :", test_df.shape)

    # 5. Sauvegarder les CSV de l'expérience
    train_csv = os.path.join(OUTPUT_DIR, "e1_train.csv")
    test_csv = os.path.join(OUTPUT_DIR, "e1_test.csv")

    save_csv(train_df, train_csv)
    save_csv(test_df, test_csv)

    print("\nCSV sauvegardés :")
    print(train_csv)
    print(test_csv)

    # 6. Convertir au format fastText
    train_txt = os.path.join(OUTPUT_DIR, "e1_train.txt")
    test_txt = os.path.join(OUTPUT_DIR, "e1_test.txt")

    save_fasttext_format(train_df, train_txt)
    save_fasttext_format(test_df, test_txt)

    print("\nFichiers fastText créés :")
    print(train_txt)
    print(test_txt)

    # 7. Entraîner fastText
    print("\n=== Entraînement fastText ===")
    model = fasttext.train_supervised(
        input=train_txt,
        lr=1.0,
        epoch=25,
        wordNgrams=1,
        dim=100,
        minn=2,
        maxn=5,
        loss="softmax",
        thread=4,
    )

    model_path = os.path.join(OUTPUT_DIR, "fasttext_e1.bin")
    model.save_model(model_path)
    print("Modèle sauvegardé :", model_path)

    # 8. Évaluer le modèle
    print("\n=== Évaluation ===")
    y_true = test_df["label"].tolist()
    y_pred = []
    y_prob = []

    for text in test_df["text"]:
        pred, prob = predict_label(model, text)
        y_pred.append(pred)
        y_prob.append(prob)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")

    print("\nRapport de classification :\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    # 9. Matrice de confusion
    labels_sorted = sorted(test_df["label"].unique())
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)

    cm_df = pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted)
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix_e1.csv")
    cm_df.to_csv(cm_path, encoding="utf-8")

    print("Matrice de confusion sauvegardée :", cm_path)

    # 10. Sauvegarder les prédictions détaillées
    predictions_df = test_df.copy()
    predictions_df["predicted_label"] = y_pred
    predictions_df["probability"] = y_prob
    predictions_df["correct"] = predictions_df["label"] == predictions_df["predicted_label"]

    predictions_path = os.path.join(OUTPUT_DIR, "predictions_e1.csv")
    predictions_df.to_csv(predictions_path, index=False, encoding="utf-8")

    print("Prédictions sauvegardées :", predictions_path)

    # 11. Sauvegarder un résumé global
    results_df = pd.DataFrame([{
        "experiment": "E1",
        "model": "FastText",
        "dataset_train": "WiLI",
        "dataset_test": "WiLI",
        "n_languages": len(train_languages),
        "n_train_per_lang": int(train_df["label"].value_counts().iloc[0]),
        "n_test_per_lang": int(test_df["label"].value_counts().iloc[0]),
        "max_chars": MAX_CHARS,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "model_path": model_path,
        "confusion_matrix_path": cm_path,
        "predictions_path": predictions_path,
    }])

    results_path = os.path.join(OUTPUT_DIR, "results_e1.csv")
    results_df.to_csv(results_path, index=False, encoding="utf-8")

    print("Résumé des résultats sauvegardé :", results_path)

    # 12. Afficher quelques erreurs
    errors_df = predictions_df[predictions_df["correct"] == False][
        ["text", "label", "predicted_label", "probability"]
    ]

    print("\nExemples d'erreurs :")
    if errors_df.empty:
        print("Aucune erreur.")
    else:
        print(errors_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()