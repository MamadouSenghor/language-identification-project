import os
import pandas as pd
import fasttext
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from data_utils import (
    load_csv,
    filter_languages,
    apply_truncation,
    save_csv,
    save_fasttext_format,
)

TRAIN_PATH = "data/processed/wili_train_subset.csv"
TEST_PATH = "data/processed/wili_test_subset.csv"

# TARGET_LANGUAGES = [
#     "fra", "eng", "deu", "por", "rus",
#     "ara", "hin", "cat", "swe", "ron"
# ]

TARGET_LANGUAGES = [
    'amh', 'hau', 'ibo', 'kin', 'por', 'swa', 'yor',
    'eng', 'fra', 'spa', 'deu', 'ita',
    'nld', 'swe', 'dan', 'ron', 'cat',
    'ind', 'tur', 'pol'
]

MAX_CHARS = 100
OUTPUT_DIR = "artifacts/exp1_baseline"


def predict_label(model, text):
    labels, probs = model.predict(str(text))
    pred = labels[0].replace("__label__", "")
    prob = probs[0]
    return pred, prob


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=== EXPÉRIENCE 1 : BASELINE ===")

    # 1. Charger les données
    train_df = load_csv(TRAIN_PATH)
    test_df = load_csv(TEST_PATH)

    # 2. Garder seulement les 10 langues choisies
    train_df = filter_languages(train_df, TARGET_LANGUAGES)
    test_df = filter_languages(test_df, TARGET_LANGUAGES)

    print("Train après filtrage :", train_df.shape)
    print("Test après filtrage  :", test_df.shape)

    print("\nLangues utilisées :")
    print(sorted(train_df["label"].unique()))

    # 3. Tronquer à 100 caractères
    train_df = apply_truncation(train_df, MAX_CHARS)
    test_df = apply_truncation(test_df, MAX_CHARS)

    print("Train final :", train_df.shape)
    print("Test final  :", test_df.shape)

    # 4. Sauvegarder CSV
    train_csv = os.path.join(OUTPUT_DIR, "train.csv")
    test_csv = os.path.join(OUTPUT_DIR, "test.csv")
    save_csv(train_df, train_csv)
    save_csv(test_df, test_csv)

    # 5. Convertir au format fastText
    train_txt = os.path.join(OUTPUT_DIR, "train.txt")
    test_txt = os.path.join(OUTPUT_DIR, "test.txt")
    save_fasttext_format(train_df, train_txt)
    save_fasttext_format(test_df, test_txt)

    # 6. Entraîner fastText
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

    model_path = os.path.join(OUTPUT_DIR, "model.bin")
    model.save_model(model_path)
    print("Modèle sauvegardé :", model_path)

    # 7. Évaluer
    print("\n=== Évaluation ===")
    y_true = test_df["label"].tolist()
    y_pred = []

    for text in test_df["text"]:
        pred, _ = predict_label(model, text)
        y_pred.append(pred)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")

    print("\nRapport de classification :\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    # 8. Matrice de confusion affichée seulement
    labels_sorted = sorted(TARGET_LANGUAGES)
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)

    print("Matrice de confusion :")
    print(cm)

    # 9. Sauvegarder résumé léger
    results_df = pd.DataFrame([{
        "experiment": "E1_baseline",
        "model": "FastText",
        "n_languages": len(TARGET_LANGUAGES),
        "n_train_per_lang": int(train_df["label"].value_counts().iloc[0]),
        "n_test_per_lang": int(test_df["label"].value_counts().iloc[0]),
        "max_chars": MAX_CHARS,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "model_path": model_path,
    }])

    results_path = os.path.join(OUTPUT_DIR, "results.csv")
    results_df.to_csv(results_path, index=False, encoding="utf-8")
    print("\nRésumé sauvegardé :", results_path)

    # 10. Supprimer les .txt pour libérer de l'espace
    if os.path.exists(train_txt):
        os.remove(train_txt)
    if os.path.exists(test_txt):
        os.remove(test_txt)

    print("Fichiers temporaires .txt supprimés.")


if __name__ == "__main__":
    main()