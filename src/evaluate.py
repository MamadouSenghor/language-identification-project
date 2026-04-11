import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


TEST_PATH = "data/processed/wili_test_subset.csv"


def load_test_data(test_path=TEST_PATH):
    test_df = pd.read_csv(test_path)

    required_cols = {"text", "label"}
    if not required_cols.issubset(test_df.columns):
        raise ValueError(
            "Le fichier test doit contenir les colonnes 'text' et 'label'."
        )

    X_test = test_df["text"].astype(str)
    y_test = test_df["label"].astype(str)

    return X_test, y_test


def evaluate_model(model, X_test, y_test, show_confusion_matrix=True):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print(f"\nTest accuracy : {accuracy:.4f}\n")
    print("Classification report :")
    print(report)

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    if show_confusion_matrix:
        print("\nConfusion matrix :")
        print(cm_df)

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm_df,
        "y_pred": y_pred,
    }


def predict_examples(model, examples):
    predictions = []

    print("\nPrédictions sur quelques exemples :")
    for text in examples:
        pred = model.predict([text])[0]
        predictions.append((text, pred))
        print(f"Texte : {text}")
        print(f"Langue prédite : {pred}\n")

    return predictions


def main(model):
    print("Chargement du jeu de test...")
    X_test, y_test = load_test_data()

    print("Évaluation sur le jeu de test...")
    results = evaluate_model(model, X_test, y_test)

    examples = [
        "bonjour comment allez vous",
        "hello how are you",
        "hola amigo como estas",
        "guten morgen wie geht es dir",
        "merci bro see u demain",
    ]

    example_predictions = predict_examples(model, examples)

    return results, example_predictions


if __name__ == "__main__":
    from models.baseline_ngram import NgramLanguageIdentifier

    model = NgramLanguageIdentifier()
    main(model)
