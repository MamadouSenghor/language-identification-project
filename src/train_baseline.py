import os
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from models.baseline_ngram import NgramLanguageIdentifier


TRAIN_PATH = "data/processed/wili_train_subset.csv"
TEST_PATH = "data/processed/wili_test_subset.csv"
RESULTS_DIR = "results"


def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df["text"].astype(str)
    y_train = train_df["label"].astype(str)

    X_test = test_df["text"].astype(str)
    y_test = test_df["label"].astype(str)

    return X_train, y_train, X_test, y_test


def save_results(y_test, y_pred, accuracy):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    results_path = os.path.join(RESULTS_DIR, "baseline_results.txt")
    cm_path = os.path.join(RESULTS_DIR, "baseline_confusion_matrix.csv")

    with open(results_path, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=sorted(y_test.unique()))
    cm_df = pd.DataFrame(cm, index=sorted(y_test.unique()), columns=sorted(y_test.unique()))
    cm_df.to_csv(cm_path, encoding="utf-8")

    print(f"\nResults saved to: {results_path}")
    print(f"Confusion matrix saved to: {cm_path}")


def main():
    print("Loading data...")
    X_train, y_train, X_test, y_test = load_data()

    print("Training baseline model...")
    model = NgramLanguageIdentifier(ngram_range=(3, 5), max_iter=1000)
    model.train(X_train, y_train)

    print("Running predictions...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {accuracy:.4f}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    save_results(y_test, y_pred, accuracy)

    sample_texts = [
        "bonjour comment allez vous",
        "hello how are you",
        "hola amigo como estas",
        "guten morgen wie geht es dir",
        "merci bro see u demain"
    ]

    print("\nSample predictions:")
    for text in sample_texts:
        pred = model.predict([text])[0]
        print(f"Text: {text}")
        print(f"Predicted language: {pred}\n")


if __name__ == "__main__":
    main()