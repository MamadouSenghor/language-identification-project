import pandas as pd
import fasttext
from sklearn.metrics import accuracy_score, classification_report

MODEL_PATH = "models/lid.176.bin"
TEST_PATH = "data/processed/wili_test_subset.csv"

LABEL_MAP = {
    "__label__fr": "fra",
    "__label__en": "eng",
    "__label__es": "spa",
    "__label__de": "deu",
}


def predict_label(model, text):
    labels, probs = model.predict(text)
    pred = LABEL_MAP.get(labels[0], labels[0])
    return pred, probs[0]


def main():
    df = pd.read_csv(TEST_PATH)
    model = fasttext.load_model(MODEL_PATH)

    y_true = df["label"].tolist()
    y_pred = []

    for text in df["text"]:
        pred, prob = predict_label(model, str(text))
        y_pred.append(pred)

    print("Accuracy globale :", accuracy_score(y_true, y_pred))
    print("\nRapport de classification :\n")
    print(classification_report(y_true, y_pred))


if __name__ == "__main__":
    main()