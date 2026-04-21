import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)


TEST_PATH = "data/processed/wili_test_subset.csv"


def load_test_data(test_path=TEST_PATH):
    test_df = pd.read_csv(test_path)

    required_cols = {"text", "label"}
    if not required_cols.issubset(test_df.columns):
        raise ValueError("Le fichier test doit contenir les colonnes 'text' et 'label'.")

    test_df = test_df.dropna(subset=["text", "label"]).copy()

    test_df["text"] = test_df["text"].astype(str).str.strip()
    test_df["label"] = test_df["label"].astype(str).str.strip()

    test_df = test_df[test_df["text"] != ""].copy()
    test_df = test_df[test_df["label"] != ""].copy()
    test_df = test_df[test_df["label"].str.lower() != "nan"].copy()

    X_test = test_df["text"]
    y_test = test_df["label"]

    return X_test, y_test


def get_top_confusions(y_true, y_pred, top_k=10):
    errors = pd.DataFrame({"true": y_true, "pred": y_pred})
    errors = errors[errors["true"] != errors["pred"]].copy()

    if errors.empty:
        return pd.DataFrame(columns=["true", "pred", "count"])

    top_errors = (
        errors.groupby(["true", "pred"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return top_errors


def evaluate_model(model, X_test, y_test, show_confusion_matrix=True, show_report=False):
    mask = X_test.notna() & y_test.notna()
    X_test = X_test[mask].astype(str)
    y_test = y_test[mask].astype(str)

    valid_mask = y_test.str.lower() != "nan"
    X_test = X_test[valid_mask]
    y_test = y_test[valid_mask]

    y_pred = pd.Series(model.predict(X_test), index=X_test.index).astype(str)

    accuracy = accuracy_score(y_test, y_pred)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    report_text = classification_report(y_test, y_pred, zero_division=0)
    report_dict = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    top_confusions = get_top_confusions(y_test, y_pred, top_k=10)

    if show_report:
        print(report_text)

    if show_confusion_matrix:
        print(cm_df)

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "classification_report": report_text,
        "classification_report_dict": report_dict,
        "confusion_matrix": cm_df,
        "top_confusions": top_confusions,
        "y_pred": y_pred
    }


def predict_examples(model, examples):
    predictions = []
    for text in examples:
        pred = model.predict([text])[0]
        predictions.append((text, pred))
    return predictions


def main(model, test_path=TEST_PATH, show_confusion_matrix=True, show_report=False):
    X_test, y_test = load_test_data(test_path)
    results = evaluate_model(
        model,
        X_test,
        y_test,
        show_confusion_matrix=show_confusion_matrix,
        show_report=show_report
    )

    examples = [
        "bonjour comment allez vous",
        "hello how are you",
        "hola amigo como estas",
        "guten morgen wie geht es dir",
        "merci bro see u demain"
    ]

    example_predictions = predict_examples(model, examples)

    return results, example_predictions