from datasets import load_dataset
import os
import pandas as pd


LANGUAGES_TO_KEEP = ["fra", "eng", "spa", "deu"]


def load_wili():
    return load_dataset("MartinThoma/wili_2018")


def add_label_names(df, label_names):
    df["label_name"] = df["label"].apply(lambda x: label_names[x])
    return df


def save_subset(dataset, output_dir="data/processed"):
    os.makedirs(output_dir, exist_ok=True)

    label_names = dataset["train"].features["label"].names

    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])

    train_df = add_label_names(train_df, label_names)
    test_df = add_label_names(test_df, label_names)

    train_subset = train_df[train_df["label_name"].isin(LANGUAGES_TO_KEEP)].copy()
    test_subset = test_df[test_df["label_name"].isin(LANGUAGES_TO_KEEP)].copy()

    # garder seulement les colonnes utiles
    train_subset = train_subset[["sentence", "label_name"]]
    test_subset = test_subset[["sentence", "label_name"]]

    # renommer pour simplifier la suite du projet
    train_subset.columns = ["text", "label"]
    test_subset.columns = ["text", "label"]

    train_path = os.path.join(output_dir, "wili_train_subset.csv")
    test_path = os.path.join(output_dir, "wili_test_subset.csv")

    train_subset.to_csv(train_path, index=False)
    test_subset.to_csv(test_path, index=False)

    print("Subset saved.")
    print("Train subset size:", len(train_subset))
    print("Test subset size:", len(test_subset))
    print("\nTrain labels distribution:")
    print(train_subset["label"].value_counts())
    print("\nSaved files:")
    print(train_path)
    print(test_path)


if __name__ == "__main__":
    dataset = load_wili()
    save_subset(dataset)