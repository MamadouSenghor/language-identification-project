import os
import pandas as pd
from datasets import load_dataset

from preprocess import preprocess_dataframe


DEFAULT_LANGUAGES_TO_KEEP = ["fra", "eng", "spa", "deu"]


def load_wili():
    return load_dataset("MartinThoma/wili_2018")


def add_label_names(df, label_names):
    df = df.copy()
    df["label_name"] = df["label"].apply(lambda x: label_names[x])
    return df


def sample_per_label(df, label_column="label", n_per_label=None, random_state=42):
    if n_per_label is None:
        return df.copy()

    if label_column not in df.columns:
        raise ValueError(
            f"Colonne '{label_column}' introuvable. Colonnes disponibles: {df.columns.tolist()}"
        )

    sampled_groups = []
    unique_labels = df[label_column].unique()

    for label in unique_labels:
        group = df[df[label_column] == label].copy()
        n = min(len(group), n_per_label)
        sampled_group = group.sample(n=n, random_state=random_state)
        sampled_groups.append(sampled_group)

    sampled = pd.concat(sampled_groups, axis=0, ignore_index=True)
    return sampled


def prepare_split(
    df,
    label_names,
    languages_to_keep=DEFAULT_LANGUAGES_TO_KEEP,
    max_chars=100,
    n_per_label=None,
    random_state=42
):
    df = add_label_names(df, label_names)

    subset = df[df["label_name"].isin(languages_to_keep)].copy()
    subset = subset[["sentence", "label_name"]]
    subset.columns = ["text", "label"]

    subset = preprocess_dataframe(
        subset,
        text_column="text",
        label_column="label",
        max_chars=max_chars
    )

    subset = sample_per_label(
        subset,
        label_column="label",
        n_per_label=n_per_label,
        random_state=random_state
    )

    return subset


def save_subset(
    dataset,
    output_dir="data/processed",
    languages_to_keep=DEFAULT_LANGUAGES_TO_KEEP,
    prefix="wili",
    max_chars=100,
    n_train_per_label=None,
    n_test_per_label=None,
    random_state=42
):
    os.makedirs(output_dir, exist_ok=True)

    label_names = dataset["train"].features["label"].names

    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])

    train_subset = prepare_split(
        train_df,
        label_names,
        languages_to_keep=languages_to_keep,
        max_chars=max_chars,
        n_per_label=n_train_per_label,
        random_state=random_state
    )
    test_subset = prepare_split(
        test_df,
        label_names,
        languages_to_keep=languages_to_keep,
        max_chars=max_chars,
        n_per_label=n_test_per_label,
        random_state=random_state
    )

    train_path = os.path.join(output_dir, f"{prefix}_train_subset.csv")
    test_path = os.path.join(output_dir, f"{prefix}_test_subset.csv")

    train_subset.to_csv(train_path, index=False, encoding="utf-8")
    test_subset.to_csv(test_path, index=False, encoding="utf-8")

    print("Subset saved.")
    print("Languages kept:", languages_to_keep)
    print("Max chars:", max_chars)
    print("Train subset size:", len(train_subset))
    print("Test subset size:", len(test_subset))

    print("\nTrain labels distribution:")
    print(train_subset["label"].value_counts())

    print("\nTest labels distribution:")
    print(test_subset["label"].value_counts())

    print("\nSaved files:")
    print(train_path)
    print(test_path)

    return train_subset, test_subset


if __name__ == "__main__":
    dataset = load_wili()
    save_subset(
        dataset,
        languages_to_keep=["fra", "eng", "spa", "deu"],
        max_chars=100,
        n_train_per_label=500,
        n_test_per_label=500
    )