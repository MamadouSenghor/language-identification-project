import os
import pandas as pd
from datasets import load_dataset

from preprocess import preprocess_dataframe


#LANGUAGES_TO_KEEP = ["fra", "eng", "spa", "deu"]
LANGUAGES_TO_KEEP = ['cdo', 'glk', 'jam', 'lug', 'san', 'rue', 'wol', 'new', 'mwl', 'bre', 'ara', 'hye', 'xmf', 'ext', 'cor', 'yor', 'div', 'asm', 'lat', 'cym', 'hif', 'ace', 'kbd', 'tgk', 'rus', 'nso', 'mya', 'msa', 'ava', 'cbk', 'urd', 'deu', 'swa', 'pus', 'bxr', 'udm', 'csb', 'yid', 'vro', 'por', 'pdc', 'eng', 'tha', 'hat', 'lmo', 'pag', 'jav', 'chv', 'nan', 'sco', 'kat', 'bho', 'bos', 'kok', 'oss', 'mri', 'fry', 'cat', 'azb', 'kin', 'hin', 'sna', 'dan', 'egl', 'mkd', 'ron', 'bul', 'hrv', 'som', 'pam', 'nav', 'ksh', 'nci', 'khm', 'sgs', 'srn', 'bar', 'cos', 'ckb', 'pfl', 'arz', 'roa-tara', 'fra', 'mai', 'zh-yue', 'guj', 'fin', 'kir', 'vol', 'hau', 'afr', 'uig', 'lao', 'swe', 'slv', 'kor', 'szl', 'srp', 'dty', 'nrm']


def load_wili():
    return load_dataset("MartinThoma/wili_2018")


def add_label_names(df, label_names):
    df = df.copy()
    df["label_name"] = df["label"].apply(lambda x: label_names[x])
    return df


def prepare_split(df, label_names, languages_to_keep=LANGUAGES_TO_KEEP):
    df = add_label_names(df, label_names)

    subset = df[df["label_name"].isin(languages_to_keep)].copy()
    subset = subset[["sentence", "label_name"]]
    subset.columns = ["text", "label"]

    subset = preprocess_dataframe(subset, text_column="text", label_column="label")

    return subset


def save_subset(dataset, output_dir="data/processed"):
    os.makedirs(output_dir, exist_ok=True)

    label_names = dataset["train"].features["label"].names

    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])

    train_subset = prepare_split(train_df, label_names)
    test_subset = prepare_split(test_df, label_names)

    train_path = os.path.join(output_dir, "wili_train_subset.csv")
    test_path = os.path.join(output_dir, "wili_test_subset.csv")

    train_subset.to_csv(train_path, index=False, encoding="utf-8")
    test_subset.to_csv(test_path, index=False, encoding="utf-8")

    print("Subset saved.")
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
    save_subset(dataset)