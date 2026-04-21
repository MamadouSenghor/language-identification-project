# import os
# import pandas as pd

# # 🔹 chemin vers ton dataset
# DATA_DIR ='../afrisent-semeval-2023/data'

# # 🔹 sortie
# OUTPUT_TRAIN = "data/processed/afrisenti_train.csv"
# OUTPUT_TEST = "data/processed/afrisenti_test.csv"

# train_rows = []
# test_rows = []

# languages = os.listdir(DATA_DIR)

# for lang in languages:
#     lang_path = os.path.join(DATA_DIR, lang)

#     if not os.path.isdir(lang_path):
#         continue

#     # =========================
#     # TRAIN (train.tsv)
#     # =========================
#     train_file = os.path.join(lang_path, "train.tsv")

#     if os.path.exists(train_file):
#         df = pd.read_csv(train_file, sep="\t")

#         text_col = "tweet" if "tweet" in df.columns else df.columns[1]

#         for text in df[text_col]:
#             train_rows.append({
#                 "text": str(text),
#                 "label": lang
#             })

#     # =========================
#     # TEST (test.tsv)
#     # =========================
#     test_file = os.path.join(lang_path, "test.tsv")

#     if os.path.exists(test_file):
#         df = pd.read_csv(test_file, sep="\t")

#         text_col = "tweet" if "tweet" in df.columns else df.columns[1]

#         for text in df[text_col]:
#             test_rows.append({
#                 "text": str(text),
#                 "label": lang
#             })

# # =========================
# # créer DataFrames
# # =========================
# train_df = pd.DataFrame(train_rows)
# test_df = pd.DataFrame(test_rows)

# # =========================
# # nettoyage simple
# # =========================
# def clean_text(text):
#     text = str(text).strip()
#     text = " ".join(text.split())
#     return text

# train_df["text"] = train_df["text"].apply(clean_text)
# test_df["text"] = test_df["text"].apply(clean_text)

# # enlever textes vides
# train_df = train_df[train_df["text"] != ""]
# test_df = test_df[test_df["text"] != ""]

# # =========================
# # stats
# # =========================
# print("=== TRAIN ===")
# print("Taille :", train_df.shape)
# print("Langues :", train_df["label"].nunique())
# print(train_df["label"].value_counts().head())

# print("\n=== TEST ===")
# print("Taille :", test_df.shape)
# print("Langues :", test_df["label"].nunique())
# print(test_df["label"].value_counts().head())

# # =========================
# # sauvegarde
# # =========================
# os.makedirs("data/processed", exist_ok=True)

# train_df.to_csv(OUTPUT_TRAIN, index=False, encoding="utf-8")
# test_df.to_csv(OUTPUT_TEST, index=False, encoding="utf-8")

# print("\nFichiers sauvegardés :")
# print(OUTPUT_TRAIN)
# print(OUTPUT_TEST)


import os
import pandas as pd
from datasets import load_dataset
 
os.makedirs("data/processed", exist_ok=True)
 
AFRISENTI_LANGS = [
    "amh", "hau", "ibo", "arq", "ary", "yor", "por",
    "twi", "tso", "tir", "orm", "pcm", "kin", "swa"
]
 
dfs_train = []
dfs_test = []
split_report = []
valid_langs = []
failed_langs = []
 
for lang in AFRISENTI_LANGS:
    print(f"\nLoading {lang}...")
 
    try:
        ds = load_dataset(
            "HausaNLP/AfriSenti-Twitter",
            lang,
            trust_remote_code=True
        )
 
        available_splits = list(ds.keys())
        print("Available splits:", available_splits)
 
        split_report.append({
            "lang": lang,
            "status": "ok",
            "splits": ",".join(available_splits)
        })
 
        # train side = train + validation si dispo
        train_parts = []
 
        if "train" in ds:
            train_parts.append(pd.DataFrame(ds["train"])[["tweet"]].copy())
 
        if "validation" in ds:
            train_parts.append(pd.DataFrame(ds["validation"])[["tweet"]].copy())
 
        if train_parts:
            train_df = pd.concat(train_parts, ignore_index=True)
            train_df["label"] = lang
            dfs_train.append(train_df)
        else:
            print(f"[WARN] No train/validation split for {lang}")
 
        # test side
        if "test" in ds:
            test_df = pd.DataFrame(ds["test"])[["tweet"]].copy()
            test_df["label"] = lang
            dfs_test.append(test_df)
        else:
            print(f"[WARN] No test split for {lang}")
 
        valid_langs.append(lang)
 
    except Exception as e:
        print(f"[FAIL] {lang} -> {type(e).__name__}: {e}")
        split_report.append({
            "lang": lang,
            "status": "failed",
            "splits": "",
            "error": f"{type(e).__name__}: {e}"
        })
        failed_langs.append(lang)
 
# concat seulement si on a des données
if not dfs_train or not dfs_test:
    raise ValueError("Aucune langue AfriSenti exploitable n'a pu être chargée.")
 
afri_train = pd.concat(dfs_train, ignore_index=True)
afri_test = pd.concat(dfs_test, ignore_index=True)
 
# standardisation
afri_train = afri_train.rename(columns={"tweet": "text"})
afri_test = afri_test.rename(columns={"tweet": "text"})
 
afri_train["text"] = afri_train["text"].astype(str).str.strip()
afri_test["text"] = afri_test["text"].astype(str).str.strip()
 
afri_train = afri_train[afri_train["text"] != ""].copy()
afri_test = afri_test[afri_test["text"] != ""].copy()
 
# sauvegarde
afri_train.to_csv("data/processed/afri_train_subset.csv", index=False, encoding="utf-8")
afri_test.to_csv("data/processed/afri_test_subset.csv", index=False, encoding="utf-8")
 
split_report_df = pd.DataFrame(split_report)
split_report_df.to_csv("data/processed/afri_split_report.csv", index=False, encoding="utf-8")
 
print("\n===== RÉSUMÉ =====")
print("Langues valides :", valid_langs)
print("Langues échouées:", failed_langs)
print("Nombre de langues valides :", len(valid_langs))
print("\nAfriSenti train:", afri_train.shape)
print("AfriSenti test :", afri_test.shape)
print("\nLangues train:")
print(afri_train["label"].value_counts())
print("\nLangues test:")
print(afri_test["label"].value_counts())