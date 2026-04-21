import os
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)

    required_cols = {"text", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Le fichier {path} doit contenir les colonnes {required_cols}")

    df = df.copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    df["text"] = df["text"].apply(lambda x: " ".join(x.split()).strip())
    df = df[df["text"] != ""].copy()

    return df


def clean_and_truncate_text(text: str, max_chars: int) -> str:
    text = str(text).strip()
    text = " ".join(text.split())
    return text[:max_chars]


def filter_languages(df: pd.DataFrame, languages: list[str]) -> pd.DataFrame:
    return df[df["label"].isin(languages)].copy()


def show_languages(df: pd.DataFrame, name: str) -> None:
    print(f"\nLangues réellement présentes dans {name} :")
    print(sorted(df["label"].unique()))


def show_distribution(df: pd.DataFrame, name: str) -> None:
    print(f"\nRépartition {name} :")
    print(df["label"].value_counts().sort_index())


def apply_truncation(df: pd.DataFrame, max_chars: int) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].apply(lambda x: clean_and_truncate_text(x, max_chars))
    df = df[df["text"] != ""].copy()
    return df


def check_min_examples(df: pd.DataFrame, languages: list[str], n_per_lang: int, split_name: str) -> None:
    problems = []

    for lang in languages:
        count = (df["label"] == lang).sum()
        if count < n_per_lang:
            problems.append(f"{split_name} - {lang}: {count} < {n_per_lang}")

    if problems:
        raise ValueError("Pas assez d'exemples pour certaines langues :\n" + "\n".join(problems))


def sample_per_language(
    df: pd.DataFrame,
    languages: list[str],
    n_per_lang: int,
    random_state: int = 42
) -> pd.DataFrame:
    parts = []

    for lang in languages:
        lang_df = df[df["label"] == lang].copy()

        if len(lang_df) < n_per_lang:
            raise ValueError(
                f"La langue {lang} n'a pas assez d'exemples : {len(lang_df)} < {n_per_lang}"
            )

        sampled = lang_df.sample(n=n_per_lang, random_state=random_state)
        parts.append(sampled)

    result = pd.concat(parts, ignore_index=True)
    return result.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def save_csv(df: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")


def save_fasttext_format(df: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            label = row["label"]
            text = row["text"].replace("\n", " ").strip()
            f.write(f"__label__{label} {text}\n")