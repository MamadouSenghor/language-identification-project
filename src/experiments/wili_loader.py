"""
Chargement du dataset WiLI-2018 depuis HuggingFace.

WiLI-2018 est un dataset d'identification de langue basé sur Wikipédia.
Il couvre 235 langues avec 500 paragraphes par langue.

Dataset HuggingFace : wili_2018

Les 20 langues retenues pour l'entraînement (WILI_20_LANGS) :
  ── 12 communes WiLI ∩ AfriSenti ──
  ── 8 langues WiLI uniquement (forte représentation Wikipedia) ──
"""

from __future__ import annotations

import os
import pandas as pd

if not os.environ.get("HF_HOME"):
    _scratch = f"/scratch/{os.environ.get('USER', 'user')}"
    _default = (
        os.path.join(_scratch, ".cache", "huggingface")
        if os.path.isdir(_scratch)
        else os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    )
    os.environ["HF_HOME"] = _default

_HF_CACHE = os.path.join(os.environ["HF_HOME"], "datasets")
os.makedirs(_HF_CACHE, exist_ok=True)

from datasets import load_dataset


DATASET_NAME = "wili_2018"

# Mapping code WiLI → code canonique (AfriSenti pour les langues communes)
WILI_CODE_MAP = {
    "orm": "oro",  # Oromo : WiLI='orm', AfriSenti='oro'
}

# Langues communes WiLI-2018 ∩ AfriSenti (codes AfriSenti)
COMMON_LANGS = [
    "amh",
    "ary",
    "hau",
    "ibo",
    "kin",
    "oro",
    "pcm",
    "por",
    "swa",
    "tir",
    "twi",
    "yor",
]

# Langues WiLI uniquement (absentes d'AfriSenti)
WILI_ONLY_LANGS = ["ara", "deu", "eng", "fra", "hin", "rus", "spa", "tur"]

# Ensemble complet : 20 langues utilisées pour l'entraînement (Exp 1, 2, 4)
WILI_20_LANGS = sorted(COMMON_LANGS + WILI_ONLY_LANGS)

# Paramètres d'entraînement standard
DEFAULT_N_PER_LANG = 500
DEFAULT_MAX_CHARS = 100


def _get_label_names(dataset_split):
    """Retourne la liste ordonnée des noms de labels (ClassLabel → str)."""
    feature = dataset_split.features.get("label")
    if feature is not None and hasattr(feature, "names"):
        return feature.names
    return None


def load_wili_for_langs(
    languages,
    split="train",
    n_per_lang=DEFAULT_N_PER_LANG,
    max_chars=DEFAULT_MAX_CHARS,
    seed=42,
):
    """
    Charge WiLI-2018 pour les langues demandées.
    """
    lang_set = set(languages)

    # Mapping code canonique ←→ code WiLI
    reverse_map = {}
    for wili_code, canonical in WILI_CODE_MAP.items():
        if canonical in lang_set:
            reverse_map[wili_code] = canonical
    for code in lang_set:
        if code not in WILI_CODE_MAP.values():
            reverse_map[code] = code  # code identique dans les deux datasets

    print(f"  Chargement WiLI-2018 split='{split}'... (première fois : 1-2 min)")
    ds = load_dataset(DATASET_NAME, split=split, cache_dir=_HF_CACHE)
    label_names = _get_label_names(ds)

    df = ds.to_pandas()
    text_col = "sentence" if "sentence" in df.columns else "text"

    if label_names is not None:
        df["lang_code"] = df["label"].apply(lambda x: label_names[int(x)])
    else:
        df["lang_code"] = df["label"].astype(str)

    df = df[df["lang_code"].isin(reverse_map)].copy()
    df["label"] = df["lang_code"].map(reverse_map)
    df = df.rename(columns={text_col: "text"})
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)

    # Troncature
    if max_chars is not None:
        from experiments.runner import truncate_texts

        df["text"] = truncate_texts(df["text"], max_chars)

    # Sous-échantillonnage équilibré
    if n_per_lang is not None:
        df = (
            df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), n_per_lang), random_state=seed))
            .reset_index(drop=True)
        )

    found = sorted(df["label"].unique())
    missing = sorted(lang_set - set(found))
    if missing:
        print(f"  [WARN] Langues non trouvées dans WiLI-2018 : {missing}")
    print(f"  Langues chargées ({len(found)}) : {found}")
    print(
        f"  Total : {len(df)} exemples  " f"(~{len(df)//max(len(found),1)} par langue)"
    )

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_wili_train_test(
    languages=None,
    n_per_lang=DEFAULT_N_PER_LANG,
    max_chars=DEFAULT_MAX_CHARS,
    seed=42,
):
    """
    Charge train + test WiLI pour les expériences.
    """
    if languages is None:
        languages = WILI_20_LANGS
    train_df = load_wili_for_langs(languages, "train", n_per_lang, max_chars, seed)
    test_df = load_wili_for_langs(languages, "test", None, max_chars, seed)
    return train_df, test_df


def describe(df, name=""):
    """Affiche la distribution des langues dans un DataFrame."""
    prefix = f"  [{name}] " if name else "  "
    print(f"{prefix}Total : {len(df)} exemples | {df['label'].nunique()} langues")
    print(df["label"].value_counts().to_string())
