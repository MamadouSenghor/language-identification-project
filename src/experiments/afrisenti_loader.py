"""
Chargement du dataset AfriSenti depuis HuggingFace.

AfriSenti est un dataset de sentiment en langues africaines.
Dans notre contexte (identification de la langue), on utilise le code
de langue comme label — chaque tweet est dans la langue de sa config.

Dataset HuggingFace : masakhane/afrisenti
Chaque config correspond à une langue (hau, yor, swa, ...).

Langues disponibles (13) :
  amh  Amharic
  arq  Algerian Arabic Dialect
  ary  Moroccan Arabic Dialect
  hau  Hausa
  ibo  Igbo
  kin  Kinyarwanda
  oro  Oromo
  pcm  Nigerian Pidgin
  por  Portuguese (Mozambique)
  swa  Swahili
  tir  Tigrinya
  twi  Twi
  yor  Yoruba
"""

from __future__ import annotations

import os
import pandas as pd

# Redirige le cache HuggingFace vers un répertoire accessible en écriture.
# Priorité : HF_HOME défini par l'utilisateur > scratch > home
if not os.environ.get("HF_HOME"):
    _scratch = f"/scratch/{os.environ.get('USER', 'user')}"
    _default = os.path.join(_scratch, ".cache", "huggingface") \
               if os.path.isdir(_scratch) \
               else os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    os.environ["HF_HOME"] = _default

_HF_CACHE = os.path.join(os.environ["HF_HOME"], "datasets")
os.makedirs(_HF_CACHE, exist_ok=True)

from datasets import load_dataset, get_dataset_config_names


DATASET_NAME = "masakhane/afrisenti"

# Mapping code canonique (notre système) → code config AfriSenti
# oro (Oromo) = orm dans AfriSenti, oro dans WiLI/notre modèle
AFRISENTI_CODE_MAP: dict[str, str] = {"oro": "orm"}

# Toutes les langues connues d'AfriSenti (fallback si get_dataset_config_names échoue)
ALL_LANGS_FALLBACK = [
    "amh", "arq", "ary", "hau", "ibo",
    "kin", "oro", "pcm", "por", "swa",
    "tir", "twi", "yor",
]

# Langues communes WiLI-2018 ∩ AfriSenti (codes canoniques de notre système)
# arq (Algerian Arabic) exclu : pas de Wikipédia dans WiLI-2018.
COMMON_LANGS = [
    "amh", "ary", "hau", "ibo", "kin",
    "oro", "pcm", "por", "swa", "tir", "twi", "yor",
]

# Groupes prédéfinis pour l'expérience 3
LANGS_4  = ["hau", "yor", "swa", "amh"]
LANGS_8  = ["hau", "yor", "swa", "amh", "ibo", "kin", "por", "tir"]
LANGS_12 = COMMON_LANGS

# Anciens groupes conservés pour compatibilité
LANGS_5  = ["hau", "yor", "swa", "amh", "ibo"]
LANGS_10 = ["hau", "yor", "swa", "amh", "ibo", "pcm", "ary", "kin", "twi", "por"]


def get_all_languages():
    """Retourne toutes les configs disponibles dans AfriSenti."""
    try:
        return sorted(get_dataset_config_names(DATASET_NAME, cache_dir=_HF_CACHE))
    except Exception:
        print("  [WARN] Impossible de récupérer les configs — utilisation du fallback.")
        return ALL_LANGS_FALLBACK


def _extract_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Détecte et renomme la colonne texte selon la version du dataset.
    Colonnes possibles : 'tweet', 'text', 'sentence'.
    """
    for col in ("tweet", "text", "sentence"):
        if col in df.columns:
            return df.rename(columns={col: "text"})
    raise ValueError(f"Aucune colonne texte trouvée. Colonnes disponibles : {list(df.columns)}")


def load_language_split(lang: str, split: str = "train") -> pd.DataFrame:
    """
    Charge un split (train / validation / test) pour une langue donnée.

    Args:
        lang  : code de langue (ex. "hau", "yor")
        split : "train", "validation" ou "test"

    Returns:
        DataFrame avec colonnes "text" et "label" (code de langue)
    """
    afri_lang = AFRISENTI_CODE_MAP.get(lang, lang)   # oro → orm pour AfriSenti
    ds = load_dataset(DATASET_NAME, afri_lang, split=split, cache_dir=_HF_CACHE)
    df = _extract_text_column(ds.to_pandas())
    df = df[["text"]].copy()
    df["label"] = lang   # on conserve le code canonique (oro, pas orm)
    df["text"]  = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)
    return df


def load_afrisenti(
    languages,
    split: str = "train",
    n_per_lang=None,
    max_chars=None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Charge et combine plusieurs langues d'AfriSenti.

    Args:
        languages  : liste de codes de langues à charger
        split      : "train", "validation" ou "test"
        n_per_lang : nombre max d'exemples par langue (None = tout)
        max_chars  : tronquer les textes à N caractères (None = texte complet)
        seed       : graine aléatoire pour le sous-échantillonnage

    Returns:
        DataFrame combiné avec colonnes "text" et "label"
    """
    frames = []
    for lang in languages:
        try:
            df = load_language_split(lang, split=split)
        except Exception as e:
            print(f"  [WARN] Impossible de charger '{lang}' ({split}) : {e}")
            continue

        if n_per_lang is not None and len(df) > n_per_lang:
            df = df.sample(n=n_per_lang, random_state=seed)

        frames.append(df)

    if not frames:
        raise RuntimeError(f"Aucune langue chargée pour le split '{split}'.")

    combined = pd.concat(frames, ignore_index=True)

    if max_chars is not None:
        from experiments.runner import truncate_texts
        combined["text"] = truncate_texts(combined["text"], max_chars)

    return combined.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_afrisenti_train_test(
    languages,
    n_per_lang=None,
    max_chars=None,
    merge_val_in_train: bool = False,
    seed: int = 42,
):
    """
    Charge train (+ optionnellement validation) et test pour les expériences.

    Args:
        languages          : codes de langues
        n_per_lang         : exemples max par langue dans le train
        max_chars          : troncature des textes
        merge_val_in_train : si True, fusionne train + validation (Exp 5)
        seed               : graine aléatoire

    Returns:
        (train_df, test_df) avec colonnes "text" et "label"
    """
    train_df = load_afrisenti(languages, "train",      n_per_lang, max_chars, seed)
    test_df  = load_afrisenti(languages, "test",       None,       max_chars, seed)

    if merge_val_in_train:
        val_df   = load_afrisenti(languages, "validation", n_per_lang, max_chars, seed)
        train_df = pd.concat([train_df, val_df], ignore_index=True)
        train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return train_df, test_df


def describe(df: pd.DataFrame, name: str = "") -> None:
    """Affiche la distribution des langues dans un DataFrame."""
    header = f"  [{name}] " if name else "  "
    print(f"{header}Total : {len(df)} exemples | {df['label'].nunique()} langues")
    print(df["label"].value_counts().to_string())
