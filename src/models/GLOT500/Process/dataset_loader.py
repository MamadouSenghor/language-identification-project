# =============================================================================
# dataset_loader.py
# Module de chargement et préparation des données — INDÉPENDANT du pipeline
#
# Pour changer de dataset : modifier UNIQUEMENT ce fichier.
# Interface de sortie garantie :
#   train_df : pd.DataFrame avec colonnes ['text', 'lang']
#   test_df  : pd.DataFrame avec colonnes ['text', 'lang']
#   ELIGIBLE_LANGS : list[str] — langues avec assez d'exemples
# =============================================================================

import pandas as pd
import numpy as np
import random
from collections import Counter
from datasets import load_dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# PARAMÈTRES DE FILTRAGE (ajuster selon le dataset)
# ─────────────────────────────────────────────────────────────────────────────
MIN_EXAMPLES_PER_LANG = 50   # Seuil minimum pour qu'une langue soit éligible
TRAIN_RATIO           = 0.80  # Proportion pour le train (le reste = test)
MAX_LANGS             = None  # None = toutes les langues disponibles

# ─────────────────────────────────────────────────────────────────────────────
# CHARGEMENT WILI-2018
# Pour changer de dataset, remplacer uniquement cette fonction
# et garantir le même format de sortie (DataFrame avec 'text' et 'lang')
# ─────────────────────────────────────────────────────────────────────────────

def load_wili2018():
    """
    Charge WiLI-2018 et retourne deux DataFrames (train, test)
    avec les colonnes ['text', 'lang'] (lang = code ISO lisible, ex: 'fra').

    Interface de sortie :
        train_df      : pd.DataFrame['text', 'lang']
        test_df       : pd.DataFrame['text', 'lang']
        eligible_langs: list[str]  — langues avec >= MIN_EXAMPLES_PER_LANG
    """
    print("⏳ Chargement WiLI-2018 depuis HuggingFace...")
    raw = load_dataset("wili_2018", trust_remote_code=True)

    train_raw = raw["train"]
    test_raw  = raw["test"]

    # ── Récupération des noms de langues ──────────────────────────────────────
    # WiLI encode les langues comme des entiers → les features contiennent les noms
    label_feature = train_raw.features["label"]

    # Compatibilité : ClassLabel ou Value
    if hasattr(label_feature, "names"):
        id2lang = {i: name for i, name in enumerate(label_feature.names)}
    else:
        # Fallback : utiliser l'entier directement comme identifiant de langue
        all_ids = set(train_raw["label"]) | set(test_raw["label"])
        id2lang = {i: f"lang_{i:04d}" for i in all_ids}

    print(f"✅ {len(id2lang)} langues trouvées dans WiLI-2018")

    # ── Construction des DataFrames ───────────────────────────────────────────
    def to_df(split):
        texts  = split["sentence"]
        labels = [id2lang[lbl] for lbl in split["label"]]
        return pd.DataFrame({"text": texts, "lang": labels})

    train_df = to_df(train_raw)
    test_df  = to_df(test_raw)

    # ── Filtrage des langues éligibles ────────────────────────────────────────
    train_counts = train_df["lang"].value_counts()
    eligible     = train_counts[train_counts >= MIN_EXAMPLES_PER_LANG].index.tolist()

    if MAX_LANGS is not None:
        eligible = eligible[:MAX_LANGS]

    train_df = train_df[train_df["lang"].isin(eligible)].reset_index(drop=True)
    test_df  = test_df[test_df["lang"].isin(eligible)].reset_index(drop=True)

    print(f"📊 Train : {len(train_df):,} exemples | {train_df['lang'].nunique()} langues")
    print(f"📊 Test  : {len(test_df):,} exemples  | {test_df['lang'].nunique()} langues")
    print(f"✅ Langues éligibles (≥{MIN_EXAMPLES_PER_LANG} ex) : {len(eligible)}")

    return train_df, test_df, eligible


# ─────────────────────────────────────────────────────────────────────────────
# UTILITAIRES DE PRÉPARATION (partagés, indépendants du dataset)
# ─────────────────────────────────────────────────────────────────────────────

def truncate_chars(text: str, max_chars: int) -> str:
    """Tronque un texte à max_chars caractères."""
    text = str(text)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    return cut[:last_space].strip() if last_space > max_chars // 2 else cut.strip()


def sample_balanced(
    df: pd.DataFrame,
    langs: list,
    n_per_lang: int,
    max_chars: int,
    seed: int = SEED,
) -> pd.DataFrame:
    """
    Crée un DataFrame équilibré :
      - `langs`      : langues à inclure
      - `n_per_lang` : nb max d'exemples par langue
      - `max_chars`  : longueur max du texte en caractères
    Garantit que toutes les langues demandées ont au moins 1 exemple.
    """
    parts = []
    missing = []

    for lang in langs:
        subset = df[df["lang"] == lang]
        if len(subset) == 0:
            missing.append(lang)
            continue
        n      = min(n_per_lang, len(subset))
        sample = subset.sample(n, random_state=seed).copy()
        sample["text"] = sample["text"].apply(
            lambda t: truncate_chars(t, max_chars)
        )
        # Supprimer les textes vides après troncature
        sample = sample[sample["text"].str.strip().str.len() > 0]
        if len(sample) > 0:
            parts.append(sample[["text", "lang"]])
        else:
            missing.append(lang)

    if missing:
        print(f"  ⚠️  {len(missing)} langues sans exemples après troncature : "
              f"{missing[:5]}{'...' if len(missing) > 5 else ''}")

    if not parts:
        return pd.DataFrame(columns=["text", "lang"])

    return pd.concat(parts, ignore_index=True)


def get_lang_pools(train_df: pd.DataFrame, thresholds: list = [10, 100, 1000]) -> dict:
    """
    Retourne un dict {seuil: [langues_avec_au_moins_seuil_exemples]}.
    Utile pour choisir la bonne liste selon n_examples requis.
    """
    counts = train_df["lang"].value_counts()
    return {
        t: counts[counts >= t].index.tolist()
        for t in thresholds
    }


# ─────────────────────────────────────────────────────────────────────────────
# POINT D'ENTRÉE — Exécuté quand on importe ou exécute ce fichier
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_df, test_df, ELIGIBLE_LANGS = load_wili2018()
    pools = get_lang_pools(train_df)
    for t, langs in pools.items():
        print(f"  Langues avec ≥{t:5d} exemples : {len(langs)}")
