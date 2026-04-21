"""
Fonctions utilitaires de bruit pour l'évaluation de robustesse en LID.

Types de bruit supportés :
    - char_substitution
    - char_deletion
    - char_insertion
    - char_swap
    - word_deletion
    - accent_removal
    - combined

Ce module ne lance aucune expérience par lui-même.
Il est conçu pour être importé depuis les notebooks ou scripts d'expériences.
"""

from __future__ import annotations

import random
import string
import unicodedata
from typing import Callable, Iterable


ASCII_ALPHABET = list(string.ascii_lowercase)


# ---------------------------------------------------------------------------
# Fonctions de bruit élémentaires
# ---------------------------------------------------------------------------

def remove_accents(text: str, rate: float = 1.0) -> str:
    """
    Supprime les accents et diacritiques avec une certaine probabilité.
    """
    if not isinstance(text, str) or not text:
        return text

    if random.random() >= rate:
        return text

    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def char_substitution(text: str, rate: float) -> str:
    """
    Remplace aléatoirement des caractères non-espace par des lettres ASCII.
    """
    if not isinstance(text, str) or not text:
        return text

    chars = list(text)
    for i, c in enumerate(chars):
        if c != " " and random.random() < rate:
            chars[i] = random.choice(ASCII_ALPHABET)
    return "".join(chars)


def char_deletion(text: str, rate: float) -> str:
    """
    Supprime aléatoirement des caractères non-espace.
    """
    if not isinstance(text, str) or not text:
        return text

    kept = [c for c in text if c == " " or random.random() >= rate]
    result = "".join(kept).strip()

    # éviter un texte vide
    return result if result else text


def char_insertion(text: str, rate: float) -> str:
    """
    Insère aléatoirement des lettres ASCII après certains caractères.
    """
    if not isinstance(text, str) or not text:
        return text

    chars = []
    for c in text:
        chars.append(c)
        if c != " " and random.random() < rate:
            chars.append(random.choice(ASCII_ALPHABET))
    return "".join(chars)


def char_swap(text: str, rate: float) -> str:
    """
    Échange deux caractères adjacents non-espace.
    """
    if not isinstance(text, str) or len(text) <= 1:
        return text

    chars = list(text)
    i = 0
    while i < len(chars) - 1:
        if chars[i] != " " and chars[i + 1] != " " and random.random() < rate:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2
        else:
            i += 1
    return "".join(chars)


def word_deletion(text: str, rate: float) -> str:
    """
    Supprime aléatoirement des mots entiers.
    """
    if not isinstance(text, str) or not text:
        return text

    words = text.split()
    if not words:
        return text

    kept = [w for w in words if random.random() >= rate]
    return " ".join(kept) if kept else words[0]


def accent_noise(text: str, rate: float) -> str:
    """
    Wrapper uniforme pour la suppression d'accents.
    """
    return remove_accents(text, rate=rate)


# ---------------------------------------------------------------------------
# Registre des fonctions de bruit
# ---------------------------------------------------------------------------

NOISE_FUNCTIONS: dict[str, Callable[[str, float], str]] = {
    "char_substitution": char_substitution,
    "char_deletion": char_deletion,
    "char_insertion": char_insertion,
    "char_swap": char_swap,
    "word_deletion": word_deletion,
    "accent_removal": accent_noise,
}


# ---------------------------------------------------------------------------
# Application du bruit
# ---------------------------------------------------------------------------

def apply_noise(
    texts: Iterable[str],
    noise_type: str,
    noise_rate: float,
    seed: int = 42,
) -> list[str]:
    """
    Applique un type de bruit homogène à une liste de textes.
    """
    if noise_type not in NOISE_FUNCTIONS:
        raise ValueError(
            f"Type de bruit inconnu : '{noise_type}'. "
            f"Choix disponibles : {list(NOISE_FUNCTIONS.keys())}"
        )

    random.seed(seed)
    fn = NOISE_FUNCTIONS[noise_type]
    return [fn(str(text), noise_rate) for text in texts]


def apply_combined_noise(
    texts: Iterable[str],
    noise_rate: float,
    seed: int = 42,
) -> list[str]:
    """
    Applique un bruit combiné plus réaliste.

    Ordre :
        1. suppression des accents
        2. swap de caractères
        3. substitution de caractères
    """
    random.seed(seed)
    results: list[str] = []

    for text in texts:
        t = str(text)
        t = remove_accents(t, rate=min(noise_rate * 2.0, 1.0))
        t = char_swap(t, rate=noise_rate * 0.5)
        t = char_substitution(t, rate=noise_rate * 0.3)
        results.append(t)

    return results


def apply_noise_to_texts(
    texts: Iterable[str],
    noise_type: str,
    noise_rate: float,
    seed: int = 42,
) -> list[str]:
    """
    Interface unique pour appliquer soit un bruit simple, soit le bruit combiné.
    """
    if noise_type == "combined":
        return apply_combined_noise(texts, noise_rate=noise_rate, seed=seed)

    return apply_noise(
        texts=texts,
        noise_type=noise_type,
        noise_rate=noise_rate,
        seed=seed,
    )