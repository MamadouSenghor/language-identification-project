"""
Script de noise injection — test de robustesse des modèles d'identification de langue.

Simule les bruits typiques des textes courts (tweets, messages, commentaires) :
    - Substitution de caractères
    - Suppression de caractères
    - Insertion de caractères
    - Échange de caractères adjacents (typos clavier)
    - Suppression de mots
    - Suppression des accents / diacritiques
    - Bruit combiné (réaliste)

Utilisation :
    cd language-identification-project
    python src/noise_injection.py

Résultats sauvegardés dans outputs/robustness/
"""

import os
import sys
import random
import string
import unicodedata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Fonctions de bruit individuelles
# ---------------------------------------------------------------------------

def remove_accents(text: str, rate: float = 1.0) -> str:
    """
    Supprime les accents et diacritiques (é→e, ü→u, ñ→n, à→a…).
    Particulièrement pertinent pour le français, l'espagnol et l'allemand.

    Args:
        text : texte source
        rate : probabilité d'appliquer la transformation (0–1)
    """
    if random.random() >= rate:
        return text
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def char_substitution(text: str, rate: float) -> str:
    """
    Remplace aléatoirement des caractères non-espace par une lettre ASCII minuscule.
    Simule les erreurs de frappe sur clavier.
    """
    chars = list(text)
    for i, c in enumerate(chars):
        if c != " " and random.random() < rate:
            chars[i] = random.choice(string.ascii_lowercase)
    return "".join(chars)


def char_deletion(text: str, rate: float) -> str:
    """
    Supprime aléatoirement des caractères non-espace.
    Simule l'omission de lettres dans les messages informels.
    """
    kept = [c for c in text if c == " " or random.random() >= rate]
    result = "".join(kept).strip()
    return result if result else text   # éviter les textes vides


def char_insertion(text: str, rate: float) -> str:
    """
    Insère aléatoirement des lettres ASCII minuscules après chaque caractère.
    Simule les frappes accidentelles.
    """
    chars = []
    for c in text:
        chars.append(c)
        if c != " " and random.random() < rate:
            chars.append(random.choice(string.ascii_lowercase))
    return "".join(chars)


def char_swap(text: str, rate: float) -> str:
    """
    Échange deux caractères adjacents non-espace avec probabilité `rate`.
    Simule les erreurs de transposition clavier (ex. "teh" → "the").
    """
    chars = list(text)
    i = 0
    while i < len(chars) - 1:
        if chars[i] != " " and chars[i + 1] != " " and random.random() < rate:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2  # éviter de re-swapper le même couple
        else:
            i += 1
    return "".join(chars)


def word_deletion(text: str, rate: float) -> str:
    """
    Supprime aléatoirement des mots entiers.
    Simule les messages tronqués ou incomplets.
    """
    words = text.split()
    if not words:
        return text
    kept = [w for w in words if random.random() >= rate]
    return " ".join(kept) if kept else words[0]   # garder au moins 1 mot


def accent_noise(text: str, rate: float) -> str:
    """
    Supprime les accents avec probabilité `rate` (wrapper pour uniformité).
    """
    return remove_accents(text, rate=rate)


# ---------------------------------------------------------------------------
# Registre des fonctions de bruit
# ---------------------------------------------------------------------------

NOISE_FUNCTIONS = {
    "char_substitution": char_substitution,
    "char_deletion":     char_deletion,
    "char_insertion":    char_insertion,
    "char_swap":         char_swap,
    "word_deletion":     word_deletion,
    "accent_removal":    accent_noise,
}


# ---------------------------------------------------------------------------
# Application du bruit sur un corpus
# ---------------------------------------------------------------------------

def apply_noise(texts, noise_type: str, noise_rate: float, seed: int = 42):
    """
    Applique un type de bruit homogène sur une liste de textes.

    Args:
        texts      : list ou pd.Series de strings
        noise_type : clé dans NOISE_FUNCTIONS
        noise_rate : intensité du bruit (0.0 = aucun, 1.0 = maximum)
        seed       : graine aléatoire pour reproductibilité

    Returns:
        list de strings bruités
    """
    if noise_type not in NOISE_FUNCTIONS:
        raise ValueError(
            f"Type de bruit inconnu : '{noise_type}'. "
            f"Choix disponibles : {list(NOISE_FUNCTIONS)}"
        )
    random.seed(seed)
    fn = NOISE_FUNCTIONS[noise_type]
    return [fn(str(t), noise_rate) for t in texts]


def apply_combined_noise(texts, noise_rate: float, seed: int = 42):
    """
    Applique un mélange réaliste de bruits simulant un tweet ou SMS :
        1. Suppression des accents  (probabilité forte : 2× noise_rate)
        2. Swap de caractères       (probabilité modérée)
        3. Substitution             (probabilité faible)

    Args:
        texts      : list ou pd.Series de strings
        noise_rate : intensité de base (0–1)
        seed       : graine aléatoire

    Returns:
        list de strings bruités
    """
    random.seed(seed)
    results = []
    for text in texts:
        t = str(text)
        t = remove_accents(t, rate=min(noise_rate * 2.0, 1.0))
        t = char_swap(t, rate=noise_rate * 0.5)
        t = char_substitution(t, rate=noise_rate * 0.3)
        results.append(t)
    return results


# ---------------------------------------------------------------------------
# Évaluation de robustesse
# ---------------------------------------------------------------------------

def evaluate_robustness(
    models_dict: dict,
    X_test,
    y_test,
    noise_type: str = "char_substitution",
    noise_rates=None,
    seed: int = 42,
):
    """
    Évalue plusieurs modèles sur des données bruitées à différentes intensités.

    Args:
        models_dict : {"nom_modèle": model_instance, ...}
                      Les modèles doivent exposer model.predict(texts)
        X_test      : pd.Series ou list de textes de test
        y_test      : pd.Series ou list de labels de test
        noise_type  : type de bruit (voir NOISE_FUNCTIONS ou 'combined')
        noise_rates : list de taux de bruit (défaut: [0, 0.05, 0.10, 0.20, 0.30])
        seed        : graine aléatoire

    Returns:
        pd.DataFrame  colonnes: ["noise_rate", <model_name1>, <model_name2>, ...]
    """
    if noise_rates is None:
        noise_rates = [0.0, 0.05, 0.10, 0.20, 0.30]

    X_list = list(X_test)
    y_list = list(y_test)
    results = []

    for rate in noise_rates:
        # Application du bruit
        if noise_type == "combined":
            X_noisy = apply_combined_noise(X_list, rate, seed=seed)
        else:
            X_noisy = apply_noise(X_list, noise_type, rate, seed=seed)

        row = {"noise_rate": rate}
        for model_name, model in models_dict.items():
            y_pred = model.predict(X_noisy)
            acc = accuracy_score(y_list, y_pred)
            row[model_name] = acc
            print(f"  [{model_name:20s}] bruit={rate:5.1%} → acc={acc:.4f}")

        results.append(row)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_robustness_curve(results_df: pd.DataFrame, noise_type: str, save_path=None):
    """
    Trace les courbes d'accuracy en fonction du taux de bruit pour un type donné.
    """
    model_cols = [c for c in results_df.columns if c != "noise_rate"]
    markers = ["o", "s", "^", "D", "v", "P"]

    plt.figure(figsize=(8, 5))
    for i, col in enumerate(model_cols):
        plt.plot(
            results_df["noise_rate"] * 100,
            results_df[col],
            marker=markers[i % len(markers)],
            linewidth=2,
            label=col,
        )

    plt.title(f"Robustesse au bruit : {noise_type}", fontsize=13)
    plt.xlabel("Taux de bruit (%)")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.xticks(results_df["noise_rate"] * 100)
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Graphique sauvegardé : {save_path}")

    plt.show()


def plot_robustness_summary(all_results: dict, models_dict: dict, output_dir: str):
    """
    Graphique en barres : dégradation moyenne de chaque modèle par type de bruit.
    Dégradation = acc(0 %) − acc(taux_max).
    """
    model_names = list(models_dict.keys())
    noise_types = list(all_results.keys())

    degradation = {m: [] for m in model_names}
    for noise_type, df in all_results.items():
        max_rate = df["noise_rate"].max()
        for m in model_names:
            if m not in df.columns:
                degradation[m].append(0.0)
                continue
            acc_clean = df.loc[df["noise_rate"] == 0.0, m].values[0]
            acc_noisy = df.loc[df["noise_rate"] == max_rate, m].values[0]
            degradation[m].append(acc_clean - acc_noisy)

    x = np.arange(len(noise_types))
    width = 0.6 / max(len(model_names), 1)

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (m, vals) in enumerate(degradation.items()):
        offset = (i - (len(model_names) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=m, alpha=0.85)

    ax.set_title(
        "Dégradation de l'accuracy par type de bruit\n"
        "(acc@0 % − acc@taux_max)",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(noise_types, rotation=25, ha="right")
    ax.set_ylabel("Dégradation (points)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.4)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "robustness_summary.png")
    plt.savefig(save_path, dpi=150)
    print(f"\nRésumé global sauvegardé : {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Analyse complète
# ---------------------------------------------------------------------------

def run_full_robustness_analysis(
    models_dict: dict,
    X_test,
    y_test,
    output_dir: str = "outputs/robustness",
    noise_rates=None,
    seed: int = 42,
):
    """
    Lance l'analyse complète : tous types de bruit × tous modèles × tous taux.

    Args:
        models_dict : {"nom": model, ...}
        X_test      : textes de test
        y_test      : labels de test
        output_dir  : répertoire pour les graphiques et CSV
        noise_rates : taux de bruit à tester
        seed        : graine aléatoire

    Returns:
        dict {noise_type: pd.DataFrame}
    """
    if noise_rates is None:
        noise_rates = [0.0, 0.05, 0.10, 0.20, 0.30]

    os.makedirs(output_dir, exist_ok=True)

    noise_types_to_test = list(NOISE_FUNCTIONS.keys()) + ["combined"]
    all_results = {}

    print("=" * 60)
    print("  Analyse de robustesse au bruit")
    print(f"  Modèles : {list(models_dict.keys())}")
    print(f"  Taux    : {noise_rates}")
    print("=" * 60)

    for noise_type in noise_types_to_test:
        print(f"\n--- Type de bruit : {noise_type} ---")
        results_df = evaluate_robustness(
            models_dict,
            X_test,
            y_test,
            noise_type=noise_type,
            noise_rates=noise_rates,
            seed=seed,
        )
        all_results[noise_type] = results_df

        # Sauvegarde CSV
        csv_path = os.path.join(output_dir, f"robustness_{noise_type}.csv")
        results_df.to_csv(csv_path, index=False)

        # Graphique par type de bruit
        plot_path = os.path.join(output_dir, f"robustness_{noise_type}.png")
        plot_robustness_curve(results_df, noise_type, save_path=plot_path)

    # Graphique récapitulatif global
    plot_robustness_summary(all_results, models_dict, output_dir)

    return all_results


# ---------------------------------------------------------------------------
# Exemples de textes bruités (démo)
# ---------------------------------------------------------------------------

DEMO_TEXTS = {
    "fra": [
        "Bonjour, comment allez-vous aujourd'hui ?",
        "Je voudrais réserver une table pour ce soir.",
        "C'est une très bonne idée de sortir se promener.",
    ],
    "eng": [
        "Hello, how are you doing today?",
        "I would like to book a table for tonight.",
        "It's a great idea to go for a walk.",
    ],
    "spa": [
        "Hola, ¿cómo estás hoy?",
        "Me gustaría reservar una mesa para esta noche.",
        "Es una gran idea salir a caminar.",
    ],
    "deu": [
        "Hallo, wie geht es Ihnen heute?",
        "Ich möchte einen Tisch für heute Abend reservieren.",
        "Es ist eine großartige Idee, spazieren zu gehen.",
    ],
}


def demo_noise(noise_type="combined", noise_rate=0.15, seed=42):
    """
    Affiche des exemples de textes avant/après application du bruit.
    Utile pour visualiser rapidement l'effet d'un type de bruit.
    """
    print(f"\n{'='*60}")
    print(f"Démo : {noise_type}  (rate={noise_rate:.0%})")
    print("=" * 60)

    for lang, texts in DEMO_TEXTS.items():
        print(f"\n[{lang.upper()}]")
        for text in texts:
            if noise_type == "combined":
                noisy = apply_combined_noise([text], noise_rate, seed=seed)[0]
            else:
                noisy = apply_noise([text], noise_type, noise_rate, seed=seed)[0]
            print(f"  Original : {text}")
            print(f"  Bruité   : {noisy}")


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    from models.baseline_ngram import NgramLanguageIdentifier
    from models.transformer_mbert import MBertLanguageIdentifier

    TRAIN_PATH    = "data/processed/wili_train_subset.csv"
    TEST_PATH     = "data/processed/wili_test_subset.csv"
    MBERT_DIR     = "models/mbert_finetuned"
    OUTPUT_DIR    = "outputs/robustness"
    NOISE_RATES   = [0.0, 0.05, 0.10, 0.20, 0.30]

    # --- Démo visuelle ---
    demo_noise("combined", noise_rate=0.15)
    demo_noise("accent_removal", noise_rate=1.0)

    # --- Chargement des données ---
    print("\nChargement des données...")
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    X_train = train_df["text"].astype(str)
    y_train = train_df["label"].astype(str)
    X_test  = test_df["text"].astype(str)
    y_test  = test_df["label"].astype(str)

    # --- Baseline N-gram ---
    print("\nEntraînement du baseline N-gram...")
    ngram_model = NgramLanguageIdentifier()
    ngram_model.train(X_train, y_train)

    models_dict = {"N-gram TF-IDF": ngram_model}

    # --- mBERT (si déjà entraîné) ---
    if os.path.exists(MBERT_DIR):
        print("\nChargement du modèle mBERT fine-tuné...")
        mbert_model = MBertLanguageIdentifier.load(MBERT_DIR)
        models_dict["mBERT"] = mbert_model
    else:
        print(
            f"\n[INFO] Modèle mBERT non trouvé dans '{MBERT_DIR}'.\n"
            "       Lancez d'abord : python src/train_transformer.py\n"
            "       L'analyse sera effectuée uniquement sur le baseline.\n"
        )

    # --- Analyse complète ---
    results = run_full_robustness_analysis(
        models_dict,
        X_test,
        y_test,
        output_dir=OUTPUT_DIR,
        noise_rates=NOISE_RATES,
    )

    return results


if __name__ == "__main__":
    main()
