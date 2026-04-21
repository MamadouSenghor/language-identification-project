"""
Évaluation de la robustesse des modèles selon la longueur du texte.

Principe : les textes du jeu de test (min ~140 chars) sont tronqués à des
longueurs croissantes pour simuler des textes courts (tweets, SMS, fragments).

Longueurs testées : 10, 20, 30, 50, 75, 100, 150, 200 caractères + texte complet

Produit :
  - outputs/length_eval/length_accuracy.csv
  - outputs/length_eval/length_accuracy_curve.png
  - outputs/length_eval/length_accuracy_by_lang.png
  - outputs/length_eval/length_heatmap.png
  - outputs/length_eval/length_report.txt

Utilisation :
    cd language-identification-project
    python src/evaluate_text_length.py
"""

import os
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRAIN_PATH   = "data/processed/wili_train_subset.csv"
TEST_PATH    = "data/processed/wili_test_subset.csv"
MBERT_DIR    = "models/mbert_finetuned"
OUTPUT_DIR   = "outputs/length_eval"

TEXT_LENGTHS = [10, 20, 30, 50, 75, 100, 150, 200, None]  # None = texte complet
LANGUAGES    = ["deu", "eng", "fra", "spa"]


# ---------------------------------------------------------------------------
# Troncature
# ---------------------------------------------------------------------------

def truncate_texts(texts, max_chars):
    """
    Tronque chaque texte à `max_chars` caractères.
    Si max_chars est None, retourne les textes tels quels (texte complet).

    Troncature propre : coupe à la fin du dernier mot complet pour éviter
    les tokens coupés en plein milieu (ex. "comm" → token inconnu).
    """
    if max_chars is None:
        return list(texts)

    result = []
    for text in texts:
        t = str(text)
        if len(t) <= max_chars:
            result.append(t)
        else:
            cut = t[:max_chars]
            # Reculer jusqu'au dernier espace pour ne pas couper un mot
            last_space = cut.rfind(" ")
            if last_space > max_chars // 2:   # garder au moins la moitié
                cut = cut[:last_space]
            result.append(cut.strip())
    return result


def label_for_length(max_chars):
    """Retourne un label lisible pour l'axe X des graphiques."""
    return "Complet" if max_chars is None else f"{max_chars} c."


# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------

def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    X_train = train_df["text"].astype(str)
    y_train = train_df["label"].astype(str)
    X_test  = test_df["text"].astype(str)
    y_test  = test_df["label"].astype(str)

    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# Évaluation principale
# ---------------------------------------------------------------------------

def evaluate_length(models_dict, X_test, y_test, lengths=TEXT_LENGTHS):
    """
    Évalue chaque modèle sur des textes tronqués à chaque longueur.

    Args:
        models_dict : {"nom": model}  — models exposent .predict(texts)
        X_test      : pd.Series de textes
        y_test      : pd.Series de labels
        lengths     : liste de longueurs (None = texte complet)

    Returns:
        results_df  : DataFrame  colonnes ["length_label", <model>, ...]
        perclass_df : dict {"model": DataFrame (length_label × langue)}
    """
    y_list = list(y_test)
    rows   = []
    # Détails par langue : {model_name: {lang: [acc par longueur]}}
    perclass = {m: {lang: [] for lang in LANGUAGES} for m in models_dict}

    for max_chars in lengths:
        lbl     = label_for_length(max_chars)
        X_trunc = truncate_texts(list(X_test), max_chars)
        row     = {"length_label": lbl, "max_chars": max_chars if max_chars else 99999}

        for model_name, model in models_dict.items():
            y_pred = list(model.predict(X_trunc))
            acc    = accuracy_score(y_list, y_pred)
            row[model_name] = acc

            # Accuracy par langue
            for lang in LANGUAGES:
                idx      = [i for i, y in enumerate(y_list) if y == lang]
                y_true_l = [y_list[i] for i in idx]
                y_pred_l = [y_pred[i] for i in idx]
                lang_acc = accuracy_score(y_true_l, y_pred_l) if y_true_l else 0.0
                perclass[model_name][lang].append(lang_acc)

        rows.append(row)
        print(f"  [{lbl:>8}]  " +
              "  ".join(f"{m}: {row[m]:.4f}" for m in models_dict))

    results_df = pd.DataFrame(rows)

    # Construire un DataFrame par-langue par modèle
    length_labels = [label_for_length(l) for l in lengths]
    perclass_dfs  = {}
    for model_name in models_dict:
        df = pd.DataFrame(perclass[model_name], index=length_labels)
        perclass_dfs[model_name] = df

    return results_df, perclass_dfs


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_accuracy_curve(results_df, output_dir):
    """
    Courbe globale : accuracy vs longueur pour chaque modèle.
    """
    model_cols = [c for c in results_df.columns
                  if c not in ("length_label", "max_chars")]
    markers    = ["o", "s", "^", "D", "v"]
    colors     = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]

    fig, ax = plt.subplots(figsize=(10, 5))

    x = range(len(results_df))
    for i, col in enumerate(model_cols):
        ax.plot(
            x, results_df[col],
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            linewidth=2.2,
            markersize=7,
            label=col,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["length_label"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Longueur maximale du texte")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy selon la longueur du texte", fontsize=13)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.35)
    ax.axvline(x=results_df.index[results_df["length_label"] == "Complet"][0],
               color="gray", linestyle="--", linewidth=1, alpha=0.6,
               label="_Texte complet")
    plt.tight_layout()

    path = os.path.join(output_dir, "length_accuracy_curve.png")
    plt.savefig(path, dpi=150)
    print(f"  Courbe globale → {path}")
    plt.show()


def plot_per_language(perclass_dfs, results_df, output_dir):
    """
    Grille 2×2 : une courbe par langue, toutes les longueurs, tous les modèles.
    """
    model_names = list(perclass_dfs.keys())
    colors      = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
    markers     = ["o", "s", "^", "D"]
    x_labels    = results_df["length_label"].tolist()
    x           = range(len(x_labels))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    axes_flat = axes.flatten()

    for idx, lang in enumerate(LANGUAGES):
        ax = axes_flat[idx]
        for j, model_name in enumerate(model_names):
            vals = perclass_dfs[model_name][lang].tolist()
            ax.plot(x, vals,
                    marker=markers[j % len(markers)],
                    color=colors[j % len(colors)],
                    linewidth=2,
                    markersize=6,
                    label=model_name)

        ax.set_title(f"Langue : {lang.upper()}", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.grid(True, axis="y", alpha=0.35)
        if idx == 0:
            ax.legend(fontsize=9)

    fig.supylabel("Accuracy", fontsize=11)
    fig.suptitle("Accuracy par langue selon la longueur du texte", fontsize=13)
    plt.tight_layout()

    path = os.path.join(output_dir, "length_accuracy_by_lang.png")
    plt.savefig(path, dpi=150)
    print(f"  Courbes par langue → {path}")
    plt.show()


def plot_heatmap(perclass_dfs, output_dir):
    """
    Heatmap : (longueur × langue) pour chaque modèle — côte à côte.
    """
    model_names = list(perclass_dfs.keys())
    n_models    = len(model_names)

    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, model_name in zip(axes, model_names):
        df   = perclass_dfs[model_name]   # index=longueur, cols=langue
        data = df.values                  # shape (n_lengths, n_langs)

        im = ax.imshow(data, aspect="auto", cmap="RdYlGn",
                       vmin=0.5, vmax=1.0, origin="upper")
        plt.colorbar(im, ax=ax, format="%.0f%%",
                     ticks=np.arange(0.5, 1.01, 0.1))

        ax.set_xticks(range(len(LANGUAGES)))
        ax.set_xticklabels([l.upper() for l in LANGUAGES])
        ax.set_yticks(range(len(df.index)))
        ax.set_yticklabels(df.index)
        ax.set_title(model_name, fontsize=11, fontweight="bold")

        # Annoter chaque cellule
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                        fontsize=8,
                        color="white" if val < 0.75 else "black")

    fig.suptitle("Heatmap accuracy — longueur × langue", fontsize=13)
    plt.tight_layout()

    path = os.path.join(output_dir, "length_heatmap.png")
    plt.savefig(path, dpi=150)
    print(f"  Heatmap → {path}")
    plt.show()


# ---------------------------------------------------------------------------
# Rapport texte
# ---------------------------------------------------------------------------

def write_report(results_df, perclass_dfs, output_dir):
    """
    Génère un rapport .txt synthétique avec les chiffres clés.
    """
    model_cols = [c for c in results_df.columns
                  if c not in ("length_label", "max_chars")]

    lines = []
    lines.append("=" * 70)
    lines.append("  RAPPORT — Accuracy selon la longueur du texte")
    lines.append("=" * 70)

    # Tableau global
    lines.append("\n--- Accuracy globale ---\n")
    header = f"{'Longueur':>10}" + "".join(f"  {m:>20}" for m in model_cols)
    lines.append(header)
    lines.append("-" * len(header))
    for _, row in results_df.iterrows():
        line = f"{row['length_label']:>10}"
        for m in model_cols:
            line += f"  {row[m]:>19.4f}"
        lines.append(line)

    # Point de saturation (longueur à partir de laquelle l'acc > 95 %)
    lines.append("\n--- Longueur de saturation (acc ≥ 95 %) ---\n")
    for m in model_cols:
        sat = results_df[results_df[m] >= 0.95]["length_label"].values
        if len(sat):
            lines.append(f"  {m}: première longueur ≥ 95 % → {sat[0]}")
        else:
            lines.append(f"  {m}: n'atteint jamais 95 %")

    # Dégradation à 10 chars vs texte complet
    lines.append("\n--- Dégradation (texte complet → 10 caractères) ---\n")
    row_full = results_df[results_df["length_label"] == "Complet"].iloc[0]
    row_10   = results_df[results_df["length_label"] == "10 c."].iloc[0]
    for m in model_cols:
        delta = row_full[m] - row_10[m]
        lines.append(f"  {m}: {row_full[m]:.4f} → {row_10[m]:.4f}  (−{delta:.4f})")

    # Tableau par langue pour chaque modèle
    for model_name, df in perclass_dfs.items():
        lines.append(f"\n--- Accuracy par langue — {model_name} ---\n")
        header = f"{'Longueur':>10}" + "".join(f"  {l.upper():>8}" for l in LANGUAGES)
        lines.append(header)
        lines.append("-" * len(header))
        for lbl, row in df.iterrows():
            line = f"{lbl:>10}" + "".join(f"  {row[l]:>8.4f}" for l in LANGUAGES)
            lines.append(line)

    report = "\n".join(lines)
    path   = os.path.join(output_dir, "length_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"  Rapport texte → {path}")
    print("\n" + report)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    from models.baseline_ngram import NgramLanguageIdentifier
    from models.transformer_mbert import MBertLanguageIdentifier

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Évaluation selon la longueur du texte")
    print(f"  Longueurs : {[label_for_length(l) for l in TEXT_LENGTHS]}")
    print("=" * 60)

    # --- Données ---
    print("\nChargement des données...")
    X_train, y_train, X_test, y_test = load_data()
    print(f"  Train : {len(X_train)}  |  Test : {len(X_test)}")

    # --- Modèle N-gram ---
    print("\nEntraînement du baseline N-gram...")
    ngram = NgramLanguageIdentifier()
    ngram.train(X_train, y_train)

    models_dict = {"N-gram TF-IDF": ngram}

    # --- mBERT ---
    if os.path.exists(MBERT_DIR):
        print(f"\nChargement de mBERT depuis '{MBERT_DIR}'...")
        mbert = MBertLanguageIdentifier.load(MBERT_DIR)
        models_dict["mBERT"] = mbert
    else:
        print(
            f"\n[INFO] mBERT non trouvé dans '{MBERT_DIR}'.\n"
            "       L'évaluation portera uniquement sur le baseline N-gram.\n"
            "       Lancez d'abord : python src/train_transformer.py\n"
        )

    # --- Évaluation ---
    print("\nÉvaluation en cours...\n")
    results_df, perclass_dfs = evaluate_length(models_dict, X_test, y_test)

    # --- Sauvegarde CSV ---
    csv_path = os.path.join(OUTPUT_DIR, "length_accuracy.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\n  CSV → {csv_path}")

    # --- Graphiques ---
    print("\nGénération des graphiques...")
    plot_accuracy_curve(results_df, OUTPUT_DIR)
    plot_per_language(perclass_dfs, results_df, OUTPUT_DIR)
    plot_heatmap(perclass_dfs, OUTPUT_DIR)

    # --- Rapport ---
    print("\nRédaction du rapport...")
    write_report(results_df, perclass_dfs, OUTPUT_DIR)

    print("\nTerminé. Résultats dans :", OUTPUT_DIR)
    return results_df, perclass_dfs


if __name__ == "__main__":
    main()
