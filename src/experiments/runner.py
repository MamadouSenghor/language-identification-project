"""
Utilitaires communs à toutes les expériences.

Fournit :
  - compute_metrics()       → accuracy + macro-F1 + rapport par classe
  - truncate_texts()        → troncature propre à N caractères
  - plot_confusion_matrix() → heatmap de la matrice de confusion
  - plot_curve()            → courbe(s) sur un axe continu
  - save_json()             → sauvegarde JSON structurée
  - load_mbert()            → charge MBertLanguageIdentifier depuis le disque
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # backend non-interactif : sauvegarde sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, labels=None):
    """
    Calcule accuracy, macro-F1 et rapport détaillé par classe.

    Args:
        y_true  : liste de labels réels
        y_pred  : liste de labels prédits
        labels  : liste ordonnée des classes (optionnel)

    Returns:
        dict avec accuracy, macro_f1, report (str), per_class (dict)
    """
    y_true = list(y_true)
    y_pred = list(y_pred)

    acc      = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report   = classification_report(y_true, y_pred, zero_division=0)

    if labels is None:
        labels = sorted(set(y_true))

    # F1 par classe calculé sur les tableaux complets (évite l'erreur binary/multiclass)
    from sklearn.metrics import precision_recall_fscore_support
    _, _, f1s, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class = {}
    for i, lang in enumerate(labels):
        idx = [j for j, y in enumerate(y_true) if y == lang]
        yt  = [y_true[j] for j in idx]
        yp  = [y_pred[j] for j in idx]
        per_class[lang] = {
            "accuracy": accuracy_score(yt, yp) if idx else 0.0,
            "f1":       float(f1s[i]),
            "support":  int(supports[i]),
        }

    return {
        "accuracy":  acc,
        "macro_f1":  macro_f1,
        "report":    report,
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Troncature
# ---------------------------------------------------------------------------

def truncate_texts(texts, max_chars):
    """
    Tronque chaque texte à `max_chars` caractères en coupant à la fin
    du dernier mot complet (évite les tokens coupés dans mBERT).

    Args:
        texts     : list ou pd.Series de strings
        max_chars : int ou None (None = texte complet)

    Returns:
        list de strings
    """
    if max_chars is None:
        return list(texts)

    result = []
    for text in texts:
        t = str(text)
        if len(t) <= max_chars:
            result.append(t)
            continue
        cut        = t[:max_chars]
        last_space = cut.rfind(" ")
        if last_space > max_chars // 2:
            cut = cut[:last_space]
        result.append(cut.strip())
    return result


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, labels, title, save_path=None):
    """
    Génère et sauvegarde une heatmap de la matrice de confusion.

    Args:
        y_true    : labels réels
        y_pred    : labels prédits
        labels    : liste ordonnée des classes
        title     : titre du graphique
        save_path : chemin de sauvegarde (optionnel)
    """
    cm    = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    fig, ax = plt.subplots(figsize=(max(5, len(labels)), max(4, len(labels) - 1)))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title, fontsize=12)

    thresh = cm.max() / 2
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    fontsize=8,
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
    return cm_df


def plot_curve(x_vals, y_dict, xlabel, ylabel, title,
               save_path=None, pct_yaxis=True):
    """
    Trace une ou plusieurs courbes sur un axe X commun.

    Args:
        x_vals     : liste de valeurs pour l'axe X (strings ou nombres)
        y_dict     : {"nom_série": [valeurs]} — une courbe par entrée
        xlabel     : label axe X
        ylabel     : label axe Y
        title      : titre
        save_path  : chemin de sauvegarde (optionnel)
        pct_yaxis  : formater l'axe Y en pourcentages
    """
    markers = ["o", "s", "^", "D", "v", "P"]
    colors  = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800", "#00BCD4"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(x_vals))

    for i, (name, vals) in enumerate(y_dict.items()):
        ax.plot(x, vals,
                marker=markers[i % len(markers)],
                color=colors[i % len(colors)],
                linewidth=2.2, markersize=7, label=name)

    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x_vals], rotation=30, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)
    if pct_yaxis:
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.legend()
    ax.grid(True, axis="y", alpha=0.35)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Persistance
# ---------------------------------------------------------------------------

def save_json(data, path):
    """Sauvegarde un dict en JSON (crée les répertoires si nécessaire)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def load_mbert(model_dir):
    """
    Charge un MBertLanguageIdentifier fine-tuné depuis le disque.

    Args:
        model_dir : chemin du dossier (doit contenir mbert_config.json)

    Returns:
        MBertLanguageIdentifier prêt à l'emploi
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from models.transformer_mbert import MBertLanguageIdentifier
    return MBertLanguageIdentifier.load(model_dir)


def train_mbert(X_train, y_train, epochs=3, lr=2e-5, batch_size=32,
                max_length=128, X_val=None, y_val=None):
    """
    Instancie et fine-tune un nouveau MBertLanguageIdentifier.

    Returns:
        (model, history)
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from models.transformer_mbert import MBertLanguageIdentifier

    model = MBertLanguageIdentifier(
        num_labels=len(set(y_train)),
        max_length=max_length,
        batch_size=batch_size,
    )
    history = model.fit(
        X_train, y_train,
        epochs=epochs, lr=lr,
        X_val=X_val, y_val=y_val,
    )
    return model, history
