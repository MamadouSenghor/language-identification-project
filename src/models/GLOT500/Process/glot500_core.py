# =============================================================================
# glot500_core.py
# Module partagé par les 4 expériences GLot500
#
# Contient :
#   - Chargement du modèle / tokenizer (avec cache)
#   - Entraînement + évaluation (Trainer HuggingFace)
#   - Bruit artificiel (Exp 2)
#   - Sauvegarde standardisée des résultats (JSON + CSV)
#   - Utilitaires de visualisation communs (matrice de confusion, courbes)
# =============================================================================

import os, json, time, random, warnings
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from torch.utils.data import Dataset as TorchDataset
from sklearn.metrics import (
    accuracy_score, f1_score,
    confusion_matrix, classification_report,
)
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION GLOBALE — modifier ici
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAME    = "cis-lmu/glot500-base"
MODEL_SHORT   = "GLot500"          # Nom court pour les graphiques et sauvegardes
N_EPOCHS      = 3
BATCH_SIZE    = 16                  # Réduire à 8 si OOM
MAX_TOKEN_LEN = 128
LEARNING_RATE = 2e-5
WEIGHT_DECAY  = 0.01
SEED          = 42
RESULTS_DIR   = "results"           # Dossier de sauvegarde commun à toutes les exps
TMP_DIR       = "/tmp/glot500_train"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# TOKENIZER (chargé une seule fois)
# ─────────────────────────────────────────────────────────────────────────────
_TOK = None

def get_tokenizer():
    global _TOK
    if _TOK is None:
        print(f"Chargement tokenizer {MODEL_NAME}...")
        _TOK = AutoTokenizer.from_pretrained(MODEL_NAME)
        print("Tokenizer pret.")
    return _TOK


# ─────────────────────────────────────────────────────────────────────────────
# DATASET PYTORCH
# ─────────────────────────────────────────────────────────────────────────────
class LangDataset(TorchDataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_TOKEN_LEN):
        self.enc = tokenizer(
            texts, truncation=True, padding=True,
            max_length=max_length, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = self.labels[idx]
        return item


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRIQUES
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENTRAÎNEMENT + ÉVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df:  pd.DataFrame,
    langs:    list,
    max_chars: int = 100,
    n_per_lang_train: int = 500,
    n_per_lang_test:  int = 500,
    extra_tag: str = "",
) -> dict:
    """
    Entraîne GLot500 sur train_df et évalue sur test_df.

    Paramètres
    ----------
    train_df          : DataFrame ['text', 'lang']
    test_df           : DataFrame ['text', 'lang']  (peut être bruité)
    langs             : liste des langues à utiliser
    max_chars         : troncature du texte
    n_per_lang_train  : exemples par langue (train)
    n_per_lang_test   : exemples par langue (test)
    extra_tag         : info supplémentaire pour les logs

    Retour
    ------
    dict avec accuracy, f1_macro, per_lang_f1, confusion_matrix, y_true, y_pred
    """
    t0  = time.time()
    tok = get_tokenizer()

    # Sous-ensembles équilibrés
    train_sub = _sample(train_df, langs, n_per_lang_train, max_chars)
    test_sub  = _sample(test_df,  langs, n_per_lang_test,  max_chars)

    # Intersection des langues présentes dans les deux splits
    common = sorted(set(train_sub["lang"]) & set(test_sub["lang"]))
    if len(common) < 2:
        return {"error": f"Moins de 2 langues communes : {common}"}

    train_sub = train_sub[train_sub["lang"].isin(common)].reset_index(drop=True)
    test_sub  = test_sub[test_sub["lang"].isin(common)].reset_index(drop=True)

    le = LabelEncoder().fit(common)
    y_train = le.transform(train_sub["lang"])
    y_test  = le.transform(test_sub["lang"])

    train_ds = LangDataset(train_sub["text"].tolist(), y_train, tok)
    test_ds  = LangDataset(test_sub["text"].tolist(),  y_test,  tok)

    # Modèle
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(common), ignore_mismatched_sizes=True,
    ).to(DEVICE)

    os.makedirs(TMP_DIR, exist_ok=True)
    args = TrainingArguments(
        output_dir=TMP_DIR,
        num_train_epochs=N_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        report_to="none",
        fp16=(DEVICE == "cuda"),
        seed=SEED,
        dataloader_num_workers=0,
        logging_strategy="steps",
        logging_steps=20,
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # Prédictions complètes pour la matrice de confusion
    pred_out  = trainer.predict(test_ds)
    y_pred    = np.argmax(pred_out.predictions, axis=1)
    acc       = float(accuracy_score(y_test, y_pred))
    f1        = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm        = confusion_matrix(y_test, y_pred, labels=list(range(len(common))))
    report    = classification_report(
        y_test, y_pred, target_names=le.classes_, zero_division=0, output_dict=True
    )
    per_lang  = {lang: report[lang]["f1-score"] for lang in le.classes_ if lang in report}

    del model
    torch.cuda.empty_cache()

    return {
        "model":       MODEL_SHORT,
        "accuracy":    acc,
        "f1_macro":    f1,
        "n_train":     len(train_sub),
        "n_test":      len(test_sub),
        "n_langs":     len(common),
        "langs":       common,
        "max_chars":   max_chars,
        "n_per_lang":  n_per_lang_train,
        "per_lang_f1": per_lang,
        "cm":          cm.tolist(),
        "cm_labels":   le.classes_.tolist(),
        "y_true":      y_test.tolist(),
        "y_pred":      y_pred.tolist(),
        "elapsed_s":   round(time.time() - t0, 1),
        "extra_tag":   extra_tag,
    }


def _sample(df, langs, n, max_chars, seed=SEED):
    """Sous-échantillonnage équilibré avec troncature."""
    parts = []
    for lang in langs:
        sub = df[df["lang"] == lang]
        if len(sub) == 0:
            continue
        s = sub.sample(min(n, len(sub)), random_state=seed).copy()
        s["text"] = s["text"].apply(lambda t: _trunc(str(t), max_chars))
        s = s[s["text"].str.strip().str.len() > 0]
        if len(s):
            parts.append(s[["text", "lang"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["text","lang"])


def _trunc(text, n):
    if len(text) <= n:
        return text
    cut = text[:n]
    sp  = cut.rfind(" ")
    return cut[:sp].strip() if sp > n // 2 else cut.strip()


# ─────────────────────────────────────────────────────────────────────────────
# BRUIT ARTIFICIEL (Expérience 2)
# ─────────────────────────────────────────────────────────────────────────────
def apply_noise(text: str, noise_rate: float, seed: int = None) -> str:
    """
    Applique du bruit caractère sur un texte.
    Opérations : insertion, suppression, permutation (noise_rate = fraction de chars modifiés).
    """
    if seed is not None:
        random.seed(seed)
    chars  = list(text)
    n_ops  = max(1, int(len(chars) * noise_rate))
    ops    = ["insert", "delete", "swap"]
    ALPHA  = "abcdefghijklmnopqrstuvwxyz0123456789 "

    for _ in range(n_ops):
        if len(chars) < 2:
            break
        op  = random.choice(ops)
        idx = random.randint(0, len(chars) - 1)
        if op == "insert":
            chars.insert(idx, random.choice(ALPHA))
        elif op == "delete":
            chars.pop(idx)
        elif op == "swap" and idx < len(chars) - 1:
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]

    return "".join(chars)


def add_noise_to_df(df: pd.DataFrame, noise_rate: float) -> pd.DataFrame:
    """Applique apply_noise sur toute la colonne 'text'."""
    noisy = df.copy()
    noisy["text"] = noisy["text"].apply(
        lambda t: apply_noise(t, noise_rate)
    )
    return noisy


# ─────────────────────────────────────────────────────────────────────────────
# SAUVEGARDE STANDARDISÉE
# ─────────────────────────────────────────────────────────────────────────────
def save_results(results: dict, exp_name: str) -> str:
    """
    Sauvegarde les résultats d'une expérience dans RESULTS_DIR.
    Retourne le chemin du fichier JSON.
    Format : results/{MODEL_SHORT}_{exp_name}.json
    """
    path = os.path.join(RESULTS_DIR, f"{MODEL_SHORT}_{exp_name}.json")
    # Convertir les numpy arrays en listes pour la sérialisation JSON
    clean = _json_safe(results)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    print(f"Resultats sauvegardes : {path}")
    return path


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def load_results(exp_name: str) -> dict:
    """Charge les résultats depuis le JSON sauvegardé."""
    path = os.path.join(RESULTS_DIR, f"{MODEL_SHORT}_{exp_name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATIONS COMMUNES
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

C_ACC = "#1565C0"   # bleu foncé
C_F1  = "#E53935"   # rouge
C_BAR = "#42A5F5"   # bleu clair


def plot_confusion_matrix(
    cm, labels,
    title="Matrice de confusion",
    save_path=None,
    max_labels=30,
    figsize=None,
):
    """
    Affiche la matrice de confusion normalisée (recall par ligne).
    Si > max_labels langues, affiche seulement les plus confondues.
    """
    cm  = np.array(cm)
    lbl = list(labels)

    # Limiter si trop de langues → garder les plus confondues (diagonale la + faible)
    if len(lbl) > max_labels:
        diag     = cm.diagonal() / (cm.sum(axis=1) + 1e-9)
        worst_idx = np.argsort(diag)[:max_labels]
        cm  = cm[np.ix_(worst_idx, worst_idx)]
        lbl = [lbl[i] for i in worst_idx]
        title += f" (top-{max_labels} confusions)"

    # Normalisation par ligne (recall)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sum > 0, cm / row_sum, 0)

    fs = figsize or (max(10, len(lbl) * 0.4 + 2), max(8, len(lbl) * 0.4))
    fig, ax = plt.subplots(figsize=fs)
    sns.heatmap(
        cm_norm, ax=ax,
        xticklabels=lbl, yticklabels=lbl,
        annot=(len(lbl) <= 20),
        fmt=".2f" if len(lbl) <= 20 else "",
        cmap="Blues", vmin=0, vmax=1,
        linewidths=0.3 if len(lbl) <= 20 else 0,
        cbar_kws={"label": "Recall (normalisé par ligne)"},
    )
    ax.set_xlabel("Langue prédite", fontsize=10)
    ax.set_ylabel("Langue réelle",  fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    plt.xticks(rotation=45, ha="right", fontsize=max(6, 9 - len(lbl) // 10))
    plt.yticks(rotation=0,  fontsize=max(6, 9 - len(lbl) // 10))
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure sauvegardee : {save_path}")
    plt.show()


def plot_per_lang_f1(
    per_lang_f1: dict,
    title="F1 par langue",
    save_path=None,
    top_n=20,
):
    """Barplot horizontal des F1 par langue (top/bottom)."""
    df = pd.Series(per_lang_f1).sort_values()
    if len(df) > top_n * 2:
        df = pd.concat([df.head(top_n), df.tail(top_n)])
        title += f" (top/bottom {top_n})"

    fig, ax = plt.subplots(figsize=(9, max(5, len(df) * 0.3)))
    colors  = [C_F1 if v < 0.5 else C_BAR for v in df.values]
    ax.barh(df.index, df.values * 100, color=colors, edgecolor="white", height=0.7)
    ax.axvline(x=df.mean() * 100, color="gray", linestyle="--", lw=1.2, label="Moyenne")
    ax.set_xlabel("F1-score (%)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 105)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure sauvegardee : {save_path}")
    plt.show()


def plot_degradation_curve(
    x_vals, acc_vals, f1_vals,
    xlabel="Niveau de bruit (%)",
    title="Courbe de dégradation",
    save_path=None,
    x_labels=None,
):
    """Courbe Accuracy + F1 en fonction d'un paramètre variable."""
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = list(range(len(x_vals)))

    ax.plot(xs, [v * 100 for v in acc_vals], "o-",
            color=C_ACC, lw=2.5, ms=9, label="Accuracy")
    ax.plot(xs, [v * 100 for v in f1_vals],  "s--",
            color=C_F1,  lw=2,   ms=8, label="F1-macro")

    for xi, (a, f) in zip(xs, zip(acc_vals, f1_vals)):
        ax.annotate(f"{a*100:.1f}", (xi, a*100),
                    textcoords="offset points", xytext=(0,  8),
                    ha="center", fontsize=9, color=C_ACC, fontweight="bold")
        ax.annotate(f"{f*100:.1f}", (xi, f*100),
                    textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=9, color=C_F1)

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels if x_labels else [str(v) for v in x_vals], fontsize=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(fontsize=10)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure sauvegardee : {save_path}")
    plt.show()


def plot_multi_curves(
    results_dict: dict,
    x_key: str,
    y_key: str = "accuracy",
    group_key: str = None,
    xlabel: str = "",
    ylabel: str = "Score (%)",
    title: str = "",
    save_path: str = None,
    log_x: bool = False,
):
    """
    Courbes multiples depuis une liste de résultats.
    results_dict : {group_label: [{x_key: val, y_key: val, ...}]}
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = plt.cm.Set1(np.linspace(0, 0.85, max(len(results_dict), 1)))
    markers = ["o", "s", "^", "D", "v"]

    for i, (label, rows) in enumerate(results_dict.items()):
        df_  = pd.DataFrame(rows).sort_values(x_key)
        xs   = df_[x_key].tolist()
        ys   = (df_[y_key] * 100).tolist()
        ax.plot(xs, ys, markers[i % 5] + "-",
                color=colors[i], lw=2.2, ms=8, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y),
                        textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=colors[i])

    if log_x:
        ax.set_xscale("log")
        all_xs = [r[x_key] for rows in results_dict.values() for r in rows]
        ticks  = sorted(set(int(v) for v in all_xs if v > 0))
        ax.set_xticks(ticks)
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(fontsize=9)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure sauvegardee : {save_path}")
    plt.show()


def summary_table(results_list: list, cols=None) -> pd.DataFrame:
    """Retourne un DataFrame lisible depuis une liste de dicts de résultats."""
    if cols is None:
        cols = ["model", "extra_tag", "n_langs", "n_per_lang", "max_chars",
                "accuracy", "f1_macro", "n_train", "n_test", "elapsed_s"]
    rows = []
    for r in results_list:
        row = {c: r.get(c, "") for c in cols}
        if "accuracy" in row:
            row["accuracy"] = round(float(row["accuracy"]) * 100, 2)
        if "f1_macro" in row:
            row["f1_macro"] = round(float(row["f1_macro"]) * 100, 2)
        rows.append(row)
    return pd.DataFrame(rows)
