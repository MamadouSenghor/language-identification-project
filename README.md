# Détection automatique de la langue

**Projet – Traitement automatique des langues naturelles (IFT714)**

**Groupe 4**

- Mamadou Senghor — senm1912
- Mamadou Mountaha M Ndoye — ndom2748
- Fatou Thiam — thif3006
- Maty Seck Mboup — mbom2903

Université de Sherbrooke  
Hiver 2026

## Description du projet

Ce projet vise à développer un système de détection automatique de la langue pour des textes courts.

La détection de langue est une tâche fondamentale dans les pipelines de traitement automatique des langues (NLP). Elle consiste à identifier automatiquement la langue dans laquelle un texte est écrit.

Cette étape est cruciale pour de nombreuses applications :

- traduction automatique
- analyse de sentiments
- recherche d'information multilingue
- assistants conversationnels
- filtrage et modération de contenu

Les textes courts (tweets, commentaires, messages) représentent un défi particulier car ils contiennent peu d'information linguistique.

Dans ce projet, nous comparons différentes approches pour la détection de langue, notamment :

- un baseline basé sur des n-grammes de caractères
- des modèles multilingues pré-entraînés

## Datasets

Nous utilisons plusieurs datasets pour nos expériences :

**1. WiLI-2018** (Wikipedia Language Identification Dataset)

- Source : https://huggingface.co/datasets/MartinThoma/wili_2018
- 235 000 textes en plus de 200 langues
- Extraits de Wikipédia

**2. AFRI** (African Languages Dataset)

- Données en domaines variés
- Diversité linguistique africaine

**Variantes de données utilisées selon les expériences :**

- **Expérience 1 (Baseline)** : 20 langues (français, anglais, espagnol, allemand)
- **Expérience 2 (Baseline bruitée)** : même ensemble avec ajout de bruit synthétique
- **Expérience 3 (Basse ressource)** : sous-ensembles réduits (10, 50, 100, 200, 500 exemples)
- **Expérience 4 (Domaine social)** : données AFRI avec textes de réseaux sociaux
- **Expérience 5 (Cross-domain)** : WiLI-2018 avec variantes de nettoyage
- **Expérience 6** : Ensemble complet WiLI pour évaluation à grande échelle

## Structure du projet

```
language-identification-project/
├── data/
│   ├── raw/
│   │   └── wili_2018/
│   └── processed/
│       ├── wili_train_subset.csv
│       ├── wili_test_subset.csv
│       ├── afri_train_subset.csv
│       ├── afri_test_subset.csv
│       ├── wili_clean_exp1_train_subset.csv
│       ├── wili_clean_exp1_test_subset.csv
│       └── [autres variantes pour expériences]
│
├── notebooks/
│   ├── 01_explore_data.ipynb
│   ├── 02_baseline_wili.ipynb
│   ├── 03_baseline_wili_noise.ipynb
│   ├── 03_in_domain_social.ipynb
│   ├── 04_low_resource.ipynb
│   ├── 05_cross_domain.ipynb
│   └── baseline_experiments.ipynb
│
├── src/
│   ├── config.py
│   ├── load_data.py
│   ├── preprocess.py
│   ├── train_baseline.py
│   ├── evaluate.py
│   ├── experiments/
│   │   └── exp1_clean.py
│   ├── models/
│   │   └── baseline_ngram.py
│   └── utils/
│       ├── logging.py
│       └── noise.py
│
├── results/
│   ├── baseline/
│   ├── noise_robustness/
│   ├── in_domain/
│   ├── low_resource/
│   └── cross_domain/
│
├── reports/
│
├── requirements.txt
└── README.md
```

## Installation

**1. Cloner le projet**

```bash
git clone https://github.com/MamadouSenghor/language-identification-project.git
cd language-identification-project
```

**2. Créer un environnement virtuel**

```bash
python -m venv venv
```

**3. Activer l'environnement**

Windows :
```bash
venv\Scripts\activate
```

Linux / Mac :
```bash
source venv/bin/activate
```

**4. Installer les dépendances**

```bash
pip install -r requirements.txt
```

**Dépendances principales :** pandas, numpy, scikit-learn, datasets, matplotlib, jupyter, transformers, torch

**Google Colab**

1. Ouvrir Google Colab
2. Charger un notebook depuis le dépôt GitHub
3. Exécuter les cellules dans l'ordre

Ou préparer manuellement l'environnement Colab :

```bash
!git clone https://github.com/MamadouSenghor/language-identification-project.git
%cd language-identification-project
!pip install -r requirements.txt
```

## Préparation des données et exécution

Contrairement à l'exécution via scripts Python, toutes les expériences sont exécutées directement à partir des **notebooks Jupyter**. Chaque notebook gère le chargement, la préparation et le traitement des données pour son expérience spécifique.

**Modules utilitaires disponibles** (utilisés par les notebooks) :
- `src/load_data.py` — Fonctions pour charger les datasets depuis HuggingFace
- `src/preprocess.py` — Fonctions de nettoyage et prétraitement des textes
- `src/config.py` — Configuration centralisée

**Exécution des expériences :**

Ouvrez et exécutez le notebook correspondant à votre expérience :

- **`01_explore_data.ipynb`** — Exploration initiale des données
- **`02_baseline_wili.ipynb`** — Baseline sur WiLI-2018
- **`03_baseline_wili_noise.ipynb`** — Test de robustesse au bruit
- **`03_in_domain_social.ipynb`** — Évaluation sur domaine social (AFRI)
- **`04_low_resource.ipynb`** — Apprentissage avec données limitées
- **`05_cross_domain.ipynb`** — Évaluation cross-domain

## Modèle

**Baseline - TF-IDF + Régression Logistique**

Approche commune à toutes les expériences :
- Vectorisation : TF-IDF sur n-grammes de caractères (1-3)
- Classificateur : Régression Logistique
- Les n-grammes capturent les motifs orthographiques spécifiques à chaque langue

### Résultats expérimentaux

Les résultats de chaque expérience sont sauvegardés automatiquement dans `results/` organisés par type :

```
results/
├── baseline/           # Expérience 1 : Baseline WiLI-2018
├── noise_robustness/   # Expérience 2 : Robustesse au bruit
├── in_domain/          # Expérience 4 : Domaine social (AFRI)
├── low_resource/       # Expérience 3 : Basse ressource
└── cross_domain/       # Expérience 5 : Cross-domain
```

Chaque dossier contient :
- `*_summary.json` — métriques globales (accuracy, precision, recall, F1)
- `*_confusion_matrix.csv` — matrice de confusion
- `*_top_confusions.csv` — paires de langues les plus confondues
- `*_predictions.csv` — prédictions détaillées (le cas échéant)

## Expérimentations

Tous les expériences sont exécutées via des **notebooks Jupyter** dédiés. Chaque notebook est indépendant et contient l'ensemble du pipeline pour une expérience donnée.

### Architecture des notebooks

| Notebook | Description | Données | Objectif |
|----------|-------------|---------|----------|
| `01_explore_data.ipynb` | Exploration des données | WiLI-2018 + AFRI | Analyse descriptive et visualisation |
| `02_baseline_wili.ipynb` | Baseline référence | WiLI-2018 (20 langues) | TF-IDF + Régression logistique |
| `03_baseline_wili_noise.ipynb` | Robustesse au bruit | WiLI-2018 + bruit synthétique | Évaluer l'impact du bruit |
| `03_in_domain_social.ipynb` | Domaine social | AFRI (textes réseaux sociaux) | Performance sur données hors-domaine |
| `04_low_resource.ipynb` | Basse ressource | WiLI-2018 (10-500 exemples) | Apprentissage avec données limitées |
| `05_cross_domain.ipynb` | Cross-domain | WiLI-2018 (variantes nettoyage) | Transfert entre domaines |
| `baseline_experiments.ipynb` | Synthèse complète | Tous les résultats | Comparaison et analyse finale |

### Utilisation

Pour exécuter une expérience :

1. Ouvrir le notebook Jupyter correspondant :
   ```bash
   jupyter notebook notebooks/02_baseline_wili.ipynb
   ```

2. Exécuter les cellules dans l'ordre (Shift + Enter)

3. Les résultats sont sauvegardés automatiquement dans `results/{experiment}/`

### Résultats produits par chaque notebook

Tous les notebooks sauvegardent leurs résultats dans le dossier `results/{experiment}/` :
- `*_summary.json` — métriques globales (accuracy, precision, recall, F1)
- `*_confusion_matrix.csv` — matrice de confusion
- `*_top_confusions.csv` — paires de langues les plus confondues
- `*_predictions.csv` — prédictions détaillées (optionnel)

## Métriques d'évaluation

Les performances sont évaluées avec :

- **Accuracy** — proportion de prédictions correctes
- **Precision** — proportion de langues correctement identifiées parmi celles prédites
- **Recall** — proportion de langues correctement identifiées parmi celles réelles
- **F1-score** — moyenne harmonique entre précision et recall
- **Confusion matrix** — matrice montrant les confusions entre paires de langues

## Modules utilitaires

- `src/config.py` — Configuration centralisée du projet
- `src/load_data.py` — Chargement et téléchargement des datasets
- `src/preprocess.py` — Nettoyage et prétraitement des textes
- `src/evaluate.py` — Métriques et évaluation
- `src/utils/noise.py` — Génération de bruit synthétique
- `src/utils/logging.py` — Utilitaires de journalisation

## Travaux futurs

Les prochaines étapes du projet incluent :

- Tester davantage de langues et de domaines
- Comparer avec des modèles multilingues pré-entraînés (mBERT, XLM-RoBERTa)
- Implémenter des approches d'apprentissage en basse ressource (few-shot, transfer learning)
- Analyser les erreurs systématiques par paires de langues
- Évaluer sur des textes réels bruités (orthographe, codes-mélange)
- Explorer l'adaptation de domaine (domain adaptation techniques)

## Références

- Joulin et al., 2017. Bag of Tricks for Efficient Text Classification. https://aclanthology.org/E17-2068/

- Pires et al., 2019. How Multilingual is Multilingual BERT. https://arxiv.org/abs/1906.01502

- Thoma, 2018. WiLI-2018 Dataset. https://zenodo.org/record/841984

## Licence

Projet académique réalisé dans le cadre du cours :

**IFT714 — Traitement automatique des langues naturelles**

Université de Sherbrooke
