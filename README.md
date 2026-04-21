Détection automatique de la langue
Projet – Traitement automatique des langues naturelles (IFT714)

Groupe 4

Mamadou Senghor — senm1912

Mamadou Mountaha M Ndoye — ndom2748

Fatou Thiam — thif3006

Maty Seck Mboup — mbom2903

Université de Sherbrooke
Hiver 2026

Description du projet

Ce projet vise à développer un système de détection automatique de la langue pour des textes courts.

La détection de langue est une tâche fondamentale dans les pipelines de traitement automatique des langues (NLP). Elle consiste à identifier automatiquement la langue dans laquelle un texte est écrit.

Cette étape est cruciale pour de nombreuses applications :

traduction automatique

analyse de sentiments

recherche d'information multilingue

assistants conversationnels

filtrage et modération de contenu

Les textes courts (tweets, commentaires, messages) représentent un défi particulier car ils contiennent peu d’information linguistique.

Dans ce projet, nous comparons différentes approches pour la détection de langue, notamment :

un baseline basé sur des n-grammes de caractères

des modèles multilingues pré-entraînés

Dataset

Nous utilisons le dataset WiLI-2018 (Wikipedia Language Identification Dataset).

Dataset HuggingFace :

https://huggingface.co/datasets/MartinThoma/wili_2018

Caractéristiques :

plus de 200 langues

235 000 textes

extraits de Wikipédia

utilisé dans plusieurs travaux de recherche sur l’identification de langue

Pour nos expériences initiales, nous utilisons un sous-ensemble de 4 langues :

français (fra)

anglais (eng)

espagnol (spa)

allemand (deu)

Chaque langue contient environ 500 exemples.

Structure du projet
language-identification-project
│
├── data
│   ├── raw
│   └── processed
│
├── notebooks
│   └── baseline_experiments.ipynb
│
├── src
│   ├── load_data.py
│   ├── train_baseline.py
│   └── models
│       └── baseline_ngram.py
│
├── results
│
├── reports
│
├── requirements.txt
└── README.md
Installation
1. Cloner le projet
git clone https://github.com/MamadouSenghor/language-identification-project.git
cd language-identification-project
2. Créer un environnement virtuel
python -m venv venv
3. Activer l’environnement
Windows
venv\Scripts\activate
Linux / Mac
source venv/bin/activate
4. Installer les dépendances
pip install -r requirements.txt

Google Colab
1. Ouvrir Google Colab.
2. Charger le notebook `notebooks/colab_setup.ipynb` depuis le dépôt GitHub ou depuis ce projet.
3. Exécuter les cellules dans l'ordre.

Si vous préférez préparer manuellement l'environnement Colab, utilisez :

```bash
!git clone https://github.com/MamadouSenghor/language-identification-project.git
%cd language-identification-project
!pip install -r requirements.txt
```

Préparation des données

Le script suivant télécharge et prépare le dataset WiLI :

python src/load_data.py

Ce script :

télécharge le dataset depuis HuggingFace

extrait un sous-ensemble de langues

sauvegarde les données dans :

data/processed/wili_train_subset.csv
data/processed/wili_test_subset.csv
Baseline

Nous implémentons un modèle baseline basé sur :

TF-IDF de n-grammes de caractères + Régression logistique

Les n-grammes de caractères capturent les motifs orthographiques spécifiques à chaque langue.

Entraîner le modèle baseline
python src/train_baseline.py

Le script :

charge les données

entraîne le modèle

évalue les performances

Les résultats sont sauvegardés dans :

results/baseline_results.txt
results/baseline_confusion_matrix.csv
Expérimentations

Les expérimentations et analyses peuvent être réalisées dans le notebook :

notebooks/baseline_experiments.ipynb

Ce notebook permet :

d’explorer les données

d’entraîner les modèles

d’analyser les erreurs

de visualiser les résultats

Métriques d’évaluation

Les performances sont évaluées avec :

Accuracy

Precision

Recall

F1-score

Confusion matrix

Travaux futurs

Les prochaines étapes du projet incluent :

tester davantage de langues

comparer plusieurs modèles

utiliser des modèles multilingues pré-entraînés (BERT)

analyser les erreurs du modèle

évaluer les performances sur des textes courts bruités

Références

Joulin et al., 2017
Bag of Tricks for Efficient Text Classification
https://aclanthology.org/E17-2068/

Pires et al., 2019
How Multilingual is Multilingual BERT
https://arxiv.org/abs/1906.01502

Thoma, 2018
WiLI-2018 Dataset
https://zenodo.org/record/841984

Licence

Projet académique réalisé dans le cadre du cours :

IFT714 — Traitement automatique des langues naturelles

Université de Sherbrooke.