# src/config.py

SEED = 42

WILI_LANGUAGES =[
    'amh', 'hau', 'ibo', 'kin', 'por', 'swa', 'yor',
    'eng', 'fra', 'spa', 'deu', 'ita',
    'nld', 'swe', 'dan', 'ron', 'cat',
    'ind', 'tur', 'pol'
]

MAX_CHARS = 100
N_TRAIN_PER_LABEL = 500
N_TEST_PER_LABEL = 500

TFIDF_PARAMS = {
    "analyzer": "char",
    "ngram_range": (3, 5),
    "max_features": 50000,
    "lowercase": True,
}

LR_PARAMS = {
    "max_iter": 1000,
    "C": 1.0,
    "random_state": SEED,
}