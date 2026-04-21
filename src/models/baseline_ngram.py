from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class NgramLanguageIdentifier:
    def __init__(
        self,
        ngram_range=(3, 5),
        max_iter=1000,
        max_features=50000,
        random_state=42,
        C=1.0,
    ):
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            lowercase=True,
            max_features=max_features
        )
        self.model = LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            C=C
        )

    def train(self, texts, labels):
        if len(texts) == 0:
            raise ValueError("texts ne doit pas être vide.")
        if len(labels) == 0:
            raise ValueError("labels ne doit pas être vide.")
        if len(texts) != len(labels):
            raise ValueError("texts et labels doivent avoir la même longueur.")

        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        return self.model.predict(X)

    def predict_proba(self, texts):
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)