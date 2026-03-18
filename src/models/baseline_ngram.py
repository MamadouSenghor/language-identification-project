from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class NgramLanguageIdentifier:
    def __init__(self, ngram_range=(3, 5), max_iter=1000):
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range
        )
        self.model = LogisticRegression(max_iter=max_iter)

    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        return self.model.predict(X)