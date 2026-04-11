from baseline_ngram import NgramLanguageIdentifier
import evaluate


def main():
    # Charger les données de test
    X_test, y_test = evaluate.load_test_data()

    # Initialiser et entraîner le modèle
    model = NgramLanguageIdentifier()
    model.train(X_test, y_test)

    # Évaluer le modèle sur les données de test
    results = evaluate.evaluate_model(model, X_test, y_test)

    # Prédire sur quelques exemples
    examples = [
        "This is an English sentence.",
        "Ceci est une phrase française.",
        "Dies ist ein deutscher Satz.",
    ]
    evaluate.predict_examples(model, examples)


if __name__ == "__main__":
    main()
