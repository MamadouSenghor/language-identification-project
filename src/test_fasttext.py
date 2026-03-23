import fasttext

MODEL_PATH = "models/lid.176.bin"

LABEL_MAP = {
    "__label__fr": "fra",
    "__label__en": "eng",
    "__label__es": "spa",
    "__label__de": "deu",
}

model = fasttext.load_model(MODEL_PATH)

texts = [
    "Bonjour tout le monde",
    "Hello how are you",
    "Hola amigo",
    "Guten Morgen"
]

for text in texts:
    labels, probabilities = model.predict(text)
    predicted_label = LABEL_MAP.get(labels[0], labels[0])

    print(f"Texte : {text}")
    print(f"Prédiction : {predicted_label}")
    print(f"Probabilité : {probabilities[0]}")
    print("-" * 40)