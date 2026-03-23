import fasttext

MODEL_PATH = "models/lid.176.bin"

model = fasttext.load_model(MODEL_PATH)

text = "Bonjour tout le monde"
labels, probabilities = model.predict(text)

print("Label prédit :", labels[0])
print("Probabilité :", probabilities[0])