import torch
from SimpleNN import SimpleNN
from sentence_transformers import SentenceTransformer
from NN2 import NN2

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
checkpoint = torch.load("sentiment_classifier_NN2.pt", map_location=device)
encoder = SentenceTransformer("all-MiniLM-L6-v2")

if (checkpoint["model_type"] == "SimpleNN"):
    model = SimpleNN(checkpoint["input_dim"]).to(device)
elif (checkpoint["model_type"] == "NN2"):
    model = NN2(checkpoint["input_dim"]).to(device)
else:
    raise ValueError(f"Invalid model type: {checkpoint['model_type']}")

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

while True:
    review = input("Enter a review: ")
    if not review.strip():
        break

    embedding = encoder.encode([review])
    embedding = torch.tensor(embedding, dtype=torch.float32).to(device)

    with torch.no_grad():
        logit = model(embedding)          # (1, 1)
        prob = torch.sigmoid(logit).item()
        pred = int(prob > 0.5)

    print(f"Positive probability: {prob:.4f}")
    print(f"Prediction: {'positive' if pred == 1 else 'negative'}")