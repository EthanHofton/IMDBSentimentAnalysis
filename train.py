from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from SimpleNN import SimpleNN
from NN2 import NN2
import torch.optim as optim
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, TensorDataset
import sys

model = SentenceTransformer("all-MiniLM-L6-v2")

# load the IMDB dataset from csv

import pandas as pd

df = pd.read_csv("IMDB Dataset.csv")

# label embed the labels (positive 1 or negative 0) 

df["sentiment"] = df["sentiment"].apply(lambda x: 1 if x == "positive" else 0)
# remove empty reviews
df['review'] = df['review'].apply(lambda x: x.strip() if x is not None else None)
df = df[df['review'].notna()]

# reduce dataset to 1000 reviews
# df = df.sample(10000)

# split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(df['review'].values, df['sentiment'].values, test_size=0.2, random_state=42)

X_train = model.encode(X_train)
X_test = model.encode(X_test)

########################################################
# Training
########################################################
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

train_ds = TensorDataset(X_train, y_train)
val_ds = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# train a simple NN classifier
if sys.argv[1] == "SimpleNN":
    model = SimpleNN(384).to(device)
elif sys.argv[1] == "NN2":
    model = NN2(384).to(device)
else:
    raise ValueError(f"Invalid model type: {sys.argv[1]}")

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

max_epochs = 1000
patience = 5
best_val_loss = float('inf')
epochs_no_improve = 0
best_model_state = None
for epoch in range(max_epochs):
    # ---- Train ----
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()

        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * xb.size(0)
    
    train_loss /= len(train_loader.dataset)

    # ---- Validation ----
    model.eval()
    val_loss = 0.0
    correct = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            val_loss += loss.item() * xb.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).int()
            correct += (preds == yb.int()).sum().item()

    val_loss /= len(val_loader.dataset)
    val_acc = correct / len(val_loader.dataset)
    print(f"Epoch {epoch+1:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # --- Early stopping check ---
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        best_model_state = model.state_dict()  # save best model
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break

model.load_state_dict(best_model_state)

# save the model
torch.save({
    "model_state_dict": model.state_dict(),
    "input_dim": 384,
    "model_type": "NN2"
}, "sentiment_classifier_NN2.pt")

# with torch.no_grad():
#     model.eval()

#     review = "This movie was surprisingly good and well acted."
#     embedding = model.encode([review])
#     embedding = torch.tensor(embedding, dtype=torch.float32).to(device)

#     with torch.no_grad():
#         logit = model(embedding)
#         prob = torch.sigmoid(logit).item()

#     print("Positive probability:", prob)
