import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_recall_curve

from main import load_data, preprocess_data

torch.manual_seed(42)

X_train, X_test, y_train, y_test = preprocess_data(load_data())
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)

scaler = StandardScaler().fit(X_tr)

def to_tensor(X):
    return torch.tensor(scaler.transform(X), dtype=torch.float32)

y_t = torch.tensor(y_tr.values, dtype=torch.float32)
loader = DataLoader(TensorDataset(to_tensor(X_tr), y_t),
                    batch_size=2048, shuffle=True)

model = nn.Sequential(
    nn.Linear(X_tr.shape[1], 64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 1))
loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y_t == 0).sum() / (y_t == 1).sum())
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(15):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb).squeeze(1), yb)
        loss.backward()
        optimizer.step()
        total += loss.item()
    print(f"Epoch {epoch + 1}: loss {total / len(loader):.4f}")

model.eval()
with torch.no_grad():
    val_prob = torch.sigmoid(model(to_tensor(X_val))).squeeze(1).numpy()
    test_prob = torch.sigmoid(model(to_tensor(X_test))).squeeze(1).numpy()

# Pick the threshold on validation data, not on the test set
p, r, t = precision_recall_curve(y_val, val_prob)
f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-9)
threshold = t[f1.argmax()]

print("\n--- Classification Report (PyTorch) ---")
print(classification_report(y_test, test_prob >= threshold,
                            target_names=["Legit", "Fraud"]))