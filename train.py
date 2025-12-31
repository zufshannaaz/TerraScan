import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd
from dataset import SoilImageDataset
from model import SoilCNN
from sklearn.preprocessing import LabelEncoder
import joblib
import torch.nn as nn
import torch.optim as optim

# -----------------------------
# 1. Load CSV and encode labels
# -----------------------------
df = pd.read_csv("soil_images_encoded.csv")

# Fit label encoder on soil_type column if not already encoded
if "label" not in df.columns:
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["soil_type"])
    joblib.dump(label_encoder, "soil_label_encoder.pkl")
else:
    # If already encoded, still save encoder for predict.py
    label_encoder = LabelEncoder()
    label_encoder.fit(df["soil_type"])
    joblib.dump(label_encoder, "soil_label_encoder.pkl")

# -----------------------------
# 2. Image transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# -----------------------------
# 3. Dataset and DataLoader
# -----------------------------
dataset = SoilImageDataset(df, transform=transform)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

# -----------------------------
# 4. Model setup
# -----------------------------
num_classes = df["label"].nunique()
model = SoilCNN(num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# 5. Training loop
# -----------------------------
for epoch in range(10):
    for images, labels in dataloader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# -----------------------------
# 6. Save model and encoder
# -----------------------------
torch.save(model.state_dict(), "soil_cnn.pth")
print("✅ Model saved as soil_cnn.pth")
print("✅ Label encoder saved as soil_label_encoder.pkl")
