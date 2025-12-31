import torch
from torchvision import transforms
from PIL import Image
import joblib
import pandas as pd
from model import SoilCNN

# -----------------------------
# 1. Load model + encoder
# -----------------------------
num_classes = 9  # must match training
model = SoilCNN(num_classes)
model.load_state_dict(torch.load("soil_cnn.pth"))
model.eval()

label_encoder = joblib.load("soil_label_encoder.pkl")

# -----------------------------
# 2. Define transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# -----------------------------
# 3. Predict function
# -----------------------------
def predict_image(img_path):
    image = Image.open(img_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # add batch dimension
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    soil_type = label_encoder.inverse_transform([predicted.item()])[0]
    return soil_type

# -----------------------------
# 4. Use CSV instead of hardcoding
# -----------------------------
df = pd.read_csv("soil_images_encoded.csv")
first_image = df["image_path"].iloc[0]   # <-- your snippet goes here
print("Predicted soil type:", predict_image(first_image))
