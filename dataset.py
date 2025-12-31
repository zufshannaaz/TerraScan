import pandas as pd
from sklearn.preprocessing import LabelEncoder
from torchvision import transforms
from PIL import Image
import torch
from torch.utils.data import Dataset

# Load CSV
df = pd.read_csv("soil_images.csv")

# Encode soil_type labels
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["soil_type"])

# Save encoded labels for reuse
df.to_csv("soil_images_encoded.csv", index=False)

# Custom dataset class
class SoilImageDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]["image_path"]
        label = self.df.iloc[idx]["label"]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
