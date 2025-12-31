import pickle
from sklearn.preprocessing import LabelEncoder

# 9-class soil type list
classes = [
    "Alluvial Soil",
    "Black Soil",
    "Lateritic Gravelly Soil",
    "Lateritic Soil",
    "Red Gravelly Soil",
    "Red Loamy Soil",
    "Red Sandy Loam",
    "Red Sandy Soil",
    "Red Soil"
]

# Create and fit encoder
le = LabelEncoder()
le.fit(classes)

# Save the encoder
with open("soil_label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Label encoder created successfully!")
print("Classes:", le.classes_)
