from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import numpy as np

# ----------------------------------
# 1️⃣ LOAD YOUR TRAINED MODEL
# ----------------------------------
model = load_model(r"D:\Mini Project\TerraScan\backend\soil_cnn_model.h5")
print("Model Loaded Successfully!\n")


# ----------------------------------
# 2️⃣ PATHS TO SPLIT DATASET
# ----------------------------------
train_dir = r"D:\Mini Project\TerraScan\dataset_split\train"
val_dir   = r"D:\Mini Project\TerraScan\dataset_split\val"
test_dir  = r"D:\Mini Project\TerraScan\dataset_split\test"


# ----------------------------------
# 3️⃣ IMAGE GENERATORS
# ----------------------------------
datagen = ImageDataGenerator(rescale=1./255)

val_generator = datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),     # change if your model uses different size
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)


# ----------------------------------
# 4️⃣ EVALUATE ON VALIDATION DATA
# ----------------------------------
val_loss, val_acc = model.evaluate(val_generator)
print(f"\nValidation Accuracy: {val_acc:.4f}")
print(f"Validation Loss:     {val_loss:.4f}\n")


# ----------------------------------
# 5️⃣ PREDICTIONS FOR CONFUSION MATRIX
# ----------------------------------
y_true = val_generator.classes
y_pred = model.predict(val_generator)
y_pred_classes = np.argmax(y_pred, axis=1)

class_labels = list(val_generator.class_indices.keys())


# ----------------------------------
# 6️⃣ CONFUSION MATRIX
# ----------------------------------
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ----------------------------------
# 6️⃣ CONFUSION MATRIX (FIXED VERSION)
# ----------------------------------
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ----------------------------------
# 6️⃣ CONFUSION MATRIX (FINAL FIXED VERSION)
# ----------------------------------

# Force confusion matrix to include all classes (even if some have 0 images)
cm = confusion_matrix(
    y_true,
    y_pred_classes,
    labels=range(len(class_labels))   # <<< IMPORTANT
)

fig, ax = plt.subplots(figsize=(10, 8))

# Display with correct label alignment
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
disp.plot(cmap='Blues', ax=ax, colorbar=False)

# FIX tick label mismatch
ax.set_xticks(np.arange(len(class_labels)))
ax.set_yticks(np.arange(len(class_labels)))

plt.xticks(rotation=45)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# ----------------------------------
# 7️⃣ CLASSIFICATION REPORT
# ----------------------------------
from sklearn.metrics import classification_report

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred_classes,
    labels=list(range(len(class_labels))),   # force all classes
    target_names=class_labels,
    zero_division=0                         # avoid warnings for 0 samples
))



# ----------------------------------
# 8️⃣ OPTIONAL — TEST ON IMAGES FROM TEST FOLDER
# ----------------------------------
test_generator = datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

test_loss, test_acc = model.evaluate(test_generator)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"Test Loss:     {test_loss:.4f}\n")
