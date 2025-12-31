# backend/finetune_mobilenet.py
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# ---------- SETTINGS ----------
DATA_DIR = "dataset_split"
IMG_SIZE = 224
BATCH = 16
EPOCHS = 30
BASE_MODEL_PATH = "backend/mobilenet_soil_model.h5"   # existing saved model (from previous transfer run)
OUT_MODEL = "backend/mobilenet_soil_ft.h5"
PLOTS_DIR = "backend/training_plots_ft"
UNFREEZE_LAST_N = 20
LR = 1e-6
EPOCHS = 15

# ------------------------------

os.makedirs(PLOTS_DIR, exist_ok=True)

# Data generators (same augmentation as before, slightly stronger)
train_aug = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.12,
    height_shift_range=0.12,
    zoom_range=0.18,
    brightness_range=(0.6,1.4),
    horizontal_flip=True
)
val_aug = ImageDataGenerator(rescale=1./255)

train_gen = train_aug.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode='categorical',
    shuffle=True
)
val_gen = val_aug.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode='categorical',
    shuffle=False
)

# Load existing model
print("Loading base model:", BASE_MODEL_PATH)
base_model = load_model(BASE_MODEL_PATH)
base_model.summary()

# Identify base MobileNet layers and unfreeze last N layers of the base
# We assume the base MobileNet is the first part of the model; find layer index where global_average_pooling2d is located
all_layers = base_model.layers
# If model was constructed from MobileNet base + heads, find base layer indexes by name 'block_...'/conv1 etc.
# We'll unfreeze the last UNFREEZE_LAST_N trainable layers overall (safe).
count = 0
for layer in reversed(all_layers):
    if not layer.trainable:
        layer.trainable = True
        count += 1
    else:
        # If already trainable, leave
        count += 1
    if count >= UNFREEZE_LAST_N:
        break

# Alternatively, if that approach is too aggressive, you can selectively unfreeze layers by name:
# for layer in base_model.layers[-UNFREEZE_LAST_N:]: layer.trainable = True

# Compile with low LR
base_model.compile(optimizer=Adam(learning_rate=LR), loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks
checkpoint = ModelCheckpoint(OUT_MODEL, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
early = EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1)
reduce = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)

# Train
history = base_model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=[checkpoint, early, reduce]
)

# Save final
base_model.save(OUT_MODEL.replace('.h5','_final.h5'))
print("Saved final model to:", OUT_MODEL.replace('.h5','_final.h5'))

# Plot
plt.figure(); plt.plot(history.history['accuracy'], label='train_acc'); plt.plot(history.history['val_accuracy'], label='val_acc'); plt.legend(); plt.title('Accuracy'); plt.savefig(os.path.join(PLOTS_DIR,'accuracy_ft.png'), dpi=200)
plt.figure(); plt.plot(history.history['loss'], label='train_loss'); plt.plot(history.history['val_loss'], label='val_loss'); plt.legend(); plt.title('Loss'); plt.savefig(os.path.join(PLOTS_DIR,'loss_ft.png'), dpi=200)
print("Saved fine-tune plots to", PLOTS_DIR)
