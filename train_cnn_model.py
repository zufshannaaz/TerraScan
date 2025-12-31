# backend/train_model.py
"""
Train script for TerraScan soil image classifier.

Usage (single line):
  python backend/train_model.py \
    --data_dir dataset_split \
    --img_size 128 \
    --batch 16 \
    --epochs 60 \
    --out_model backend/new_trained_model.h5 \
    --plots_dir backend/training_plots

What it does:
 - Loads dataset from dataset_split/train, /val, /test (expected folder structure)
 - Applies augmentation on the fly for training
 - Builds a compact, robust CNN (uses GlobalAveragePooling2D)
 - Uses class weights computed from training folder counts
 - Saves best model by val_accuracy and training plots (accuracy + loss)
 - Prints model summary and final test evaluation
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', required=True, help='Path to dataset_split folder (containing train/val/test)')
    p.add_argument('--img_size', type=int, default=128)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--out_model', default='backend/new_trained_model.h5')
    p.add_argument('--plots_dir', default='backend/training_plots')
    return p.parse_args()

def build_model(input_shape=(128,128,3), num_classes=9):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        GlobalAveragePooling2D(),

        Dense(128, activation='relu'),
        Dropout(0.35),

        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def make_generators(data_dir, img_size, batch_size):
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    # augmentation only for training
    train_aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=25,
        width_shift_range=0.12,
        height_shift_range=0.12,
        shear_range=0.12,
        zoom_range=0.12,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=(0.75, 1.25),
        fill_mode='nearest'
    )
    val_aug = ImageDataGenerator(rescale=1./255)
    test_aug = ImageDataGenerator(rescale=1./255)

    train_gen = train_aug.flow_from_directory(
        train_dir, target_size=(img_size, img_size),
        batch_size=batch_size, class_mode='categorical', shuffle=True
    )
    val_gen = val_aug.flow_from_directory(
        val_dir, target_size=(img_size, img_size),
        batch_size=batch_size, class_mode='categorical', shuffle=False
    )
    test_gen = test_aug.flow_from_directory(
        test_dir, target_size=(img_size, img_size),
        batch_size=batch_size, class_mode='categorical', shuffle=False
    )
    return train_gen, val_gen, test_gen

def compute_weights(train_gen):
    classes = list(train_gen.class_indices.keys())
    # build labels array for computing class weights
    counts = {}
    for k,v in train_gen.class_indices.items():
        counts[k] = 0
    # count files by scanning directory
    for cls in counts.keys():
        folder = os.path.join(train_gen.directory, cls)
        counts[cls] = len([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder,f))])
    y = []
    for cls, count in counts.items():
        y += [cls] * count
    class_labels = np.array([train_gen.class_indices[c] for c in y])
    classes_idx = np.unique(class_labels)
    weights = compute_class_weight(class_weight='balanced', classes=classes_idx, y=class_labels)
    class_weight_dict = {int(classes_idx[i]): float(weights[i]) for i in range(len(classes_idx))}
    return class_weight_dict

def plot_history(h, outdir):
    os.makedirs(outdir, exist_ok=True)
    # accuracy
    plt.figure(figsize=(6,4))
    plt.plot(h.history['accuracy'], label='train_acc')
    plt.plot(h.history['val_accuracy'], label='val_acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'accuracy.png'), dpi=200)
    plt.close()
    # loss
    plt.figure(figsize=(6,4))
    plt.plot(h.history['loss'], label='train_loss')
    plt.plot(h.history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'loss.png'), dpi=200)
    plt.close()

def evaluate_and_report(model, test_gen, out_prefix='backend'):
    steps = int(np.ceil(test_gen.samples / test_gen.batch_size))
    preds_prob = model.predict(test_gen, steps=steps, verbose=1)
    preds = np.argmax(preds_prob, axis=1)
    trues = test_gen.classes
    class_indices = test_gen.class_indices
    idx2class = {v:k for k,v in class_indices.items()}
    class_names = [idx2class[i] for i in range(len(idx2class))]

    # Classification report & confusion matrix
    print("\nClassification Report:")
    print(classification_report(trues, preds, target_names=class_names, digits=4))

    cm = confusion_matrix(trues, preds, labels=range(len(class_names)))
    import pandas as pd
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(os.path.join(out_prefix, 'confusion_matrix_table.csv'))
    # Save per-image prediction
    fnames = test_gen.filenames
    df = pd.DataFrame({
        'image_path': [os.path.join(test_gen.directory, f) for f in fnames],
        'true_label': [idx2class[i] for i in trues],
        'pred_label': [idx2class[i] for i in preds],
        'probabilities': preds_prob.tolist()
    })
    df.to_csv(os.path.join(out_prefix, 'preds_image_results.csv'), index=False)
    print("Saved preds and confusion matrix under", out_prefix)

if __name__ == '__main__':
    args = parse_args()

    # 1) Make generators
    train_gen, val_gen, test_gen = make_generators(args.data_dir, args.img_size, args.batch)

    num_classes = len(train_gen.class_indices)
    print("Detected classes:", train_gen.class_indices)
    print("Num classes:", num_classes)

    # 2) Build model
    model = build_model(input_shape=(args.img_size, args.img_size, 3), num_classes=num_classes)
    model.summary()

    # 3) compute class weights
    class_weights = compute_weights(train_gen)
    print("Class weights:", class_weights)

    # 4) callbacks
    os.makedirs(os.path.dirname(args.out_model) or '.', exist_ok=True)
    os.makedirs(args.plots_dir, exist_ok=True)
    checkpoint = ModelCheckpoint(args.out_model, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
    early = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1)

    # 5) Train
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=[checkpoint, early, reduce_lr]
    )

    # 6) Save last model (redundant but useful)
    model.save(args.out_model.replace('.h5','_final.h5'))
    print("Saved final model to", args.out_model.replace('.h5','_final.h5'))

    # 7) Plot training graphs
    plot_history(history, args.plots_dir)
    print("Saved training plots to", args.plots_dir)

    # 8) Evaluate on test set using the best saved model
    best_model = load_model(args.out_model)
    print("Loaded best model from", args.out_model)
    evaluate_and_report(best_model, test_gen, out_prefix=os.path.dirname(args.out_model) or '.')

    print("Training complete.")
