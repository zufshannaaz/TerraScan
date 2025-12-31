# backend/evaluate_image_model_autodetect.py
"""
Auto-detect version of evaluate_image_model.

Usage (single line):
    python backend/evaluate_image_model_autodetect.py \
      --model backend/soil_cnn_model_patched.h5 \
      --test_dir dataset_split/test \
      --batch 16 \
      --out backend/preds_image_results.csv \
      --cm backend/confusion_matrix.png

This script:
 - Loads the Keras model and inspects model.input_shape to auto-select target image size and channels
 - Falls back to a safe default (64x64 RGB) if detection fails
 - Handles grayscale (1-channel) vs RGB (3-channel) conversion automatically
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--test_dir', required=True)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--out', default='preds_image_results.csv')
    p.add_argument('--cm', default='confusion_matrix.png')
    return p.parse_args()

def determine_model_input(model):
    # inspect common attributes
    input_shape = None
    try:
        # model.input_shape may be like (None, 112, 112, 3) or (None, 112, 112, 1)
        input_shape = model.input_shape
    except Exception:
        pass

    # fallback: try to read the first layer's input_shape
    if input_shape is None:
        try:
            input_shape = model.layers[0].input_shape
        except Exception:
            input_shape = None

    # Normalize into (height, width, channels)
    if input_shape:
        # drop batch dimension if present
        if len(input_shape) == 4:
            _, h, w, c = input_shape
            # some models use channels_first -> (None, channels, h, w)
            if h is None or w is None or c is None:
                # try alternative
                if input_shape[1] and input_shape[2]:
                    h, w = input_shape[1], input_shape[2]
                    c = input_shape[3] if len(input_shape) > 3 else 3
            return int(h or 0), int(w or 0), int(c or 3)
        elif len(input_shape) == 3:
            # (h,w,c) or (c,h,w)
            a,b,c = input_shape
            if a is None:
                return int(b or 64), int(c or 64), 3
            return int(a), int(b), int(c)
    # default
    return 64, 64, 3

def build_generator(test_dir, img_h, img_w, channels, batch):
    # Keras ImageDataGenerator supports color_mode='grayscale' or 'rgb'
    color_mode = 'grayscale' if channels == 1 else 'rgb'
    gen = ImageDataGenerator(rescale=1./255)
    it = gen.flow_from_directory(
        test_dir,
        target_size=(img_h, img_w),
        batch_size=batch,
        class_mode='categorical',
        shuffle=False,
        color_mode=color_mode
    )
    return it

def plot_cm(cm, classes, out_path):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    args = parse_args()
    # existence checks
    if not os.path.exists(args.model):
        print("ERROR: model file not found:", args.model); sys.exit(1)
    if not os.path.isdir(args.test_dir):
        print("ERROR: test_dir not found or not a folder:", args.test_dir); sys.exit(1)

    print("Loading model:", args.model)
    model = load_model(args.model)
    print("Model loaded. Summarizing top layers (first 10):")
    try:
        model.summary(print_fn=lambda s: print(s))
    except Exception:
        pass

    img_h, img_w, channels = determine_model_input(model)
    if img_h == 0 or img_w == 0:
        print("Could not detect input shape precisely; using default 64x64x3")
        img_h, img_w, channels = 64, 64, 3

    print(f"Detected/Using input size: {img_h}x{img_w}, channels={channels}")

    test_gen = build_generator(args.test_dir, img_h, img_w, channels, args.batch)
    class_indices = test_gen.class_indices
    if not class_indices:
        print("No classes detected in test_dir. Check folder structure."); sys.exit(1)
    idx2class = {v:k for k,v in class_indices.items()}
    class_names = [idx2class[i] for i in range(len(idx2class))]

    steps = int(np.ceil(test_gen.samples / test_gen.batch_size))
    print(f"Found {test_gen.samples} images belonging to {len(class_names)} classes.")
    print(f"Predicting {test_gen.samples} images in {steps} steps...")

    # Try predict. If the model fails because of unexpected internal shape we catch and provide guidance.
    try:
        preds_prob = model.predict(test_gen, steps=steps, verbose=1)
    except ValueError as e:
        print("\nERROR during prediction. Likely input-size/channel mismatch.")
        print("Full error:\n", e)
        print("\nActionable fixes:")
        print(" - Check model.input_shape (shown above in summary) and ensure test images are resized to that.")
        print(" - If model expects a flattened precomputed vector, you will need to run the same preprocessing pipeline used in training.")
        sys.exit(1)

    if preds_prob.ndim == 1:
        preds_prob = np.vstack([1-preds_prob, preds_prob]).T

    preds = np.argmax(preds_prob, axis=1)
    trues = test_gen.classes

    # Metrics
    acc = accuracy_score(trues, preds)
    print(f"\nOverall accuracy: {acc:.4f}\n")
    print("Classification report:\n")
    print(classification_report(trues, preds, target_names=class_names, digits=4))

    cm = confusion_matrix(trues, preds, labels=range(len(class_names)))
    plot_cm(cm, class_names, args.cm)
    print("Saved confusion matrix to:", args.cm)

    # Save per-image predictions
    filenames = test_gen.filenames
    full_paths = [os.path.join(args.test_dir, f) for f in filenames]
    df = pd.DataFrame({
        'image_path': full_paths,
        'true_label': [idx2class[i] for i in trues],
        'pred_label': [idx2class[i] for i in preds],
        'probabilities': preds_prob.tolist()
    })
    df.to_csv(args.out, index=False)
    print("Saved per-image predictions to:", args.out)

if __name__ == "__main__":
    main()
