"""
evaluate_image_model.py

Run (from project root):
    python backend/evaluate_image_model.py \
        --model backend/soil_cnn_model_patched.h5 \
        --test_dir backend/dataset_split/test_images \
        --img_size 64 \
        --batch 32 \
        --out preds_image_results.csv \
        --cm confusion_matrix.png

Notes:
 - The script assumes your test images are organized as:
    test_images/<class_name>/*.jpg
 - If you used a label encoder pickle (soil_label_encoder.pkl), place it in backend/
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
    p.add_argument('--img_size', type=int, default=64)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--out', default='preds_image_results.csv')
    p.add_argument('--cm', default='confusion_matrix.png')
    return p.parse_args()

def load_test_generator(test_dir, img_size, batch):
    gen = ImageDataGenerator(rescale=1./255)
    it = gen.flow_from_directory(
        test_dir,
        target_size=(img_size, img_size),
        batch_size=batch,
        class_mode='categorical',
        shuffle=False
    )
    return it

def plot_cm(cm, classes, out_path):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    args = parse_args()
    if not os.path.exists(args.model):
        print("ERROR: model file not found:", args.model); sys.exit(1)
    if not os.path.isdir(args.test_dir):
        print("ERROR: test_dir not found or not a folder:", args.test_dir); sys.exit(1)

    model = load_model(args.model)
    test_gen = load_test_generator(args.test_dir, args.img_size, args.batch)
    class_indices = test_gen.class_indices
    idx2class = {v:k for k,v in class_indices.items()}
    class_names = [idx2class[i] for i in range(len(idx2class))]

    steps = int(np.ceil(test_gen.samples / test_gen.batch_size))
    print(f"Predicting {test_gen.samples} images in {steps} steps...")
    preds_prob = model.predict(test_gen, steps=steps, verbose=1)
    preds = np.argmax(preds_prob, axis=1)
    trues = test_gen.classes

    acc = accuracy_score(trues, preds)
    p,r,f,s = precision_recall_fscore_support(trues, preds, average=None, labels=range(len(class_names)))
    print(f"\nOverall accuracy: {acc:.4f}")
    print("\nClassification report:\n", classification_report(trues, preds, target_names=class_names, digits=4))

    cm = confusion_matrix(trues, preds, labels=range(len(class_names)))
    plot_cm(cm, class_names, args.cm)
    print("Confusion matrix saved to", args.cm)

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
    print("Per-image predictions saved to", args.out)

if __name__ == "__main__":
    main()
