# backend/debug_and_remap.py
"""
Single-file diagnostics + remap utility for TerraScan.
Place this file in backend/ and run:
    python backend/debug_and_remap.py --model backend/new_trained_model.h5 --test_dir dataset_split/test --train_dir dataset_split/train --img_size 128 --batch 16

It prints:
 - counts per split
 - train/val/test class_indices
 - prediction distribution
 - classification report (original)
 - if mappings differ: classification report after remapping predictions to training mapping
"""
import argparse, os, sys
import numpy as np, pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--test_dir', required=True)
    p.add_argument('--train_dir', required=True)
    p.add_argument('--img_size', type=int, default=128)
    p.add_argument('--batch', type=int, default=16)
    return p.parse_args()

def print_counts(base):
    print("\nDATASET COUNTS (per class)")
    for split in ['train','val','test']:
        d = os.path.join(os.path.dirname(base), split) if base.endswith('/test') else os.path.join(os.path.dirname(base), split)
        d = os.path.join(os.path.dirname(base), split) if False else None
    # better using explicit paths from args; caller will print separately

def counts_by_folder(path):
    print(f"\nChecking folder: {path}")
    if not os.path.isdir(path):
        print("  MISSING:", path); return {}
    rows=[]
    for c in sorted(os.listdir(path)):
        p=os.path.join(path,c)
        if os.path.isdir(p):
            files=[f for f in os.listdir(p) if os.path.isfile(os.path.join(p,f))]
            rows.append((c,len(files)))
    if rows:
        df=pd.DataFrame(rows,columns=['class','count']).sort_values('class')
        print(df.to_string(index=False))
    else:
        print("  (no class subfolders found)")
    return dict(rows)

def load_gens(train_dir, test_dir, img_size, batch):
    gen = ImageDataGenerator(rescale=1./255)
    print("\nCreating generators (no shuffle for stable indexes)...")
    train_gen = gen.flow_from_directory(train_dir, target_size=(img_size,img_size), batch_size=batch, class_mode='categorical', shuffle=False)
    val_dir = os.path.join(os.path.dirname(train_dir),'val')
    val_gen = None
    if os.path.isdir(val_dir):
        val_gen = gen.flow_from_directory(val_dir, target_size=(img_size,img_size), batch_size=batch, class_mode='categorical', shuffle=False)
    test_gen = gen.flow_from_directory(test_dir, target_size=(img_size,img_size), batch_size=batch, class_mode='categorical', shuffle=False)
    return train_gen, val_gen, test_gen

def summarize_preds(df):
    print("\nTrue label counts:")
    print(df['true_label'].value_counts().to_string())
    print("\nPredicted label counts:")
    print(df['pred_label'].value_counts().to_string())
    mis = df[df['true_label'] != df['pred_label']]
    print(f"\nMisclassified examples: {len(mis)} (showing up to 10)")
    if len(mis)>0:
        print(mis[['image_path','true_label','pred_label']].head(10).to_string(index=False))

def main():
    args=parse()
    if not os.path.exists(args.model):
        print("Model file not found:", args.model); sys.exit(1)
    # Check folder counts
    train_dir = args.train_dir
    val_dir = os.path.join(os.path.dirname(train_dir),'val')
    test_dir = args.test_dir
    print("=== Folder counts ===")
    counts_by_folder(train_dir)
    if os.path.isdir(val_dir):
        counts_by_folder(val_dir)
    counts_by_folder(test_dir)

    # create generators
    train_gen, val_gen, test_gen = load_gens(train_dir, test_dir, args.img_size, args.batch)
    print("\nClass index mappings:")
    print(" train.class_indices:", train_gen.class_indices)
    if val_gen:
        print("   val.class_indices:", val_gen.class_indices)
    print("  test.class_indices:", test_gen.class_indices)

    # load model & predict
    print("\nLoading model and predicting on test set...")
    model = load_model(args.model)
    steps = int(np.ceil(test_gen.samples / test_gen.batch_size))
    preds_prob = model.predict(test_gen, steps=steps, verbose=1)
    preds = np.argmax(preds_prob, axis=1)
    trues = test_gen.classes
    # build dataframe
    fnames = test_gen.filenames
    idx2test = {v:k for k,v in test_gen.class_indices.items()}
    idx2train = {v:k for k,v in train_gen.class_indices.items()}
    df = pd.DataFrame({
        'image_path':[os.path.join(test_gen.directory,f) for f in fnames],
        'true_label':[idx2test[i] for i in trues],
        'pred_label':[idx2test[i] for i in preds]  # predicted names in test mapping
    })
    print("\n--- Raw classification report (using test mapping) ---")
    try:
        print(classification_report(trues, preds, target_names=[idx2test[i] for i in sorted(idx2test.keys())], digits=4))
    except Exception as e:
        print("Could not print raw classification report:", e)
    summarize_preds(df)

    # Check if mapping differs
    train_map = train_gen.class_indices
    test_map = test_gen.class_indices
    if train_map != test_map:
        print("\n*** Detected DIFFERENT class index mappings between train and test. Attempting remap of predictions to train mapping... ***")
        # remap preds: test-index -> class name -> train-index
        remapped_preds = []
        for p in preds:
            cname = idx2test[p]
            remapped_preds.append(train_map[cname])
        remapped_preds = np.array(remapped_preds)
        print("\n--- Classification report AFTER REMAPPING to TRAIN label order ---")
        try:
            trues_train_order = trues  # true labels are already numeric but correspond to test mapping; we must map true numeric -> train numeric
            # To get true labels in train index order, convert true numeric (test idx) -> class name -> train idx
            trues_mapped = []
            for t in trues:
                cname = idx2test[t]
                trues_mapped.append(train_map[cname])
            trues_mapped = np.array(trues_mapped)
            names_train_order = [idx2train[i] for i in sorted(idx2train.keys())]
            print(classification_report(trues_mapped, remapped_preds, target_names=names_train_order, digits=4))
            cm = confusion_matrix(trues_mapped, remapped_preds, labels=range(len(names_train_order)))
            cm_df = pd.DataFrame(cm, index=names_train_order, columns=names_train_order)
            cm_csv = os.path.join(os.path.dirname(args.model),'confusion_matrix_remapped.csv')
            cm_df.to_csv(cm_csv)
            print("Saved remapped confusion matrix to", cm_csv)
        except Exception as e:
            print("Remap failed:", e)
    else:
        print("\nClass index mapping is identical for train/test — mapping NOT the issue.")
        print("If performance is poor, consider: data quality, augmentation, transfer learning.")
        # provide quick suggestion summary
        print("\nQuick suggestions:")
        print(" - Check that train images are representative and not mislabeled.")
        print(" - Increase augmentation (rotation/brightness/flips).")
        print(" - Use transfer learning (MobileNetV2) if problem persists.")

if __name__=='__main__':
    main()
