"""
evaluate_param_model.py

Purpose:
 - If soil_param_model.pkl exists (sklearn regressor/classifier), evaluate it on a test CSV with true N,P,K,OC,pH.
 - If model not found, compute baseline stats (mean/std) from CSV to help with later comparison.

Run:
   python backend/evaluate_param_model.py \
       --model backend/soil_param_model.pkl \
       --test_csv backend/soil_parameters_with_coords.csv \
       --out results_param.csv

If you don't have model file, omit --model to get baseline metrics computed from CSV.
"""
import argparse, os, sys, joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, f1_score

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=None, help='Path to param model pickle (optional)')
    p.add_argument('--test_csv', required=True)
    p.add_argument('--out', default='param_evaluation_results.csv')
    return p.parse_args()

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'mae': mae, 'rmse': rmse, 'r2': r2}

def main():
    args = parse_args()
    if not os.path.exists(args.test_csv):
        print("ERROR: test csv not found:", args.test_csv); sys.exit(1)

    df = pd.read_csv(args.test_csv)
    # required columns
    required = ['N','P','K','OC','pH']
    for c in required:
        if c not in df.columns:
            print(f"ERROR: required column '{c}' not in CSV."); sys.exit(1)

    # If model provided, load and predict; otherwise create baseline (mean)
    if args.model and os.path.exists(args.model):
        model = joblib.load(args.model)
        print("Loaded param model:", args.model)
        # Expect model supports predict(X) where X is tabular features (adjust as needed)
        # Define input features — adapt if your model expects a different set
        feat_cols = ['lat','lon'] if 'lat' in df.columns and 'lon' in df.columns else []
        # try to use available numeric columns except targets
        numeric_cols = [c for c in df.columns if df[c].dtype.kind in 'fi' and c not in required]
        X = df[numeric_cols + feat_cols].fillna(0).values
        # predict: if multi-output regressor predicts N,P,K,OC,pH together; otherwise predict separately
        y_pred = model.predict(X)
        # Normalize predicted shape
        y_true = df[required].values
        if y_pred.ndim == 1 or y_pred.shape[1] == 1:
            print("Model outputs single column. Trying to map to pH only.")
            # assume pH regression
            metrics_pH = regression_metrics(df['pH'].values, y_pred.ravel())
            print("pH regression metrics:", metrics_pH)
            out_df = pd.DataFrame([metrics_pH], index=['pH'])
            out_df.to_csv(args.out)
            print("Saved results to", args.out)
            return
        else:
            names = ['N','P','K','OC','pH']
            results = {}
            for i,name in enumerate(names):
                metrics = regression_metrics(y_true[:,i], y_pred[:,i])
                results[name] = metrics
            # write summary
            rows = []
            for k,v in results.items():
                rows.append({'param': k, 'mae': v['mae'], 'rmse': v['rmse'], 'r2': v['r2']})
            out_df = pd.DataFrame(rows)
            out_df.to_csv(args.out, index=False)
            print("Saved results to", args.out)
            return
    else:
        print("No param model provided or file missing. Computing baseline stats from CSV.")
        baseline = {}
        for c in required:
            baseline[c] = {'mean': float(df[c].mean()), 'std': float(df[c].std()), 'min': float(df[c].min()), 'max': float(df[c].max())}
        out_df = pd.DataFrame([{ 'param': k, **v } for k,v in baseline.items()])
        out_df.to_csv(args.out, index=False)
        print("Saved baseline stats to", args.out)
        return

if __name__ == "__main__":
    main()
