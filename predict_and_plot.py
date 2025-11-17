# predict_and_plot.py
# Usage:
#   venv\Scripts\activate   (Windows)  OR  source venv/bin/activate (mac/linux)
#   python predict_and_plot.py

import os
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt

MODEL_PATH = "output/nb_pipeline.pkl"
INPUT_CSV = "output/tiktok_comments_clean.csv"
OUT_CSV = "output/tiktok_comments_with_predictions.csv"
OUT_PLOT = "output/pred_label_distribution.png"

def load_model(path):
    if not os.path.exists(path):
        print("Model not found:", path)
        sys.exit(1)
    return joblib.load(path)

def load_data(path):
    if not os.path.exists(path):
        print("Input CSV not found:", path)
        sys.exit(1)
    df = pd.read_csv(path)
    if "clean" not in df.columns:
        print("'clean' column not found in", path)
        sys.exit(1)
    df["clean"] = df["clean"].astype(str)
    return df

def predict(df, pipeline):
    preds = pipeline.predict(df["clean"].values)
    df["pred_label"] = preds
    # Try to get class probabilities if pipeline supports it
    try:
        proba = pipeline.predict_proba(df["clean"].values)
        classes = list(pipeline.classes_)
        # if 'positive' in classes, save its prob column as example
        if "positive" in classes:
            pos_idx = classes.index("positive")
            df["prob_positive"] = proba[:, pos_idx]
    except Exception:
        pass
    return df

def plot_distribution(df, out_path):
    counts = df["pred_label"].value_counts().reindex(["positive","neutral","negative"]).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(6,4))
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Predicted label distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.5, str(v), ha="center")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print("Saved plot ->", out_path)

def main():
    print("Loading model:", MODEL_PATH)
    pipeline = load_model(MODEL_PATH)

    print("Loading data:", INPUT_CSV)
    df = load_data(INPUT_CSV)

    print("Predicting...")
    df_out = predict(df, pipeline)

    os.makedirs("output", exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    print("Saved predictions ->", OUT_CSV)

    print("\nDistribution:")
    print(df_out["pred_label"].value_counts())

    print("\nSaving distribution plot...")
    plot_distribution(df_out, OUT_PLOT)
    print("Done.")

if __name__ == "__main__":
    main()
