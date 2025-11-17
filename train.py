"""
train.py
Train a simple Naive Bayes pipeline from labeled CSV.

Usage:
  python train.py --labeled output/labeled_comments.csv --out output
"""
import argparse
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils import resample
import matplotlib.pyplot as plt

def balance_to_ratio(df, label_col="label"):
    groups = df.groupby(label_col)
    max_n = groups.size().max()
    frames = []
    for name, g in groups:
        if len(g) < max_n:
            up = resample(g, replace=True, n_samples=max_n, random_state=42)
            frames.append(up)
        else:
            frames.append(g)
    return pd.concat(frames).sample(frac=1, random_state=42).reset_index(drop=True)

def train_nb(labeled_csv, output_dir="output", test_size=0.2):
    df = pd.read_csv(labeled_csv)
    if "label" not in df.columns:
        raise ValueError("CSV harus punya kolom 'label' dengan values: positive/neutral/negative")
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin(["positive","neutral","negative"])]
    print("Original distribution:")
    print(df["label"].value_counts())

    df_bal = balance_to_ratio(df, label_col="label")
    print("Balanced distribution:")
    print(df_bal["label"].value_counts())

    X = df_bal["clean"].astype(str).values
    y = df_bal["label"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("nb", MultinomialNB())
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=["positive","neutral","negative"])
    print("Confusion matrix:\n", cm)

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "nb_pipeline.pkl")
    joblib.dump(pipeline, model_path)
    print("Saved pipeline ->", model_path)

    # simple confusion matrix plot
    fig, ax = plt.subplots(figsize=(4,3))
    im = ax.imshow(cm)
    ax.set_xticks([0,1,2])
    ax.set_yticks([0,1,2])
    ax.set_xticklabels(["positive","neutral","negative"])
    ax.set_yticklabels(["positive","neutral","negative"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix_train.png"))
    plt.show()
    return pipeline

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True, help="path to labeled csv (must contain 'clean' and 'label')")
    ap.add_argument("--out", default="output", help="output dir")
    args = ap.parse_args()
    train_nb(args.labeled, args.out)
