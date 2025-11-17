import joblib
import pandas as pd

pipe = joblib.load("output/nb_pipeline.pkl")
df = pd.read_csv("output/tiktok_comments_clean.csv")

df["pred_label"] = pipe.predict(df["clean"].astype(str))

df.to_csv("output/tiktok_comments_with_predictions.csv", index=False)

print("Saved -> output/tiktok_comments_with_predictions.csv")
