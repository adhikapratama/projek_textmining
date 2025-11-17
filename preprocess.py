# preprocess.py
import re
import pandas as pd

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text or "")
    t = text.strip()
    t = t.replace("\n", " ").replace("\r", " ")
    t = re.sub(r'http\S+', '', t)
    t = re.sub(r'www\.\S+', '', t)
    t = re.sub(r'@\w+', '', t)
    t = re.sub(r'#\w+', '', t)
    # keep letters, numbers, common punctuation; allow unicode letters
    t = re.sub(r'[^0-9A-Za-z\u00C0-\u017F\s\.\,\!\?\-]', ' ', t)
    t = re.sub(r'\s+', ' ', t)
    return t.strip()

def dedup_comments(df: pd.DataFrame, text_col="clean") -> pd.DataFrame:
    df = df.copy()
    df[text_col] = df[text_col].astype(str).apply(lambda x: x.strip())
    df = df[df[text_col] != ""]
    df = df.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    return df

def remove_sensitive(text: str) -> str:
    t = text
    t = re.sub(r'\S+@\S+\.\S+', '[email]', t)
    t = re.sub(r'\+?\d[\d\-\s]{5,}\d', '[phone]', t)
    return t
