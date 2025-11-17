"""
tiktok_sentiment_pipeline.py
Scrape up to MAX_COMMENTS YouTube comments using Selenium, clean them, produce sample_for_labeling.csv and labeled template.

Usage:
  - put chromedriver executable in repo root or in PATH
  - set VIDEO_URL variable below (default uses your video id)
  - python tiktok_sentiment_pipeline.py
"""

import time
import os
from tqdm import tqdm
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
from preprocess import clean_text, dedup_comments, remove_sensitive
from label_utils import save_csv

# ---------- CONFIG ----------
VIDEO_URL = "https://youtu.be/cAbfvkXzoww" 
MAX_COMMENTS = 400
OUTPUT_DIR = "output"
CHROMEDRIVER_PATH = "./chromedriver.exe"  # jika chromedriver di PATH, set None
HEADLESS = True
SCROLL_PAUSE = 1.0
# ----------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

def init_driver(headless=True):
    options = Options()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--log-level=3")
    # optional user agent to reduce detection
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    if CHROMEDRIVER_PATH:
        service = Service(CHROMEDRIVER_PATH)
        driver = webdriver.Chrome(service=service, options=options)
    else:
        driver = webdriver.Chrome(options=options)
    driver.set_window_size(1200, 1000)
    return driver

def scroll_to_load_comments(driver, max_comments=400):
    driver.get(VIDEO_URL)
    time.sleep(3)

    # initial page-down to reveal comments section
    body = driver.find_element(By.TAG_NAME, "body")
    for _ in range(8):
        body.send_keys(Keys.PAGE_DOWN)
        time.sleep(0.25)

    collected = []
    seen_texts = set()
    last_len = 0
    pbar = tqdm(total=max_comments, desc="Loading comments")
    scroll_tries = 0
    max_no_new = 6

    while len(collected) < max_comments and scroll_tries < 80:
        driver.execute_script("window.scrollBy(0, 800);")
        time.sleep(SCROLL_PAUSE)

        # expand "Show more replies" / "View replies" buttons if present
        try:
            buttons = driver.find_elements(By.XPATH, "//yt-formatted-string[contains(., 'View replies') or contains(., 'Show more replies') or contains(., 'Lihat balasan') or contains(., 'Tampilkan balasan')]")
            for b in buttons:
                try:
                    driver.execute_script("arguments[0].click();", b)
                    time.sleep(0.1)
                except Exception:
                    continue
        except Exception:
            pass

        html = driver.page_source
        soup = BeautifulSoup(html, "lxml")
        elems = soup.select("#content-text")
        for e in elems:
            txt = e.get_text(" ", strip=True)
            if not txt:
                continue
            if txt in seen_texts:
                continue
            seen_texts.add(txt)
            collected.append(txt)
            pbar.update(1)
            if len(collected) >= max_comments:
                break

        if len(collected) == last_len:
            scroll_tries += 1
        else:
            scroll_tries = 0
            last_len = len(collected)

        # small extra scroll to load more
        driver.execute_script("window.scrollBy(0, 1200);")
        time.sleep(0.3)

    pbar.close()
    return collected[:max_comments]

def main():
    print("Starting Selenium scraping (headless={})...".format(HEADLESS))
    driver = init_driver(headless=HEADLESS)
    try:
        comments = scroll_to_load_comments(driver, max_comments=MAX_COMMENTS)
    finally:
        driver.quit()

    print(f"Scraped {len(comments)} comments.")
    df_raw = pd.DataFrame({"text": comments})
    raw_path = os.path.join(OUTPUT_DIR, "tiktok_comments_raw.csv")
    df_raw.to_csv(raw_path, index=False)
    print("Saved raw ->", raw_path)

    # cleaning
    df_raw["clean"] = df_raw["text"].astype(str).apply(clean_text)
    df_clean = dedup_comments(df_raw, text_col="clean")
    df_clean["clean"] = df_clean["clean"].apply(remove_sensitive)
    clean_path = os.path.join(OUTPUT_DIR, "tiktok_comments_clean.csv")
    df_clean.to_csv(clean_path, index=False)
    print("Saved clean ->", clean_path)

    # sample for labeling (balanced by length buckets)
    try:
        df_clean["len_bucket"] = pd.qcut(df_clean["clean"].str.len().replace(0,1), q=5, duplicates="drop")
        sample = df_clean.groupby("len_bucket", group_keys=False).apply(lambda x: x.sample(min(len(x), max(1, int(0.1 * len(df_clean))//5))))
        if sample.empty:
            raise Exception("empty sample")
        sample = sample.drop(columns=["len_bucket"])
    except Exception:
        sample = df_clean.head(min(50, len(df_clean)))

    sample_path = os.path.join(OUTPUT_DIR, "sample_for_labeling.csv")
    sample.to_csv(sample_path, index=False)
    print("Saved sample_for_labeling ->", sample_path)

    labeled_template = sample.copy()
    labeled_template["label"] = ""  # human to fill: positive/neutral/negative
    labeled_template_path = os.path.join(OUTPUT_DIR, "labeled_comments.csv")
    labeled_template.to_csv(labeled_template_path, index=False)
    print("Saved labeled template ->", labeled_template_path)

if __name__ == "__main__":
    main()
