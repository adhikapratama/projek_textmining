# tiktok-sentiment (Selenium-based YouTube comments scraping + NB train)

Setup:
1. Clone repo, put chromedriver executable in repo root or in PATH.
2. Create virtualenv and install:
   python -m venv venv
   # windows
   venv\Scripts\activate
   # mac/linux
   source venv/bin/activate
   pip install -r requirements.txt

3. (Optional) download NLTK resources:
   python -c "import nltk; nltk.download('vader_lexicon')"

Run scraper:
- edit VIDEO_URL in tiktok_sentiment_pipeline.py if needed
- ensure CHROMEDRIVER_PATH correct (default ./chromedriver)
- run:
  python tiktok_sentiment_pipeline.py

This produces:
- output/tiktok_comments_raw.csv
- output/tiktok_comments_clean.csv
- output/sample_for_labeling.csv
- output/labeled_comments.csv   # template for manual labeling

Labeling:
- Open output/labeled_comments.csv, fill column `label` with values:
  positive / neutral / negative
- Save file.

Train:
- Run:
  python train.py --labeled output/labeled_comments.csv --out output

Outputs from training:
- output/nb_pipeline.pkl
- output/confusion_matrix_train.png

Notes:
- This uses Selenium and HTML parsing. YouTube layout can change; selectors (#content-text) might need update.
- If comments mostly in Indonesian, VADER/English lexicons are not ideal. Manual labeling or Indo models recommended.
- Scraping at scale risks rate-limiting or blocks — use responsibly.
