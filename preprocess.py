# preprocess.py
import re
import pandas as pd
import os
from emoji import demojize
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = text.replace("\n"," ")
    # demojize preserves emoji as :smile:
    text = demojize(text)
    # remove urls
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # remove mentions and hashtags (optional: keep hashtag words)
    text = re.sub(r'@\w+','', text)
    text = re.sub(r'#','', text)
    # remove special characters except emoticon tokens like :smile:
    text = re.sub(r'[^A-Za-z0-9 :_]', ' ', text)
    # Normalize spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def detect_language_safe(text):
    try:
        return detect(text)
    except:
        return "unknown"

def preprocess_dataframe(df, text_columns):
    # merge text columns
    df = df.copy()
    df['text_raw'] = df[text_columns].fillna('').agg(' '.join, axis=1)
    df['text_clean'] = df['text_raw'].apply(clean_text)
    df['lang'] = df['text_clean'].apply(detect_language_safe)
    # simple length filter
    df = df[df['text_clean'].str.len() > 3].reset_index(drop=True)
    return df

if __name__ == "__main__":
    import glob
    os.makedirs("processed", exist_ok=True)
    files = glob.glob("data/*.csv")
    out = []
    for f in files:
        df = pd.read_csv(f)
        if 'text' in df.columns:
            df2 = preprocess_dataframe(df, ['text'])
        elif 'title' in df.columns or 'selftext' in df.columns:
            cols = [c for c in ['title','text','selftext'] if c in df.columns]
            df2 = preprocess_dataframe(df, cols)
        else:
            # fall back to first string column
            strcols = [c for c in df.columns if df[c].dtype == object]
            df2 = preprocess_dataframe(df, [strcols[0]] if strcols else [])
        basename = os.path.splitext(os.path.basename(f))[0]
        df2.to_csv(os.path.join("processed", f"{basename}_processed.csv"), index=False)
        out.append(df2)
    print("Processed files saved in processed/")
