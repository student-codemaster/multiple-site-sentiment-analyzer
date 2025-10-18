# merge_datasets.py
import glob
import pandas as pd
import os
from sklearn.model_selection import train_test_split
os.makedirs("merged", exist_ok=True)

def merge_processed():
    files = glob.glob("processed/*_processed.csv")
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        # unify columns
        df = df.rename(columns={c:c.lower() for c in df.columns})
        if 'text_clean' not in df.columns:
            # fallback
            text_cols = [c for c in df.columns if 'text' in c]
            df['text_clean'] = df[text_cols[0]].astype(str)
        df['source_file'] = os.path.basename(f)
        dfs.append(df[['text_raw','text_clean','lang','source_file']])
    merged = pd.concat(dfs, ignore_index=True)
    merged.to_csv(os.path.join("merged","merged_all.csv"), index=False)
    print("Merged to merged/merged_all.csv")
    return merged

if __name__ == "__main__":
    merged = merge_processed()
    # optionally create a small labeled sample by manual annotation
    sample = merged.sample(n=min(500, len(merged)), random_state=42)
    sample.to_csv("merged/sample_for_labeling.csv", index=False)
    print("Sample for labeling saved to merged/sample_for_labeling.csv")
