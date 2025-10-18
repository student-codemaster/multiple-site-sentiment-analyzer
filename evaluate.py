# evaluate.py
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import classification_report, confusion_matrix
os.makedirs("figures", exist_ok=True)

def eval_classical(test_csv, pipeline_joblib=os.path.join("results","logreg_pipeline.joblib")):
    pipeline, le = joblib.load(pipeline_joblib)
    df = pd.read_csv(test_csv)
    X = df['text_clean'].astype(str)
    y_true = le.transform(df['label'])
    y_pred = pipeline.predict(X)
    print(classification_report(y_true, y_pred, target_names=le.classes_))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig("figures/confusion_matrix.png")
    print("Confusion matrix saved to figures/")

def trend_over_time(merged_csv="merged/merged_all.csv", classifier_joblib=os.path.join("results","logreg_pipeline.joblib")):
    pipeline, le = joblib.load(classifier_joblib)
    df = pd.read_csv(merged_csv)
    df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
    df['pred'] = pipeline.predict(df['text_clean'].astype(str))
    df['pred_label'] = le.inverse_transform(df['pred'])
    df['date'] = df['created_at'].dt.date.fillna(pd.to_datetime("today").date())
    agg = df.groupby(['date','pred_label']).size().unstack(fill_value=0)
    agg.plot(figsize=(12,6))
    plt.title("Sentiment Trend Over Time")
    plt.tight_layout()
    plt.savefig("figures/sentiment_trend.png")
    print("Trend saved to figures/sentiment_trend.png")

if __name__ == "__main__":
    # if you have a labeled test set:
    if os.path.exists("merged/sample_for_labeling.csv"):
        # you may label this sample manually and save as test_labeled.csv with a label column
        pass
    # Run trend (requires that merged data has created_at; if not use publishedAt/published_utc)
    trend_over_time()
