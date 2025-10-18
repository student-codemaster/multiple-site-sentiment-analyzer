# train_models.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch
from config import *

os.makedirs(RESULTS_DIR, exist_ok=True)

def weak_label_with_vader(df):
    # quick weak labeling using NLTK's VADER
    import nltk
    nltk.download('vader_lexicon')
    from nltk.sentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    labels = []
    for t in df['text_clean'].astype(str):
        s = sia.polarity_scores(t)['compound']
        if s >= 0.05:
            labels.append('positive')
        elif s <= -0.05:
            labels.append('negative')
        else:
            labels.append('neutral')
    df['label'] = labels
    return df

def train_classical(df):
    df = df.dropna(subset=['text_clean'])
    if 'label' not in df.columns:
        df = weak_label_with_vader(df)
    le = LabelEncoder()
    y = le.fit_transform(df['label'])
    X_train, X_test, y_train, y_test = train_test_split(df['text_clean'], y, test_size=0.2, random_state=42, stratify=y)
    pipeline = make_pipeline(TfidfVectorizer(max_features=20000), LogisticRegression(max_iter=1000))
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print("Logistic Regression results")
    print(classification_report(y_test, preds, target_names=le.classes_))
    joblib.dump((pipeline, le), os.path.join(RESULTS_DIR, "logreg_pipeline.joblib"))
    return pipeline, le

# Fine-tune BERT (simple example)
def finetune_bert(df, model_name=BERT_MODEL_NAME, epochs=EPOCHS):
    # require label column
    if 'label' not in df.columns:
        df = weak_label_with_vader(df)
    le = LabelEncoder()
    df['label_idx'] = le.fit_transform(df['label'])
    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42, stratify=df['label_idx'])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    num_labels = len(le.classes_)

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.texts = texts
            self.labels = labels
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, idx):
            item = tokenizer(self.texts[idx], truncation=True, padding='max_length', max_length=MAX_LEN, return_tensors='pt')
            item = {k:v.squeeze() for k,v in item.items()}
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_dataset = Dataset(train_df['text_clean'].tolist(), train_df['label_idx'].tolist())
    val_dataset = Dataset(val_df['text_clean'].tolist(), val_df['label_idx'].tolist())

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    training_args = TrainingArguments(
        output_dir=os.path.join(RESULTS_DIR,"bert_finetuned"),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=2e-5,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        seed=RANDOM_STATE
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        from sklearn.metrics import accuracy_score, f1_score
        return {"accuracy": accuracy_score(labels, preds), "f1_macro": f1_score(labels, preds, average='macro')}

    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset, compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(os.path.join(RESULTS_DIR,"bert_finetuned_final"))
    # save label encoder
    joblib.dump(le, os.path.join(RESULTS_DIR,"label_encoder.joblib"))
    print("BERT fine-tuning done.")
    return model, tokenizer, le

if __name__ == "__main__":
    df = pd.read_csv("merged/merged_all.csv")
    # create weak labels if unlabeled
    df = weak_label_with_vader(df)
    pipe, le = train_classical(df)
    # If you have stronger labels, put them in merged/labeled.csv and uncomment the finetune block:
    # labeled = pd.read_csv("merged/labeled.csv")
    # finetune_bert(labeled)
