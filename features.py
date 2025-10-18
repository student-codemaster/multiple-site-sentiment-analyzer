# features.py
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import os
from transformers import AutoTokenizer, AutoModel
import torch

def tfidf_features(texts, max_features=20000, ngram_range=(1,2)):
    vect = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X = vect.fit_transform(texts)
    return X, vect

def bert_sentence_embeddings(texts, model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=32, device=None):
    # Use a sentence-transformers-style lightweight model; if not available, fall back to bert-base
    from transformers import AutoTokenizer, AutoModel
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    all_embs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, return_tensors='pt', max_length=128).to(device)
            out = model(**encoded, return_dict=True)
            if hasattr(out, 'pooler_output') and out.pooler_output is not None:
                emb = out.pooler_output.cpu().numpy()
            else:
                # mean pooling of last hidden state
                last = out.last_hidden_state
                mask = encoded['attention_mask'].unsqueeze(-1).expand(last.size()).float()
                emb = (last * mask).sum(1) / mask.sum(1)
                emb = emb.cpu().numpy()
            all_embs.append(emb)
    return np.vstack(all_embs)

if __name__ == "__main__":
    import pandas as pd
    df = pd.read_csv("merged/merged_all.csv")
    texts = df['text_clean'].astype(str).tolist()[:200]  # quick test
    emb = bert_sentence_embeddings(texts)
    print("BERT embeddings shape:", emb.shape)
