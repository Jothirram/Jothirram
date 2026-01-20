import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import os
import joblib

DATA_CSV = "data/medicines.csv"
MODEL_DIR = "model_data"
os.makedirs(MODEL_DIR, exist_ok=True)

def build_corpus(df):
    return (df['name'] + " | " +
            df['active_ingredients'] + " | " +
            df['indication'] + " | " +
            df['dosage_form']).tolist()

def main():
    df = pd.read_csv(DATA_CSV)
    texts = build_corpus(df)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    np.save(f"{MODEL_DIR}/embeddings.npy", embeddings)
    meta = df.to_dict(orient="list")

    with open(f"{MODEL_DIR}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    nn = NearestNeighbors(metric='cosine', algorithm='brute')
    nn.fit(embeddings)
    joblib.dump(nn, f"{MODEL_DIR}/nn.joblib")

if __name__ == "__main__":
    main()
