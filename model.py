import os, json, numpy as np, joblib
from sentence_transformers import SentenceTransformer

MODEL_DIR = "model_data"

class MedicineRecommender:
    def __init__(self):
        self.emb = np.load(f"{MODEL_DIR}/embeddings.npy")
        with open(f"{MODEL_DIR}/meta.json") as f:
            self.meta = json.load(f)
        self.nn = joblib.load(f"{MODEL_DIR}/nn.joblib")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def find(self, query, top_k=5):
        q_emb = self.model.encode([query], convert_to_numpy=True)
        dists, idxs = self.nn.kneighbors(q_emb, n_neighbors=top_k+5)
        results = []
        for d, i in zip(dists[0], idxs[0]):
            results.append({
                k: self.meta[k][i] for k in self.meta
            } | {"score": float(1-d)})
        return results[:top_k]
