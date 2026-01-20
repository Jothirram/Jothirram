from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np, json, joblib, os
from sentence_transformers import SentenceTransformer

app = Flask(__name__, static_folder="static", static_url_path="/")
CORS(app)

MODEL_DIR = "model_data"
emb = np.load(f"{MODEL_DIR}/embeddings.npy")
with open(f"{MODEL_DIR}/meta.json") as f:
    meta = json.load(f)
nn = joblib.load(f"{MODEL_DIR}/nn.joblib")
model = SentenceTransformer('all-MiniLM-L6-v2')


def _meta_get(key, idx):
    """Helper to get meta values tolerant to key naming (singular/plural)."""
    if key in meta:
        arr = meta[key]
    elif key + 's' in meta:
        arr = meta[key + 's']
    elif key.endswith('s') and key[:-1] in meta:
        arr = meta[key[:-1]]
    else:
        return None
    if idx < 0 or idx >= len(arr):
        return None
    return arr[idx]


@app.route("/api/suggest", methods=["GET"])
def api_suggest():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"query": q, "results": []})
    q_low = q.lower()

    # Try exact match, then startswith to detect what the user likely means
    names_key = 'name' if ('name' in meta) else ('names' if 'names' in meta else None)
    names = meta.get(names_key) if names_key else list(meta.values())[0]

    matched_idx = None
    # exact match first
    for idx, name in enumerate(names):
        if not name:
            continue
        if name.strip().lower() == q_low:
            matched_idx = idx
            break
    # then startswith
    if matched_idx is None:
        for idx, name in enumerate(names):
            if not name:
                continue
            if name.strip().lower().startswith(q_low):
                matched_idx = idx
                break

    results = []

    # If we found a medicine the user likely meant, return alternatives by active ingredient (preferred)
    if matched_idx is not None:
        ai_key = 'active_ingredients' if 'active_ingredients' in meta else ('active_ingredient' if 'active_ingredient' in meta else 'active_ingredients')
        matched_ai = _meta_get(ai_key, matched_idx) if ai_key else None

        if matched_ai:
            matched_ai_low = matched_ai.strip().lower()
            # find other entries sharing the active ingredient
            for idx in range(len(names)):
                ai_val = _meta_get(ai_key, idx)
                if not ai_val:
                    continue
                ai_low = ai_val.strip().lower()
                # containment check to match combos like "Amoxicillin + Clavulanic acid"
                if matched_ai_low in ai_low:
                    # exclude the exact same item
                    name_val = _meta_get('name', idx)
                    orig_name = _meta_get('name', matched_idx)
                    if name_val and orig_name and name_val.strip().lower() == orig_name.strip().lower():
                        continue
                    results.append({
                        "id": int(_meta_get('id', idx)) if _meta_get('id', idx) is not None else idx,
                        "name": name_val,
                        "brand": _meta_get('brand', idx),
                        "active_ingredients": ai_val
                    })
                if len(results) >= 12:
                    break

        # If no results yet, try matching by same indication
        if not results:
            ind_key = 'indication' if 'indication' in meta else ('indications' if 'indications' in meta else 'indication')
            matched_ind = _meta_get(ind_key, matched_idx) if ind_key else None
            if matched_ind:
                matched_ind_low = matched_ind.strip().lower()
                for idx in range(len(names)):
                    ind_val = _meta_get(ind_key, idx)
                    if not ind_val:
                        continue
                    ind_low = ind_val.strip().lower()
                    if matched_ind_low in ind_low or ind_low in matched_ind_low:
                        name_val = _meta_get('name', idx)
                        orig_name = _meta_get('name', matched_idx)
                        if name_val and orig_name and name_val.strip().lower() == orig_name.strip().lower():
                            continue
                        results.append({
                            "id": int(_meta_get('id', idx)) if _meta_get('id', idx) is not None else idx,
                            "name": name_val,
                            "brand": _meta_get('brand', idx),
                            "active_ingredients": _meta_get('active_ingredients', idx)
                        })
                    if len(results) >= 12:
                        break

    # Fallback: starts-with across names
    if not results:
        limit = 12
        for idx, name in enumerate(names):
            if not name: continue
            if name.strip().lower().startswith(q_low):
                results.append({
                    "id": int(_meta_get('id', idx)) if _meta_get('id', idx) is not None else idx,
                    "name": name,
                    "brand": _meta_get('brand', idx),
                    "active_ingredients": _meta_get('active_ingredients', idx)
                })
            if len(results) >= limit:
                break

    return jsonify({"query": q, "results": results})


@app.get("/api/search")
def search():
    q = request.args.get("q", "")
    if not q:
        return jsonify({"error": "Query missing"}), 400
    q_emb = model.encode([q], convert_to_numpy=True)
    dists, idxs = nn.kneighbors(q_emb, n_neighbors=10)
    out = []
    seen = set()
    for d,i in zip(dists[0], idxs[0]):
        name = _meta_get('name', i)
        if name in seen: continue
        seen.add(name)
        # build object using meta keys
        item = {}
        for k in meta:
            val = _meta_get(k, i)
            item[k] = val
        item.update({"score": float(1-d)})
        out.append(item)
    return jsonify({"query": q, "results": out[:5]})


@app.get("/")
def home():
    return send_from_directory("static", "index.html")


if __name__ == "__main__":
    app.run(debug=True)
