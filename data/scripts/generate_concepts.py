"""
generate_concepts.py
--------------------
Generates CONCEPT_PROBES from your image DB using K-Means clustering
and writes them to backend/concepts.json.

Run as script:
    py data/generate_concepts.py
    py data/generate_concepts.py --clusters 8 --top-per-cluster 5

Import as module:
    from data.generate_concepts import generate_concepts
    concepts = generate_concepts()

from data.generate_concepts import generate_concepts

# Just get concepts without saving
result = generate_concepts(n_clusters=5, save=False, verbose=False)
concept_list = result["concept_probes"]

# Get concepts + full cluster report
result = generate_concepts(n_clusters=8)
print(result["cluster_report"])
"""

import os
import json
import argparse
import numpy as np
import torch
import open_clip
import chromadb
from dotenv import load_dotenv
from sklearn.cluster import KMeans

load_dotenv()

MODEL_NAME     = os.getenv("MODEL_NAME", "ViT-B-16-SigLIP")
PRETRAINED     = os.getenv("PRETRAINED", "webli")
CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chroma_db/chroma_db")
OUTPUT_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "concepts.json")

SEED_WORDS = [
    # People
    "a person", "a man", "a woman", "a child", "a crowd", "a portrait", "a face",
    # Animals
    "a dog", "a cat", "a bird", "a horse", "wildlife", "an animal",
    # Nature
    "a forest", "mountains", "ocean", "a beach", "a river", "a sunset",
    "clouds", "sky", "snow", "rain", "fog", "flowers", "trees",
    # Urban
    "a city", "a street", "architecture", "a building", "a bridge",
    # Art styles
    "abstract art", "a painting", "minimalist", "colorful", "black and white",
    "modern art", "classical art", "watercolor", "oil painting", "a sketch",
    # Objects
    "a vase", "furniture", "still life", "food", "a vehicle", "technology",
    "a sculpture", "ceramics", "fabric", "lighting",
    # Scene type
    "outdoor scene", "indoor scene", "nature landscape", "urban cityscape",
    # Time / mood
    "daytime", "nighttime", "warm tones", "cool tones", "dark mood", "bright scene",
    # Style
    "fashion", "sports", "interior design", "macro photography", "aerial view",
]


# ── Core functions ────────────────────────────────────────────────────────────

def _load_model():
    model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    tokenizer   = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    return model, tokenizer


def _fetch_embeddings():
    client     = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_collection("my_images")
    data       = collection.get(include=["embeddings", "uris"])
    return np.array(data["embeddings"], dtype=np.float32), data["uris"]


def _label_centroid(centroid, model, tokenizer, top_k):
    centroid_t = torch.tensor(centroid).unsqueeze(0)
    centroid_t = centroid_t / centroid_t.norm(dim=-1, keepdim=True)
    scores = []
    for word in SEED_WORDS:
        tokens = tokenizer([word])
        with torch.no_grad():
            txt_emb = model.encode_text(tokens)
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        scores.append((word, (centroid_t @ txt_emb.T).item()))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


# ── Public API ────────────────────────────────────────────────────────────────

def generate_concepts(n_clusters=5, top_per_cluster=4, save=True, verbose=True):
    """
    Generate concept probes from the image DB.

    Returns:
        dict with keys:
            'concept_probes' : list[str]   – deduplicated concepts to use in search
            'cluster_report' : dict        – per-cluster details
    """
    if verbose:
        print(f"Loading {MODEL_NAME}...")
    model, tokenizer = _load_model()

    if verbose:
        print("Fetching embeddings from ChromaDB...")
    embeddings, uris = _fetch_embeddings()
    if verbose:
        print(f"  {len(embeddings)} images found")

    n_clusters = min(n_clusters, len(embeddings))
    if verbose:
        print(f"Clustering into {n_clusters} groups...")
    km        = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels    = km.fit_predict(embeddings)
    centroids = km.cluster_centers_

    all_concepts   = []
    cluster_report = {}

    for cid in range(n_clusters):
        members  = [uris[i] for i, l in enumerate(labels) if l == cid]
        top      = _label_centroid(centroids[cid], model, tokenizer, top_per_cluster)
        concepts = [w for w, _ in top]

        cluster_report[f"cluster_{cid}"] = {
            "size":          len(members),
            "sample_images": [os.path.basename(m) for m in members[:3]],
            "concepts":      {w: round(float(s), 4) for w, s in top},
        }
        all_concepts.extend(concepts)

        if verbose:
            print(f"\nCluster {cid} ({len(members)} images):")
            for w, s in top:
                print(f"  {s:.2%}  {w}")

    # Deduplicate preserving order
    seen, unique = set(), []
    for c in all_concepts:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    result = {"concept_probes": unique, "cluster_report": cluster_report}

    if save:
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        with open(OUTPUT_PATH, "w") as f:
            json.dump(result, f, indent=2)
        if verbose:
            print(f"\n{'='*50}")
            print(f"Saved {len(unique)} concepts → {OUTPUT_PATH}")

    return result


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate concept probes from image DB")
    parser.add_argument("--clusters",        type=int, default=5, help="Number of K-Means clusters (default: 5)")
    parser.add_argument("--top-per-cluster", type=int, default=4, help="Top concepts per cluster (default: 4)")
    args = parser.parse_args()

    result = generate_concepts(
        n_clusters=args.clusters,
        top_per_cluster=args.top_per_cluster,
    )
    print(f"\nFinal concept probes: {result['concept_probes']}")
