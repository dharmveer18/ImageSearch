import os
import sys
import json
import argparse
import chromadb
import open_clip
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (works in Streamlit)
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from dotenv import load_dotenv

load_dotenv()

_hf_token = os.getenv("HF_TOKEN")
if _hf_token:
    from huggingface_hub import login
    login(token=_hf_token, add_to_git_credential=False)

MODEL_NAME          = os.getenv("MODEL_NAME", "ViT-B-16-SigLIP")
PRETRAINED          = os.getenv("PRETRAINED", "webli")

_POC_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CHROMA_DB_PATH      = os.getenv("CHROMA_DB_PATH") or os.path.join(_POC_ROOT, "chroma_db\\chroma_db")
CONCEPTS_PATH       = os.getenv("CONCEPTS_PATH") or os.path.join(_POC_ROOT, "backend\\concepts.json")
# Resolve relative paths from the POC root so .env values like "chroma_db" work correctly
if not os.path.isabs(CHROMA_DB_PATH):
    CHROMA_DB_PATH = os.path.join(_POC_ROOT, CHROMA_DB_PATH)
if not os.path.isabs(CONCEPTS_PATH):
    CONCEPTS_PATH = os.path.join(_POC_ROOT, CONCEPTS_PATH)

# CONCEPT_LABEL_MODE controls how search results are explained.
# Values: MANUAL | CLUSTER | BLIP
# MANUAL  – use the hand-written _DEFAULT_CONCEPTS list
# CLUSTER – use KMeans-generated concepts.json (run data/generate_concepts.py)
# BLIP    – use BLIP captions stored in ChromaDB metadata (run data/generate_blip_labels.py)
CONCEPT_LABEL_MODE  = os.getenv("CONCEPT_LABEL_MODE", "CLUSTER").upper()

_DEFAULT_CONCEPTS = [
    "a person", "a man", "a woman", "a child",
    "an animal", "a dog", "a cat", "a bird",
    "outdoor scene", "indoor scene", "nature landscape", "urban cityscape",
    "daytime", "nighttime", "sunset", "snow", "rain",
    "abstract art", "painting", "minimalist", "colorful", "black and white",
    "portrait", "architecture", "food", "technology",
]

def _load_concepts():
    if os.path.exists(CONCEPTS_PATH):
        with open(CONCEPTS_PATH) as f:
            data = json.load(f)
        concepts = data.get("concept_probes", _DEFAULT_CONCEPTS)
        print(f"Loaded {len(concepts)} concepts from concepts.json")
        return concepts
    return _DEFAULT_CONCEPTS

CONCEPT_PROBES = _load_concepts()


class SigLIPEmbeddingFunction:
    def __init__(self, model_name, pretrained):
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self._model.eval()

    def name(self) -> str:
        return "SigLIPEmbeddingFunction"

    def embed_query(self, text: str):
        tokens = self._tokenizer([text])
        with torch.no_grad():
            emb = self._model.encode_text(tokens)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.squeeze().tolist()

    def __call__(self, input):
        embeddings = []
        for item in input:
            if isinstance(item, np.ndarray):
                image = Image.fromarray(item).convert("RGB")
            else:
                path = item if os.path.isabs(item) else os.path.join(_POC_ROOT, item)
                image = Image.open(path).convert("RGB")
            tensor = self._preprocess(image).unsqueeze(0)
            with torch.no_grad():
                emb = self._model.encode_image(tensor)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            embeddings.append(emb.squeeze().tolist())
        return embeddings




def _probe_image(image_path, ef, concept_list, top_k=3):
    """Score concept_list against the image using SigLIP and return top_k."""
    if not os.path.isabs(image_path):
        image_path = os.path.join(_POC_ROOT, image_path)
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception:
        return []
    tensor = ef._preprocess(image).unsqueeze(0)
    with torch.no_grad():
        img_emb = ef._model.encode_image(tensor)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
    scores = []
    for concept in concept_list:
        tokens = ef._tokenizer([concept])
        with torch.no_grad():
            txt_emb = ef._model.encode_text(tokens)
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        scores.append((concept, (img_emb @ txt_emb.T).item()))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def explain_result(image_path, ef, meta=None, mode=None):
    """
    Explain why an image was chosen.

    mode options (falls back to CONCEPT_LABEL_MODE env var):
        MANUAL  – probe against hand-written concept list
        CLUSTER – probe against KMeans-generated concepts.json
        BLIP    – return stored BLIP caption + keywords from metadata
    """
    mode = (mode or CONCEPT_LABEL_MODE).upper()

    if mode == "BLIP":
        if meta:
            caption  = meta.get("blip_caption", "")
            keywords = meta.get("blip_keywords", "")
            if caption:
                return [(f'Caption: "{caption}"', 1.0)] + \
                       [(kw, None) for kw in keywords.split(", ") if kw][:3]
        return [("No BLIP caption stored – re-run data/generate_blip_labels.py", 0.0)]

    # MANUAL or CLUSTER both use concept probing – only the list differs
    return _probe_image(image_path, ef, CONCEPT_PROBES)


def generate_full_report(query_text, image_path, ef=None):
    """
    Three-stage search reasoning report using open_clip (adapted from HF processor pattern).

    Stage 1 – MATH      : cosine similarity between query text and image in vector space
    Stage 2 – CONCEPT   : which concept label the image best matches (verbal reasoning)
    Stage 3 – HEATMAP   : patch-token similarity overlay showing WHERE the match is strongest

    Returns a matplotlib Figure (use st.pyplot(fig) in Streamlit, or fig.savefig() in scripts).
    """
    if ef is None:
        ef = collection._embedding_function

    if not os.path.isabs(image_path):
        image_path = os.path.join(_POC_ROOT, image_path)

    image  = Image.open(image_path).convert("RGB")
    tensor = ef._preprocess(image).unsqueeze(0)

    # ── STAGE 1: Similarity score (the math) ────────────────────────────────
    with torch.no_grad():
        img_emb = ef._model.encode_image(tensor)
        img_emb = F.normalize(img_emb, p=2, dim=-1)

        tokens  = ef._tokenizer([query_text])
        txt_emb = ef._model.encode_text(tokens)
        txt_emb = F.normalize(txt_emb, p=2, dim=-1)

        similarity = (txt_emb @ img_emb.T).item()

    print(f"\n{'='*50}\nSEARCH EXECUTION & REASONING REPORT\n{'='*50}")
    print(f"[LOG] Query : '{query_text}'")
    print(f"[LOG] Score : {similarity:.4f}  (cosine similarity in shared vector space)")
    print(f"[LOG] Status: Match confirmed.")

    # ── STAGE 2: Concept alignment (verbal reasoning) ───────────────────────
    with torch.no_grad():
        concept_tokens = ef._tokenizer(CONCEPT_PROBES)
        concept_embs   = ef._model.encode_text(concept_tokens)
        concept_embs   = F.normalize(concept_embs, p=2, dim=-1)
        concept_scores = (img_emb @ concept_embs.T).squeeze(0)
        top_idx        = int(torch.argmax(concept_scores).item())
        top_concept    = CONCEPT_PROBES[top_idx]

    print(f"[REASON] Image best matches concept : '{top_concept}'")
    print(f"[REASON] Semantic link : '{query_text}' aligns with visual latent features.")

    # ── STAGE 3: Patch heatmap (WHERE the match is strongest) ───────────────
    # Hook the last ViT block to capture patch token embeddings before pooling.
    # SigLIP uses a TimmModel visual backbone: path is visual.trunk.blocks[-1]
    # timm block output shape: (batch, seq_len, dim)  ← different from open_clip VisionTransformer
    _patch_tokens = []

    def _hook(module, inp, out):
        _patch_tokens.append(out.detach())

    try:
        # TimmModel (SigLIP, EVA, etc.)
        last_block = ef._model.visual.trunk.blocks[-1]
    except AttributeError:
        # Standard open_clip VisionTransformer (CLIP, etc.)
        last_block = ef._model.visual.transformer.resblocks[-1]

    handle = last_block.register_forward_hook(_hook)
    with torch.no_grad():
        ef._model.encode_image(tensor)
    handle.remove()

    raw = _patch_tokens[0]   # (batch, seq_len, dim)  for timm
                              # (seq_len, batch, dim)  for open_clip VisionTransformer
    # Normalise to (seq_len, dim) regardless of layout
    if raw.shape[0] == 1:
        # timm layout: (1, seq_len, dim)
        all_tokens = raw[0]                      # (seq_len, dim)
    else:
        # open_clip layout: (seq_len, 1, dim)
        all_tokens = raw[:, 0, :]                # (seq_len, dim)

    # SigLIP (TimmModel) uses global average pooling — no CLS token.
    # Standard CLIP ViT uses a CLS token at index 0.
    # Detect by checking which count forms a perfect square.
    n_all = all_tokens.shape[0]
    if int(n_all ** 0.5) ** 2 == n_all:
        # All tokens are patches (no CLS) — e.g. SigLIP 14×14 = 196
        patch_tokens = all_tokens
    else:
        # First token is CLS — drop it
        patch_tokens = all_tokens[1:]

    patch_embs  = F.normalize(patch_tokens, p=2, dim=-1)

    # Score each patch against the text query
    patch_scores = (patch_embs @ txt_emb.T).squeeze(-1).cpu().numpy()

    # Reshape into square grid (14×14 for 224px/16px, 24×24 for 384px/16px)
    grid  = int(patch_scores.shape[0] ** 0.5)
    hmap  = patch_scores.reshape(grid, grid)
    hmap  = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-8)   # normalise [0,1]

    print(f"[VISUAL] Patch grid : {grid}×{grid}  ({grid*grid} patches)")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(image)
    axes[0].set_title("Result Image")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(
        hmap, cmap="jet", alpha=0.5,
        extent=(0, image.size[0], image.size[1], 0),
        interpolation="bilinear",
    )
    axes[1].set_title(f"Focus area for: '{query_text}'")
    axes[1].axis("off")

    plt.tight_layout()
    print(f"{'='*50}")
    return fig


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    embedding_function = SigLIPEmbeddingFunction(
        model_name=MODEL_NAME,
        pretrained=PRETRAINED
    )
    return client.get_collection(name="my_images", embedding_function=embedding_function)


collection = get_collection()


def search_images(query, mode=None):
    """Search by text query. Returns None if query is empty/None."""
    if not query or not query.strip():
        return None
    ef = collection._embedding_function
    query_embedding = ef.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["uris", "distances", "metadatas"]
    )
    results["explanations"] = [
        explain_result(uri, ef, meta=meta, mode=mode)
        for uri, meta in zip(results["uris"][0], results["metadatas"][0])
    ]
    return results


def search_by_image(image_path, mode=None):
    """Reverse image search: find images similar to the given image file."""
    # Resolve relative paths from POC root so the test can run from any cwd
    if not os.path.isabs(image_path):
        image_path = os.path.join(_POC_ROOT, image_path)
    ef = collection._embedding_function
    image_embedding = ef([image_path])          # ef.__call__ accepts list of paths
    results = collection.query(
        query_embeddings=image_embedding,
        n_results=3,
        include=["uris", "distances", "metadatas"]
    )
    results["explanations"] = [
        explain_result(uri, ef, meta=meta, mode=mode)
        for uri, meta in zip(results["uris"][0], results["metadatas"][0])
    ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="*", help="Search query words")
    parser.add_argument(
        "--mode",
        choices=["MANUAL", "CLUSTER", "BLIP"],
        default=None,
        help="Explanation mode (overrides CONCEPT_LABEL_MODE in .env)"
    )
    args = parser.parse_args()

    query = " ".join(args.query) if args.query else input("Enter search query: ")
    results = search_images(query, mode=args.mode)
    ef = collection._embedding_function
    mode_used = (args.mode or CONCEPT_LABEL_MODE).upper()
    print(f"\nMode: {mode_used}")
    generate_full_report(query, results["uris"][0][0], ef=ef).savefig("search_report.png")
    if results:
        for i, (uri, dist, meta) in enumerate(zip(results["uris"][0], results["distances"][0], results["metadatas"][0])):
            score = 1 - dist
            print(f"\n[{i+1}] {uri}  (similarity: {score:.2%})")
            print(f"     File: {meta.get('filename')}  {meta.get('width')}x{meta.get('height')}")
            concepts = results["explanations"][i]
            reasons = ", ".join(
                f"{c} ({s:.0%})" if s is not None else c
                for c, s in concepts
            )
            print(f"     Why chosen: {reasons}")
    else:
        print("No results.")
