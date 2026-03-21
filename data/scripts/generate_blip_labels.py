"""
generate_blip_labels.py
-----------------------
Captions every image in the DB using BLIP, extracts keywords,
and stores them back into ChromaDB metadata as:
    blip_caption   : "a blue ceramic vase on a wooden table"
    blip_keywords  : "blue, ceramic, vase, wooden, table"

Run as script (from POC/):
    py data/generate_blip_labels.py

Import as module:
    from data.generate_blip_labels import generate_blip_labels
    generate_blip_labels()
"""

import os
import re
import chromadb
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

_hf_token = os.getenv("HF_TOKEN")
if _hf_token:
    from huggingface_hub import login
    login(token=_hf_token, add_to_git_credential=False)

CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chroma_db")

# Stop words to drop from keyword extraction
_STOP = {
    "a", "an", "the", "of", "on", "in", "at", "to", "is", "are", "and",
    "with", "by", "for", "that", "this", "there", "it", "its", "from",
    "over", "under", "some", "very", "more", "also", "as", "or", "be",
    "has", "have", "been", "was", "were", "do", "does", "done",
}


def _load_blip():
    from transformers import BlipProcessor, BlipForConditionalGeneration
    import torch
    print("Loading BLIP captioning model...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model     = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    model.eval()
    return processor, model


def _caption(image_path, processor, model):
    import torch
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception:
        return "", ""
    inputs = processor(image, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(out[0], skip_special_tokens=True)
    # Extract keywords: unique non-stop words, alphabetic, length > 2
    words = re.findall(r"[a-z]+", caption.lower())
    keywords = list(dict.fromkeys(w for w in words if w not in _STOP and len(w) > 2))
    return caption, ", ".join(keywords)


def generate_blip_labels(verbose=True):
    """
    Caption all images in ChromaDB with BLIP and store results in metadata.

    Returns:
        dict mapping image_id → {"caption": str, "keywords": str}
    """
    processor, model = _load_blip()

    client     = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_collection("my_images")
    data       = collection.get(include=["uris", "metadatas"])

    ids       = data["ids"]
    uris      = data["uris"]
    metadatas = data["metadatas"]

    results = {}
    total   = len(ids)

    for i, (img_id, uri, meta) in enumerate(zip(ids, uris, metadatas)):
        if verbose:
            print(f"[{i+1}/{total}] Captioning {os.path.basename(uri)} ...", end=" ")

        caption, keywords = _caption(uri, processor, model)

        updated_meta = {**meta, "blip_caption": caption, "blip_keywords": keywords}
        collection.update(ids=[img_id], metadatas=[updated_meta])

        results[img_id] = {"caption": caption, "keywords": keywords}

        if verbose:
            print(f'"{caption}"')

    if verbose:
        print(f"\nDone. Stored BLIP labels for {total} images.")

    return results


if __name__ == "__main__":
    generate_blip_labels()
