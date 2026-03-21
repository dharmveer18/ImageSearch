import os

from dotenv import load_dotenv
import chromadb
from chromadb.utils.data_loaders import ImageLoader
import open_clip
import torch
from PIL import Image
import numpy as np
import glob

load_dotenv()
IMAGE_DIR = os.getenv("IMAGE_DIR")
MODEL_NAME = os.getenv("MODEL_NAME")
PRETRAINED = os.getenv("PRETRAINED")
CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chroma_db")


class SigLIPEmbeddingFunction:
    """Custom embedding function for SigLIP models via open_clip."""

    def __init__(self, model_name, pretrained):
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self._model.eval()

    def name(self) -> str:
        return "SigLIPEmbeddingFunction"

    def __call__(self, input):
        embeddings = []
        for item in input:
            if isinstance(item, np.ndarray):
                image = Image.fromarray(item).convert("RGB")
            else:
                image = Image.open(item).convert("RGB")
            tensor = self._preprocess(image).unsqueeze(0)
            with torch.no_grad():
                emb = self._model.encode_image(tensor)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            embeddings.append(emb.squeeze().tolist())
        return embeddings


# 1. Setup Persistent Database
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# 2. Define SigLIP Embedding Function
embedding_function = SigLIPEmbeddingFunction(
    model_name=MODEL_NAME,
    pretrained=PRETRAINED
)

# 3. Create the Collection (drop first so re-ingesting always produces fresh, complete metadata)
try:
    client.delete_collection(name="my_images")
    print("Dropped existing collection.")
except Exception:
    pass  # collection didn't exist yet

collection = client.create_collection(
    name="my_images",
    embedding_function=embedding_function,
    data_loader=ImageLoader(),
    metadata={"hnsw:space": "cosine"}
)


image_files = glob.glob(os.path.join(IMAGE_DIR, "*.*"))

# 5. Add to Chroma
print(f"Indexing {len(image_files)} images...")

def get_image_metadata(path):
    try:
        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
    except Exception:
        width, height, mode = 0, 0, "unknown"
    filename = os.path.basename(path)
    return {
        "path": path,
        "filename": filename,
        "width": width,
        "height": height,
        "color_mode": mode,
    }

metadatas = [get_image_metadata(p) for p in image_files]

collection.add(
    ids=[f"img_{i}" for i in range(len(image_files))],
    uris=image_files,
    metadatas=metadatas
)
print("Done! Database created in ./chroma_db")

# ── Generate concept labels (both methods) ────────────────────────────────────
print("\n--- Generating CLUSTER concept probes ---")
from generate_concepts import generate_concepts
generate_concepts(n_clusters=5, verbose=True)

print("\n--- Generating BLIP captions ---")
from generate_blip_labels import generate_blip_labels
generate_blip_labels(verbose=True)

print("\nIngestion complete. Use CONCEPT_LABEL_MODE in .env to choose explanation mode.")
