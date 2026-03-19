import os

from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction
from chromadb.utils.data_loaders import ImageLoader
import glob

load_dotenv()     
IMAGE_DIR = os.getenv("IMAGE_DIR")
MODEL_NAME = os.getenv("MODEL_NAME")
PRETRAINED = os.getenv("PRETRAINED")
# 1. Setup Persistent Database
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Define SigLIP Embedding Function
# This ensures the "meaning" of the image is captured correctly
embedding_function = OpenCLIPEmbeddingFunction(
    model_name=MODEL_NAME, 
    checkpoint=PRETRAINED
)

# 3. Create the Collection
collection = client.get_or_create_collection(
    name="my_images",
    embedding_function=embedding_function,
    data_loader=ImageLoader()
)


image_files = glob.glob(os.path.join(IMAGE_DIR, "*.*"))

# 5. Add to Chroma
print(f"Indexing {len(image_files)} images...")
collection.add(
    ids=[f"img_{i}" for i in range(len(image_files))],
    uris=image_files,
    metadatas=[{"path": p} for p in image_files]
)
print("Done! Database created in ./chroma_db")