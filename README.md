Image Search POC: 
https://github.com/TIBHannover/iart-indexer
using SigLIP for multimodal embeddings
ChromaDB for vector storage and search

🏗️ Architecture & Logic
# Data Acquisition: 
Images are fetched from the Unsplash API.
# Vectorization: 
Google's SigLIP (Sigmoid Language-Image Pre-training) converts images into 768-dimensional vectors.
# Persistence: 
Vectors and metadata are stored in a local ChromaDB instance.
Also store actual images.

# Retrieval: 
  User search input convert into vector and do vector search, give top-k tokens to model and The Prompt: "Explain why this image matches the user's query. use top k tokens also

🚀 Quick Start for Developers

1. Environment SetupEnsure you have Python 3.9+ installed.
  We recommend using a virtual environment.
  source venv/bin/activate  
  # On Windows: venv\Scripts\activate
  pip install -r requirements.txt
2. copy env_example to .env file and set your config

3. Running the PipelineFollow these steps in order to initialize the database:
  StepScriptDescription

    # python scripts/download_images.py  
      Downloads 20-50 sample images into data/images/.
    # python scripts/ingestImages.py 
      Processes images through SigLIP and saves to chroma_db/.                                                        

🛠️ Tech StackFrontend: 


Vector DB: ChromaDB (Local persistent storage)
Model: SIGLIP via sentence-transformers



🔮 Next Steps & Roadmap

[ ] CI/CD: GitHub Actions (Automated script validation)

[ ] Streamlit (chosen for rapid POC iteration)

[ ] FastAPI Migration: Move search logic to a dedicated backend once multi-user support is needed.


[ ] XAI Integration: Connect OpenAI/Gemini API to generate "curator notes" for each match.

[ ] GitHub Action: Automate re-indexing when new images are added to the data/ folder.

[ ] https://github.com/TIBHannover/iart-indexer
# Automate to other developer the HandoverSince specific actions:
Requirement Locking:

Run pip freeze > requirements.txt before pushing so the other dev has the exact same library versions.

GitHub Action Validation: I have included the .github/workflows/poc-validation.yml logic in the README's context so they can see if their changes break the ingestion flow.

Local DB Sharing: Do not commit the chroma_db/ folder to Git. It is better to let the other dev run the ingest.py script locally to ensure their environment handles the model weights correctly.
