from data.load_documents import load_documents
from data.preprocess import clean_text
from embeddings.embedder import Embedder
from vector_store.faiss_store import VectorStore

import pickle

print("Loading documents...")

docs, categories = load_documents()

print("Cleaning text...")

docs = [clean_text(d) for d in docs]

print("Generating embeddings...")

embedder = Embedder()

embeddings = embedder.embed_documents(docs)

print("Embedding shape:", len(embeddings))

print("Building FAISS index...")

dimension = len(embeddings[0])

vector_store = VectorStore(dimension)

vector_store.add(embeddings, docs)

print("Saving vector database...")

with open("vector_db.pkl", "wb") as f:
    pickle.dump(vector_store, f)

print("Done! Vector DB created.")