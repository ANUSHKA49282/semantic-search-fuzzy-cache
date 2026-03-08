import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.load_documents import load_documents
from data.preprocess import clean_text
from embeddings.embedder import Embedder

from clustering.fuzzy_cluster import FuzzyCluster


import pickle

print("Loading documents...")

docs, categories = load_documents()

print("Cleaning documents...")

docs = [clean_text(d) for d in docs]

print("Generating embeddings...")

embedder = Embedder()

embeddings = embedder.embed_documents(docs)

print("Running fuzzy clustering...")

cluster_model = FuzzyCluster(n_clusters=10)

cluster_model.fit(embeddings)

print("Saving clustering model...")

with open("cluster_model.pkl", "wb") as f:
    pickle.dump(cluster_model, f)

print("Clustering completed!")