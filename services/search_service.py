import pickle
import numpy as np

from embeddings.embedder import Embedder
from cache.semantic_cache import SemanticCache


class SearchService:

    def __init__(self):

        print("Loading vector database...")
        with open("vector_db.pkl", "rb") as f:
            self.vector_store = pickle.load(f)

        print("Loading cluster model...")
        with open("cluster_model.pkl", "rb") as f:
            self.cluster_model = pickle.load(f)

        self.embedder = Embedder()

        self.cache = SemanticCache()

    def detect_cluster(self, embedding):

        centers = self.cluster_model.centers

        similarities = []

        for center in centers:

            sim = np.dot(embedding, center) / (
                np.linalg.norm(embedding) * np.linalg.norm(center)
            )

            similarities.append(sim)

        return int(np.argmax(similarities))

    def search(self, query):

        embedding = self.embedder.embed_query(query)

        cluster = self.detect_cluster(embedding)

        hit, entry, score = self.cache.lookup(embedding, cluster)

        if hit:

            return {
                "cache_hit": True,
                "matched_query": entry["query"],
                "similarity_score": float(score),
                "result": entry["result"],
                "cluster": cluster
            }

        results = self.vector_store.search(embedding, k=3)

        result_text = results[0]

        self.cache.add(query, embedding, result_text, cluster)

        return {
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": 0,
            "result": result_text,
            "cluster": cluster
        }