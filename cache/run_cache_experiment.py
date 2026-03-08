import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import random

from embeddings.embedder import Embedder
from cache.semantic_cache import SemanticCache


queries = [
    "space satellite launch",
    "satellite launched into orbit",
    "rocket launch mission",
    "computer graphics rendering",
    "3d rendering graphics",
    "gpu rendering technology",
    "baseball match results",
    "baseball team performance",
    "medical cancer treatment",
    "cancer therapy research",
    "politics middle east conflict",
    "middle east war politics",
    "religion debate god",
    "atheism religious debate",
]


embedder = Embedder()


def run_experiment(threshold):

    print("\nRunning experiment with threshold:", threshold)

    cache = SemanticCache(threshold=threshold)

    for _ in range(100):

        query = random.choice(queries)

        embedding = embedder.embed_query(query)

        hit, entry, score = cache.lookup(embedding, cluster_id=0)

        if not hit:

            result = "dummy result"

            cache.add(query, embedding, result, cluster_id=0)

    stats = cache.stats()

    print("Total entries:", stats["total_entries"])
    print("Hit count:", stats["hit_count"])
    print("Miss count:", stats["miss_count"])
    print("Hit rate:", stats["hit_rate"])


thresholds = [0.70, 0.80, 0.90, 0.95]

for t in thresholds:

    run_experiment(t)