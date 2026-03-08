from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict


class SemanticCache:

    def __init__(self, threshold=0.9):

        # cache grouped by cluster
        self.cache = defaultdict(list)

        self.threshold = threshold

        self.hit_count = 0
        self.miss_count = 0

    def lookup(self, query_embedding, cluster_id):

        # only search queries inside the same cluster
        for entry in self.cache[cluster_id]:

            similarity = cosine_similarity(
                [query_embedding],
                [entry["embedding"]]
            )[0][0]

            if similarity >= self.threshold:

                self.hit_count += 1

                return True, entry, similarity

        self.miss_count += 1

        return False, None, None

    def add(self, query, embedding, result, cluster_id):

        self.cache[cluster_id].append({

            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster_id
        })

    def stats(self):

        total = self.hit_count + self.miss_count

        hit_rate = self.hit_count / total if total else 0

        total_entries = sum(len(v) for v in self.cache.values())

        return {
            "total_entries": total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }

    def clear(self):

        self.cache.clear()

        self.hit_count = 0
        self.miss_count = 0