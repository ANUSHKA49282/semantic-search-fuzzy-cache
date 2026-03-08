import numpy as np
import skfuzzy as fuzz

class FuzzyCluster:

    def __init__(self, n_clusters=10):

        self.n_clusters = n_clusters

    def fit(self, embeddings):

        data = np.array(embeddings).T

        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data,
            self.n_clusters,
            2,
            error=0.005,
            maxiter=1000
        )

        self.centers = cntr
        self.membership = u

    def get_distribution(self, doc_index):

        return self.membership[:, doc_index]