import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pickle
import numpy as np

from data.load_documents import load_documents
from data.preprocess import clean_text


print("Loading documents...")

docs, categories = load_documents()

docs = [clean_text(d) for d in docs]


print("Loading clustering model...")

with open("cluster_model.pkl", "rb") as f:
    cluster_model = pickle.load(f)


membership = cluster_model.membership


num_clusters = membership.shape[0]
num_docs = membership.shape[1]

print("\nTotal clusters:", num_clusters)
print("Total documents:", num_docs)


print("\nCluster sizes (dominant membership):")

cluster_counts = [0] * num_clusters

for i in range(num_docs):

    dominant = np.argmax(membership[:, i])

    cluster_counts[dominant] += 1


for i in range(num_clusters):

    print(f"Cluster {i}: {cluster_counts[i]} documents")


print("\nExample documents per cluster:")

for c in range(num_clusters):

    print("\nCluster", c)

    shown = 0

    for i in range(num_docs):

        dominant = np.argmax(membership[:, i])

        if dominant == c:

            print("-", docs[i][:120])

            shown += 1

            if shown == 3:
                break


print("\nBoundary (uncertain) documents:")

for i in range(num_docs):

    dist = membership[:, i]

    top2 = np.sort(dist)[-2:]

    if abs(top2[1] - top2[0]) < 0.05:

        print("\nUncertain document:")
        print(docs[i][:200])

        break