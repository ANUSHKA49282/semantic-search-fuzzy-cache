# Semantic Search System with Fuzzy Clustering and Semantic Cache

## Overview

This project implements a lightweight semantic search system built on the 20 Newsgroups dataset (~20,000 documents). The system combines vector embeddings, fuzzy clustering, and a semantic cache layer to efficiently retrieve semantically similar documents.

The objective is to demonstrate how semantic embeddings, clustering, and caching can work together to reduce redundant computation and improve query response efficiency.

The system contains three main components:

1. Vector embeddings and vector database for semantic search
2. Fuzzy clustering to capture overlapping document topics
3. Semantic cache to reuse results for similar queries

---

## System Architecture

The system pipeline consists of the following stages:

1. Dataset Preprocessing

The 20 Newsgroups dataset contains noisy content such as email headers, signatures, URLs, and special characters. To improve semantic quality, the preprocessing step removes:
- email addresses
- URLs
- special characters
- extra whitespace

This produces cleaner text for embedding generation.

---

2. Embedding Generation

Each document is converted into a vector representation using the Sentence Transformers model:

all-MiniLM-L6-v2

This model was chosen because it is:
- lightweight
- fast
- effective for semantic similarity tasks

Each document is converted into a dense vector embedding that captures semantic meaning.

---

3. Vector Database

All document embeddings are stored in a FAISS vector index.

FAISS (Facebook AI Similarity Search) enables fast nearest-neighbor search in high-dimensional vector spaces. When a query is received, the system retrieves the most semantically similar documents using vector similarity.

The vector index is stored locally as:

vector_db.pkl

---

4. Fuzzy Clustering

The semantic structure of the dataset is discovered using Fuzzy C-Means clustering.

Unlike traditional clustering, fuzzy clustering allows each document to belong to multiple clusters with different membership probabilities.

Example:

Document: "Gun control law debate"

Cluster membership:

Cluster 2 -> 0.62  
Cluster 5 -> 0.28  
Cluster 7 -> 0.10  

This reflects the fact that real-world topics overlap. A document about gun legislation may belong to both political and legal discussions.

The clustering model is saved as:

cluster_model.pkl

Cluster analysis scripts are included to:
- examine cluster sizes
- view representative documents per cluster
- identify boundary documents with uncertain cluster membership

---

5. Semantic Cache

Traditional caching systems only reuse results when queries match exactly. This system implements a semantic cache that detects similar queries using embeddings.

When a query is received:
- the query is converted into an embedding
- cosine similarity is computed with cached queries
- if similarity exceeds a threshold, the cached result is returned

The cache stores entries in the form:

{
  query,
  embedding,
  result,
  cluster
}

The cache is also cluster-aware. Queries are only compared against cached queries belonging to the same cluster. This reduces lookup complexity and improves performance as the cache grows.

---

## Semantic Cache Threshold Experiment

The cache similarity threshold controls the trade-off between cache reuse and semantic accuracy.

Experiments were conducted with different similarity thresholds.

Results:

Threshold 0.70  
Hit Rate: 0.92  

Threshold 0.80  
Hit Rate: 0.88  

Threshold 0.90  
Hit Rate: 0.86  

Threshold 0.95  
Hit Rate: 0.86  

Lower thresholds produce more cache hits but increase the risk of incorrect matches. Higher thresholds ensure stronger semantic similarity but reduce cache reuse.

A threshold between 0.85 and 0.90 provides a good balance between accuracy and performance.

---

## FastAPI Service

The system exposes a REST API built with FastAPI.

The API provides three endpoints.

---

POST /query

Accepts a natural language query and performs the following steps:

1. Generate query embedding
2. Detect semantic cluster
3. Check semantic cache
4. If cache hit -> return cached result
5. If cache miss -> perform FAISS vector search
6. Store result in cache

Example request:

{
  "query": "space satellite launch"
}

Example response:

{
  "query": "space satellite launch",
  "cache_hit": true,
  "matched_query": "satellite launch mission",
  "similarity_score": 0.91,
  "result": "...retrieved document text...",
  "dominant_cluster": 3
}

---

GET /cache/stats

Returns statistics about cache usage.

Example response:

{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}

---

DELETE /cache

Clears the cache and resets statistics.

---

## Project Structure

semantic_search_system

api  
    server.py

services  
    search_service.py

cache  
    semantic_cache.py  
    run_cache_experiment.py  

clustering  
    fuzzy_cluster.py  
    run_clustering.py  
    analyze_clusters.py  

embeddings  
    embedder.py  

vector_store  
    faiss_store.py  

data  
    load_documents.py  
    preprocess.py  
    extract_dataset.py  

dataset  

vector_db.pkl  
cluster_model.pkl  

main.py  
requirements.txt  
README.md

---

## Running the Project

Step 1: Clone the repository

git clone <repository-url>  
cd semantic_search_system

---

Step 2: Create virtual environment

python -m venv venv

Activate environment

Windows:

venv\Scripts\activate

Mac/Linux:

source venv/bin/activate

---

Step 3: Install dependencies

pip install -r requirements.txt

---

Step 4: Build vector database

python main.py

---

Step 5: Run clustering

python clustering/run_clustering.py

---

Step 6: Start API server

uvicorn api.server:app --reload

Open the API documentation:

http://127.0.0.1:8000/docs

---

## Dataset

20 Newsgroups dataset

https://archive.ics.uci.edu/dataset/113/twenty+newsgroups

---

## Technologies Used

Python  
FastAPI  
Sentence Transformers  
FAISS  
Scikit-learn  
Scikit-fuzzy  
NumPy  
Pandas

---

## Key Features

Semantic document retrieval using vector embeddings  
Fuzzy clustering with overlapping topic membership  
Custom semantic cache implemented from scratch  
Cluster-aware cache lookup optimization  
Cache threshold experimentation and analysis  
REST API service using FastAPI

---

## Author

SUNKE ANUSHKA