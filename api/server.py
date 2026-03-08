from fastapi import FastAPI
from pydantic import BaseModel

from services.search_service import SearchService


app = FastAPI()

service = SearchService()


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_system(request: QueryRequest):

    result = service.search(request.query)

    return {
        "query": request.query,
        "cache_hit": result["cache_hit"],
        "matched_query": result["matched_query"],
        "similarity_score": result["similarity_score"],
        "result": result["result"],
        "dominant_cluster": result["cluster"]
    }


@app.get("/cache/stats")
def cache_stats():

    return service.cache.stats()


@app.delete("/cache")
def clear_cache():

    service.cache.clear()

    return {"message": "cache cleared"}