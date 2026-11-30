import atexit
import json
import pickle
import re
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from config import (BM25_PATH, CHUNKS_PATH, COLLECTION, EMBED_MODEL, KEY_RE, QDRANT_PATH, QUERY_PREFIX, RRF_K,
                    TICKETS_PATH, TOP_K, TOP_N)

TOKEN_RE = re.compile(r"[a-z0-9_.\-]+")


def tokenize(text):
    tokens = []
    for t in TOKEN_RE.findall(text.lower()):
        t = t.strip(".-")
        if not t:
            continue
        tokens.append(t)
        parts = [p for p in re.split(r"[.\-_]", t) if p]
        if len(parts) > 1:
            tokens += parts
    return tokens


@lru_cache(maxsize=1)
def _load():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with open(BM25_PATH, "rb") as f:
        b = pickle.load(f)
    chunks = {c["chunk_id"]: c for c in json.loads(CHUNKS_PATH.read_text())}
    ids = b["chunk_ids"]
    if {c["key"] for c in chunks.values()} != {t["key"] for t in json.loads(TICKETS_PATH.read_text())}:
        raise RuntimeError("chunks.json and tickets.json keys differ, rerun index.py")
    if set(ids) != set(chunks) or len(ids) != len(chunks):
        raise RuntimeError("chunks.json and bm25 ids differ, rerun index.py")
    comps = np.array([chunks[i]["component"] for i in ids])
    by_key = {}
    for i in ids:
        by_key.setdefault(chunks[i]["key"], []).append(i)
    client = QdrantClient(path=str(QDRANT_PATH))
    atexit.register(client.close)
    if client.count(COLLECTION).count != len(ids):
        raise RuntimeError("Qdrant count and bm25 ids differ, rerun index.py")
    return {"by_key": by_key, "client": client, "model": SentenceTransformer(EMBED_MODEL, device=device),
            "bm25": b["bm25"], "ids": ids, "comps": comps, "chunks": chunks}


def dense_search(query, n=TOP_N, component=None):
    s = _load()
    vec = s["model"].encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    flt = Filter(must=[FieldCondition(key="component", match=MatchValue(value=component))]) if component else None
    pts = s["client"].query_points(COLLECTION, query=vec, query_filter=flt, limit=n).points
    return [p.id for p in pts]


def bm25_search(query, n=TOP_N, component=None):
    s = _load()
    scores = s["bm25"].get_scores(tokenize(query))
    if component:
        scores = np.where(s["comps"] == component, scores, -np.inf)
    order = np.argsort(-scores)[:n]
    return [s["ids"][i] for i in order if scores[i] > 0]


def rrf(*rankings):
    score = {}
    for r in rankings:
        for rank, cid in enumerate(r):
            score[cid] = score.get(cid, 0) + 1 / (RRF_K + rank + 1)
    return sorted(score, key=score.get, reverse=True)


def to_results(chunk_ids, k):
    chunks = _load()["chunks"]
    out, seen = [], set()
    for cid in chunk_ids:
        c = chunks[cid]
        if c["key"] in seen:
            continue
        seen.add(c["key"])
        out.append(c)
        if len(out) == k:
            break
    return out


def search(query, k=TOP_K, component=None, mode="hybrid"):
    if mode == "dense":
        ids = dense_search(query, component=component)
    elif mode == "bm25":
        ids = bm25_search(query, component=component)
    else:
        ids = rrf(dense_search(query, component=component), bm25_search(query, component=component))
        by_key = _load()["by_key"]
        exact = [i for k in KEY_RE.findall(query) for i in by_key.get(k.upper(), [])]
        if component:
            exact = [i for i in exact if _load()["chunks"][i]["component"] == component]
        ids = exact + ids
    return to_results(ids, k)
