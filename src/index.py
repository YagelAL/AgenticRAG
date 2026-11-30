import json
import pickle
import sys
import time

import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import ingest
from config import (CHUNK_WORDS, BM25_PATH, CHUNKS_PATH, COLLECTION, EMBED_MODEL, QDRANT_PATH, TICKETS_PATH)
from retrieve import tokenize


def split_long(chunks, tok, limit=500):
    out = []
    for c in chunks:
        head, _, body = c["text"].partition("\n")
        if len(tok(c["text"])["input_ids"]) <= limit or len(body.split()) < 2:
            out.append(c)
            continue
        words = body.split()
        mid = len(words) // 2
        halves = [{**c, "text": f"{head}\n{' '.join(w)}"} for w in (words[:mid], words[mid:])]
        out += split_long(halves, tok, limit)
    return out


def main():
    t0 = time.time()
    tickets = json.loads(TICKETS_PATH.read_text())
    size = int(sys.argv[1]) if len(sys.argv) > 1 else CHUNK_WORDS
    chunks = ingest.build_chunks(tickets, size)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(EMBED_MODEL, device=device)
    model.max_seq_length = 512
    n_tok = [len(x) for x in model.tokenizer([c["text"] for c in chunks])["input_ids"]]
    over_before = sum(n > 512 for n in n_tok) / len(n_tok)
    chunks = split_long(chunks, model.tokenizer)
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    CHUNKS_PATH.write_text(json.dumps(chunks))
    texts = [c["text"] for c in chunks]
    n_tok = [len(x) for x in model.tokenizer(texts)["input_ids"]]
    over = sum(n > 512 for n in n_tok) / len(n_tok)
    vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    import shutil
    shutil.rmtree(QDRANT_PATH, ignore_errors=True)
    client = QdrantClient(path=str(QDRANT_PATH))
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
    for i in range(0, len(chunks), 256):
        client.upsert(COLLECTION, [PointStruct(id=c["chunk_id"], vector=v.tolist(), payload=c)
                                   for c, v in zip(chunks[i:i + 256], vecs[i:i + 256])])
    count = client.count(COLLECTION).count
    client.close()

    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": [c["chunk_id"] for c in chunks]}, f)
    print(f"device={device} chunk_words={size} tickets={len(tickets)} chunks={len(chunks)} qdrant_count={count}")
    print(f">512 tokens: {over:.2%} (before token split {over_before:.2%})  wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
