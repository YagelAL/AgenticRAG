import os
import re
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW = ROOT / "data" / "raw"
INDEX = ROOT / "data" / "index"
EVAL = ROOT / "data" / "eval"
QDRANT_PATH = INDEX / "qdrant"
BM25_PATH = INDEX / "bm25.pkl"
TICKETS_PATH = ROOT / "data" / "tickets.json"
CHUNKS_PATH = ROOT / "data" / "chunks.json"

KEY_RE = re.compile(r"KAFKA-\d+", re.I)
# Unicode tag chars, lone surrogates, zero-width, bidi controls and isolates, variation selectors: invisible to humans, readable by the LLM
INVISIBLE_RE = re.compile("[\u00AD\u034F\u061C\u115F\u1160\u180E\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u2069\uFE00-\uFE0F\uFEFF\u3164\uFFA0"
                          "\uD800-\uDFFF\U000E0000-\U000E007F\U000E0100-\U000E01EF]")


def strip_invisible(text):
    return INVISIBLE_RE.sub("", text or "")

JIRA = "https://issues.apache.org/jira"
MAX_KEY = 21669
PAGE_SIZE = 1000

CHUNK_WORDS = 180
CHUNK_OVERLAP = 40
COLLECTION = "kafka"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_N = 50
RRF_K = 60
TOP_K = 5
MAX_LOOPS = 2

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "EMPTY")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
