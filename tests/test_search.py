import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import BM25_PATH  # noqa: E402

pytestmark = pytest.mark.skipif(not BM25_PATH.exists(), reason="index not built")


def test_search_finds_identifiers():
    from retrieve import search
    top = search("KAFKA-12345", 5)
    assert top and top[0]["key"] == "KAFKA-12345"
    hits = search("max.poll.interval.ms", 5)
    assert hits and any("max.poll.interval.ms" in h["text"] for h in hits)
    comp = search("rebalance", 5, "none")
    assert comp and all(h["component"] == "none" for h in comp)
