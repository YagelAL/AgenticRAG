import argparse
import json
import os
import random
import re
import time
from collections import defaultdict
from itertools import zip_longest

import numpy as np

from config import EVAL, KEY_RE, TICKETS_PATH

MODES = ["dense", "bm25", "hybrid"]
KS = [1, 3, 5, 10]
BOOT = 10_000
STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "do", "does", "how", "what",
        "why", "when", "can", "i", "it", "that", "this", "with", "as", "at", "by", "from", "my", "you", "should"}
ID_RE = re.compile(r"[A-Za-z].*[._]|[a-z][A-Z]")
OVERLAP_MAX = 0.8


def ci(values, rng):
    v = np.asarray(values, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    means = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def words(text):
    return {w.strip(".") for w in re.findall(r"[a-z0-9_.]+", text.lower())} - {""} - STOP


def overlap(q, t):
    qw = words(q)
    return len(qw & words(t["summary"] + " " + t["description"])) / max(1, len(qw))


def leaky(q, t):
    if KEY_RE.search(q):
        return True
    tw = words(t["summary"] + " " + t["description"])
    for tok in re.findall(r"[A-Za-z0-9_.]+", q):
        tok = tok.strip(".")
        if ID_RE.search(tok) and tok.lower() in tw:
            return True
    return overlap(q, t) > OVERLAP_MAX


def build(n, out):
    from agent import LLM, UNTRUSTED, fence
    llm = LLM()
    tickets = [t for t in json.load(open(TICKETS_PATH)) if len(t["description"]) >= 300]
    by_comp = defaultdict(list)
    for t in tickets:
        by_comp[t["component"]].append(t)
    rng = random.Random(0)
    for v in by_comp.values():
        rng.shuffle(v)
    order = [t for group in zip_longest(*(by_comp[c] for c in sorted(by_comp))) for t in group if t]
    kept, dropped, overlaps = 0, 0, []
    tmp = f"{out}.tmp"
    with open(tmp, "w") as f:
        for t in order:
            if kept >= n:
                break
            q = llm.text("Write one natural question a Kafka user might ask whose answer is in this ticket. Paraphrase, "
                         "do not copy the title. Do not include ticket ids, class names or config names. Output only "
                         "the question." + UNTRUSTED, fence(t["key"], t["description"][:1500])).strip()
            if not q or leaky(q, t):
                dropped += 1
                continue
            overlaps.append(overlap(q, t))
            f.write(json.dumps({"question": q, "gold": [t["key"]] + t["duplicates"], "source": "llm",
                                "component": t["component"]}) + "\n")
            kept += 1
    os.replace(tmp, out)
    print(f"wrote {kept}/{n} questions to {out}; dropped {dropped} leaky/empty; "
          f"mean question-ticket token overlap {np.mean(overlaps) if overlaps else float('nan'):.2f}")


def retrieval(path):
    from retrieve import search
    qs = load(path)
    rng = np.random.default_rng(0)
    ranks = {m: [] for m in MODES}
    skipped = 0
    for q in qs:
        text = KEY_RE.sub("", q["question"]).strip()
        if not text:
            skipped += 1
            continue
        for m in MODES:
            keys = [r["key"] for r in search(text, max(KS), None, mode=m)]
            hit = [i + 1 for i, k in enumerate(keys) if k in q["gold"]]
            ranks[m].append(hit[0] if hit else 0)
    metrics = {m: {**{f"recall@{k}": [float(0 < r <= k) for r in ranks[m]] for k in KS},
                   "MRR": [1 / r if r else 0.0 for r in ranks[m]]} for m in MODES}
    print(f"file={path} n={len(ranks['hybrid'])} skipped_empty_after_key_strip={skipped} (percentile bootstrap 95% CI, {BOOT} resamples)")
    names = [f"recall@{k}" for k in KS] + ["MRR"]
    print(f"{'':8}" + "".join(f"{n:>22}" for n in names))
    for m in MODES:
        row = ""
        for n in names:
            mean, lo, hi = ci(metrics[m][n], rng)
            row += f"{mean:7.3f} [{lo:.3f},{hi:.3f}]"
        print(f"{m:8}" + row)
    for other in ("dense", "bm25"):
        for n in ("recall@5", "MRR"):
            d = np.array(metrics["hybrid"][n]) - np.array(metrics[other][n])
            mean, lo, hi = ci(d, rng)
            print(f"paired hybrid-{other} {n}: {mean:+.3f} [{lo:.3f},{hi:.3f}] n={len(d)}")


def agent(path):
    from agent import ask
    qs = load(path)
    rng = np.random.default_rng(0)
    hit, prec, cited, loops, lat = [], [], [], [], []
    skipped = 0
    for q in qs:
        r = ask(q["question"])
        if r["llm_down"]:
            skipped += 1
            continue
        c = r["citations"]
        hit.append(float(any(k in q["gold"] for k in c)))
        cited.append(float(len(c) > 0))
        if c:
            prec.append(sum(k in q["gold"] for k in c) / len(c))
        loops.append(r["loops"])
        lat.append(r["latency"])
    print(f"file={path} n={len(qs)} excluded_llm_down={skipped} n_scored={len(hit)}")
    for name, v in [("citation_hit", hit), ("citation_precision", prec), ("has_citation", cited),
                    ("avg_loops", loops), ("latency_s", lat)]:
        mean, lo, hi = ci(v, rng)
        print(f"{name:20}{mean:7.3f} [{lo:.3f},{hi:.3f}] n={len(v)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["build", "retrieval", "agent"], required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--file", default=str(EVAL / "questions.jsonl"))
    a = p.parse_args()
    {"build": lambda: build(a.n, a.file), "retrieval": lambda: retrieval(a.file), "agent": lambda: agent(a.file)}[a.mode]()
