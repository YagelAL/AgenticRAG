import json
import re
import time

import requests

from config import CHUNKS_PATH, CHUNK_OVERLAP, CHUNK_WORDS, JIRA, MAX_KEY, PAGE_SIZE, RAW, TICKETS_PATH, strip_invisible

JQL = f"project=KAFKA AND resolution=Fixed AND key <= KAFKA-{MAX_KEY} ORDER BY key DESC"
FIELDS = "summary,description,comment,components,priority,status,created,issuelinks"
BOT_AUTHORS = {"githubbot", "asfgit"}
BOT_RE = re.compile(r"^(GitHub|Github) user .* (opened|closed) a pull request|^Issue resolved by pull request")


def fetch_page(start):
    path = RAW / f"page_{start:06d}.json"
    if path.exists():
        return json.loads(path.read_text())
    params = {"jql": JQL, "fields": FIELDS, "maxResults": PAGE_SIZE, "startAt": start}
    for attempt in range(5):
        try:
            r = requests.get(f"{JIRA}/rest/api/2/search", params=params, timeout=120,
                             headers={"User-Agent": "AgenticRAG-portfolio/0.1"})
        except requests.RequestException:
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code == 200:
            path.write_text(r.text)
            time.sleep(1)
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 2 ** attempt * 2)))
            continue
        r.raise_for_status()
    raise RuntimeError(f"page {start} failed")


def clean(text):
    text = strip_invisible(text).replace("\r\n", "\n").replace("\xa0", " ")
    text = re.sub(r"\{code[^}]*\}(.*?)\{code\}", lambda m: m.group(1).strip()[:1500], text, flags=re.S)
    text = re.sub(r"\{noformat\}(.*?)\{noformat\}", lambda m: m.group(1).strip()[:1500], text, flags=re.S)
    text = re.sub(r"\{(quote|panel[^}]*)\}", "", text)
    text = re.sub(r"\[~([^\]]+)\]", r"@\1", text)
    text = re.sub(r"\[([^\]|]+)\|[^\]]+\]", r"\1", text)
    text = re.sub(r"!\S+?!", "", text)
    text = re.sub(r"^h[1-6]\.\s*", "", text, flags=re.M)
    text = re.sub(r"\{\{(.*?)\}\}", r"\1", text)
    text = re.sub(r"(?<!\w)([*_+\-])(\S[^\n]*?\S)\1(?!\w)", r"\2", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def is_bot(c):
    author = (c.get("author") or {}).get("name", "")
    return author in BOT_AUTHORS or bool(BOT_RE.match((c.get("body") or "").strip()))


def split_words(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    words = [w[:60] for w in words]
    if len(words) <= size:
        return [text] if words else []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)
            if i == 0 or i + overlap < len(words)]


def build_ticket(issue, stats):
    f = issue["fields"]
    comps = [c["name"] for c in f.get("components") or []]
    comments = []
    for c in (f.get("comment") or {}).get("comments", []):
        if is_bot(c):
            stats["dropped"] += 1
            continue
        body = clean(c.get("body"))
        if len(body) < 20:
            stats["dropped"] += 1
            continue
        stats["kept"] += 1
        comments.append(body)
    dups = [l[k]["key"] for l in f.get("issuelinks") or [] for k in ("outwardIssue", "inwardIssue")
            if k in l and (l["type"]["name"] == "Duplicate")]
    return {"key": issue["key"], "summary": strip_invisible(f["summary"]), "description": clean(f.get("description")),
            "comments": comments, "component": comps[0] if comps else "none", "components": comps,
            "priority": (f.get("priority") or {}).get("name"), "status": (f.get("status") or {}).get("name"),
            "created": f.get("created"), "url": f"{JIRA}/browse/{issue['key']}", "duplicates": dups}


def build_chunks(tickets, size=CHUNK_WORDS):
    chunks = []
    for t in tickets:
        head = f"{t['key']}: {t['summary']}"
        base = {k: t[k] for k in ("key", "component", "components", "priority", "status", "created", "url", "summary")}
        parts = split_words(t["description"], size)
        for i, p in enumerate(parts or [""]):
            chunks.append({**base, "chunk_type": "description", "text": f"{head}\n{p}".strip() if i == 0 else f"{head}\n{p}"})
        group, n = [], 0
        pieces = [p for c in t["comments"] for p in split_words(c, size)]
        for c in pieces:
            if group and n + len(c.split()) > size:
                chunks.append({**base, "chunk_type": "comments", "text": f"{head}\n" + "\n".join(group)})
                group, n = [], 0
            group.append(c)
            n += len(c.split())
        if group:
            chunks.append({**base, "chunk_type": "comments", "text": f"{head}\n" + "\n".join(group)})
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    return chunks


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    issues, start, total = [], 0, None
    while total is None or start < total:
        page = fetch_page(start)
        total = page["total"]
        if not page["issues"]:
            break
        issues += page["issues"]
        start += len(page["issues"])
        print(f"fetched {start}/{total}")
    (RAW / "manifest.json").write_text(json.dumps({"jql": JQL, "total": total, "fetched": len(issues)}))
    stats = {"kept": 0, "dropped": 0}
    tickets = [build_ticket(i, stats) for i in issues]
    TICKETS_PATH.write_text(json.dumps(tickets))
    if CHUNKS_PATH.exists():
        CHUNKS_PATH.unlink()
        print("deleted stale chunks.json, run index.py next")
    print(f"tickets={len(tickets)} manifest_total={total} (run index.py to build chunks)")
    print(f"comments kept={stats['kept']} dropped(bot/short)={stats['dropped']}")


if __name__ == "__main__":
    main()
