"""Chunk raw docs (+ optional hand-written extra_docs.jsonl) into chunks.jsonl."""
import json
from config import DATA, CHUNK_WORDS, CHUNK_OVERLAP

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []

def chunk_text(text):
    words = text.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    for i in range(0, max(len(words), 1), step):
        piece = words[i:i + CHUNK_WORDS]
        if piece:
            yield " ".join(piece)
        if i + CHUNK_WORDS >= len(words):
            break

def main():
    # extra_docs.jsonl contains synthetic evaluation fixtures for conflict and
    # prompt-injection handling; these are explicitly marked in their metadata.
    source_docs = read_jsonl(DATA / "raw_docs.jsonl") + read_jsonl(DATA / "extra_docs.jsonl")
    docs_by_id = {}
    for doc in source_docs:
        previous = docs_by_id.get(doc["doc_id"])
        if previous and previous["text"] != doc["text"]:
            raise ValueError(f"Conflicting document text for doc_id {doc['doc_id']!r}")
        docs_by_id.setdefault(doc["doc_id"], doc)
    docs = list(docs_by_id.values())
    duplicate_count = len(source_docs) - len(docs)
    n = 0
    with open(DATA / "chunks.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            for j, c in enumerate(chunk_text(d["text"])):
                f.write(json.dumps({
                    "chunk_id": f"{d['doc_id']}#{j}", "doc_id": d["doc_id"],
                    "title": d["title"], "lang": d["lang"], "url": d.get("url", ""),
                    "revid": d.get("revid"), "source_type": d.get("source_type", "wikipedia"),
                    "source_note": d.get("source_note", ""), "license": d.get("license"),
                    "text": c}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{len(docs)} unique docs -> {n} chunks ({duplicate_count} duplicate source records skipped)")

if __name__ == "__main__":
    main()
