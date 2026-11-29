import json
from collections import Counter

chunks = [json.loads(line) for line in open("data/chunks.jsonl", encoding="utf-8") if line.strip()]
wiki = [c for c in chunks if c["source_type"] == "wikipedia"]
fixtures = [c for c in chunks if c["source_type"] != "wikipedia"]

print("Total chunks:", len(chunks))
print("Total documents:", len({c["doc_id"] for c in chunks}))
print("Wikipedia articles:", len({c["doc_id"] for c in wiki}), "| chunks:", len(wiki))
print("Fixture documents:", len({c["doc_id"] for c in fixtures}), "| chunks:", len(fixtures))
print("Wikipedia chunks by language:", dict(Counter(c["lang"] for c in wiki)))
print("Fixture chunks by language:", dict(Counter(c["lang"] for c in fixtures)))
print("Chunks per article (mean):", round(len(wiki) / len({c["doc_id"] for c in wiki}), 1))