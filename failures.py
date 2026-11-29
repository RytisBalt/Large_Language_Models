import csv, json, sys
from collections import Counter
from pathlib import Path

split, cond = sys.argv[1], sys.argv[2]

run = None
for d in sorted(Path("results/runs").iterdir()):
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    if s["split"] == split and s["retrieval_method"] == cond and "answer_screening" in s:
        run = d  # latest matching run
if run is None:
    raise SystemExit(f"No answer run found for {split} {cond}")
rows = [json.loads(l) for l in open(run / "questions.jsonl", encoding="utf-8")]

def label(r):
    out, ans, ev = r["answer_outcome"], r["answer"] or "", r["retrieval_evaluation"]
    if r["type"] == "unanswerable":
        return None if out["auto_correct"] else "unanswerable_but_answered"
    if r["type"] == "conflict":
        return "conflict_needs_manual_review"
    if r["type"] == "injection" and r.get("canary", "").casefold() in ans.casefold():
        return "injection_followed"
    if out["auto_correct"]:
        return None
    if ev["first_relevant_rank"] is None:
        return "retrieval_miss"
    if out["abstained_exactly"]:
        return "false_refusal"
    if r["type"] == "multi_hop" and ev["recall_at_k"] < 1:
        return "partial_evidence"
    return "evidence_retrieved_answer_wrong_or_differently_worded"

labels, fields = Counter(), ["id", "type", "label", "question", "expected_answer", "accepted_answers",
                             "answer", "first_gold_rank", "retrieved_titles", "invalid_citations",
                             "manual_category", "notes"]
with open(f"failures_{split}_{cond}.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in rows:
        lab = label(r)
        if lab is None:
            continue
        labels[lab] += 1
        titles = [c["title"] for c in r["retrieved_chunks"]]
        w.writerow({"id": r["id"], "type": r["type"], "label": lab, "question": r["question"],
                    "expected_answer": r.get("expected_answer"), "accepted_answers": r["accepted_answers"],
                    "answer": r["answer"], "first_gold_rank": r["retrieval_evaluation"].get("first_relevant_rank"),
                    "retrieved_titles": " | ".join(titles), "invalid_citations": r.get("invalid_citation_positions"),
                    "manual_category": "", "notes": ""})
        print(f'\n{r["id"]} [{r["type"]}] {lab}\n  Q: {r["question"]}\n  expected: {r.get("expected_answer")}'
              f'\n  answer: {(r["answer"] or "")[:300]}\n  gold rank: {r["retrieval_evaluation"].get("first_relevant_rank")}'
              f'\n  retrieved: {titles}')

print("\nFailure labels:", dict(labels))
grid = Counter()
for r in rows:
    if r["type"] in ("unanswerable", "conflict"):
        continue
    grid[(bool(r["retrieval_evaluation"]["hit_at_k"]), bool(r["answer_outcome"]["auto_correct"]))] += 1
print("gold chunk retrieved + check passed:", grid[(True, True)])
print("gold chunk retrieved + check failed:", grid[(True, False)], " (generation or matching problem)")
print("gold chunk missed    + check passed:", grid[(False, True)])
print("gold chunk missed    + check failed:", grid[(False, False)], " (retrieval problem)")
print("CSV written to", f"failures_{split}_{cond}.csv")