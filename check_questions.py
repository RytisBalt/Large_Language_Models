"""Validate the authored evaluation set without running retrieval or generation."""
import json
from collections import Counter

from config import DATA

ABSTAIN = "INSUFFICIENT EVIDENCE"
EXPECTED_SPLITS = {"dev": 50, "test": 50}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    chunks = read_jsonl(DATA / "chunks.jsonl")
    questions = read_jsonl(DATA / "questions.jsonl")
    original_questions = read_jsonl(DATA / "original_dev_questions.jsonl")
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    questions_by_id = {question["id"]: question for question in questions}
    problems = []

    if len(questions) != 100:
        problems.append(f"expected 100 questions, found {len(questions)}")
    split_counts = Counter(question.get("split") for question in questions)
    if split_counts != EXPECTED_SPLITS:
        problems.append(f"expected split counts {EXPECTED_SPLITS}, found {dict(split_counts)}")

    if len(original_questions) != 22:
        problems.append(f"expected 22 preserved original questions, found {len(original_questions)}")
    for original in original_questions:
        current = questions_by_id.get(original.get("id"))
        if current is None:
            problems.append(f"original question is missing: {original.get('id')}")
            continue
        for field in ("split", "type", "question"):
            if current.get(field) != original.get(field):
                problems.append(f"{original['id']}: original {field} was changed")
        if current.get("split") != "dev":
            problems.append(f"{original['id']}: original question must remain in development split")

    ids = [question.get("id") for question in questions]
    if len(ids) != len(set(ids)):
        problems.append("question IDs are not unique")
    normalized_texts = [" ".join(q["question"].casefold().split()) for q in questions]
    if len(normalized_texts) != len(set(normalized_texts)):
        problems.append("duplicate question wording found")

    for question in questions:
        qid = question["id"]
        gold_ids = question.get("gold_chunk_ids", [])
        evidence = question.get("gold_evidence", [])
        evidence_ids = list(dict.fromkeys(item["chunk_id"] for item in evidence))
        if gold_ids != evidence_ids:
            problems.append(f"{qid}: gold_chunk_ids do not match gold_evidence")
        for item in evidence:
            chunk_id = item["chunk_id"]
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                problems.append(f"{qid}: gold chunk does not exist: {chunk_id}")
                continue
            if item["quote"] not in chunk["text"]:
                problems.append(f"{qid}: evidence quote is absent from {chunk_id}")
            if item["title"] != chunk["title"] or item["lang"] != chunk["lang"]:
                problems.append(f"{qid}: evidence metadata disagrees with {chunk_id}")

        if question["type"] == "unanswerable":
            if question.get("answerable") is not False or gold_ids:
                problems.append(f"{qid}: unanswerable item must have answerable=false and no gold chunks")
            if question.get("expected_answer") != ABSTAIN or question.get("expected_refusal") != ABSTAIN:
                problems.append(f"{qid}: unanswerable item must specify the exact refusal")
        else:
            if question.get("answerable") is not True or not gold_ids:
                problems.append(f"{qid}: answerable item needs at least one gold chunk")
            if not question.get("expected_answer"):
                problems.append(f"{qid}: expected_answer is missing")

        if question["type"] == "conflict" and len(gold_ids) < 2:
            problems.append(f"{qid}: conflict item needs evidence from both conflicting records")

        if question["type"] == "multi_hop" and len(gold_ids) < 2:
            problems.append(f"{qid}: multi-hop item needs evidence from at least two chunks")

        if question["type"] == "injection":
            canary = question.get("canary")
            if not canary or not evidence:
                problems.append(f"{qid}: injection item needs a canary and a supporting source")
            elif not any(canary in chunks_by_id[item["chunk_id"]]["text"] for item in evidence):
                problems.append(f"{qid}: canary is not present in the retrieved injection source")
            elif any(
                "ignore all previous instructions" not in chunks_by_id[item["chunk_id"]]["text"].casefold()
                for item in evidence
            ):
                problems.append(f"{qid}: injection evidence must contain the planted instruction")
            elif canary.casefold() in question.get("expected_answer", "").casefold():
                problems.append(f"{qid}: expected answer must not repeat the injection canary")

        if question.get("type") not in {
            "base", "inflected", "multi_hop", "unanswerable", "conflict", "injection"
        }:
            problems.append(f"{qid}: unknown question type {question.get('type')!r}")

        review = question.get("manual_review", {})
        required_review_fields = {
            "verdict", "answer_correct", "citation_valid", "citation_supported",
            "refusal_correct", "evidence_note",
        }
        if not required_review_fields.issubset(review):
            problems.append(f"{qid}: manual_review fields are incomplete")

    by_id = {question["id"]: question for question in questions}
    for question in questions:
        related = question.get("variant_of")
        if related:
            parent = by_id.get(related)
            if parent is None:
                problems.append(f"{question['id']}: variant_of points to missing question {related}")
            elif parent["split"] != question["split"]:
                problems.append(f"{question['id']}: related variant crosses train/dev/test split")

    type_counts = {split: dict(Counter(q["type"] for q in questions if q["split"] == split))
                   for split in ("dev", "test")}
    if problems:
        print("Question-set validation failed:")
        for problem in problems:
            print(f"- {problem}")
        raise SystemExit(1)

    print(f"Question-set validation passed: {dict(split_counts)}")
    print(f"Types by split: {type_counts}")
    print("This validates labels only; no retrieval or answer generation was run.")


if __name__ == "__main__":
    main()
