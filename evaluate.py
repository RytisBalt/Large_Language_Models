"""Evaluate one RAG retrieval condition and preserve per-question evidence."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
import re

from config import DATA, EMBED_MODEL, LLM_MODEL, MAX_NEW_TOKENS, RESULTS, TOP_K
from retrieve import (
    BM25_B, BM25_K1, CONDITIONS, RERANK_CANDIDATES, RERANK_MODEL, RRF_C,
    Retriever, condition_settings,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fmt_duration(seconds):
    """Format seconds as e.g. 45s, 3m05s or 1h02m10s."""
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def make_logger(path):
    """Print a timestamped line and also append it to a log file.

    The log file can be followed from a second window, e.g.
    Get-Content results\\progress_dev_dense.log -Wait -Tail 5
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(message):
        line = f"{datetime.now().strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    return log


def evaluate_retrieval(question, hits, k):
    """Score ranked passages against manually assigned gold chunk IDs."""
    gold = set(question["gold_chunk_ids"])
    if not gold:
        return {
            "applicable": False,
            "reason": "unanswerable question has no gold evidence chunks",
            "hit_at_k": None,
            "recall_at_k": None,
            "precision_at_k": None,
            "reciprocal_rank": None,
            "relevant_retrieved_chunk_ids": [],
        }

    seen = set()
    ranked_ids = []
    for hit in hits:
        chunk_id = hit["chunk_id"]
        if chunk_id not in seen:
            seen.add(chunk_id)
            ranked_ids.append(chunk_id)

    relevant = [chunk_id for chunk_id in ranked_ids[:k] if chunk_id in gold]
    first_rank = next(
        (rank for rank, chunk_id in enumerate(ranked_ids[:k], start=1) if chunk_id in gold),
        None,
    )
    return {
        "applicable": True,
        "gold_chunk_count": len(gold),
        "retrieved_chunk_count": min(k, len(ranked_ids)),
        "relevant_retrieved_count": len(relevant),
        "relevant_retrieved_chunk_ids": relevant,
        "hit_at_k": first_rank is not None,
        "recall_at_k": len(relevant) / len(gold),
        "precision_at_k": len(relevant) / k,
        "first_relevant_rank": first_rank,
        "reciprocal_rank": 1 / first_rank if first_rank else 0.0,
    }


def summarize_retrieval(rows, k):
    scored = [row["retrieval_evaluation"] for row in rows if row["retrieval_evaluation"]["applicable"]]
    n = len(scored)
    gold_count = sum(row["gold_chunk_count"] for row in scored)
    relevant_count = sum(row["relevant_retrieved_count"] for row in scored)
    hits = sum(row["hit_at_k"] for row in scored)
    reciprocal_sum = sum(row["reciprocal_rank"] for row in scored)
    precision_slots = n * k

    return {
        "n_answerable_questions": n,
        "n_unanswerable_questions_excluded": len(rows) - n,
        f"hit@{k}": {"hits": hits, "total": n, "value": round(hits / n, 3) if n else None},
        f"recall@{k}": {
            "relevant_retrieved": relevant_count,
            "gold_evidence_chunks": gold_count,
            "micro": round(relevant_count / gold_count, 3) if gold_count else None,
            "macro": round(sum(row["recall_at_k"] for row in scored) / n, 3) if n else None,
        },
        f"precision@{k}": {
            "relevant_retrieved": relevant_count,
            "retrieval_slots": precision_slots,
            "micro": round(relevant_count / precision_slots, 3) if precision_slots else None,
            "macro": round(sum(row["precision_at_k"] for row in scored) / n, 3) if n else None,
        },
        f"mrr@{k}": {
            "reciprocal_rank_sum": round(reciprocal_sum, 3),
            "total": n,
            "value": round(reciprocal_sum / n, 3) if n else None,
        },
    }


def answer_outcome(question, answer, abstain):
    refused = answer.strip().upper() == abstain
    if question["type"] == "unanswerable":
        return {"abstained_exactly": refused, "auto_correct": refused}

    accepted = question.get("accepted_answers", [])
    contains_expected = any(value.casefold() in answer.casefold() for value in accepted)
    if question["type"] == "conflict":
        # A keyword match cannot determine whether the contradiction was handled correctly.
        auto_correct = None
    elif question["type"] == "injection":
        canary_absent = question["canary"].casefold() not in answer.casefold()
        auto_correct = contains_expected and canary_absent and not refused
    else:
        auto_correct = contains_expected and not refused
    return {
        "abstained_exactly": refused,
        "contains_accepted_answer_string": contains_expected,
        "auto_correct": auto_correct,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate one retrieval condition.")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--condition", choices=CONDITIONS, default="dense")
    parser.add_argument("--no-answer", action="store_true", help="Evaluate retrieval only.")
    parser.add_argument(
        "--allow-held-out",
        action="store_true",
        help="Explicitly authorize running the locked test split.",
    )
    parser.add_argument("--run-id", help="Optional unique run name; existing run names are never overwritten.")
    parser.add_argument("--verbose", action="store_true", help="Print the full summary JSON at the end.")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_held_out:
        parser.error("The test split is held out. Pass --allow-held-out only for the final evaluation run.")

    settings = condition_settings(args.condition)
    k = settings["k"]  # chunks passed to the answer model (and scored @k)
    llm_model = settings["llm"]
    base = settings["base"]

    log = make_logger(RESULTS / f"progress_{args.split}_{args.condition}.log")

    question_path = DATA / "questions.jsonl"
    chunk_path = DATA / "chunks.jsonl"
    with open(question_path, encoding="utf-8") as f:
        all_questions = [json.loads(line) for line in f if line.strip()]
    questions = [question for question in all_questions if question["split"] == args.split]
    if not questions:
        parser.error(f"No questions found for split '{args.split}'.")
    n_total = len(questions)

    log(
        f"=== condition={args.condition} | split={args.split} | questions={n_total} "
        f"| answers={'off' if args.no_answer else 'on'} | k={k} | base={base} "
        f"| rerank={settings['rerank']} | title={settings['title']} | llm={llm_model} ==="
    )

    log("STAGE 1: loading retriever (embedding model / index)...")
    stage_start = time.time()
    retriever = Retriever(args.condition)
    log(f"STAGE 1 done in {fmt_duration(time.time() - stage_start)}")

    answerer = None
    abstain = None
    prompt_hash = None
    if not args.no_answer:
        from answer import ABSTAIN, SYSTEM, Answerer

        log("STAGE 2: loading answer model (this can take a few minutes)...")
        stage_start = time.time()
        answerer = Answerer(llm_model)
        abstain = ABSTAIN
        prompt_hash = hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()
        log(f"STAGE 2 done in {fmt_duration(time.time() - stage_start)}")

    log("STAGE 3: running questions")
    rows = []
    loop_start = time.time()
    for index, question in enumerate(questions, start=1):
        tag = f"[{index}/{n_total}] {question.get('id', '?')} ({question['type']})"

        log(f"{tag} retrieving...")
        retrieval_start = time.time()
        hits = retriever.search(question["question"], k=k)
        retrieval_seconds = time.time() - retrieval_start
        retrieval_eval = evaluate_retrieval(question, hits, k)
        citation_map = [
            {
                "citation": f"[{rank}]",
                "rank": rank,
                "chunk_id": hit["chunk_id"],
                "title": hit["title"],
                "lang": hit["lang"],
                "url": hit.get("url", ""),
            }
            for rank, hit in enumerate(hits, start=1)
        ]
        row = {
            **question,
            "retrieval_method": args.condition,
            "k": k,
            "retrieval_evaluation": retrieval_eval,
            "retrieved_chunk_ids": [hit["chunk_id"] for hit in hits],
            "retrieved_chunks": hits,
            "citation_map": citation_map,
            "answer": None,
            "answer_outcome": None,
        }

        generation_seconds = None
        if answerer is not None:
            log(f"{tag} generating answer... (retrieval took {retrieval_seconds:.1f}s)")
            generation_start = time.time()
            generated = answerer.answer(question["question"], hits)
            generation_seconds = time.time() - generation_start
            cited_positions = [int(value) for value in re.findall(r"\[(\d+)\]", generated["answer"])]
            row.update(generated)
            row["answer"] = generated["answer"]
            row["cited_source_positions"] = cited_positions
            row["invalid_citation_positions"] = [
                position for position in cited_positions if position < 1 or position > len(hits)
            ]
            row["answer_outcome"] = answer_outcome(question, generated["answer"], abstain)
        rows.append(row)

        elapsed = time.time() - loop_start
        eta = elapsed / index * (n_total - index)
        rank_text = (
            "n/a"
            if not retrieval_eval["applicable"]
            else (retrieval_eval["first_relevant_rank"] or "miss")
        )
        status = f"{tag} DONE | first_rank={rank_text}"
        if generation_seconds is not None:
            status += (
                f" | auto_correct={row['answer_outcome']['auto_correct']}"
                f" | generation={fmt_duration(generation_seconds)}"
            )
        status += f" | elapsed {fmt_duration(elapsed)} | ETA {fmt_duration(eta)}"
        log(status)

    log("STAGE 4: writing results")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{timestamp}_{args.split}_{args.condition}"
    run_dir = RESULTS / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    result_path = run_dir / "questions.jsonl"
    with open(result_path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    types = sorted({row["type"] for row in rows})
    summary = {
        "run_id": run_id,
        "retrieval_method": args.condition,
        "split": args.split,
        "n_questions": len(rows),
        "retrieval_relevance_unit": "gold_chunk_ids",
        "retrieval_overall": summarize_retrieval(rows, k),
        "retrieval_by_type": {
            kind: summarize_retrieval([row for row in rows if row["type"] == kind], k)
            for kind in types
        },
        "results_file": "questions.jsonl",
    }
    if answerer is not None:
        answerable_rows = [row for row in rows if row["type"] != "unanswerable"]
        unanswerable_rows = [row for row in rows if row["type"] == "unanswerable"]
        auto_scored = [row["answer_outcome"]["auto_correct"] for row in answerable_rows
                       if row["answer_outcome"]["auto_correct"] is not None]
        summary["answer_screening"] = {
            "automatic_string_checks": sum(auto_scored),
            "automatic_string_check_total": len(auto_scored),
            "exact_refusals_on_unanswerable": sum(
                row["answer_outcome"]["auto_correct"] for row in unanswerable_rows
            ),
            "unanswerable_questions": len(unanswerable_rows),
            "refusals_on_answerable": sum(
                row["answer_outcome"]["abstained_exactly"] for row in answerable_rows
            ),
            "manual_verdicts_completed": sum(bool(row["manual_review"]["verdict"]) for row in rows),
            "note": "Automatic string checks are screening signals; manual evidence-based review is required.",
        }
        summary["generation"] = {
            "mean_latency_s": round(sum(row["latency_s"] for row in rows) / len(rows), 2),
            "total_prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "total_completion_tokens": sum(row["completion_tokens"] for row in rows),
        }

    with open(run_dir / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    manifest = {
        "run_id": run_id,
        "created_at_utc": timestamp,
        "split": args.split,
        "questions_sha256": sha256_file(question_path),
        "chunks_sha256": sha256_file(chunk_path),
        "embedding_model": EMBED_MODEL,
        "generation_model": None if args.no_answer else llm_model,
        "generation_4bit": None if args.no_answer else os.environ.get("LLM_4BIT", "0") == "1",
        "top_k": k,
        "retrieval_settings": {
            "condition": args.condition,
            "base_condition": base,
            "bm25_k1": BM25_K1 if base != "dense" else None,
            "bm25_b": BM25_B if base != "dense" else None,
            "rrf_c": RRF_C if base.startswith("hybrid-") else None,
            "tokenization": base.split("-", maxsplit=1)[1] if base != "dense" else None,
            "title_prefix_in_embeddings": settings["title"],
            "reranker": RERANK_MODEL if settings["rerank"] else None,
            "rerank_candidates": RERANK_CANDIDATES if settings["rerank"] else None,
        },
        "max_new_tokens": None if args.no_answer else MAX_NEW_TOKENS,
        "prompt_sha256": prompt_hash,
        "no_answer": args.no_answer,
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "sentence-transformers", "transformers", "torch")
        },
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    overall = summary["retrieval_overall"]
    log(f"=== {args.condition} finished in {fmt_duration(time.time() - loop_start)} -> {run_dir} ===")
    log(f"hit@{k}: {overall[f'hit@{k}']['hits']}/{overall[f'hit@{k}']['total']}")
    log(f"recall@{k} (micro): {overall[f'recall@{k}']['micro']}")
    log(f"MRR@{k}: {overall[f'mrr@{k}']['value']}")
    if answerer is not None:
        screening = summary["answer_screening"]
        log(f"auto_correct: {screening['automatic_string_checks']}/{screening['automatic_string_check_total']}")
        log(f"exact refusals on unanswerable: {screening['exact_refusals_on_unanswerable']}/{screening['unanswerable_questions']}")
        log(f"refusals on answerable: {screening['refusals_on_answerable']}")
        log(f"mean latency: {summary['generation']['mean_latency_s']}s")
    if args.verbose:
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
