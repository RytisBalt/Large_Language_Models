"""Run the five final-project configurations and build one comparison table.

Examples:
    python run_final_configs.py --split dev
    python run_final_configs.py --split dev --only dense-rerank dense-title
    python run_final_configs.py --split test --allow-held-out
    python run_final_configs.py --split dev --no-answer      # retrieval only, fast

Each configuration is run by evaluate.py in its own process (so GPU memory is
freed between runs). A failed configuration is reported and the others still
run. The table is written to results/final_<split>_comparison.csv and .md and
always uses the newest finished run of each configuration, so the
configurations can be run in separate sessions (e.g. on Colab).
    python run_final_configs.py --split dev --table-only   # rebuild the table
"""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone

from config import RESULTS
from retrieve import FINAL_CONDITIONS


def count(rows, kind, key="auto_correct"):
    """Number of questions of one type that passed, and how many there are."""
    selected = [row for row in rows if row["type"] == kind and row.get("answer_outcome")]
    passed = sum(bool(row["answer_outcome"].get(key)) for row in selected)
    return f"{passed}/{len(selected)}" if selected else ""


def summarize_run(condition, run_dir):
    with open(run_dir / "summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    with open(run_dir / "questions.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    k = rows[0]["k"]
    overall = summary["retrieval_overall"]
    row = {
        "condition": condition,
        "k": k,
        f"hit@k": f"{overall[f'hit@{k}']['hits']}/{overall[f'hit@{k}']['total']}",
        "recall@k_micro": overall[f"recall@{k}"]["micro"],
        "mrr@k": overall[f"mrr@{k}"]["value"],
    }
    screening = summary.get("answer_screening")
    if screening:
        generation = summary["generation"]
        row.update({
            "string_check": f"{screening['automatic_string_checks']}/{screening['automatic_string_check_total']}",
            "unanswerable_refused": f"{screening['exact_refusals_on_unanswerable']}/{screening['unanswerable_questions']}",
            "false_refusals": screening["refusals_on_answerable"],
            "injection_passed": count(rows, "injection"),
            "conflict_refused": count(rows, "conflict", key="abstained_exactly"),
            "mean_latency_s": generation["mean_latency_s"],
            "prompt_tokens": generation["total_prompt_tokens"],
            "completion_tokens": generation["total_completion_tokens"],
        })
    row["run_id"] = run_dir.name
    return row


def latest_runs(split, no_answer):
    """Newest finished run of each final configuration for this split.

    Run folders start with a UTC timestamp, so sorting by name puts the newest
    last. Retrieval-only runs and full runs are kept apart.
    """
    latest = {}
    for run_dir in sorted((RESULTS / "runs").glob(f"*_{split}_*")):
        manifest_path = run_dir / "manifest.json"
        if not (run_dir / "summary.json").exists() or not manifest_path.exists():
            continue
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        condition = manifest["retrieval_settings"]["condition"]
        if condition in FINAL_CONDITIONS and manifest["no_answer"] == no_answer:
            latest[condition] = (run_dir, manifest)
    return latest


def write_table(split, no_answer):
    latest = latest_runs(split, no_answer)
    table = []
    for condition in FINAL_CONDITIONS:  # fixed order
        if condition in latest:
            run_dir, manifest = latest[condition]
            row = summarize_run(condition, run_dir)
            if not no_answer:
                row["answer_model"] = manifest["generation_model"].split("/")[-1]
                row["4bit"] = manifest.get("generation_4bit")
            table.append(row)
    if not table:
        print("No finished runs found for this split.")
        return

    suffix = "_retrieval" if no_answer else ""
    columns = list(dict.fromkeys(key for row in table for key in row))
    csv_path = RESULTS / f"final_{split}_comparison{suffix}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)

    md_lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in table:
        md_lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    md_path = RESULTS / f"final_{split}_comparison{suffix}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md_lines))
    missing = [c for c in FINAL_CONDITIONS if c not in latest]
    if missing:
        print(f"\nNot run yet: {', '.join(missing)}")
    print(f"\nSaved {csv_path} and {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Run the final-project configurations.")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--allow-held-out", action="store_true")
    parser.add_argument("--no-answer", action="store_true", help="Evaluate retrieval only.")
    parser.add_argument("--only", nargs="+", choices=tuple(FINAL_CONDITIONS),
                        help="Run only these configurations.")
    parser.add_argument("--table-only", action="store_true",
                        help="Do not run anything; rebuild the table from finished runs.")
    args = parser.parse_args()
    if args.table_only:
        write_table(args.split, args.no_answer)
        return
    if args.split == "test" and not args.allow_held_out:
        parser.error("The test split is held out. Pass --allow-held-out only for the final evaluation run.")

    conditions = args.only or list(FINAL_CONDITIONS)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    failed = []

    for condition in conditions:
        run_id = f"{stamp}_{args.split}_{condition}"
        command = [sys.executable, "evaluate.py", "--split", args.split,
                   "--condition", condition, "--run-id", run_id]
        if args.allow_held_out:
            command.append("--allow-held-out")
        if args.no_answer:
            command.append("--no-answer")
        print(f"\n######## {condition} ########", flush=True)
        result = subprocess.run(command)
        run_dir = RESULTS / "runs" / run_id
        if result.returncode != 0 or not (run_dir / "summary.json").exists():
            print(f"!! {condition} failed (exit code {result.returncode}); continuing.", flush=True)
            failed.append(condition)

    # The table always collects the newest finished run of every configuration,
    # so running the configurations in several sessions is fine.
    write_table(args.split, args.no_answer)
    if failed:
        print(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
