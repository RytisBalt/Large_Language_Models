import json
from pathlib import Path

print(f'{"split":5} {"condition":15} {"hit@5":7} {"recall@5":9} {"mrr@5":7} {"auto":7} {"refusals":9} run')
for p in sorted(Path("results/runs").glob("*/summary.json")):
    s = json.loads(p.read_text(encoding="utf-8"))
    o = s["retrieval_overall"]
    a = s.get("answer_screening")
    auto = f'{a["automatic_string_checks"]}/{a["automatic_string_check_total"]}' if a else "-"
    ref = f'{a["exact_refusals_on_unanswerable"]}/{a["unanswerable_questions"]}' if a else "-"
    print(f'{s["split"]:5} {s["retrieval_method"]:15} {o["hit@5"]["hits"]}/{o["hit@5"]["total"]:<4} '
          f'{o["recall@5"]["micro"]:<9} {o["mrr@5"]["value"]:<7} {auto:7} {ref:9} {p.parent.name}')