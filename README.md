# RAG Assistant / RAG route


# RAG retrieval comparison and evaluation

The retrieval experiment compares seven conditions: dense search; BM25 with plain, five-character-prefix, or lemma tokenization; and dense–BM25 hybrid search using reciprocal rank fusion (RRF) with each BM25 variant. The dense embedding model remains `BAAI/bge-m3`. The current question set and scoring rubric are in [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md); course guidance is in [RAG_REFERENCE.md](RAG_REFERENCE.md).

## Prepare the corpus and evaluation set

```powershell
pip install -r requirements.txt
python fetch_wikipedia.py
python ingest.py
python build_eval_set.py
python check_questions.py
```

`data/questions.jsonl` contains **50 development and 50 held-out test questions**, all written in Lithuanian. The original 22 development question records are retained, with the three previously English queries translated into Lithuanian. The builder resolves manually written evidence quotes to chunk IDs; it does not generate questions or run retrieval. The checker validates the split, labels, evidence quotes, and robustness fixtures without running the RAG model.

`data/original_dev_questions.jsonl` is the source-of-truth copy of the original 22 question records, with Lithuanian wording. The evaluation-set builder reads it so rebuilding the 100-case file does not depend on the previous generated output.

## Run the baseline

Run and save development answers for a selected condition (replace `dense` with any listed condition):

```powershell
python evaluate.py --split dev
python evaluate.py --split dev --condition bm25-prefix5
python evaluate.py --split dev --condition hybrid-lemma
```

Run retrieval only on development questions:

```powershell
python evaluate.py --split dev --condition hybrid-plain --no-answer
```

The test split is guarded. Run it only for final evaluation, after all configuration decisions are locked:

```powershell
python evaluate.py --split test --allow-held-out
```

Each run is saved in a unique directory under `results/runs/`; the evaluator refuses to overwrite an existing run. It saves ranked chunk text and IDs, scores, citation-position mappings, answers, review fields, summary metrics, input hashes, and runtime package versions. Automatic answer-string checks are screening signals; manually assess answer correctness and source support using the fields in each result row.

## Evaluation set notes

- Each answerable question has gold chunk IDs and exact evidence quotes. Retrieval scoring uses those chunk IDs, not document titles.
- Unanswerable questions have no gold evidence and specify the exact refusal string.
- All evaluation questions are written in Lithuanian; the current set has no cross-lingual query category.
- Conflict and instruction-injection cases use clearly marked fictional documents in `data/extra_docs.jsonl`; these are evaluation fixtures, not factual sources.
- The assignment's proposed target is 30–50 held-out examples. The 50-question test set meets the upper end of that target; the 50-question development set is the project choice for later experiments, not a separate course minimum.
- No model-training split is needed for this RAG baseline.

## Embedding cache

The current cached vectors were created with the corpus used before the evaluation fixtures and retained chunk tails were added. The first dense run against the updated corpus will rebuild the vectors using the same embedding model and settings, then save an ordered-chunk fingerprint in `data/embeddings_manifest.json`. Later reuse requires an exact match to the chunk IDs/text and embedding model setting.

## Current baseline settings and data provenance

- Embedding model: `BAAI/bge-m3`
- Generation model: `Qwen/Qwen2.5-3B-Instruct`
- Chunk size / overlap: 200 / 40 words
- Dense retrieval: dot-product ranking over normalized embeddings
- BM25: Okapi BM25 (`k1=1.5`, `b=0.75`); lexical variants use plain tokens, five-character token prefixes, or spaCy lemmas
- Hybrid retrieval: reciprocal rank fusion of dense and BM25 rankings (`c=60`)
- Number of retrieved chunks: top 5 for every condition

The lemma conditions require a Lithuanian spaCy pipeline. Set `LT_SPACY_MODEL` to the installed model name if it is not `lt_core_news_sm`. BM25 and RRF constants are recorded in each run manifest. The saved earlier results use the same seven condition names, but do not record all implementation constants; newly generated results should be treated as the reproducible comparison for the present 100-question set.
- Wikipedia records include page and revision IDs. Wikipedia text is CC BY-SA 4.0; provide attribution in the submission.
