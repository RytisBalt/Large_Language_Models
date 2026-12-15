# Large Language Models Midterm: Lithuanian Wikipedia RAG

## Authors

- Rytis Baltaduonis
- Andrius Tamulevičius
- Justas Kundrotas

This midterm follows the Assistant / RAG route. The project includes a local question-answering prototype, a bilingual Wikipedia corpus, and a Lithuanian evaluation suite.

## Introduction

- *Corpus:* The index uses 104 unique Wikipedia articles (52 Lithuanian and 52 English) and 15 synthetic documents for testing conflicting sources and prompt injection. Text is split into 200-word chunks with 40 words of overlap. Each chunk retains its source metadata.
- *Retrieval:* The dense baseline ranks chunks by cosine similarity using BAAI/bge-m3 embeddings. The comparison includes BM25 with plain words, five-character prefixes, or lemmas, plus hybrid versions that combine each BM25 ranking with the dense ranking using reciprocal rank fusion.
- *Answering:* The five highest-ranked chunks go to Qwen/Qwen2.5-3B-Instruct as numbered sources. The prompt asks the model to cite its sources, flag contradictions, ignore instructions embedded in passages, and return INSUFFICIENT EVIDENCE when the passages do not support an answer.

## Evaluation

The [evaluation suite](data/questions.jsonl) has 50 development questions and 50 held-out test questions, all written in Lithuanian. It covers standard questions, inflected wording, questions requiring two passages, missing evidence, conflicting sources, and prompt injection. Retrieval is scored against annotated evidence chunks. Generated answers are screened separately.

Dense retrieval performed best on the held-out set, finding at least one gold chunk for 43 of 45 answerable questions. In the dense answer run, 27 of 42 scored answers passed the automatic string check. That check measures whether an accepted answer string appears and gives limited evidence about completeness or citation support.

## Run locally

From the project folder, install the dependencies.

```powershell
python -m pip install -r requirements.txt
```

Ask a question with the Python script.

```powershell
python ask.py "Kada vyko Žalgirio mūšis?"
```

Or launch the desktop app, enter a question, and click **Ask**.

```powershell
python app.py
```

Both options show the answer and its numbered sources.

### Run the evaluation

```powershell
python evaluate.py --split dev --condition dense
```

Add --no-answer to evaluate retrieval alone or use --condition hybrid-prefix5 to try a hybrid setup.

For the held-out baseline, run python evaluate.py --split test --condition dense --allow-held-out. 

The results are saved in [results/runs](results/runs).

To rebuild the corpus and evaluation suite, run these commands in order.

python fetch_wikipedia.py
python ingest.py
python build_eval_set.py
python check_questions.py

## Final project configurations

All five configurations reuse the mid-term index (`data/embeddings.npy`), so only inference changes:

| Condition | What changes |
|---|---|
| `dense-rerank` | Dense retrieval picks 20 chunks, `BAAI/bge-reranker-v2-m3` re-sorts them, and the top 5 are kept |
| `dense-rerank-k3` | Same as `dense-rerank`, but only 3 chunks go to the answer model |
| `dense-rerank-7b` | Same as `dense-rerank`, but the answer model is `Qwen/Qwen2.5-7B-Instruct` |
| `dense-rerank-k3-7b` | Reranker, 3 chunks and the 7B answer model combined |
| `hybrid-prefix5-rerank` | Hybrid-prefix5 picks 20 chunks, the reranker re-sorts them, and the top 5 are kept |

Run all five and build a comparison table (`results/final_<split>_comparison.csv` and `.md`):

python run_final_configs.py --split dev
python run_final_configs.py --split test --allow-held-out

Run a single configuration with `python evaluate.py --split dev --condition dense-rerank`. For the 7B model on a GPU with less than about 16 GB, install `bitsandbytes` and set `LLM_4BIT=1`. Retrieval metrics are computed at the k each condition uses, so the k3 conditions report @3.

## AI usage

Claude assisted with pipeline optimization, failure analysis, and report editing.

## Future Work

The final project could build on the midterm baseline by exploring different retrieval configurations, such as changing the chunk size, adjusting how dense and keyword search are combined, or reranking retrieved passages. It could also compare different embedding models or models used to generate answers. The evaluation suite can help assess how these changes affect retrieval and answer quality.
