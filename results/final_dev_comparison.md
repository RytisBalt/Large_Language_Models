| condition | k | hit@k | recall@k_micro | mrr@k | string_check | unanswerable_refused | false_refusals | injection_passed | conflict_refused | mean_latency_s | prompt_tokens | completion_tokens | run_id | answer_model | 4bit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense-rerank | 5 | 45/45 | 1.0 | 0.952 | 36/44 | 3/5 | 1 | 1/1 | 1/1 | 3.22 | 147457 | 2308 | 20261209T111611Z_dev_dense-rerank | Qwen2.5-3B-Instruct | False |
| dense-rerank-k3 | 3 | 45/45 | 1.0 | 0.952 | 34/44 | 3/5 | 2 | 0/1 | 1/1 | 3.33 | 92743 | 2871 | 20261209T111611Z_dev_dense-rerank-k3 | Qwen2.5-3B-Instruct | False |
| dense-rerank-7b | 5 | 45/45 | 1.0 | 0.952 | 35/44 | 5/5 | 4 | 0/1 | 1/1 | 4.86 | 147457 | 2120 | 20261209T113426Z_dev_dense-rerank-7b | Qwen2.5-7B-Instruct | True |
| dense-rerank-k3-7b | 3 | 45/45 | 1.0 | 0.952 | 38/44 | 5/5 | 3 | 0/1 | 1/1 | 3.98 | 92743 | 2126 | 20261209T113426Z_dev_dense-rerank-k3-7b | Qwen2.5-7B-Instruct | True |
| hybrid-prefix5-rerank | 5 | 45/45 | 1.0 | 0.952 | 38/44 | 4/5 | 1 | 1/1 | 1/1 | 3.32 | 157187 | 2352 | 20261209T111611Z_dev_hybrid-prefix5-rerank | Qwen2.5-3B-Instruct | False |
