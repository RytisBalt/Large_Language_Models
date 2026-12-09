| condition | k | hit@k | recall@k_micro | mrr@k | string_check | unanswerable_refused | false_refusals | injection_passed | conflict_refused | mean_latency_s | prompt_tokens | completion_tokens | run_id | answer_model | 4bit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense-rerank | 5 | 45/45 | 1.0 | 0.954 | 22/42 | 3/5 | 5 | 0/3 | 2/3 | 3.42 | 142270 | 2497 | 20261209T115218Z_test_dense-rerank | Qwen2.5-3B-Instruct | False |
| dense-rerank-k3 | 3 | 43/45 | 0.907 | 0.944 | 27/42 | 3/5 | 2 | 1/3 | 1/3 | 3.25 | 89688 | 2770 | 20261209T115218Z_test_dense-rerank-k3 | Qwen2.5-3B-Instruct | False |
| dense-rerank-7b | 5 | 45/45 | 1.0 | 0.954 | 31/42 | 4/5 | 6 | 0/3 | 1/3 | 5.5 | 142270 | 2772 | 20261209T120941Z_test_dense-rerank-7b | Qwen2.5-7B-Instruct | True |
| dense-rerank-k3-7b | 3 | 43/45 | 0.907 | 0.944 | 28/42 | 5/5 | 8 | 0/3 | 2/3 | 4.55 | 89688 | 2541 | 20261209T120941Z_test_dense-rerank-k3-7b | Qwen2.5-7B-Instruct | True |
| hybrid-prefix5-rerank | 5 | 45/45 | 1.0 | 0.956 | 22/42 | 3/5 | 4 | 1/3 | 2/3 | 3.82 | 160183 | 2791 | 20261209T115218Z_test_hybrid-prefix5-rerank | Qwen2.5-3B-Instruct | False |
