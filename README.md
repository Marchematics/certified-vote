# Certifying a weighted vote

Find the winning answer without scoring every solution. Call `certified_vote(answers, costs, query, mode="lazy")` in `certified_vote.py`. The callback reads one solution score by index. For multiple scales, see `requested_scales` and `all_scales` in `scale_queries.py`.

## Replay on MATH-500

Use Python 3.10, PyArrow 25.0.1 and Math-Verify. In the [Llama completion archive](https://huggingface.co/datasets/HuggingFaceH4/Llama-3.2-3B-Instruct-best-of-N-completions), choose seed 1, 256 completions, temperature 0.8 and aggregation strategy `last`.

```sh
python aij_replay.py train-00000-of-00001.parquet --paired paired.json > results.json
diff -u replay.json results.json
python answer_accuracy.py train-00000-of-00001.parquet > accuracy.json
```

In `paired.json`, compare `unit_lazy` and `fixed_free` on votes with the same winner. With 64 candidates the counts are 5,571 and 7,485. After caching Greedy's scores, `new_same_lower` bounds additional queries on unchanged votes from below and `new_changed_upper` bounds them on changed votes from above.

In `accuracy.json`, `mean_to_power_*` and `minimum_to_power_*` count changes in correctness.
