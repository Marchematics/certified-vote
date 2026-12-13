# Certifying a weighted vote

Find the winning answer without scoring every solution. `certified_vote.py` takes answers in generation order, query costs and a callback that returns a solution weight. Set `mode="lazy"` to request one score at a time.

## Reuse a score across scales

In `scale_queries.py`, `requested_scales(answers, costs, query, scales)` takes an iterable of increasing functions from the unit interval onto itself. It yields each winner and cumulative cost. The eager rule carries forward scores and unused balances.

For a scale chosen later, `all_scales(answers, query)` returns the scores to keep, indexed by solution. Missing entries may be treated as zero for exact comparisons. With scores strictly between zero and one, the record has minimum cost in generation order within answers.

Run the small unit cases with `python -m unittest test_scale_queries`.

## Replay the public Llama votes on MATH-500

Use Python 3.10 and PyArrow 25.0.1. From the [public completion archive](https://huggingface.co/datasets/HuggingFaceH4/Llama-3.2-3B-Instruct-best-of-N-completions/tree/ececaacab21564bc1b89c334e14185d8f4e605eb), select the seed 1 directory with 256 completions, temperature 0.8 and aggregation strategy last. Run from the directory containing the scripts:

```sh
python aij_replay.py train-00000-of-00001.parquet --paired paired.json > results.json
diff -u replay.json results.json
```

For votes with the same winner, compare `same_before` with `same_after` and `same_free_before` with `same_free_after`. For all contested votes, `unit_calls_*` and `fixed_calls_*` count queries at the two exponents. The suffix `pair` denotes eager scoring and `opt` gives the minimum under generation order within each answer.

The new file `paired.json` reports only contested votes where both scales select the same answer. Each row in the paper uses one pool size. Compare `unit_lazy` with `fixed_free` to see how many queries the original scale saves against the best unrestricted schedule on the second scale. For each method, `_up` and `_down` count questions requiring more and fewer queries after rescaling.

| Solutions | Same winner | Lazy, original | Unrestricted minimum, rescaled |
| ---: | ---: | ---: | ---: |
| 16 | 368 | 1939 | 2424 |
| 32 | 397 | 3145 | 4213 |
| 64 | 413 | 5571 | 7485 |

## Answer accuracy

Install Math-Verify and run `python answer_accuracy.py train-00000-of-00001.parquet` on the same archive. The script grades the first extracted answer in each winning group. The keys `mean_to_power_*` and `minimum_to_power_*` split changed answers by correctness before and after the switch.

| Solutions | Mean correct | Power correct | Minimum correct |
| ---: | ---: | ---: | ---: |
| 8 | 288 | 290 | 291 |
| 16 | 313 | 317 | 317 |
| 32 | 319 | 323 | 323 |

Each row covers the same 500 questions with distinct solution positions. The 64-solution extension also reports transitions for the 56 decisions that changed between Mean and Power. The paper reports costs at that size. The Qwen comparisons use separate candidate pools.
