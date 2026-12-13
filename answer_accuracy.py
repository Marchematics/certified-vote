"""Replay the labelled comparisons on the public MATH-500 completions."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

from latex2sympy2_extended import NormalizationConfig
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
import pyarrow.parquet as pq

from aij_answers import answer_key, extract_answer, normalize
from aij_replay import EXPONENT, SHA
from certified_vote import certified_vote, prefix_optimum


TEX = LatexExtractionConfig(normalization_config=NormalizationConfig(
    basic_latex=True, units=True, malformed_operators=True, nits=True,
    boxed="all", equations=False))


@lru_cache(maxsize=4096)
def parsed(value):
    text = normalize(value).strip().strip("$")
    if not text:
        return []
    return [x for x in parse("$" + text + "$",
                             extraction_config=[TEX, ExprExtractionConfig()],
                             fallback_mode="no_fallback", parsing_timeout=2)
            if not isinstance(x, str)]


def correct(gold, value):
    x, y = parsed(gold), parsed(value)
    if x and y:
        return bool(verify(x, y, timeout_seconds=2))
    return normalize(value).strip("$ ") == gold.strip("$ ")


def log_vote(answers, scores):
    groups = defaultdict(list)
    peak = max(scores)
    for a, score in zip(answers, scores):
        groups[a].append(score - peak)

    def total(a):
        top = max(groups[a])
        return top + math.log(sum(math.exp(x - top) for x in groups[a]))

    return max(groups, key=total)


def record(row, k, stats):
    answers, lengths, means, minima, first = [], [], [], [], {}
    for i in range(k - 8, 2*k - 8):
        text, steps = row["completions"][i], row["scores"][i]
        a = answer_key(text)
        if not steps:
            raise ValueError("Missing step scores in the selected slots")
        if not a:
            continue
        assert all(0 <= x <= 1 for x in steps)
        first.setdefault(a, extract_answer(text, "math500"))
        answers.append(a)
        lengths.append(len(text.encode("utf-8")))
        logs = [math.log(max(x, 1e-12)) for x in steps]
        means.append(mean(logs))
        minima.append(min(logs))
    assert answers
    gold = normalize(str(row["answer"]))
    scores = {"mean": means, "power": [EXPONENT*x for x in means], "minimum": minima}
    counts = Counter(answers)
    # Group priority, including ties between two groups' best scores.
    best = {}
    for a, x in zip(answers, means):
        best[a] = max(x, best.get(a, -math.inf))
    winners = {"plurality": max(counts, key=counts.get),
               "best": max(best, key=best.get)}
    for name, logs in scores.items():
        winner = log_vote(answers, logs)
        winners[name] = winner
        if k == 8:
            continue
        weights = list(map(math.exp, logs))
        for unit, prices in (("calls", [1]*len(answers)), ("bytes", lengths)):
            target, oracle = prefix_optimum(answers, prices, weights)
            assert target == winner
            tag = name + "_" + unit + "_"
            stats[tag + "opt"] += oracle
            for mode in ("lazy", "greedy", "order", "pair"):
                selected, cost = certified_vote(answers, prices, weights.__getitem__, mode)
                assert selected == winner and cost >= oracle
                if mode in ("lazy", "pair"):
                    assert cost <= 2*oracle
                stats[tag + mode] += cost
    labels = {name: correct(gold, first[w]) for name, w in winners.items()}
    for name, label in labels.items():
        stats[name + "_correct"] += int(label)
    for base in ("mean", "minimum"):
        if winners[base] == winners["power"]:
            continue
        key = base + "_to_power_"
        stats[key + "changed"] += 1
        transition = ("right" if labels[base] else "wrong") + "_to_" + (
            "right" if labels["power"] else "wrong")
        stats[key + transition] += 1


def main(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    result = {k: Counter() for k in (8, 16, 32, 64)}
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=2, use_threads=False,
            columns=["unique_id", "answer", "completions", "scores"]):
        for row in batch.to_pylist():
            assert row["unique_id"] not in seen
            seen.add(row["unique_id"])
            assert len(row["completions"]) == len(row["scores"]) >= 120
            for k, stats in result.items():
                record(row, k, stats)
    assert len(seen) == 500
    for k, stats in result.items():
        for base in ("mean", "minimum"):
            key = base + "_to_power_"
            assert stats[key + "wrong_to_right"] - stats[key + "right_to_wrong"] == (
                stats["power_correct"] - stats[base + "_correct"])
        if k != 8:
            assert stats["mean_to_power_changed"] == {16: 65, 32: 56, 64: 56}[k]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
