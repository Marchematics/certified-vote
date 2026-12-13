"""AIJ replay: python aij_replay.py h4.parquet > replay.json (Python 3.10)."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq
from aij_answers import answer_key
from certified_vote import ONE, units, certified_vote, prefix_optimum

SHA = "981845e427f326388f40f8ae12ead072bfe22f09d3088f9bf4279bc62bf6c238"
EXPONENT = 4.823752226222519


def certificate(groups, winner):
    # Try shorter winning prefixes first. They demand weakly longer
    # rival prefixes, so the first optimum dominates the others on rivals.
    priority = {v: -j for j, v in enumerate(groups)}
    best = None
    for k, lower in enumerate(accumulate(groups[winner], initial=0)):
        prefixes = {winner: k}
        for v, scores in groups.items():
            if v == winner:
                continue
            for h, total in enumerate(accumulate(scores, initial=0)):
                upper = total + (len(scores) - h)*ONE
                if (lower, priority[winner]) > (upper, priority[v]):
                    prefixes[v] = h
                    break
            else:
                break
        else:
            if best is None or sum(prefixes.values()) < sum(best.values()):
                best = prefixes
    return best


def evaluate(vals, scores, lengths, label, st):
    weights = list(map(math.exp, scores))
    groups = defaultdict(list)
    logs = defaultdict(list)
    peak = max(scores)
    for v, weight, score in zip(vals, weights, scores):
        groups[v].append(units(weight))
        logs[v].append(score-peak)
    totals = {v: sum(xs) for v, xs in groups.items()}
    winner = max(totals, key=totals.get)

    def logsum(v):
        high = max(logs[v])
        return high + math.log(sum(math.exp(x-high) for x in logs[v]))

    assert max(groups, key=logsum) == winner
    plan = certificate(groups, winner)
    ordered = {v: sorted(xs, reverse=v == winner) for v, xs in groups.items()}
    free = sum(certificate(ordered, winner).values())
    st[label+"_free"] += free
    calls = {"free": free}
    for kind, costs in [("calls", [1]*len(vals)), ("bytes", lengths)]:
        key = label + "_" + kind + "_"
        target, opt = prefix_optimum(vals, costs, weights)
        assert target == winner
        if kind == "calls":
            assert opt == sum(plan.values()) and free <= opt
        st[key+"all"] += sum(costs)
        st[key+"opt"] += opt
        for mode in ("order", "greedy", "pair", "lazy"):
            answer, cost = certified_vote(vals, costs, weights.__getitem__, mode)
            assert answer == winner and cost >= opt
            if mode in ("lazy", "pair"):
                assert cost <= 2*opt
            st[key+mode] += cost
            if kind == "calls":
                calls[mode] = cost
    margin = totals[winner]-max(x for v, x in totals.items() if v != winner)
    calls["pref"] = sum(plan.values())
    return winner, margin, plan, groups, calls


def compare(vals, scores, lengths, st, paired):
    runs = [evaluate(vals, [a*x for x in scores], lengths, name, st)
            for a, name in ((1., "unit"), (EXPONENT, "fixed"))]
    (w, m, old, _, f), (v, n, new, groups, g) = runs
    if w != v:
        st["changed"] += 1
        return
    paired["n"] += 1
    paired["solutions"] += len(vals)
    for name in f:
        paired["unit_"+name] += f[name]
        paired["fixed_"+name] += g[name]
        paired[name+"_up"] += int(g[name] > f[name])
        paired[name+"_down"] += int(g[name] < f[name])
    band = "large" if min(m, n)*2 >= ONE else "small"
    cost, updated = sum(old.values()), sum(new.values())
    full = sum(groups[w])
    priorities = {r: -j for j, r in enumerate(groups)}
    forced = False
    for r, xs in groups.items():
        if r == w:
            continue
        upper = sum(xs[:old[r]]) + (len(xs)-old[r])*ONE
        if (upper, priorities[r]) > (full, priorities[w]):
            assert new[r] > old[r]
            forced = True
    for prefix in ("same_", band+"_"):
        st[prefix+"n"] += 1
        st[prefix+"before"] += cost
        st[prefix+"after"] += updated
        st[prefix+"free_before"] += f["free"]
        st[prefix+"free_after"] += g["free"]
        st[prefix+"increase"] += int(updated > cost)
        st[prefix+"decrease"] += int(updated < cost)
        st[prefix+"increase_forced_rival"] += int(updated > cost and forced)


def main(path, paired_path=None):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    result = defaultdict(Counter)
    paired = defaultdict(Counter)
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=2, use_threads=False, columns=["unique_id", "completions", "scores"]):
        for row in batch.to_pylist():
            assert row["unique_id"] not in seen
            seen.add(row["unique_id"])
            assert len(row["completions"]) == len(row["scores"]) >= 120
            for k in (16, 32, 64):
                st = result[k]
                vals, scores, lengths = [], [], []
                for j in range(k-8, 2*k-8):
                    text, steps = row["completions"][j], row["scores"][j]
                    val = answer_key(text)
                    if not steps:
                        raise ValueError("Missing step scores in the selected slots")
                    if not val:
                        continue
                    assert all(0 <= p <= 1 for p in steps)
                    vals.append(val)
                    lengths.append(len(text.encode("utf-8")))
                    scores.append(mean(math.log(max(p, 1e-12)) for p in steps))
                st["eligible"] += len(vals)
                if len(set(vals)) > 1:
                    st["contested"] += 1
                    compare(vals, scores, lengths, st, paired[k])
    assert len(seen) == 500
    for k, st in result.items():
        assert paired[k]["n"] == st["same_n"] == st["contested"] - st["changed"]
        assert paired[k]["pref_up"] == st["same_increase"]
        assert paired[k]["pref_down"] == st["same_decrease"]
        # Cache Greedy's original scores. Bound new queries without
        # assuming an order for the second round.
        same = paired[k]
        uncached = st["unit_calls_all"] - st["unit_calls_greedy"]
        remaining = same["solutions"] - same["unit_greedy"]
        same["new_same_lower"] = max(0, same["fixed_free"] - same["unit_greedy"])
        same["new_changed_upper"] = uncached - remaining
        assert 0 <= same["new_same_lower"] <= remaining <= uncached
    if paired_path is not None:
        with paired_path.open("x") as out:
            print(json.dumps(paired, indent=2, sort_keys=True), file=out)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--paired", type=Path, help="New JSON file for votes with identical winners")
    args = parser.parse_args()
    main(args.archive, args.paired)
