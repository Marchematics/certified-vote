"""Certificates shared by increasing rescalings of one binary64 score.

Answers occur in generation order. The callback reads one score by index.
No model or dataset is required by this module.
"""
from collections import Counter
from math import isfinite

from certified_vote import ONE, units


def _groups(answers):
    groups = {}
    for i, answer in enumerate(answers):
        groups.setdefault(answer, []).append(i)
    if not groups:
        raise ValueError("expected a nonempty vote")
    return groups


def all_scales(answers, query):
    """Return an index-to-score record sufficient for every increasing scale.

    Missing scores may be taken as zero under exact real arithmetic. With interior scores the record
    has minimum cost among prefixes, for any positive query prices.
    """
    groups = _groups(answers)
    leading = max(groups, key=lambda a: len(groups[a]))
    rivals = [a for a in groups if a != leading]
    priority = {a: i for i, a in enumerate(groups)}
    record = {}

    def inspect(i):
        score = query(i)
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("score outside [0,1]")
        record[i] = score
        return score

    if not rivals:
        return record
    # Every scale fixes zero. Drop zero contributions before comparing
    # ordered lists, so a trailing zero never breaks a tie.
    targets = {}
    for a in rivals:
        values = [inspect(i) for i in groups[a]]
        targets[a] = sorted((x for x in values if x > 0), reverse=True)

    seen = []

    def dominates(a, ys):
        if len(seen) < len(ys) or any(x < y for x, y in zip(seen, ys)):
            return False
        return seen != ys or priority[leading] < priority[a]

    for i in groups[leading]:
        if all(dominates(a, ys) for a, ys in targets.items()):
            break
        value = inspect(i)
        if value > 0:
            seen.append(value)
            seen.sort(reverse=True)
    return record


def requested_scales(answers, costs, query, scales):
    """Yield (winner, cumulative cost) for each scale, with shared balances.

    Each scale maps [0,1] increasingly onto itself. The procedure compares
    exact sums of its binary64 outputs and uses the eager rule.
    """
    answers = tuple(answers)
    pending = _groups(answers)
    balances = list(costs)
    if len(balances) != len(answers) or any(type(c) is not int or c <= 0 for c in balances):
        raise ValueError("expected one positive integer cost per solution")
    prices = balances.copy()
    priority = {a: -i for i, a in enumerate(pending)}
    for indices in pending.values():
        indices.reverse()
    record = {}
    spent = 0
    for scale in scales:
        lower = Counter()
        for i, score in record.items():
            lower[answers[i]] += units(scale(score))
        while True:
            upper = {a: (lower[a] + ONE * len(ids), priority[a])
                     for a, ids in pending.items()}
            order = sorted(upper, key=upper.get, reverse=True)
            a = order[0]
            if len(order) == 1 or (lower[a], priority[a]) > upper[order[1]]:
                yield a, spent
                break
            pair = [pending[b][-1] for b in order[:2] if pending[b]]
            delta = min(balances[i] for i in pair)
            for i in pair:
                balances[i] -= delta
                if balances[i] == 0:
                    b = answers[i]
                    pending[b].pop()
                    score = query(i)
                    if not isfinite(score) or not 0 <= score <= 1:
                        raise ValueError("score outside [0,1]")
                    record[i] = score
                    lower[b] += units(scale(score))
                    spent += prices[i]
