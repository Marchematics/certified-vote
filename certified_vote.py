"""Exact lazy weighted voting. Inputs are in generation order.

Each answer is a nonempty hashable key; each weight is a binary64 in
[0, 1]. Costs are positive integers. Only the callback sees the scores.
"""
from collections import Counter
from math import isfinite

# All finite binary64 values are integer multiples of 2**-1074.
ONE = 1 << 1074


def units(x):
    if not isfinite(x) or not 0 <= x <= 1:
        raise ValueError("weight outside [0,1]")
    p, q = float(x).as_integer_ratio()
    return p * (ONE // q)


def certified_vote(answers, costs, query, mode="pair"):
    if not answers or len(costs) != len(answers):
        raise ValueError("expected one cost per nonempty vote")
    if mode not in ("pair", "greedy", "order", "lazy"):
        raise ValueError(mode)
    pending = {}
    for i, a in enumerate(answers):
        if not isinstance(costs[i], int) or costs[i] <= 0:
            raise ValueError("cost must be a positive integer")
        pending.setdefault(a, []).append(i)
    for indices in pending.values():
        indices.reverse()
    priority = {a: -i for i, a in enumerate(pending)}
    lower = Counter()
    residual = list(costs)
    spent = 0
    while True:
        upper = {a: (lower[a] + ONE * len(pending[a]), priority[a]) for a in pending}
        order = sorted(upper, key=upper.get, reverse=True)
        first = order[0]
        if len(order) == 1 or (lower[first], priority[first]) > upper[order[1]]:
            return first, spent
        front = [pending[a][-1] for a in order[:2] if pending[a]]
        if mode == "lazy":
            # Any rival that can still defeat the leader's lower bound
            # yields a witness. Prefer one that can fund the next query.
            threshold = (lower[first], priority[first])
            blockers = [a for a in order[1:] if upper[a] > threshold]
            def preference(a):
                if not pending[a]:
                    return 2
                return int(residual[pending[a][-1]] > 0)
            rival = max(blockers, key=preference)
            front = [pending[first][-1]]
            if pending[rival]:
                front.append(pending[rival][-1])
        elif mode == "order":
            front = [min(ids[-1] for ids in pending.values() if ids)]
        elif mode == "greedy":
            front = front[:1]
        step = min(residual[i] for i in front)
        for i in front:
            residual[i] -= step
        for i in front:
            if not residual[i]:
                a = answers[i]
                pending[a].pop()
                lower[a] += units(query(i))
                spent += costs[i]
                if mode == "lazy":
                    break


def prefix_optimum(answers, costs, weights):
    """Hindsight minimum cost for the same within-answer order."""
    prefixes = {}
    for a, c, x in zip(answers, costs, weights):
        path = prefixes.setdefault(a, [(0, 0)])
        mass, price = path[-1]
        path.append((mass + units(x), price + c))
    priority = {a: -i for i, a in enumerate(prefixes)}
    winner = max(prefixes, key=lambda a: prefixes[a][-1][0])
    best = sum(costs)
    for mass, price in prefixes[winner]:
        for rival, path in prefixes.items():
            if rival == winner:
                continue
            for j, (seen, c) in enumerate(path):
                cap = seen + (len(path)-1-j)*ONE
                if (mass, priority[winner]) > (cap, priority[rival]):
                    price += c
                    break
            else:
                break
        else:
            best = min(best, price)
    return winner, best
