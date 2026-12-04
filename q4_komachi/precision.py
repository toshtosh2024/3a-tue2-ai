"""Bounded interval/subset DP and cost-stratified root meet-in-the-middle."""
from collections import defaultdict
from decimal import Decimal
from itertools import permutations
import numpy as np

from budget import Limit, peak_mib
from komachi import Entry, OPS, ROOT_50, TARGET, combine, exact, literals, quality, unary


def splits(mask, free):
    """Ordered pairs of non-empty children; both orientations matter in free mode."""
    if free:
        left = (mask - 1) & mask
        while left:
            yield left, mask ^ left
            left = (left - 1) & mask
    else:
        for k in range(1, mask.bit_length()):
            left = mask & ((1 << k) - 1)
            if left and left != mask:
                yield left, mask ^ left


def digits_of(mask):
    return "".join(str(i + 1) for i in range(mask.bit_length()) if mask & (1 << i))


def lexemes(mask, free, grammar):
    digits = digits_of(mask)
    if len(digits) <= grammar.max_concat:
        orders = permutations(digits) if free else (digits,)
        for order in orders:
            yield from literals("".join(order), grammar)


def cell(mask, free, grammar, tables, max_cost, value_limit, budget, operations_only=False):
    best = {}
    buffer = []

    def flush():
        budget.check()
        if not buffer:
            return
        # Sort by value (primary), complexity and text length before unique.
        v = np.fromiter((a.value for a in buffer), float)
        c = np.fromiter((a.cost for a in buffer), int)
        lengths = np.fromiter((len(a.expr) for a in buffer), int)
        order = np.lexsort((lengths, c, v))
        _, first = np.unique(v[order], return_index=True)
        for idx in order[first]:
            item = buffer[idx]
            old = best.get(item.value)
            if old is None or (item.cost, len(item.expr)) < (old.cost, len(old.expr)):
                best[item.value] = item
        buffer.clear()

    def add(item):
        if item is None or item.cost > max_cost or abs(item.value) > value_limit:
            return
        buffer.append(item)
        if item.cost < max_cost:
            fact = unary(item, grammar)
            if fact and abs(fact.value) <= value_limit:
                buffer.append(fact)
        if len(buffer) >= 2048:
            flush()

    for item in lexemes(mask, free, grammar):
        if operations_only:
            item = item._replace(cost=0)
        add(item)
    for left, right in splits(mask, free):
        if left not in tables or right not in tables:
            continue
        for a in tables[left]:  # tables are sorted by cost
            budget.check()
            if a.cost >= max_cost:
                break
            for j, b in enumerate(tables[right]):
                if a.cost + b.cost + 1 > max_cost:
                    break
                if j % 512 == 0:
                    budget.check()
                for op in OPS:
                    add(combine(a, b, op))
    flush()
    return sorted(best.values(), key=lambda a: a.cost)


def masks(n, free, max_size):
    full = 1 << n
    for size in range(1, min(max_size, n) + 1):
        for mask in range(1, full):
            if mask.bit_count() == size and (free or digits_of(mask) in "123456789"):
                yield mask


def suffix_database(n, grammar, max_cost, budget):
    # No full interval needed: a non-empty prefix is already on the stack.
    tables = {}
    for mask in masks(n, False, n - 1):
        if mask & 1:
            continue
        tables[mask] = cell(mask, False, grammar, tables, max_cost, float("inf"),
                            budget, operations_only=True)
    full = (1 << n) - 1
    return {i: sorted(a.value for a in tables[full ^ ((1 << i) - 1)]) for i in range(1, n)}


def pell_targets(limit):
    """Convergents of [1;2,2,...] and intermediate fractions (residual ±2)."""
    p, q = 1, 1
    while p <= limit:
        if p > 1:
            yield p, q
        if 2 * q <= limit:
            yield 2 * q, p
        p, q = p + 2 * q, p + q


def groups(items):
    by_cost = defaultdict(list)
    for item in items:
        by_cost[item.cost].append(item)
    result = {}
    for cost, entries in by_cost.items():
        entries.sort(key=lambda x: x.value)
        result[cost] = (entries, np.fromiter((e.value for e in entries), float))
    return result


class Candidates:
    def __init__(self, grammar):
        self.grammar = grammar
        self.by_cost = {}
        self.pell = {}
        self.checks = 0
        self.side_error = defaultdict(lambda: float("inf"))

    def consider(self, expr):
        self.checks += 1
        try:
            record = quality(expr, self.grammar.factorial_max)
        except (ValueError, ZeroDivisionError):
            return None
        cost = record["complexity"]
        old = self.by_cost.get(cost)
        error = float(record["error"])
        sign = Decimal(record["decimal"]) >= ROOT_50
        self.side_error[cost, sign] = min(self.side_error[cost, sign], error)
        if old is None or ranking(record) < ranking(old):
            self.by_cost[cost] = record
        return record


def ranking(record):
    return -record["digits"], Decimal(record["error"]), record["beauty"], record["expr"]


def pell_join(left, right, targets, multiplier, max_cost, value_limit, candidates, budget):
    def integers(items):
        return {int(a.value): a for a in items if a.value > 0 and a.value.is_integer()}
    numerators, denominators = integers(left), integers(right)
    for p, q in targets:
        budget.check()
        for k in range(1, min(multiplier, int(value_limit) // p) + 1):
            if k % 256 == 0:
                budget.check()
            a, b = numerators.get(k * p), denominators.get(k * q)
            if a and b and a.cost + b.cost + 1 <= max_cost:
                try:
                    if (exact(a.expr, candidates.grammar.factorial_max) != k*p or
                            exact(b.expr, candidates.grammar.factorial_max) != k*q):
                        continue
                except (ValueError, ZeroDivisionError):
                    continue
                record = candidates.consider(f"({a.expr}/{b.expr})")
                old = candidates.pell.get((p, q))
                if record and (old is None or record["beauty"] < old["beauty"]):
                    candidates.pell[p, q] = dict(**record, numerator=p, denominator=q, multiple=k)


def join(left, right, max_cost, value_limit, candidates, budget):
    # The cheapest right-hand expression overall need not be the closest at a given cost.
    for ca, (aa, va) in left.items():
        for cb, (bb, vb) in right.items():
            if ca + cb + 1 > max_cost:
                continue
            for start in range(0, len(aa), 1024):
                budget.check()
                av = va[start:start + 1024]
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    for op, ideal in zip(OPS, (TARGET-av, av-TARGET, TARGET/av, av/TARGET)):
                        pos = np.searchsorted(vb, ideal)
                        indices = [np.clip(pos - 1, 0, len(vb)-1), np.clip(pos, 0, len(vb)-1)]
                        # Division has a pole; both outer branches can contain the best endpoint.
                        if op == "/":
                            indices.extend([np.full(len(av), j) for j in {0, len(vb)-1}])
                        for ix in indices:
                            result = {"+": np.add, "-": np.subtract, "*": np.multiply,
                                      "/": np.divide}[op](av, vb[ix])
                            delta = result - TARGET
                            valid = np.isfinite(delta) & (np.abs(result) <= value_limit)
                            # Keep close candidates on both sides: prefix accuracy can be asymmetric.
                            for positive, side in ((True, delta >= 0), (False, delta <= 0)):
                                threshold = candidates.side_error[ca + cb + 1, positive] + 1e-14
                                choices = np.flatnonzero(valid & side & (np.abs(delta) <= threshold))
                                if not choices.size:
                                    continue
                                errors = np.abs(delta[choices])
                                for i in choices[np.argsort(errors, kind="stable")]:
                                    # For a fixed side, prefix accuracy is monotone in distance.
                                    # Retain near-ties for the independent rational verification.
                                    if abs(delta[i]) > candidates.side_error[ca + cb + 1, positive] + 1e-14:
                                        break
                                    a, b = aa[start + i], bb[ix[i]]
                                    candidates.consider(f"({a.expr}{op}{b.expr})")


def precision(n, free, grammar, budget, max_size, max_cost, value_limit, multiplier):
    full = (1 << n) - 1
    tables = {}
    candidates = Candidates(grammar)
    stats = {}
    completed = []
    phase = "literals"
    active = None
    try:
        budget.check()
        for i, a in enumerate(lexemes(full, free, grammar)):
            if i % 256 == 0:
                budget.check()
            if a.cost <= max_cost and abs(a.value) <= value_limit:
                delta = a.value - TARGET
                if abs(delta) <= candidates.side_error[a.cost, delta >= 0] + 1e-14:
                    candidates.consider(a.expr)
        phase = "cells"
        for mask in masks(n, free, min(max_size, n-1)):
            active = digits_of(mask)
            budget.check()
            tables[mask] = cell(mask, free, grammar, tables, max_cost, value_limit, budget)
            stats[active] = len(tables[mask])
            # Join as soon as both children exist, so a cutoff preserves finished splits.
            other = full ^ mask
            if other not in tables:
                continue
            for left, right in ((mask, other), (other, mask)):
                if not free and left > right:
                    continue
                phase = "root"
                active = f"{digits_of(left)}|{digits_of(right)}"
                budget.check()
                pell_join(tables[left], tables[right], pell_targets(int(value_limit)),
                          multiplier, max_cost, value_limit, candidates, budget)
                join(groups(tables[left]), groups(tables[right]), max_cost, value_limit,
                     candidates, budget)
                completed.append(active)
                phase = "cells"
        status = "complete"
        phase, active = "done", None
    except Limit as exc:
        status = str(exc)
    records = sorted(candidates.by_cost.values(), key=lambda row: row["complexity"])
    front = []
    for row in records:
        if not front or row["digits"] > front[-1]["digits"]:
            front.append(row)
    return dict(status=status, phase=phase, active=active, cells=stats, splits=completed,
                seconds=budget.elapsed(), peak_mib=peak_mib(), checked=candidates.checks,
                by_cost=records, pareto=front, pell=list(candidates.pell.values()),
                solution=min(records, key=ranking, default=None))
