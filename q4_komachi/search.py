"""Ordered RPN graph search. A popped goal does not count as an expansion."""
from bisect import bisect_left
from collections import deque
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count
from math import inf
from typing import NamedTuple

from budget import Limit, peak_mib
from komachi import Entry, Grammar, OPS, TARGET, arithmetic, combine, exact, literals, quality, unary, within


class State(NamedTuple):
    pos: int
    stack: tuple[Entry, ...]
    g: int


START = State(0, (), 0)


class Space:
    def __init__(self, n, grammar):
        self.n = n
        self.grammar = grammar
        digits = "123456789"[:n]
        self.tokens = [
            [(end, item) for end in range(pos + 1, min(n, pos + grammar.max_concat) + 1)
             for item in literals(digits[pos:end], grammar)] for pos in range(n)
        ] + [[]]

    def children(self, state):
        pos, stack, g = state
        for end, token in self.tokens[pos]:
            yield State(end, stack + (token,), g)
        if len(stack) >= 2:
            for op in OPS:
                item = combine(stack[-2], stack[-1], op)
                if item is not None:
                    yield State(pos, stack[:-2] + (item,), g + 1)
        if stack and self.grammar.factorial_max >= 3:
            item = unary(stack[-1], self.grammar)
            if item is not None:
                yield State(pos, stack[:-1] + (item,), g + 1)


def mini_solutions():
    space = Space(7, Grammar(7, 0, False))
    todo = [START]
    solutions = set()
    while todo:
        state = todo.pop()
        if state.pos == 7 and len(state.stack) == 1:
            a = state.stack[0]
            if abs(a.value - 100) < 1e-6 and exact(a.expr) == 100:
                solutions.add(a.expr.removeprefix("(").removesuffix(")") + " = 100")
        else:
            todo.extend(space.children(state))
    return solutions


def suffix_distance(a, values):
    if not len(values):
        return inf
    best = inf
    for op, ideal in zip(OPS, (TARGET - a, a - TARGET, TARGET / a if a else 0, a / TARGET)):
        i = bisect_left(values, ideal)
        for j in {0, len(values) - 1, i - 1, i}:
            if 0 <= j < len(values):
                b = values[j]
                if op != "/" or b:
                    best = min(best, abs(arithmetic(op, a, b) - TARGET))
    return best


def state_key(state, places):
    return state.pos, tuple((round(e.value, places), e.expr.endswith("!")) for e in state.stack)


def solve(n, epsilon, algorithm, heuristic, grammar, budget, places=12, closed=True, pdb_cost=2):
    space = Space(n, grammar)
    expanded = generated = max_open = iterations = rejected = 0
    solution = None
    suffixes = {}
    prep = 0.0
    probes = 0
    # Only h4 consults these: possible single pushes that consume the suffix.
    last_tokens = [[e.value for end, e in ts if end == n] for ts in space.tokens]

    def one_step(state):
        """When h1 = 1, can one binary op suffice? Push itself is free."""
        nonlocal probes
        a = state.stack[0].value
        options = last_tokens[state.pos] if state.pos < n else (state.stack[1].value,)
        for b in options:
            for op in OPS:
                if op == "/" and not b:
                    continue
                probes += 1
                # Same binary64 filter as goal(). A near miss can still be
                # rejected by its exact check; here it only weakens the bound.
                if abs(arithmetic(op, a, b) - TARGET) < epsilon:
                    return True
        return False

    def estimate(state):
        if heuristic == "h0":
            return 0, 0
        s = len(state.stack)
        h = max(0, s + int(state.pos < n) - 1)
        distance = abs(state.stack[-1].value - TARGET) if s else inf
        if heuristic == "h3" and s == 1 and state.pos < n:
            if suffix_distance(state.stack[0].value, suffixes[state.pos]) >= epsilon:
                h += 2 * n + 1
        if heuristic == "h4" and h == 1 and not one_step(state):
            h += 1
        return h, distance if heuristic in ("h2", "h4") else 0

    def goal(state):
        nonlocal rejected
        if state.pos == n and len(state.stack) == 1:
            item = state.stack[0]
            if abs(item.value - TARGET) < epsilon:
                try:
                    if within(exact(item.expr, grammar.factorial_max), epsilon):
                        return dict(**quality(item.expr, grammar.factorial_max), g=state.g)
                except (ValueError, ZeroDivisionError):
                    pass
                rejected += 1
        return None

    try:
        budget.check()
        if heuristic == "h3":
            from precision import suffix_database
            suffixes = suffix_database(n, grammar, pdb_cost, budget)
            prep = budget.elapsed()
        bound = estimate(START)[0] if algorithm == "ida" else inf
        serial = count()
        while True:
            iterations += 1
            next_bound = inf
            fifo = algorithm == "bfs"
            lifo = algorithm in ("dfs", "ida")
            todo = deque() if fifo else []
            best_g = {}

            def put(state, priority=0, tie=0):
                nonlocal max_open
                if closed:
                    key = state_key(state, places)
                    if best_g.get(key, inf) <= state.g:
                        return
                    best_g[key] = state.g
                if fifo or lifo:
                    todo.append(state)
                else:
                    heappush(todo, (priority, tie, next(serial), state))
                max_open = max(max_open, len(todo))

            put(START)
            while todo:
                budget.check()
                state = todo.popleft() if fifo else todo.pop() if lifo else heappop(todo)[-1]
                if closed and state.g != best_g[state_key(state, places)]:
                    continue
                solution = goal(state)
                if solution:
                    break
                expanded += 1
                children = list(space.children(state))
                generated += len(children)
                if algorithm == "ida" and heuristic in ("h2", "h4"):
                    def priority(child):
                        h, tie = estimate(child)
                        return child.g + h, tie
                    children.sort(key=priority)
                if lifo:
                    children.reverse()
                for child in children:
                    if algorithm in ("dfs", "bfs"):
                        put(child)
                        continue
                    h, tie = estimate(child)
                    f = child.g + h
                    if f > bound:
                        next_bound = min(next_bound, f)
                        continue
                    if algorithm == "greedy":
                        f = h
                    elif algorithm.startswith("wa"):
                        f = child.g + int(algorithm[2:]) * h
                    put(child, f, tie)
            if solution or next_bound == inf:
                break
            bound = next_bound
        status = "found" if solution else "exhausted"
    except Limit as exc:
        status = str(exc)
        if heuristic == "h3" and not suffixes:
            prep = budget.elapsed()
    return dict(status=status, expanded=expanded, generated=generated, max_open=max_open,
                iterations=iterations, rejected=rejected, pdb_seconds=prep, solution=solution,
                lookahead_ops=probes,
                seconds=budget.elapsed(), peak_mib=peak_mib())
