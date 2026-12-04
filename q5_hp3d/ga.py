"""Shared genetic algorithm and exact accounting of energy evaluations."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from lattice import Scorer, crossover, decode, encode, mutate, random_walk, self_avoiding
from moves import climb, compactness, descriptors, next_neighbor

ALGORITHMS = ("darwin", "baldwin", "lamarck", "partial")


@dataclass(frozen=True)
class Config:
    population: int = 40
    elite: int = 2
    tournament: int = 3
    mutation: float = .65
    crossover: float = .8
    retries: int = 4
    penalty: int = 50
    steps: int = 4
    strategy: str = "first"
    epsilon: float = 0.
    writeback: float = .5
    max_evals: int | None = 25000
    max_gens: int | None = None
    max_seconds: float | None = None

    def __post_init__(self):
        if not 0 <= self.elite < self.population or self.tournament < 1:
            raise ValueError("require 0 <= elite < population and tournament >= 1")
        if any(not 0 <= p <= 1 for p in (self.mutation, self.crossover, self.writeback)):
            raise ValueError("probabilities must be in [0,1]")
        if min(self.steps, self.retries, self.epsilon) < 0 or self.penalty < 1:
            raise ValueError("invalid learning, retry or penalty setting")
        if self.strategy not in ("first", "best") or not np.isfinite(self.epsilon):
            raise ValueError("invalid learning strategy or epsilon")
        if self.max_evals is not None and self.max_evals < 1:
            raise ValueError("max_evals must be positive")
        if self.max_gens is not None and self.max_gens < 0:
            raise ValueError("max_gens must be nonnegative")
        if self.max_seconds is not None and not (0 < self.max_seconds < np.inf):
            raise ValueError("max_seconds must be finite and positive")
        if self.max_evals is self.max_gens is self.max_seconds is None:
            raise ValueError("supply at least one resource limit")


def warmup():
    """Compile kernels on disposable data outside the experiment clock."""
    g = np.zeros(4, dtype=np.int32)
    c = decode(g)
    encode(c)
    self_avoiding(c)
    scorer = Scorer("HHHPH")
    scorer(c)
    compactness(c, scorer.h)
    moves = descriptors(len(c))
    next_neighbor(c, moves, np.arange(len(moves)), 0)


class Ledger:
    def __init__(self, scorer, config, target):
        self.scorer, self.config, self.target = scorer, config, target
        self.evals = self.generation = 0
        self.history = []
        self.best_coords = None
        self.start = perf_counter()

    def elapsed(self):
        return perf_counter() - self.start

    def stopped(self):
        if self.history and self.target is not None and self.history[-1]["E"] <= self.target:
            return "target"
        if self.config.max_evals is not None and self.evals >= self.config.max_evals:
            return "evals"
        if self.config.max_seconds is not None and self.elapsed() >= self.config.max_seconds:
            return "time"
        return None

    def evaluate(self, coords):
        energy, collisions = self.scorer(coords)
        self.evals += 1
        if collisions == 0 and (not self.history or energy < self.history[-1]["E"]):
            self.history.append(dict(E=energy, evals=self.evals, generation=self.generation,
                                     seconds=self.elapsed()))
            self.best_coords = (coords - coords[0]).tolist()
        return energy, collisions


@dataclass
class Individual:
    genes: np.ndarray
    innate: int
    learned: int
    collisions: int
    fitness: int
    written_back: bool = False


def assess(genes, algorithm, ledger, rng):
    config = ledger.config
    coords = decode(genes)
    innate, collisions = ledger.evaluate(coords)
    learned = innate
    written_back = False
    if algorithm != "darwin" and not collisions:
        coords, learned = climb(coords, innate, ledger.evaluate, ledger.stopped, rng,
                                config.steps, config.strategy, config.epsilon, ledger.scorer.h)
        written_back = algorithm == "lamarck" or (algorithm == "partial" and
                       (config.writeback == 1 or (config.writeback > 0 and rng.random() < config.writeback)))
        if written_back:
            genes = encode(coords)
    return Individual(genes, innate, learned, collisions, learned + config.penalty * collisions, written_back)


def log_population(pop, ledger, rng):
    valid = [p for p in pop if not p.collisions]
    genes = np.stack([p.genes for p in pop])
    n = len(pop)
    hamming = 0.
    if n > 1:
        # Uniform ordered pairs with distinct individual indices.
        i = rng.integers(n, size=64)
        j = (i + rng.integers(1, n, size=64)) % n
        hamming = float(np.count_nonzero(genes[i] != genes[j], axis=1).mean())
    row = dict(generation=ledger.generation, evals=ledger.evals, seconds=ledger.elapsed(),
               evaluated_population=n, complete=n == ledger.config.population, feasible=len(valid),
               unique=len({p.genes.tobytes() for p in pop}), hamming=hamming,
               best_so_far=ledger.history[-1]["E"] if ledger.history else None)
    for field in ("innate", "learned"):
        values = [getattr(p, field) for p in valid]
        row[field + "_best"] = min(values, default=None)
        row[field + "_mean"] = float(np.mean(values)) if values else None
    return row


def run(sequence, algorithm, seed, config, target):
    if algorithm not in ALGORITHMS or len(sequence) < 3 or set(sequence) - {"H", "P"}:
        raise ValueError("invalid algorithm or sequence (at least three HP residues required)")
    init_rng, rng, log_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    ledger = Ledger(Scorer(sequence), config, target)
    logs = []
    pop = []
    reason = None
    while not reason:
        if pop:
            elites = sorted(pop, key=lambda p: p.fitness)[:config.elite]
            # Retained phenotypes need no extra energy call. A written-back
            # phenotype is now the innate structure of its elite copy.
            current = [replace(p, innate=p.learned if p.written_back else p.innate)
                       for p in elites]
        else:
            current = []
        while len(current) < config.population and not ledger.stopped():
            if not pop:
                genes = random_walk(len(sequence), init_rng)
            else:
                def parent():
                    candidates = rng.integers(len(pop), size=config.tournament)
                    return min((pop[i] for i in candidates), key=lambda p: p.fitness).genes

                genes = parent()
                if rng.random() < config.crossover:
                    genes = crossover(genes, parent(), rng)
                if rng.random() < config.mutation:
                    genes = mutate(genes, rng, config.retries)
            if ledger.stopped():
                break
            child = assess(genes, algorithm, ledger, rng)
            current.append(child)
        if current:
            logs.append(log_population(current, ledger, log_rng))
        reason = ledger.stopped()
        if reason is None and ledger.generation == config.max_gens:
            reason = "gens"
        if reason is None:
            pop = current
            ledger.generation += 1
    hit = ledger.history[-1] if reason == "target" else None
    return dict(sequence=sequence, algorithm=algorithm, seed=seed, target=target,
                stop=reason, evals=ledger.evals, seconds=ledger.elapsed(), hit=hit,
                best_E=ledger.history[-1]["E"] if ledger.history else None,
                best_coords=ledger.best_coords, improvements=ledger.history, generations=logs)
