"""Bounded mining of typed episode subgraphs and independently checked promotions."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import log2
from random import Random

from datagoblin.hashing import sha256_json

Atom = tuple[str, str, str]  # relation, destination type, destination predicate
Pattern = tuple[Atom, ...]


@dataclass(frozen=True)
class Episode:
    source: str
    edges: tuple[Atom, ...]  # rooted directed subgraphs, with a decision as the root
    verified: bool = False  # set by the independent environment checker


@dataclass(frozen=True)
class Predicate:
    terms: Pattern
    operator: str
    provenance: tuple[str, ...]
    counterexamples: tuple[str, ...]
    gain_bits: float
    surprise_bits: float
    complexity: int
    validation_count: int

    @property
    def name(self) -> str:
        return sha256_json((self.terms, self.operator))[:16]

    def applies(self, facts: Iterable[Atom]) -> bool:
        return set(self.terms).issubset(facts)


class Miner:
    def __init__(self, episodes: Iterable[Episode]) -> None:
        self.episodes = tuple(episodes)
        if not self.episodes:
            raise ValueError("the miner requires training episodes")
        self.vocabulary = tuple(sorted({atom for episode in self.episodes for atom in episode.edges}))
        bits = dict.fromkeys(self.vocabulary, 0)
        for index, episode in enumerate(self.episodes):
            for atom in episode.edges:
                bits[atom] |= 1 << index
        self.bits = bits
        self.sizes = Counter({atom: hits.bit_count() for atom, hits in bits.items()})

    def matching(self, terms: Pattern) -> int:
        matches = (1 << len(self.episodes)) - 1
        for atom in terms:
            matches &= self.bits[atom]
        return matches

    def score(self, terms: Pattern) -> tuple[float, float]:
        support = self.matching(terms).bit_count()
        if support == 0:
            return float("-inf"), 0.0
        n = len(self.episodes)
        atom_cost = log2(len(self.vocabulary) + 1)
        observed = support / n
        surprise = log2(observed) - sum(log2(self.sizes[atom] / n) for atom in terms)
        # One codeword stores the conjunction. On each match a dictionary token replaces its literals.
        gain = support * ((len(terms) - 1) * atom_cost - 1) - (len(terms) + 1) * atom_cost
        return gain, surprise

    def search(self, *, width: int = 12, order: int = 4, generations: int = 4,
               required: Atom | None = None) -> list[Pattern]:
        if width < 1 or order < 1 or generations < 0:
            raise ValueError("invalid mining budget")
        frontier = [(required,)] if required is not None else [(atom,) for atom in self.vocabulary]
        seen: set[Pattern] = set(frontier)
        for _ in range(1, order):
            expansions = {tuple(sorted((*terms, atom))) for terms in frontier for atom in self.vocabulary
                          if atom not in terms}
            frontier = sorted(expansions, key=lambda p: (*self.score(p), p), reverse=True)[:width]
            seen.update(frontier)
        rng = Random("rta03-typed-mining")
        pool = sorted(seen, key=lambda p: (*self.score(p), p), reverse=True)[:width]
        for _ in range(generations):
            children = set()
            for first, second in zip(pool, rng.sample(pool, len(pool)), strict=True):
                union = sorted(set(first) | set(second))
                child = tuple(sorted(rng.sample(union, k=min(order, len(union)))))
                if required is None or required in child:
                    children.add(child)
                mutant = tuple(sorted(set(child) ^ {rng.choice(self.vocabulary)}))
                if 1 <= len(mutant) <= order and (required is None or required in mutant):
                    children.add(mutant)
            seen.update(children)
            pool = sorted(set(pool) | children, key=lambda p: (*self.score(p), p), reverse=True)[:width]
        return sorted(seen, key=lambda p: (*self.score(p), p), reverse=True)

    def promote(
        self, operator: str, outcome: Atom, verify: Callable[[Episode], bool], *, width: int = 12,
    ) -> Predicate | None:
        for pattern in self.search(width=width, required=outcome):
            terms = tuple(atom for atom in pattern if atom != outcome)
            if not terms or any(atom[0] != "available_at_decision" for atom in terms):
                continue
            gain, surprise = self.score(pattern)
            matches = [episode for episode in self.episodes if set(terms).issubset(episode.edges)]
            good = tuple(sorted({e.source for e in matches if e.verified and outcome in e.edges and verify(e)}))
            bad = tuple(sorted({e.source for e in matches if e.source not in good}))
            if len(good) >= 3 and gain > 0 and len(good) > len(bad):
                return Predicate(terms, operator, good, bad, gain, surprise, len(terms), len(matches))
        return None


def promote_round(episodes: Iterable[Episode], operator: str, outcome: Atom,
                  verify: Callable[[Episode], bool]) -> tuple[Predicate, ...]:
    """Expose an earlier independently verified predicate to the next mining round."""
    corpus = tuple(episodes)
    predicates = []
    for _ in range(2):
        predicate = Miner(corpus).promote(operator, outcome, verify)
        if predicate is None or predicate in predicates:
            break
        predicates.append(predicate)
        feature = ("available_at_decision", "verified_predicate", predicate.name)
        corpus = tuple(Episode(e.source, (*e.edges, feature), e.verified)
                       if predicate.applies(e.edges) else e for e in corpus)
    return tuple(predicates)
