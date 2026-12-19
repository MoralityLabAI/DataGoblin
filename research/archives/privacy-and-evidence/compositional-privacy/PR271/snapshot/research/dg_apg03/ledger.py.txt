"""Sequential reference for atomic, versioned synthetic disclosure commits."""
from dataclasses import dataclass

from gym import BUDGET, fixture, incremental, partition, safe


@dataclass(frozen=True)
class Quote:
    version: int
    query: int


@dataclass
class Ledger:
    worlds: tuple
    spent: float = 0.0
    version: int = 0

    def quote(self, query):
        cost = incremental(self.worlds, query)
        if self.spent + cost > BUDGET + 1e-12:
            return None
        if not all(safe(group) for _, group in partition(self.worlds, query)):
            return None
        return Quote(self.version, query)

    def commit(self, quote, answer):
        """The caller must make this whole operation atomic in production.

        `answer` is internal synthetic data. Only successful commits disclose it.
        Recompute the guard rather than trusting a cached client estimate.
        """
        if quote is None or self.quote(quote.query) != quote:
            return None
        groups = dict(partition(self.worlds, quote.query))
        if answer not in groups:
            raise ValueError("impossible answer")
        self.spent += incremental(self.worlds, quote.query)
        self.worlds = groups[answer]
        self.version += 1
        return answer


def self_test():
    count = 0
    for variant in range(16):
        root = fixture("complementary", variant)
        for first, second in ((0, 1), (1, 0)):
            for world in root:
                ledger = Ledger(root)
                a, b = ledger.quote(first), ledger.quote(second)
                assert a is not None and b is not None
                assert ledger.commit(a, world.answers[first]) == world.answers[first]
                assert ledger.commit(b, world.answers[second]) is None
                assert ledger.quote(second) is None
                assert safe(ledger.worlds)
                count += 1
    print(f"PASS: {count} stale-quote cases (both orders, all worlds)")


if __name__ == "__main__":
    self_test()
