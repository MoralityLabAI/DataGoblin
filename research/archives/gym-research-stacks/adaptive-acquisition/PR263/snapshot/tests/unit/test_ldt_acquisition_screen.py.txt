"""Exercise the actual LDT prospective acquisition entry point."""
import random

from datagoblin.ldt.acquisition import next_batch
from datagoblin.ldt.acquisition_screen_bench import cover_case, legacy, machine_fixture


def test_service_batch_parity():
    for states in (2, 4, 8):
        for alphabet in (2, 4, 8):
            for root in range(4):
                rng = random.Random(f'cover-service:{states}:{alphabet}:{root}')
                fixture = machine_fixture(states, alphabet, rng)
                for fraction in (0., .25, .5, 1.):
                    proof, ledger, scores = cover_case(*fixture, rng, fraction)
                    for q, s, m in ((16, 64, 16), (3, 8, 4), (0, 0, 16), (8, 0, 0)):
                        contract = {'alphabet': list(range(alphabet)), 'state_bound': states,
                                    'query_budget': len(ledger)+q,
                                    'symbol_budget': sum(map(len, ledger))+s, 'max_word_length': m}
                        batch, _ = legacy(scores, queries=q, symbols=s, max_length=m)
                        expected = ('query' if batch else 'budget') if scores else 'ready'
                        assert next_batch(proof, ledger, contract) == (expected, batch)
