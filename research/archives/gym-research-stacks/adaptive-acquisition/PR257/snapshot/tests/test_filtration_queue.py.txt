from datagoblin.hillclimb import filtration_queue as q


def test_queue_custody_and_bounds():
    for r in q.REGIMES:
        for a in q.ARMS:
            row = q.trial(1, r, a, 25)
            assert row == q.trial(1, r, a, 25)
            assert row['work'] <= row['credits']
            assert row['max_backlog'] <= q.CAP
            assert row['attempted']+row['expired']+row['rejected']+row['unresolved'] == row['arrivals']
            assert row['admitted'] == sum(row['by_group']) <= row['attempted']
