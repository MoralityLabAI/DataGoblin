from datagoblin.environments import surgeon_transfer as st


def test_exact_authorization_on_every_contract_and_support():
    for rules in (*st.TRAIN, *st.TEST):
        contract = st.Contract.build(rules)
        for support in st.all_supports():
            worlds = [1 << i for i in range(64) if support & (1 << i)]
            expected = next(
                (a for a, mask in enumerate(contract.masks) if all(w & mask for w in worlds)), -1
            )
            assert contract.certified(support) == expected


def test_disjunctive_certificate_does_not_require_observing_irrelevant_field():
    contract = st.Contract.build(st.TEST[2])
    assert contract.certified(st.clause_mask((2, 3))) == 0


def test_equal_action_sets_and_support_size_do_not_preserve_query_value():
    contract = st.Contract.build(st.TRAIN[0])
    a, b = st.MASKS[0], st.FULL ^ st.MASKS[0]
    assert a.bit_count() == b.bit_count()
    assert contract.certified(a) == contract.certified(b) == -1
    assert contract.plan(a, 1)[0] > contract.plan(b, 1)[0]


def test_guarded_retrieval_recovers_all_recoverable_worlds_at_full_budget():
    train = tuple(st.Contract.build(r) for r in st.TRAIN)
    x, y = st.training_data(train)
    predict, prototypes = st.train_retrieval(x, y)
    assert len(y) == 30078
    assert prototypes == 732
    for rules in st.TEST:
        contract = st.Contract.build(rules)
        oracle = st.evaluate(contract, st.N, "oracle")
        guarded = st.evaluate(contract, st.N, "retrieval_guard", predict)
        assert guarded["recovered"] == guarded["possible"] == oracle["recovered"]
        assert guarded["rejected"] == 0
