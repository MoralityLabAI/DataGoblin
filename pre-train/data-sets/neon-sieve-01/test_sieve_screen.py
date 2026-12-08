from sieve_screen import has_true_span, hash_order_shards, is_malformed_text, normalize_generic_row, screen_record


def test_screen_record_quarantines_secret_holdout_and_copyright():
    rev = 'a' * 40
    r_sec, reason_sec = screen_record(
        source='x', stratum='s', revision=rev, doc_id='1', root='r1',
        text='key = sk-1234567890abcdef1234567890abcdef ' * 5,
        ancestry='organic', declared_rights='cleared', hold_fps=set(),
    )
    assert r_sec['custody'] == 'quarantine' and reason_sec == 'secret_detected'

    r_cp, reason_cp = screen_record(
        source='x', stratum='s', revision=rev, doc_id='2', root='r2',
        text='© 2006 Elsevier All rights reserved. ' + ('word ' * 50),
        ancestry='organic', declared_rights='cleared', hold_fps=set(),
        check_publisher_copyright=True,
    )
    assert r_cp['custody'] == 'quarantine' and reason_cp == 'publisher_copyright_restriction'

    r_ok, reason_ok = screen_record(
        source='x', stratum='s', revision=rev, doc_id='3', root='r3',
        text='Initial input x transforms into output y. ' * 8,
        ancestry='synthetic', declared_rights='cleared', hold_fps=set(),
    )
    assert r_ok['custody'] == 'train' and reason_ok == 'cleared' and r_ok['ancestry'] == 'synthetic'


def test_malformed_and_hash_order():
    assert is_malformed_text('short') == 'too_short'
    assert is_malformed_text('\x01' * 50 + 'abc' * 50) == 'control_char_corruption'
    a = hash_order_shards(['b.parquet', 'a.parquet', 'c.parquet'], 'seed-1')
    b = hash_order_shards(['c.parquet', 'a.parquet', 'b.parquet'], 'seed-1')
    assert a == b


def test_dolma_span_flags_and_oa_license():
    md_clean = {'google_gemma-3-12b-it_contains_pii': [[0, 100, False], [100, 200, None]]}
    md_flag = {'google_gemma-3-12b-it_contains_pii': [[0, 100, True]]}
    assert has_true_span(md_clean, 'google_gemma-3-12b-it_contains_pii') is False
    assert has_true_span(md_flag, 'google_gemma-3-12b-it_contains_pii') is True

    spec_pes2o = {
        'source': 'common-pile/peS2o_filtered',
        'stratum': 'common_pile_pes2o',
        'revision': 'a' * 40,
        'adapter': 'common_pile_lic',
        'ancestry': 'organic',
        'declared_rights': 'cleared',
    }
    rec = normalize_generic_row(
        spec_pes2o, 's0.json.gz', 0,
        {'id': 'p1', 'text': 'Scientific derivation steps. ' * 10, 'metadata': {'oa_license': 'CCBY'}},
        set(),
    )
    assert rec['custody'] == 'train' and rec['rights_status'] == 'cleared'
