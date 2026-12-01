"""Fixture tests for chess probe custody; requires python-chess and pytest."""
import sqlite3
import pytest
from harvest_chess import moves

LONG = "1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Ba4 Nf6 5.O-O Be7 6.Re1 b5 7.Bb3 d6 8.c3 O-O"

def test_short_probe_is_parseable_but_not_candidate():
    with pytest.raises(ValueError):
        moves("1.e4 e5")
    text, root, prefix, n, prefixes = moves("1.e4 e5", minimum_plies=1)
    assert n == 2
    assert prefix == root == prefixes[-1]

def test_short_probe_prefix_blocks_longer_candidate():
    short = moves("1.e4 e5", minimum_plies=1)
    long = moves(LONG)
    assert short[2] in long[4]
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE held_v2(prefix TEXT PRIMARY KEY, plies INTEGER)")
    con.execute("INSERT INTO held_v2 VALUES (?,?)",(short[2],2))
    marks=",".join("?" for _ in long[4])
    assert con.execute("SELECT 1 FROM held_v2 WHERE prefix IN ("+marks+")",long[4]).fetchone()

def test_other_opening_does_not_match():
    short=moves("1.d4 d5", minimum_plies=1)
    assert short[2] not in moves(LONG)[4]

def test_compact_and_spaced_san_same_root():
    assert moves(LONG)[1] == moves(LONG.replace(".",". "))[1]

@pytest.mark.parametrize("bad",["1.e4 e5 2.e4", "1.e4 2.Nf3", "1.e4 e5 2.", "1.e4 e5 ; 1.d4"])
def test_bad_probe_fails_closed(bad):
    with pytest.raises(ValueError):
        moves(bad, minimum_plies=1)
