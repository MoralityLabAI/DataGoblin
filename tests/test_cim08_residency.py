"""CPU-only engineering checks for the direct-A resident pool model."""
import runpy
from pathlib import Path

MODEL = runpy.run_path(str(Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace/residency.py"))


def test_exact_accounting():
    assert MODEL["self_test"]() == 491


def test_weight_resident_hybrid():
    seq = MODEL["schedule"](bits=4)
    replay = MODEL["replay"]
    cap = 571 * MODEL["MIB"]
    kv_first = replay(seq, 2017, 32, cap, 2048, 24, "static")
    hybrid = replay(seq, 2017, 32, cap, 2048, 16, "static")
    assert kv_first["total_external"] == 17049059328
    assert hybrid["total_external"] == 1630281728
    assert hybrid["later_weight"] == 0


def test_all_resident_threshold():
    seq = MODEL["schedule"](bits=4)
    result = MODEL["replay"](seq, 2017, 32, 603 * MODEL["MIB"], 2048, 24, "static")
    assert result["total_external"] == result["weight_unique"] == 531111936
    assert result["kv_final_resident"] == 100663296
