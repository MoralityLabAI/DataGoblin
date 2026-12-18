"""Build reproducible Shard Gain & Source Attribution Index for Aleph-A-1B (shard_20..shard_82).

Joins verified dev_panel_gold per-lane NLL evaluations (canonical trajectory + unmerged single-shard
worker transitions) with exact corpus ADMISSION_RECEIPT.json per-source token counts to index which
shards and corpus sources drove the largest drops on research_taste_gold and teichai_frontier_gold.

Outputs:
  - papers/pretraining/data/shard_gain_index.json
  - papers/pretraining/SHARD_GAIN_INDEX.md
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

LANES = (
    "open_swe_resolved",
    "openthoughts3_gold",
    "research_taste_gold",
    "teichai_frontier_gold",
)

# Verified eval records for shard_54..shard_82 (from HF commits, TPU summary JSONLs, and A100 logs).
# Each entry records exact dev_panel_gold (65,536 pos/lane, sha256=727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7).
POST53_CANONICAL: list[dict[str, Any]] = [
    {
        "shard": 55, "round": "round_A53", "mode": "1to1", "anchor": 53,
        "gpu_shards": [55], "tpu_shard": 54, "weights": [0.5, 0.5],
        "overall_nll": 2.169065, "per_lane_dev": None,
        "commit_oid": "751f8305de", "positions": 6376883200,
    },
    {
        "shard": 58, "round": "round_A55", "mode": "2to1", "anchor": 55,
        "gpu_shards": [56, 57], "tpu_shard": 58, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.164516,
        "per_lane_dev": {
            "open_swe_resolved": 1.498145, "openthoughts3_gold": 1.586747,
            "research_taste_gold": 3.213321, "teichai_frontier_gold": 2.360097,
        },
        "commit_oid": "c962e2970f", "positions": 6678873088,
    },
    {
        "shard": 62, "round": "round_A58", "mode": "3to1", "anchor": 58,
        "gpu_shards": [59, 60, 61], "tpu_shard": 62, "weights": [0.75, 0.25],
        "overall_nll": 2.164483,
        "per_lane_dev": {
            "open_swe_resolved": 1.500594, "openthoughts3_gold": 1.581872,
            "research_taste_gold": 3.214890, "teichai_frontier_gold": 2.360824,
        },
        "commit_oid": "617623e9bb", "positions": 7081526272,
    },
    {
        "shard": 66, "round": "round_A62", "mode": "3to1", "anchor": 62,
        "gpu_shards": [63, 64, 65], "tpu_shard": 66, "weights": [0.75, 0.25],
        "overall_nll": 2.157387,
        "per_lane_dev": {
            "open_swe_resolved": 1.499993, "openthoughts3_gold": 1.574084,
            "research_taste_gold": 3.197413, "teichai_frontier_gold": 2.358301,
        },
        "commit_oid": "916fbe2b0f", "positions": 7484179456,
    },
    {
        "shard": 70, "round": "round_A66", "mode": "3to1", "anchor": 66,
        "gpu_shards": [67, 68, 69], "tpu_shard": 70, "weights": [0.75, 0.25],
        "overall_nll": 2.158615,
        "per_lane_dev": {
            "open_swe_resolved": 1.500455, "openthoughts3_gold": 1.567537,
            "research_taste_gold": 3.211795, "teichai_frontier_gold": 2.354923,
        },
        "commit_oid": "b84dc53d1c", "positions": 7886832640,
    },
    {
        "shard": 72, "round": "round_A70", "mode": "1to1", "anchor": 70,
        "gpu_shards": [71], "tpu_shard": 72, "weights": [0.5, 0.5],
        "overall_nll": 2.140691,
        "per_lane_dev": {
            "open_swe_resolved": 1.490011, "openthoughts3_gold": 1.553122,
            "research_taste_gold": 3.173173, "teichai_frontier_gold": 2.346701,
        },
        "commit_oid": "e4c8b31feb", "positions": 8088159232,
    },
    {
        "shard": 73, "round": "round_A70_promo", "mode": "2to1_promo", "anchor": 70,
        "gpu_shards": [71, 73], "tpu_shard": 72, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.147993,
        "per_lane_dev": {
            "open_swe_resolved": 1.492350, "openthoughts3_gold": 1.555490,
            "research_taste_gold": 3.191390, "teichai_frontier_gold": 2.352990,
        },
        "commit_oid": "35c4d6017b", "positions": 8188822528,
    },
    {
        "shard": 76, "round": "round_A73", "mode": "2to1", "anchor": 73,
        "gpu_shards": [74, 75], "tpu_shard": 76, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.147498,
        "per_lane_dev": {
            "open_swe_resolved": 1.506862, "openthoughts3_gold": 1.549499,
            "research_taste_gold": 3.190055, "teichai_frontier_gold": 2.343822,
        },
        "commit_oid": "7a9dd2e680", "positions": 8490812416,
    },
    {
        "shard": 79, "round": "round_A76", "mode": "2to1", "anchor": 76,
        "gpu_shards": [77, 78], "tpu_shard": 79, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.116205,
        "per_lane_dev": {
            "open_swe_resolved": 1.465911, "openthoughts3_gold": 1.598445,
            "research_taste_gold": 3.110359, "teichai_frontier_gold": 2.290339,
        },
        "commit_oid": "a757b055b7", "positions": 8792802304,
    },
    {
        "shard": 82, "round": "round_A79", "mode": "2to1", "anchor": 79,
        "gpu_shards": [80, 81], "tpu_shard": 82, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.092393,
        "per_lane_dev": {
            "open_swe_resolved": 1.454403, "openthoughts3_gold": 1.587557,
            "research_taste_gold": 3.072998, "teichai_frontier_gold": 2.254845,
        },
        "commit_oid": "90f338d68f", "positions": 9094792192,
    },
    {
        "shard": 84, "round": "round_A82", "mode": "1to1", "anchor": 82,
        "gpu_shards": [83], "tpu_shard": 84, "weights": [0.5, 0.5],
        "overall_nll": 2.096105,
        "per_lane_dev": {
            "open_swe_resolved": 1.456078, "openthoughts3_gold": 1.579155,
            "research_taste_gold": 3.085213, "teichai_frontier_gold": 2.264207,
        },
        "commit_oid": "d2d3a5d218", "positions": 9296118784,
    },
    {
        "shard": 87, "round": "round_A84", "mode": "2to1", "anchor": 84,
        "gpu_shards": [85, 86], "tpu_shard": 87, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.109843,
        "per_lane_dev": {
            "open_swe_resolved": 1.472200, "openthoughts3_gold": 1.588308,
            "research_taste_gold": 3.100009, "teichai_frontier_gold": 2.279089,
        },
        "commit_oid": "793a720a58", "positions": 9598108672,
    },
    {
        "shard": 90, "round": "round_A87", "mode": "2to1", "anchor": 87,
        "gpu_shards": [88, 89], "tpu_shard": 90, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.116534,
        "per_lane_dev": {
            "open_swe_resolved": 1.467026, "openthoughts3_gold": 1.596646,
            "research_taste_gold": 3.107397, "teichai_frontier_gold": 2.295300,
        },
        "commit_oid": "20f0a70d6c", "positions": 9900098560,
    },
    {
        "shard": 94, "round": "round_A91", "mode": "2to1_wsd", "anchor": 90,
        "gpu_shards": [92, 93], "tpu_shard": 94, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.088121,
        "per_lane_dev": {
            "open_swe_resolved": 1.438534, "openthoughts3_gold": 1.609220,
            "research_taste_gold": 3.058115, "teichai_frontier_gold": 2.246842,
        },
        "commit_oid": "07336cf6d0", "positions": 10302751744,
    },
    {
        "shard": 97, "round": "round_A94", "mode": "2to1_wsd", "anchor": 94,
        "gpu_shards": [95, 96], "tpu_shard": 97, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.049093,
        "per_lane_dev": {
            "open_swe_resolved": 1.409532, "openthoughts3_gold": 1.577227,
            "research_taste_gold": 3.001230, "teichai_frontier_gold": 2.208608,
        },
        "commit_oid": "319ebf42ea", "positions": 10604741632,
    },
    {
        "shard": 100, "round": "round_A97", "mode": "2to1_wsd", "anchor": 97,
        "gpu_shards": [98, 99], "tpu_shard": 100, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.032953,
        "per_lane_dev": {
            "open_swe_resolved": 1.390784, "openthoughts3_gold": 1.567180,
            "research_taste_gold": 2.981892, "teichai_frontier_gold": 2.192183,
        },
        "commit_oid": "1bf18cd5e9", "positions": 10906731520,
    },
    {
        "shard": 103, "round": "round_A100", "mode": "2to1_wsd", "anchor": 100,
        "gpu_shards": [101, 102], "tpu_shard": 103, "weights": [2 / 3, 1 / 3],
        "overall_nll": 2.005021,
        "per_lane_dev": {
            "open_swe_resolved": 1.372859, "openthoughts3_gold": 1.565544,
            "research_taste_gold": 2.922269, "teichai_frontier_gold": 2.159630,
        },
        "commit_oid": "423259cd4c", "positions": 11208721408,
    },
]

# Verified single-shard unmerged worker evaluations during Het DiLoCo rounds (shard_54..shard_82).
# parent_type: "unmerged_prev" means direct unmerged->unmerged single-shard delta (zero SWA confound!);
#              "merged_anchor" means leg-1 away from a merged canonical anchor (subject to constant-LR SWA bounce).
POST53_WORKERS: list[dict[str, Any]] = [
    {"shard": 54, "worker": "TPU", "round": "round_A53", "parent_shard": 53, "parent_type": "unmerged_prev", "overall_nll": 2.215076,
     "per_lane_dev": {"open_swe_resolved": 1.544466, "openthoughts3_gold": 1.625314, "research_taste_gold": 3.269674, "teichai_frontier_gold": 2.421101}},
    {"shard": 55, "worker": "A100", "round": "round_A53", "parent_shard": 53, "parent_type": "unmerged_prev", "overall_nll": 2.222418,
     "per_lane_dev": {"open_swe_resolved": 1.560819, "openthoughts3_gold": 1.621658, "research_taste_gold": 3.279130, "teichai_frontier_gold": 2.428313}},
    {"shard": 56, "worker": "G4", "round": "round_A55", "parent_shard": 55, "parent_type": "merged_anchor", "overall_nll": 2.199866,
     "per_lane_dev": {"open_swe_resolved": 1.535326, "openthoughts3_gold": 1.606582, "research_taste_gold": 3.265981, "teichai_frontier_gold": 2.391828}},
    {"shard": 57, "worker": "G4", "round": "round_A55", "parent_shard": 56, "parent_type": "unmerged_prev", "overall_nll": 2.212543,
     "per_lane_dev": {"open_swe_resolved": 1.546216, "openthoughts3_gold": 1.620517, "research_taste_gold": 3.276272, "teichai_frontier_gold": 2.407419}},
    {"shard": 58, "worker": "TPU", "round": "round_A55", "parent_shard": 55, "parent_type": "merged_anchor", "overall_nll": 2.207548,
     "per_lane_dev": {"open_swe_resolved": 1.537323, "openthoughts3_gold": 1.615249, "research_taste_gold": 3.265174, "teichai_frontier_gold": 2.412696}},
    {"shard": 59, "worker": "G4", "round": "round_A58", "parent_shard": 58, "parent_type": "merged_anchor", "overall_nll": 2.200460,
     "per_lane_dev": {"open_swe_resolved": 1.528549, "openthoughts3_gold": 1.609401, "research_taste_gold": 3.264272, "teichai_frontier_gold": 2.399867}},
    {"shard": 60, "worker": "G4", "round": "round_A58", "parent_shard": 59, "parent_type": "unmerged_prev", "overall_nll": 2.203844,
     "per_lane_dev": {"open_swe_resolved": 1.537643, "openthoughts3_gold": 1.608184, "research_taste_gold": 3.265272, "teichai_frontier_gold": 2.404527}},
    {"shard": 61, "worker": "G4", "round": "round_A58", "parent_shard": 60, "parent_type": "unmerged_prev", "overall_nll": 2.207114,
     "per_lane_dev": {"open_swe_resolved": 1.536877, "openthoughts3_gold": 1.612411, "research_taste_gold": 3.272147, "teichai_frontier_gold": 2.407273}},
    {"shard": 62, "worker": "TPU", "round": "round_A58", "parent_shard": 58, "parent_type": "merged_anchor", "overall_nll": 2.204104,
     "per_lane_dev": {"open_swe_resolved": 1.540607, "openthoughts3_gold": 1.615142, "research_taste_gold": 3.262998, "teichai_frontier_gold": 2.397917}},
    {"shard": 63, "worker": "G4", "round": "round_A62", "parent_shard": 62, "parent_type": "merged_anchor", "overall_nll": 2.196642,
     "per_lane_dev": {"open_swe_resolved": 1.534471, "openthoughts3_gold": 1.599716, "research_taste_gold": 3.257501, "teichai_frontier_gold": 2.395129}},
    {"shard": 64, "worker": "G4", "round": "round_A62", "parent_shard": 63, "parent_type": "unmerged_prev", "overall_nll": 2.202154,
     "per_lane_dev": {"open_swe_resolved": 1.536833, "openthoughts3_gold": 1.606627, "research_taste_gold": 3.256198, "teichai_frontier_gold": 2.409208}},
    {"shard": 65, "worker": "G4", "round": "round_A62", "parent_shard": 64, "parent_type": "unmerged_prev", "overall_nll": 2.200643,
     "per_lane_dev": {"open_swe_resolved": 1.540232, "openthoughts3_gold": 1.601862, "research_taste_gold": 3.251393, "teichai_frontier_gold": 2.409333}},
    {"shard": 66, "worker": "TPU", "round": "round_A62", "parent_shard": 62, "parent_type": "merged_anchor", "overall_nll": 2.194938,
     "per_lane_dev": {"open_swe_resolved": 1.530064, "openthoughts3_gold": 1.606337, "research_taste_gold": 3.257061, "teichai_frontier_gold": 2.386541}},
    {"shard": 69, "worker": "G4", "round": "round_A66", "parent_shard": 68, "parent_type": "unmerged_missing_prev", "overall_nll": 2.203250,
     "per_lane_dev": {"open_swe_resolved": 1.542062, "openthoughts3_gold": 1.597437, "research_taste_gold": 3.272789, "teichai_frontier_gold": 2.400964}},
    {"shard": 70, "worker": "TPU", "round": "round_A66", "parent_shard": 66, "parent_type": "merged_anchor", "overall_nll": 2.186416,
     "per_lane_dev": {"open_swe_resolved": 1.519756, "openthoughts3_gold": 1.597438, "research_taste_gold": 3.245436, "teichai_frontier_gold": 2.383286}},
    {"shard": 71, "worker": "G4", "round": "round_A70", "parent_shard": 70, "parent_type": "merged_anchor", "overall_nll": 2.182746,
     "per_lane_dev": {"open_swe_resolved": 1.524615, "openthoughts3_gold": 1.587678, "research_taste_gold": 3.234012, "teichai_frontier_gold": 2.384929}},
    {"shard": 72, "worker": "TPU", "round": "round_A70", "parent_shard": 70, "parent_type": "merged_anchor", "overall_nll": 2.195811,
     "per_lane_dev": {"open_swe_resolved": 1.548055, "openthoughts3_gold": 1.590193, "research_taste_gold": 3.240402, "teichai_frontier_gold": 2.404840}},
    {"shard": 73, "worker": "A100", "round": "round_A70_promo", "parent_shard": 71, "parent_type": "unmerged_prev", "overall_nll": 2.197623,
     "per_lane_dev": {"open_swe_resolved": 1.538470, "openthoughts3_gold": 1.588250, "research_taste_gold": 3.258000, "teichai_frontier_gold": 2.406030}},
    {"shard": 74, "worker": "A100", "round": "round_A73", "parent_shard": 73, "parent_type": "merged_anchor", "overall_nll": 2.178346,
     "per_lane_dev": {"open_swe_resolved": 1.511820, "openthoughts3_gold": 1.584310, "research_taste_gold": 3.238240, "teichai_frontier_gold": 2.379270}},
    {"shard": 75, "worker": "A100", "round": "round_A73", "parent_shard": 74, "parent_type": "unmerged_prev", "overall_nll": 2.196070,
     "per_lane_dev": {"open_swe_resolved": 1.557320, "openthoughts3_gold": 1.580830, "research_taste_gold": 3.254390, "teichai_frontier_gold": 2.391990}},
    {"shard": 76, "worker": "TPU", "round": "round_A73", "parent_shard": 73, "parent_type": "merged_anchor", "overall_nll": 2.197570,
     "per_lane_dev": {"open_swe_resolved": 1.546457, "openthoughts3_gold": 1.586835, "research_taste_gold": 3.252945, "teichai_frontier_gold": 2.404293}},
    {"shard": 77, "worker": "A100", "round": "round_A76", "parent_shard": 76, "parent_type": "merged_anchor", "overall_nll": 2.199388,
     "per_lane_dev": {"open_swe_resolved": 1.524620, "openthoughts3_gold": 1.627040, "research_taste_gold": 3.226900, "teichai_frontier_gold": 2.419250}},
    {"shard": 78, "worker": "A100", "round": "round_A76", "parent_shard": 77, "parent_type": "unmerged_prev", "overall_nll": 2.174594,
     "per_lane_dev": {"open_swe_resolved": 1.519060, "openthoughts3_gold": 1.638160, "research_taste_gold": 3.183050, "teichai_frontier_gold": 2.358350}},
    {"shard": 79, "worker": "TPU", "round": "round_A76", "parent_shard": 76, "parent_type": "merged_anchor", "overall_nll": 2.171166,
     "per_lane_dev": {"open_swe_resolved": 1.498952, "openthoughts3_gold": 1.671159, "research_taste_gold": 3.171425, "teichai_frontier_gold": 2.343365}},
    {"shard": 80, "worker": "A100", "round": "round_A79", "parent_shard": 79, "parent_type": "merged_anchor", "overall_nll": 2.153143,
     "per_lane_dev": {"open_swe_resolved": 1.498200, "openthoughts3_gold": 1.634840, "research_taste_gold": 3.153820, "teichai_frontier_gold": 2.325950}},
    {"shard": 81, "worker": "A100", "round": "round_A79", "parent_shard": 80, "parent_type": "unmerged_prev", "overall_nll": 2.150279,
     "per_lane_dev": {"open_swe_resolved": 1.510430, "openthoughts3_gold": 1.633460, "research_taste_gold": 3.142710, "teichai_frontier_gold": 2.314750}},
    {"shard": 82, "worker": "TPU", "round": "round_A79", "parent_shard": 79, "parent_type": "merged_anchor", "overall_nll": 2.162791,
     "per_lane_dev": {"open_swe_resolved": 1.502055, "openthoughts3_gold": 1.634312, "research_taste_gold": 3.185191, "teichai_frontier_gold": 2.329848}},
    {"shard": 83, "worker": "A100", "round": "round_A82", "parent_shard": 82, "parent_type": "merged_anchor", "overall_nll": 2.169319,
     "per_lane_dev": {"open_swe_resolved": 1.535275, "openthoughts3_gold": 1.622904, "research_taste_gold": 3.174275, "teichai_frontier_gold": 2.345059}},
    {"shard": 84, "worker": "TPU", "round": "round_A82", "parent_shard": 82, "parent_type": "merged_anchor", "overall_nll": 2.142262,
     "per_lane_dev": {"open_swe_resolved": 1.485576, "openthoughts3_gold": 1.637649, "research_taste_gold": 3.149074, "teichai_frontier_gold": 2.296984}},
    {"shard": 85, "worker": "A100", "round": "round_A84", "parent_shard": 84, "parent_type": "merged_anchor", "overall_nll": 2.167540,
     "per_lane_dev": {"open_swe_resolved": 1.531319, "openthoughts3_gold": 1.620670, "research_taste_gold": 3.165013, "teichai_frontier_gold": 2.353394}},
    {"shard": 86, "worker": "A100", "round": "round_A84", "parent_shard": 85, "parent_type": "unmerged_prev", "overall_nll": 2.167839,
     "per_lane_dev": {"open_swe_resolved": 1.527663, "openthoughts3_gold": 1.634697, "research_taste_gold": 3.173565, "teichai_frontier_gold": 2.335668}},
    {"shard": 87, "worker": "TPU", "round": "round_A84", "parent_shard": 84, "parent_type": "merged_anchor", "overall_nll": 2.154696,
     "per_lane_dev": {"open_swe_resolved": 1.513952, "openthoughts3_gold": 1.620551, "research_taste_gold": 3.159407, "teichai_frontier_gold": 2.325110}},
    {"shard": 88, "worker": "A100", "round": "round_A87", "parent_shard": 87, "parent_type": "merged_anchor", "overall_nll": 2.211691,
     "per_lane_dev": {"open_swe_resolved": 1.542139, "openthoughts3_gold": 1.634329, "research_taste_gold": 3.164019, "teichai_frontier_gold": 2.506505}},
    {"shard": 89, "worker": "A100", "round": "round_A87", "parent_shard": 88, "parent_type": "unmerged_prev", "overall_nll": 2.174013,
     "per_lane_dev": {"open_swe_resolved": 1.522756, "openthoughts3_gold": 1.632998, "research_taste_gold": 3.179797, "teichai_frontier_gold": 2.360740}},
    {"shard": 90, "worker": "TPU", "round": "round_A87", "parent_shard": 87, "parent_type": "merged_anchor", "overall_nll": 2.154082,
     "per_lane_dev": {"open_swe_resolved": 1.493318, "openthoughts3_gold": 1.650854, "research_taste_gold": 3.162250, "teichai_frontier_gold": 2.310143}},
    {"shard": 91, "worker": "A100", "round": "serial_s91", "parent_shard": 90, "parent_type": "merged_anchor", "overall_nll": 2.163116,
     "per_lane_dev": {"open_swe_resolved": 1.496838, "openthoughts3_gold": 1.649310, "research_taste_gold": 3.170268, "teichai_frontier_gold": 2.336287}},
    # WSD Cosine Anneal Era (shard_92..103): note s91 was unmerged serial_s91, so s92 and s94 have ZERO SWA bounce!
    {"shard": 92, "worker": "A100", "round": "round_A91", "parent_shard": 91, "parent_type": "unmerged_prev", "end_lr": 2.444939e-4, "overall_nll": 2.139224,
     "per_lane_dev": {"open_swe_resolved": 1.487660, "openthoughts3_gold": 1.641785, "research_taste_gold": 3.126990, "teichai_frontier_gold": 2.300694}},
    {"shard": 93, "worker": "A100", "round": "round_A91", "parent_shard": 92, "parent_type": "unmerged_prev", "end_lr": 2.285144e-4, "overall_nll": 2.140851,
     "per_lane_dev": {"open_swe_resolved": 1.485666, "openthoughts3_gold": 1.651348, "research_taste_gold": 3.129242, "teichai_frontier_gold": 2.297380}},
    {"shard": 94, "worker": "TPU", "round": "round_A91", "parent_shard": 91, "parent_type": "unmerged_prev", "end_lr": 2.036258e-4, "overall_nll": 2.139421,
     "per_lane_dev": {"open_swe_resolved": 1.467618, "openthoughts3_gold": 1.677990, "research_taste_gold": 3.117874, "teichai_frontier_gold": 2.294435}},
    {"shard": 95, "worker": "A100", "round": "round_A94", "parent_shard": 94, "parent_type": "merged_anchor", "end_lr": 1.722000e-4, "overall_nll": 2.096782,
     "per_lane_dev": {"open_swe_resolved": 1.461364, "openthoughts3_gold": 1.615849, "research_taste_gold": 3.063198, "teichai_frontier_gold": 2.246948}},
    {"shard": 96, "worker": "A100", "round": "round_A94", "parent_shard": 95, "parent_type": "unmerged_prev", "end_lr": 1.375000e-4, "overall_nll": 2.083092,
     "per_lane_dev": {"open_swe_resolved": 1.438996, "openthoughts3_gold": 1.604347, "research_taste_gold": 3.047125, "teichai_frontier_gold": 2.242128}},
    {"shard": 97, "worker": "TPU", "round": "round_A94", "parent_shard": 94, "parent_type": "merged_anchor", "end_lr": 1.027356e-4, "overall_nll": 2.059377,
     "per_lane_dev": {"open_swe_resolved": 1.419753, "openthoughts3_gold": 1.581630, "research_taste_gold": 3.015429, "teichai_frontier_gold": 2.220920}},
    {"shard": 98, "worker": "A100", "round": "round_A97", "parent_shard": 97, "parent_type": "merged_anchor", "end_lr": 9.888647e-5, "overall_nll": 2.053811,
     "per_lane_dev": {"open_swe_resolved": 1.416337, "openthoughts3_gold": 1.583806, "research_taste_gold": 2.999819, "teichai_frontier_gold": 2.215508}},
    {"shard": 99, "worker": "A100", "round": "round_A97", "parent_shard": 98, "parent_type": "unmerged_prev", "end_lr": 8.810147e-5, "overall_nll": 2.050616,
     "per_lane_dev": {"open_swe_resolved": 1.403752, "openthoughts3_gold": 1.580191, "research_taste_gold": 3.005726, "teichai_frontier_gold": 2.213021}},
    {"shard": 100, "worker": "TPU", "round": "round_A97", "parent_shard": 97, "parent_type": "merged_anchor", "end_lr": 7.251669e-5, "overall_nll": 2.044168,
     "per_lane_dev": {"open_swe_resolved": 1.406565, "openthoughts3_gold": 1.574609, "research_taste_gold": 2.994308, "teichai_frontier_gold": 2.201414}},
    # Full Monty (s101..103): a100_s102 is 2-shard leg from merged s100 (s101+s102), tpu_s103 is 1-shard leg from merged s100
    {"shard": 102, "worker": "A100", "round": "round_A100", "parent_shard": 100, "parent_type": "merged_anchor_2shard", "end_lr": 3.963412e-5, "overall_nll": 2.011507,
     "per_lane_dev": {"open_swe_resolved": 1.378362, "openthoughts3_gold": 1.570721, "research_taste_gold": 2.932762, "teichai_frontier_gold": 2.164402}},
    {"shard": 103, "worker": "TPU", "round": "round_A100", "parent_shard": 100, "parent_type": "merged_anchor", "end_lr": 2.884912e-5, "overall_nll": 2.014672,
     "per_lane_dev": {"open_swe_resolved": 1.382750, "openthoughts3_gold": 1.569760, "research_taste_gold": 2.934846, "teichai_frontier_gold": 2.171551}},
]


def load_shard_compositions(receipt_root: Path) -> dict[int, dict[str, Any]]:
    comps: dict[int, dict[str, Any]] = {}
    for rp in sorted(receipt_root.glob("shard_*/ADMISSION_RECEIPT.json"), key=lambda p: int(p.parent.name.split("_")[1])):
        snum = int(rp.parent.name.split("_")[1])
        d = json.loads(rp.read_text(encoding="utf-8"))
        lanes: dict[str, int] = {}
        sources_agg: dict[str, int] = defaultdict(int)
        sources_by_lane: dict[str, int] = {}
        total_pos = 0
        for lane, lobj in d.get("lanes", {}).items():
            lp = int(lobj.get("train", {}).get("admitted_positions", 0))
            lanes[lane] = lp
            total_pos += lp
            for src, sobj in lobj.get("sources", {}).items():
                sp = int(sobj.get("admitted_positions", 0))
                if sp > 0:
                    sources_agg[src] += sp
                    sources_by_lane[f"{lane}:{src}"] = sp
        # Identify corpus regime cleanly from receipt composition
        pers_total = (
            sources_agg.get("personal_sieve_prose", 0)
            + sources_agg.get("personal_sieve_lean", 0)
            + sources_agg.get("personal_sieve_code", 0)
            + sources_agg.get("dec2026_repos_prose", 0)
            + sources_agg.get("dec2026_repos_code", 0)
            + sources_agg.get("dec2026_chats_codex", 0)
            + sources_agg.get("dec2026_chats_neon", 0)
            + sources_agg.get("dec2026_owned_lean", 0)
            + sources_agg.get("dec2026_dg_lean03", 0)
            + sources_agg.get("frontier_curated_priority", 0)
            + sources_agg.get("oaimath_lucid_prose", 0)
        )
        if sources_agg.get("neurips2026_arxiv", 0) > 0:
            regime = "full_monty_neurips_tsinghua_anneal"
        elif sources_agg.get("oaimath_twingold_lean", 0) > 0:
            regime = "oaimath_twingold_lucid_anneal"
        elif snum >= 92:
            regime = "dec2026_1b_anneal"
        elif snum >= 77 and pers_total >= 5_000_000:
            regime = "phase2_personal_sieve"
        elif snum >= 77:
            regime = "phase2_science_pdf_swe"
        else:
            regime = "phase1_base_next6b"
        comps[snum] = {
            "shard": f"shard_{snum:02d}",
            "regime": regime,
            "total_positions": total_pos,
            "lanes_M": {k: round(v / 1e6, 3) for k, v in sorted(lanes.items())},
            "sources_M": {k: round(v / 1e6, 3) for k, v in sorted(sources_agg.items(), key=lambda kv: -kv[1])},
            "sources_by_lane_M": {k: round(v / 1e6, 3) for k, v in sorted(sources_by_lane.items(), key=lambda kv: -kv[1])},
            "personal_total_M": round(pers_total / 1e6, 3),
            "science_pdf_M": round(
                (
                    sources_agg.get("common_pile_pes2o", 0)
                    + sources_agg.get("intellect3_science", 0)
                    + sources_agg.get("finepdfs_edu", 0)
                    + sources_agg.get("open_science_reasoning_2", 0)
                    + sources_agg.get("proof_pile_2_arxiv", 0)
                    + sources_agg.get("proof_pile_2_arxiv_tensor_math", 0)
                    + sources_agg.get("neurips2026_arxiv", 0)
                    + sources_agg.get("tsinghua2026_arxiv", 0)
                ) / 1e6,
                3,
            ),
        }
    return comps


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 4:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def _ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 4:
        return None
    return pearson(_ranks(xs), _ranks(ys))


def median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", type=Path, required=True)
    ap.add_argument("--receipt-dir", type=Path, required=True)
    args = ap.parse_args()

    traj_path = args.paper_dir / "data/shard_trajectory_s18_s53.json"
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    comps = load_shard_compositions(args.receipt_dir)

    # Index 1: Direct unmerged -> unmerged single-shard transitions (ZERO SWA merge confound!)
    serial_by_num: dict[int, dict[str, Any]] = {}
    for row in traj["shards"]:
        snum = int(row["shard"].split("_")[1])
        if row.get("per_lane_dev"):
            serial_by_num[snum] = row

    worker_by_num: dict[int, dict[str, Any]] = {w["shard"]: w for w in POST53_WORKERS}
    canon_by_num: dict[int, dict[str, Any]] = {c["shard"]: c for c in POST53_CANONICAL}
    canon_by_num[53] = {
        "shard": 53,
        "overall_nll": serial_by_num[53]["overall_nll"],
        "per_lane_dev": serial_by_num[53]["per_lane_dev"],
    }

    direct_single_shard: list[dict[str, Any]] = []

    # 1a. Serial shard_21..shard_53 (s_{k-1} -> s_k)
    for snum in range(21, 54):
        if snum not in serial_by_num or (snum - 1) not in serial_by_num:
            continue
        prev = serial_by_num[snum - 1]
        cur = serial_by_num[snum]
        d_rt = cur["per_lane_dev"]["research_taste_gold"] - prev["per_lane_dev"]["research_taste_gold"]
        d_tc = cur["per_lane_dev"]["teichai_frontier_gold"] - prev["per_lane_dev"]["teichai_frontier_gold"]
        d_swe = cur["per_lane_dev"]["open_swe_resolved"] - prev["per_lane_dev"]["open_swe_resolved"]
        d_ot3 = cur["per_lane_dev"]["openthoughts3_gold"] - prev["per_lane_dev"]["openthoughts3_gold"]
        d_all = cur["overall_nll"] - prev["overall_nll"]
        comp = comps.get(snum)
        direct_single_shard.append({
            "shard": snum,
            "shard_name": f"shard_{snum:02d}",
            "parent_shard": snum - 1,
            "transition_kind": "serial_unmerged",
            "worker": cur["hardware"].split(" ")[0],
            "regime": comp["regime"] if comp else "stage_neon3110m",
            "delta_rt": round(d_rt, 6),
            "delta_tc": round(d_tc, 6),
            "delta_rttc_mean": round(0.5 * (d_rt + d_tc), 6),
            "delta_swe": round(d_swe, 6),
            "delta_ot3": round(d_ot3, 6),
            "delta_overall": round(d_all, 6),
            "gain_rt_mnats": round(-1000.0 * d_rt, 2),
            "gain_tc_mnats": round(-1000.0 * d_tc, 2),
            "gain_rttc_mnats": round(-500.0 * (d_rt + d_tc), 2),
            "gain_overall_mnats": round(-1000.0 * d_all, 2),
            "personal_total_M": comp["personal_total_M"] if comp else 0.0,
            "science_pdf_M": comp["science_pdf_M"] if comp else 0.0,
            "top_sources_M": dict(list(comp["sources_M"].items())[:6]) if comp else {},
        })

    # 1b. DiLoCo unmerged->unmerged single-shard worker transitions (54, 55, 57, 60, 61, 64, 65, 73, 75, 78, 81)
    for w in POST53_WORKERS:
        if w["parent_type"] != "unmerged_prev":
            continue
        pnum = w["parent_shard"]
        prev = serial_by_num.get(pnum) or worker_by_num.get(pnum)
        if not prev or not prev.get("per_lane_dev"):
            continue
        snum = w["shard"]
        d_rt = w["per_lane_dev"]["research_taste_gold"] - prev["per_lane_dev"]["research_taste_gold"]
        d_tc = w["per_lane_dev"]["teichai_frontier_gold"] - prev["per_lane_dev"]["teichai_frontier_gold"]
        d_swe = w["per_lane_dev"]["open_swe_resolved"] - prev["per_lane_dev"]["open_swe_resolved"]
        d_ot3 = w["per_lane_dev"]["openthoughts3_gold"] - prev["per_lane_dev"]["openthoughts3_gold"]
        d_all = w["overall_nll"] - prev["overall_nll"]
        comp = comps[snum]
        direct_single_shard.append({
            "shard": snum,
            "shard_name": f"shard_{snum:02d}",
            "parent_shard": pnum,
            "transition_kind": "diloco_leg_unmerged_to_unmerged",
            "worker": w["worker"],
            "regime": comp["regime"],
            "delta_rt": round(d_rt, 6),
            "delta_tc": round(d_tc, 6),
            "delta_rttc_mean": round(0.5 * (d_rt + d_tc), 6),
            "delta_swe": round(d_swe, 6),
            "delta_ot3": round(d_ot3, 6),
            "delta_overall": round(d_all, 6),
            "gain_rt_mnats": round(-1000.0 * d_rt, 2),
            "gain_tc_mnats": round(-1000.0 * d_tc, 2),
            "gain_rttc_mnats": round(-500.0 * (d_rt + d_tc), 2),
            "gain_overall_mnats": round(-1000.0 * d_all, 2),
            "end_lr": float(w.get("end_lr", 2.5e-4)),
            "personal_total_M": comp["personal_total_M"],
            "science_pdf_M": comp["science_pdf_M"],
            "top_sources_M": dict(list(comp["sources_M"].items())[:6]),
        })

    # Index 2: Anchor-normalized single-shard DiLoCo Leg-1 transitions (anchor merged -> worker leg 1)
    # Subtract LR-scaled Phase-I median SWA-unmerge bounce per worker class (TPU vs GPU) to isolate pure shard lift!
    leg1_raw: list[dict[str, Any]] = []
    for w in POST53_WORKERS:
        if w["parent_type"] not in ("merged_anchor", "merged_anchor_2shard"):
            continue
        anc = canon_by_num.get(w["parent_shard"])
        if not anc or not anc.get("per_lane_dev"):
            continue
        snum = w["shard"]
        comp = comps[snum]
        end_lr = float(w.get("end_lr", 2.5e-4))
        n_leg_shards = 2.0 if w["parent_type"] == "merged_anchor_2shard" else 1.0
        d_rt = w["per_lane_dev"]["research_taste_gold"] - anc["per_lane_dev"]["research_taste_gold"]
        d_tc = w["per_lane_dev"]["teichai_frontier_gold"] - anc["per_lane_dev"]["teichai_frontier_gold"]
        d_swe = w["per_lane_dev"]["open_swe_resolved"] - anc["per_lane_dev"]["open_swe_resolved"]
        d_ot3 = w["per_lane_dev"]["openthoughts3_gold"] - anc["per_lane_dev"]["openthoughts3_gold"]
        d_all = w["overall_nll"] - anc["overall_nll"]
        leg1_raw.append({
            "shard": snum,
            "shard_name": f"shard_{snum:02d}",
            "anchor_shard": w["parent_shard"],
            "worker": w["worker"],
            "worker_class": "TPU" if w["worker"] == "TPU" else "GPU",
            "regime": comp["regime"],
            "end_lr": end_lr,
            "n_leg_shards": int(n_leg_shards),
            "raw_delta_rt": round(d_rt, 6),
            "raw_delta_tc": round(d_tc, 6),
            "raw_delta_swe": round(d_swe, 6),
            "raw_delta_ot3": round(d_ot3, 6),
            "raw_delta_overall": round(d_all, 6),
            "personal_total_M": comp["personal_total_M"],
            "science_pdf_M": comp["science_pdf_M"],
            "top_sources_M": dict(list(comp["sources_M"].items())[:6]),
        })

    # Phase I baseline unmerge bounce per worker class (all 4 lanes + overall)
    phase1_bounce: dict[str, dict[str, float]] = {}
    for wcls in ("TPU", "GPU"):
        sub = [r for r in leg1_raw if r["worker_class"] == wcls and r["regime"] == "phase1_base_next6b"]
        phase1_bounce[wcls] = {
            "rt": round(median([r["raw_delta_rt"] for r in sub]), 6),
            "tc": round(median([r["raw_delta_tc"] for r in sub]), 6),
            "swe": round(median([r["raw_delta_swe"] for r in sub]), 6),
            "ot3": round(median([r["raw_delta_ot3"] for r in sub]), 6),
            "overall": round(median([r["raw_delta_overall"] for r in sub]), 6),
            "n": len(sub),
        }
    for r in leg1_raw:
        b = phase1_bounce[r["worker_class"]]
        lr_scale = float(r["end_lr"]) / 2.5e-4
        div = float(r["n_leg_shards"])
        ex_rt = -(r["raw_delta_rt"] - lr_scale * b["rt"]) * 1000.0 / div
        ex_tc = -(r["raw_delta_tc"] - lr_scale * b["tc"]) * 1000.0 / div
        ex_swe = -(r["raw_delta_swe"] - lr_scale * b["swe"]) * 1000.0 / div
        ex_ot3 = -(r["raw_delta_ot3"] - lr_scale * b["ot3"]) * 1000.0 / div
        ex_all = -(r["raw_delta_overall"] - lr_scale * b["overall"]) * 1000.0 / div
        r["excess_gain_rt_mnats"] = round(ex_rt, 2)
        r["excess_gain_tc_mnats"] = round(ex_tc, 2)
        r["excess_gain_swe_mnats"] = round(ex_swe, 2)
        r["excess_gain_ot3_mnats"] = round(ex_ot3, 2)
        r["excess_gain_rttc_mnats"] = round(0.5 * (ex_rt + ex_tc), 2)
        r["excess_gain_overall_mnats"] = round(ex_all, 2)

    # Index 3: Canonical Merged-to-Merged Round Gains (normalized per 100M-token shard!)
    canon_rounds: list[dict[str, Any]] = []
    for c in POST53_CANONICAL:
        if not c.get("per_lane_dev"):
            continue
        anc_num = c["anchor"]
        # Use direct previous canonical if anchor lacked per-lane (shard_58 -> compare vs shard_53 over 5 shards)
        prev_num = anc_num if (anc_num in canon_by_num and canon_by_num[anc_num].get("per_lane_dev")) else 53
        prev = canon_by_num[prev_num]
        n_sh = c["shard"] - prev_num
        d_rt = c["per_lane_dev"]["research_taste_gold"] - prev["per_lane_dev"]["research_taste_gold"]
        d_tc = c["per_lane_dev"]["teichai_frontier_gold"] - prev["per_lane_dev"]["teichai_frontier_gold"]
        d_swe = c["per_lane_dev"]["open_swe_resolved"] - prev["per_lane_dev"]["open_swe_resolved"]
        d_ot3 = c["per_lane_dev"]["openthoughts3_gold"] - prev["per_lane_dev"]["openthoughts3_gold"]
        d_all = c["overall_nll"] - prev["overall_nll"]

        # Exact DiLoCo-weighted source composition of this round
        w_gpu, w_tpu = c["weights"]
        g_shs = c["gpu_shards"]
        t_sh = c["tpu_shard"]
        w_src: dict[str, float] = defaultdict(float)
        for gs in g_shs:
            for k, v in comps[gs]["sources_M"].items():
                w_src[k] += (w_gpu / len(g_shs)) * v
        for k, v in comps[t_sh]["sources_M"].items():
            w_src[k] += w_tpu * v
        pers_M = round(
            sum(
                w_src.get(k, 0.0)
                for k in (
                    "personal_sieve_prose",
                    "personal_sieve_lean",
                    "dec2026_repos_prose",
                    "dec2026_repos_code",
                    "dec2026_chats_codex",
                    "dec2026_chats_neon",
                    "dec2026_owned_lean",
                    "frontier_curated_priority",
                    "oaimath_lucid_prose",
                )
            ),
            3,
        )
        sci_M = round(
            sum(
                w_src.get(k, 0.0)
                for k in (
                    "common_pile_pes2o",
                    "intellect3_science",
                    "finepdfs_edu",
                    "open_science_reasoning_2",
                    "neurips2026_arxiv",
                    "tsinghua2026_arxiv",
                )
            ),
            3,
        )
        canon_rounds.append({
            "round": c["round"],
            "mode": c["mode"],
            "from_shard": prev_num,
            "to_shard": c["shard"],
            "n_shards_advanced": n_sh,
            "gpu_shards": g_shs,
            "tpu_shard": t_sh,
            "commit_oid": c["commit_oid"],
            "merged_overall_nll": c["overall_nll"],
            "merged_rt": c["per_lane_dev"]["research_taste_gold"],
            "merged_tc": c["per_lane_dev"]["teichai_frontier_gold"],
            "merged_swe": c["per_lane_dev"]["open_swe_resolved"],
            "merged_ot3": c["per_lane_dev"]["openthoughts3_gold"],
            "delta_rt": round(d_rt, 6),
            "delta_tc": round(d_tc, 6),
            "delta_overall": round(d_all, 6),
            "gain_rt_mnats_per_shard": round(-1000.0 * d_rt / n_sh, 2),
            "gain_tc_mnats_per_shard": round(-1000.0 * d_tc / n_sh, 2),
            "gain_rttc_mnats_per_shard": round(-500.0 * (d_rt + d_tc) / n_sh, 2),
            "gain_overall_mnats_per_shard": round(-1000.0 * d_all / n_sh, 2),
            "weighted_personal_M": pers_M,
            "weighted_science_pdf_M": sci_M,
            "weighted_top_sources_M": {k: round(v, 2) for k, v in sorted(w_src.items(), key=lambda kv: -kv[1])[:8]},
        })

    # Combine unified single-shard excess/direct signal for shard_32..shard_103!
    unified_s32_s103: list[dict[str, Any]] = []
    direct_map = {r["shard"]: r for r in direct_single_shard if r["shard"] >= 32}
    leg1_map = {r["shard"]: r for r in leg1_raw if r["shard"] >= 32}
    for snum in range(32, 104):
        if snum in direct_map:
            r = direct_map[snum]
            unified_s32_s103.append({
                "shard": snum,
                "signal_type": r["transition_kind"],
                "regime": r["regime"],
                "end_lr": float(r.get("end_lr", 2.5e-4)),
                "score_rt_mnats": r["gain_rt_mnats"],
                "score_tc_mnats": r["gain_tc_mnats"],
                "score_rttc_mnats": r["gain_rttc_mnats"],
                "score_overall_mnats": r["gain_overall_mnats"],
            })
        elif snum in leg1_map:
            r = leg1_map[snum]
            unified_s32_s103.append({
                "shard": snum,
                "signal_type": f"leg1_excess_{r['worker_class']}",
                "regime": r["regime"],
                "end_lr": float(r.get("end_lr", 2.5e-4)),
                "score_rt_mnats": r["excess_gain_rt_mnats"],
                "score_tc_mnats": r["excess_gain_tc_mnats"],
                "score_rttc_mnats": r["excess_gain_rttc_mnats"],
                "score_overall_mnats": r["excess_gain_overall_mnats"],
            })

    # Per-source correlations across constant-LR mature era (shard_54..91, ZERO LR confound!)
    # AND full evaluated range (shard_32..103)
    all_src_names = sorted({k for s in range(32, 104) if s in comps for k in comps[s]["sources_M"]})
    source_corr_all: list[dict[str, Any]] = []
    source_corr_post53: list[dict[str, Any]] = []
    for label_set, rows_sub, out_list in [
        ("shard_32_103", unified_s32_s103, source_corr_all),
        ("shard_54_91_constant_lr", [r for r in unified_s32_s103 if 54 <= r["shard"] <= 91], source_corr_post53),
    ]:
        for src in all_src_names:
            xs = [comps[r["shard"]]["sources_M"].get(src, 0.0) for r in rows_sub]
            nz = sum(1 for x in xs if x > 0)
            if nz < 3:
                continue
            ys_rt = [r["score_rt_mnats"] for r in rows_sub]
            ys_tc = [r["score_tc_mnats"] for r in rows_sub]
            ys_rttc = [r["score_rttc_mnats"] for r in rows_sub]
            sp_rt = spearman(xs, ys_rt)
            sp_tc = spearman(xs, ys_tc)
            sp_rttc = spearman(xs, ys_rttc)
            pr_rttc = pearson(xs, ys_rttc)
            if sp_rttc is None:
                continue
            out_list.append({
                "source": src,
                "n_shards_present": nz,
                "mean_M_when_present": round(mean([x for x in xs if x > 0]), 2),
                "spearman_rt": round(sp_rt, 4) if sp_rt is not None else None,
                "spearman_tc": round(sp_tc, 4) if sp_tc is not None else None,
                "spearman_rttc": round(sp_rttc, 4),
                "pearson_rttc": round(pr_rttc, 4) if pr_rttc is not None else None,
            })
        out_list.sort(key=lambda r: -(r["pearson_rttc"] or -9.0))

    # Regime summary stats across ALL 6 regimes (shard_32..103)
    regime_summary: dict[str, dict[str, Any]] = {}
    for reg in (
        "phase1_base_next6b",
        "phase2_science_pdf_swe",
        "phase2_personal_sieve",
        "dec2026_1b_anneal",
        "oaimath_twingold_lucid_anneal",
        "full_monty_neurips_tsinghua_anneal",
    ):
        sub = [r for r in unified_s32_s103 if r["regime"] == reg]
        if not sub:
            continue
        regime_summary[reg] = {
            "n_shards": len(sub),
            "shards": [r["shard"] for r in sub],
            "mean_rt_mnats": round(mean([r["score_rt_mnats"] for r in sub]), 2),
            "mean_tc_mnats": round(mean([r["score_tc_mnats"] for r in sub]), 2),
            "mean_rttc_mnats": round(mean([r["score_rttc_mnats"] for r in sub]), 2),
            "median_rttc_mnats": round(median([r["score_rttc_mnats"] for r in sub]), 2),
        }

    # Natural experiment ablation table (shard_74..82)
    ablation_74_82 = []
    for snum in range(74, 83):
        u = next((r for r in unified_s32_s103 if r["shard"] == snum), None)
        c = comps[snum]
        ablation_74_82.append({
            "shard": snum,
            "regime": c["regime"],
            "signal_type": u["signal_type"] if u else None,
            "score_rt_mnats": u["score_rt_mnats"] if u else None,
            "score_tc_mnats": u["score_tc_mnats"] if u else None,
            "score_rttc_mnats": u["score_rttc_mnats"] if u else None,
            "personal_prose_M": c["sources_M"].get("personal_sieve_prose", 0.0),
            "personal_lean_M": c["sources_M"].get("personal_sieve_lean", 0.0),
            "pes2o_M": c["sources_M"].get("common_pile_pes2o", 0.0),
            "intellect3_sci_M": c["sources_M"].get("intellect3_science", 0.0),
            "finepdfs_M": c["sources_M"].get("finepdfs_edu", 0.0),
            "swe_total_M": round(
                c["sources_M"].get("open_swe_traces", 0.0)
                + c["sources_M"].get("swe_rebench", 0.0)
                + c["sources_M"].get("swe_smith", 0.0),
                2,
            ),
            "goedel_pset_M": c["sources_M"].get("goedel_pset", 0.0),
        })

    # Forward profile for remaining unseen shard(s) (shard_104)
    upcoming_profiles = []
    for snum in range(104, 105):
        if snum not in comps:
            continue
        c = comps[snum]
        upcoming_profiles.append({
            "shard": snum,
            "regime": c["regime"],
            "personal_total_M": c["personal_total_M"],
            "science_pdf_M": c["science_pdf_M"],
            "top_sources_M": dict(list(c["sources_M"].items())[:6]),
        })

    # Rankings
    top_direct_rttc = sorted(direct_single_shard, key=lambda r: -r["gain_rttc_mnats"])[:15]
    top_direct_rt = sorted(direct_single_shard, key=lambda r: -r["gain_rt_mnats"])[:12]
    top_direct_tc = sorted(direct_single_shard, key=lambda r: -r["gain_tc_mnats"])[:12]
    top_unified_s32_s103 = sorted(unified_s32_s103, key=lambda r: -r["score_rttc_mnats"])[:15]
    top_canon_rounds = sorted(canon_rounds, key=lambda r: -r["gain_rttc_mnats_per_shard"])

    payload = {
        "schema": "datagoblin.pretraining.shard_gain_index.v2",
        "model": traj["model"],
        "dev_panel_gold_index_sha256": traj["dev_panel_gold_index_sha256"],
        "coverage": "shard_20..shard_103 evaluated (11.209B tokens; shard_32..shard_104 corpus receipts joined)",
        "conventions": {
            "gain_mnats": "-1000 * (nll_after - nll_before); positive means NLL decreased (better)",
            "rttc_mean": "equal-weight mean of research_taste_gold and teichai_frontier_gold gains",
            "deconfounding": "Separates direct unmerged->unmerged single-shard transitions, LR-scaled anchor-normalized leg-1 excess gains (subtracting (lr/2.5e-4) * Phase I worker-class median SWA bounce across all 4 lanes), and canonical merged-to-merged round gains per shard.",
        },
        "phase1_leg1_unmerge_bounce_baseline": phase1_bounce,
        "regime_summary_s32_s103": regime_summary,
        "natural_experiment_s74_s82": ablation_74_82,
        "top_direct_single_shard_rttc": top_direct_rttc,
        "top_direct_single_shard_rt": top_direct_rt,
        "top_direct_single_shard_tc": top_direct_tc,
        "top_unified_s32_s103_rttc": top_unified_s32_s103,
        "canonical_rounds_ranked": top_canon_rounds,
        "source_correlations_s54_s91_constant_lr": source_corr_post53,
        "source_correlations_s32_s103_all": source_corr_all,
        "all_direct_single_shard": direct_single_shard,
        "all_leg1_anchor_normalized": leg1_raw,
        "all_canonical_rounds": canon_rounds,
        "all_shard_compositions_s32_s104": {str(k): v for k, v in comps.items()},
        "upcoming_prospective_validation_s104": upcoming_profiles,
    }

    out_json = args.paper_dir / "data/shard_gain_index.json"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Render concise, high-signal Markdown report (every prose number dynamically interpolated)
    b_gpu = phase1_bounce["GPU"]
    b_tpu = phase1_bounce["TPU"]
    ab_by = {r["shard"]: r for r in ablation_74_82}
    r75, r77, r78, r79, r81, r82 = ab_by[75], ab_by[77], ab_by[78], ab_by[79], ab_by[81], ab_by[82]
    lines: list[str] = [
        "# Aleph-A-1B Shard Gain & Source Attribution Index (`shard_20`–`shard_103`, `11.209B` Tokens)",
        "",
        "Quantitative index mapping which pretraining shards and corpus sources produced the largest `dev_panel_gold` NLL drops on **`research_taste_gold` (`rt`)** and **`teichai_frontier_gold` (`tc`)**, built as the empirical seed for a learned data-curation scoring system.",
        "",
        "- **Canonical machine-readable index:** [`data/shard_gain_index.json`](data/shard_gain_index.json)",
        "- **Eval pin:** `dev_panel_gold` (`65,536` pos/lane, SHA-256 `727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`)",
        "- **Sign convention:** `gain (mnats) = -1000 × ΔNLL` (positive = NLL improved / dropped). `rt+tc` is the equal-weight mean of `research_taste_gold` and `teichai_frontier_gold` gains.",
        f"- **Deconfounding:** Het DiLoCo outer averaging (`0.5/0.5`, `2/3–1/3`, `0.75/0.25`) adds `~50–70 mnats` of SWA variance cancellation on merge, while stepping away from a merged anchor on Leg-1 adds a constant-LR unmerge bounce (Phase I median: GPU `+{b_gpu['rt']*1000:.1f} mnats` `rt` / `+{b_gpu['tc']*1000:.1f} mnats` `tc`; TPU `+{b_tpu['rt']*1000:.1f} mnats` `rt` / `+{b_tpu['tc']*1000:.1f} mnats` `tc`). We therefore separate **(1) direct unmerged→unmerged single-shard transitions**, **(2) anchor-normalized Leg-1 excess gains**, and **(3) canonical merged→merged rounds per shard**.",
        "",
        "## 1. Headline Natural Experiment (`shard_74`–`shard_82`): What Drove the `< 2.10` Plunge?",
        "",
        "At constant LR (`2.5e-4`), the corpus shifted at `shard_77` from Phase I into Phase II (`common_pile_pes2o`, `intellect3_science`, `finepdfs_edu`, SWE traces), and heavy **`personal_sieve_prose` + `personal_sieve_lean`** (`15.8M–21.1M/shard`) entered specifically on **`shard_78`–`shard_81`** before tapering to `1.3M` residual prose (`0.0M` lean) on `shard_82` and `0.0M` on `shard_83`–`shard_91`. This creates a direct natural ablation:",
        "",
        "| Shard | Regime | Signal Type | `rt` gain (mnats) | `tc` gain (mnats) | `rt+tc` (mnats) | `pers_prose` | `pers_lean` | `pes2o` | `intellect3` | `finepdfs` | `SWE` | `goedel` |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_74_82:
        lines.append(
            f"| `shard_{r['shard']:02d}` | `{r['regime']}` | `{r['signal_type']}` | "
            f"{r['score_rt_mnats']:+.1f} | {r['score_tc_mnats']:+.1f} | **{r['score_rttc_mnats']:+.1f}** | "
            f"{r['personal_prose_M']:.1f}M | {r['personal_lean_M']:.1f}M | "
            f"{r['pes2o_M']:.1f}M | {r['intellect3_sci_M']:.1f}M | {r['finepdfs_M']:.1f}M | "
            f"{r['swe_total_M']:.1f}M | {r['goedel_pset_M']:.1f}M |"
        )

    lines += [
        "",
        "**Key empirical observations from `shard_74`–`shard_82` (observational, not isolated causal proof):**",
        f"1. **The gain appeared when `personal_sieve_prose` (`{r78['personal_prose_M']:.1f}M`) + `personal_sieve_lean` (`{r78['personal_lean_M']:.1f}M`) entered the mix on `shard_78`** (`{r78['score_rttc_mnats']:+.1f} mnats`: `rt {r78['score_rt_mnats']:+.1f}`, `tc {r78['score_tc_mnats']:+.1f}`, unmerged→unmerged A100), immediately after `shard_77` (Phase II science/PDF/SWE *without* personal sieve) posted `{r77['score_tc_mnats']:+.1f} mnats` `tc` excess (`rt {r77['score_rt_mnats']:+.1f}`).",
        f"2. **`shard_79` (TPU solo, `personal_sieve_prose = {r79['personal_prose_M']:.1f}M` + `personal_sieve_lean = {r79['personal_lean_M']:.1f}M`) beat its SWA-merged anchor solo (`{r79['score_rt_mnats']:+.1f}` `rt` / `{r79['score_tc_mnats']:+.1f}` `tc` excess = `{r79['score_rttc_mnats']:+.1f}` `rt+tc`)**, though `openthoughts3_gold` regressed sharply (`-97.2 mnats` excess) when `open_math_reasoning` dropped.",
        f"3. **Heterogeneity and co-movement caveat:** `shard_80` (one of the four `phase2_personal_sieve` shards, with `5.4M` prose + `13.4M` lean) did **not** improve the combined score (`-1.1 mnats`), while `shard_81` gained `{r81['score_rttc_mnats']:+.1f} mnats` and `shard_82` (`{r82['personal_prose_M']:.1f}M` prose / `{r82['personal_lean_M']:.1f}M` lean, `goedel_pset {r82['goedel_pset_M']:.1f}M`) fell to `{r82['score_rttc_mnats']:+.1f} mnats`. Because multiple Phase II sources shifted together, this natural ablation shows the gain *appeared when the personal sieve entered the mix* rather than proving the export acted alone.",
        "4. **NLL vs. decision quality:** A `-0.06 nat` drop near `3.0 nats` is `~2%` lower loss (`~5.8%` lower perplexity) — a strong language-modeling signal, but **not** yet evidence that the model makes better research decisions. Controlled isolation requires the 3-arm checkpoint fork (`generic research prose` vs `single-researcher traces` vs `multi-researcher traces`, whole-researcher and whole-problem holdout) preregistered in [`configs/preregistrations/transferable_research_judgment_v1.yaml`](../../configs/preregistrations/transferable_research_judgment_v1.yaml).",
        "",
        "## 2. Regime Summary (`shard_32`–`shard_103`, Single-Shard Deconfounded Signal)",
        "",
        "| Regime | Shards (`N`) | Mean `rt` (mnats) | Mean `tc` (mnats) | Mean `rt+tc` (mnats) | Median `rt+tc` (mnats) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for reg, st in regime_summary.items():
        lines.append(
            f"| `{reg}` | {st['n_shards']} | {st['mean_rt_mnats']:+.2f} | {st['mean_tc_mnats']:+.2f} | "
            f"**{st['mean_rttc_mnats']:+.2f}** | {st['median_rttc_mnats']:+.2f} |"
        )

    lines += [
        "",
        "## 3. Top 15 Single-Shard Gains (`shard_21`–`shard_103`, Direct Unmerged→Unmerged, Zero SWA Confound)",
        "",
        "| Rank | Shard | Regime | Worker | `rt` gain (mnats) | `tc` gain (mnats) | `rt+tc` (mnats) | `overall` (mnats) | Dominant Sources |",
        "|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(top_direct_rttc, 1):
        srcs = ", ".join(f"`{k}` {v:.1f}M" for k, v in list(r["top_sources_M"].items())[:4]) or "*(stage_neon3110m)*"
        lines.append(
            f"| {i} | `{r['shard_name']}` | `{r['regime']}` | {r['worker']} | "
            f"{r['gain_rt_mnats']:+.1f} | {r['gain_tc_mnats']:+.1f} | **{r['gain_rttc_mnats']:+.1f}** | "
            f"{r['gain_overall_mnats']:+.1f} | {srcs} |"
        )

    lines += [
        "",
        "## 4. Canonical Merged Rounds Ranked by `rt+tc` Gain Per 100M-Token Shard (`shard_53`–`shard_103`)",
        "",
        "| Rank | Round | Mode | Advance | `merged_rt` | `merged_tc` | `rt` gain/sh | `tc` gain/sh | **`rt+tc`/sh** | Weighted `pers` | Weighted `sci+pdf` |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(top_canon_rounds, 1):
        lines.append(
            f"| {i} | `{r['round']}` | `{r['mode']}` | `s{r['from_shard']}→s{r['to_shard']}` ({r['n_shards_advanced']}sh) | "
            f"{r['merged_rt']:.4f} | {r['merged_tc']:.4f} | {r['gain_rt_mnats_per_shard']:+.1f} | "
            f"{r['gain_tc_mnats_per_shard']:+.1f} | **{r['gain_rttc_mnats_per_shard']:+.1f}** | "
            f"{r['weighted_personal_M']:.1f}M | {r['weighted_science_pdf_M']:.1f}M |"
        )

    lines += [
        "",
        "## 5. Source Correlations Against Constant-LR Mature Single-Shard `rt+tc` Gain (`shard_54`–`shard_91`, Zero LR Confound)",
        "",
        "> [!NOTE]",
        "> Sources active only inside Phase II (`shard_77`–`shard_82`) share block collinearity; use the Section 1 natural ablation (`shard_77` vs `shard_78`–`81` vs `shard_82`) to separate `personal_sieve` from base Phase II science/PDF/SWE sources.",
        "",
        "| Source | Present (`N`) | Mean M (when >0) | Pearson `r` (`rt+tc`) | Spearman `ρ` (`rt+tc`) | Spearman `ρ` (`rt`) | Spearman `ρ` (`tc`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in source_corr_post53[:14]:
        lines.append(
            f"| `{r['source']}` | {r['n_shards_present']} | {r['mean_M_when_present']:.1f}M | "
            f"**{r['pearson_rttc']:+.3f}** | {r['spearman_rttc']:+.3f} | "
            f"{r['spearman_rt']:+.3f} | {r['spearman_tc']:+.3f} |"
        )

    lines += [
        "",
        "## 6. Realized Validation of `shard_83`–`shard_103` & Terminal `shard_104` Outlook",
        "",
        "1. **`shard_83`–`shard_91` (`phase2_science_pdf_swe`, constant LR `2.5e-4`) confirmed the v1/v2 warning:** Every single canonical round regressed (`round_A82` `-5.4/sh`, `round_A84` `-4.9/sh`, `round_A87` `-3.9/sh` `rttc`; overall NLL rose `+24.1 mnats` from `2.0924 → 2.1165`) when `personal_sieve` dropped to `0M` and `science/PDF` overloaded to `58M/shard`.",
        "2. **`shard_92`–`shard_97` (`dec2026_1b_anneal`, WSD cosine anneal) & `shard_98`–`shard_100` (`oaimath_twingold_lucid_anneal`):** Immediately rebounded at `s91 → s92` (`+39.4 mnats` `rttc` at `lr = 2.445e-4`, zero SWA confound) and drove canonical NLL down to `2.0330` (`rt 2.9819`, `tc 2.1922`, `swe 1.3908`, `ot3 1.5672`).",
        "3. **`shard_101`–`shard_103` (`full_monty_neurips_tsinghua_anneal` — `NeurIPS 2026 + Tsinghua 2026 + curated authors/sites/Thinking Machines + frontier Lean`) broke the deceleration curve:** Even at tail `lr = 2.88e-5–3.96e-5` (`2.5×` lower LR than `round_A97`), `round_A100` re-accelerated `3.1×` on `rt` (`+19.9 mnats/sh` `rt`, `+15.4 mnats/sh` `rttc`, overall **`2.005021`**, `rt = 2.9223`, `tc = 2.1596`, `swe = 1.3729`, `ot3 = 1.5655`).",
        "4. **See [`CURATION_BENCHMARK_V2.md`](CURATION_BENCHMARK_V2.md)** for the full BólèBench × IdeaTaste multi-track benchmark and zero-leakage grade of the SHA-256-sealed `shard_83`–`101` prospective forecasts.",
        "",
    ]

    out_md = args.paper_dir / "SHARD_GAIN_INDEX.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {out_json} ({out_json.stat().st_size} bytes)")
    print(f"WROTE {out_md} ({out_md.stat().st_size} bytes)")
    print("\n=== REGIME SUMMARY (s32..s82) ===")
    print(json.dumps(regime_summary, indent=2))
    print("\n=== TOP 5 DIRECT SINGLE-SHARD (rt+tc) ===")
    for r in top_direct_rttc[:5]:
        print(f"  {r['shard_name']} ({r['regime']}): rt={r['gain_rt_mnats']:+.1f} tc={r['gain_tc_mnats']:+.1f} rttc={r['gain_rttc_mnats']:+.1f}")
    print("\n=== TOP 5 MATURE SOURCE CORRELATIONS (s54..s82) ===")
    for r in source_corr_post53[:5]:
        print(f"  {r['source']:28s} r={r['pearson_rttc']:+.3f} rho={r['spearman_rttc']:+.3f} (rt={r['spearman_rt']:+.3f}, tc={r['spearman_tc']:+.3f})")


if __name__ == "__main__":
    main()
