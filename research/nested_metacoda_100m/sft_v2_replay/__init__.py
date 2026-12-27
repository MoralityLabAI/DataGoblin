"""Replay-Anchored SFT v2 & Calibrated Non-Saturated Behavioral Suite (NMC-100M-SFT-V2-REPLAY).

Cleanly separated from the 10 frozen preregistration files in ../SHA256SUMS.json.
Strictly trains on nmc_fit_atlas [61001..61096] + already-seen 60M pretraining replay packs,
evaluates ONLY on disjoint nmc_dev_pilot [62001..62096], and NEVER opens nmc_confirm_sealed.
"""
