# Native research expansion and frontier replay

The existing frontier-scale manifest contains 118,648,391 screened positions. Replay it from the Git checkout using:

```sh
python replay_frontier_scale.py --work /data/aleph-next1150m --max-positions 120000000
```

Default mode is review-only. Explicit approval must bind the uncompressed manifest, source-pins digest and approved original source labels. Traces retain unverified status; no historical or sealed-eval data is accessed on public CI. The native audit expands nine pinned public repositories, using prior source hashes and roots as exclusions. MathCan and tensor-lab are resolved under the exact `patrickdugan/MathCan` and `patrickdugan/tensor-lab` names; the personal source gate requires explicit review-pending immutable tree pins. The v2 index supersedes (does not add to) the seven-repository expansion index. The v1 selected rows must be an exact prefix of v2. Both newly pinned repositories must complete candidate screening before v2 is published. Formal proof sources require separate formal-lane verification and are not admitted here. Source rights and private historical admission are still required.

The updated coverage receipt deducts the 1,341,757 positions removed by the checked-v2 diversity audit.
