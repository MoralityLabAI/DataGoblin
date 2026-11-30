# Checked v3 pilot
Six new original families: key-door navigation, crate push, constrained transport, precedence courier, exact cover, difference constraints. Four game families (8M maximum screened positions) and two frontier reasoning families (4M maximum). Each family has a 2M token cap and 30,000 attempt ceiling; the receipt reports actual screened yield and difficulty distribution. Rejected unsolved or short trajectories remain in counts. Game state-space search uses predecessor BFS and layer-set closure against shared deterministic rules; courier and exact cover use subset DP and independent enumeration; difference constraints use Bellman-Ford and Floyd-Warshall with a concrete witness. 
Screen against the entire original 4,997,421-position procedural payload and all 15,997,276 original v2 positions (including rejected v2 rows, conservatively), plus shared cross-family windows for surviving v3 candidates. Reconstruct and verify v2 shards against their original manifests. V3 payloads are deterministic gzip, exact-token counted with the frozen tokenizer and fully regenerated before publication. The output is additive candidate material only if private historical and sealed evaluation admission later succeeds. No live training configuration changes. 
Run:
```sh
python generate_checked_v3.py --self-test
python generate_checked_v3.py --indexes /data/aleph-source-indexes --out /data/checked-v3 --positions 2000000 --max-attempts 30000
```
