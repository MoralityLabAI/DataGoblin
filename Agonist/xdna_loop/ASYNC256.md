# XDNA-LOOP-06: bounded asynchronous transport prototype

Status: real CPU worker threads; simulated transport, no hardware runtime. The opaque serial C API owns four weight shards across requests and uses four worker threads. One command slot and one reply slot per worker are protected by a shared mutex/condition variable. The coordinator submits to all four workers before waiting for the barrier. Workers calculate independently outside the lock. A new weight epoch stops and joins the old workers before replacing weights and starting new threads.

A single monotonic-clock deadline covers BEGIN, all adaptive rounds and END; caller chooses 1..10,000 ms. The coordinator validates tags, checksums, reply kind, ACK zero payload and dot bounds before using replies. Both command and reply checksums cover explicit little-endian fields and payload words (FNV-1a, accidental corruption detection only). The final output and stats are committed only after all END acknowledgements and a final deadline check. Invalid inputs leave the context usable; internal error, timeout or missed requested injection poisons it. Destruction signals cooperative stop and joins all threads. No wall-clock guarantee under OS scheduling, forced cancellation or hardware recovery is implied. Caller must serialize API calls and provide disjoint buffers of the documented sizes.

## Qualification

```sh
make -f async.mk test-async
make -f async.mk clean-async
make -f async.mk test-async CXX=clang++ CXXFLAGS='-O1 -g -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-omit-frame-pointer'
make -f async.mk clean-async
make -f async.mk test-async CXX=g++ CXXFLAGS='-O1 -g -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=thread'
```

All three local builds passed 512 replay jobs across 32 epochs (448 valid complete packet matches to stage 05, 64 invalid requests, 1,728 rounds). Stage 05 was previously qualified against the fixed schedule and integer oracle. Caller-owned matrices are wiped after load. Fault suite: 36 deadline expirations (drop command, drop reply, cooperative stall at every shard/phase), 60 protocol failures (stale or duplicate reply substitution, corrupted command/reply, out-of-range dot with valid checksum, invalid command tag with valid checksum), and one missed injection after adaptive exit. All 97 leave output/stats untouched and reject further loads/runs on the poisoned context. Fresh context and invalid caller-fault controls are tested. Duplicate injection substitutes a previous reply for an expected reply; arbitrary late extra messages, multi-client interleavings and untrusted adversaries are outside this simulator. Fault injection is a test API, not a production device feature.

Stats count logical frames and payloads, with a hypothetical 36-byte tag/checksum header per command/reply. Actual in-process objects contain full arrays, padding and test metadata; no serialized wire format or real DMA measurement. No timing speedup claim. The eight-round limit and single request at a time are deliberate.

## Hardware handoff

Compile/route/execute the existing finite IRON graph first. Then implement a supported transport that can preserve weight residency across requests. Validate actual queues, tagged replies, coherency, deadlines and driver-specific reset/cancellation receipts; a CPU condition-variable test cannot establish those properties on XDNA. Compare against an optimized resident-weight XRT baseline. No automatic device access or firmware modifications.
